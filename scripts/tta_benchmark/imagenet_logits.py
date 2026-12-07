"""Cache ImageNet validation logits for every test-time augmentation view of several timm models.

One `<model>.npy` file (float16, images x views x 1000) plus `<model>.json` per model.
A finished model is skipped on restart.
"""

import argparse
import json
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import timm
import torch
from torch.utils.data import DataLoader, Dataset

MODELS = [
    "resnet18.tv_in1k",
    "resnet18.a1_in1k",
    "resnet50.tv_in1k",
    "resnet50.a1_in1k",
    "convnext_tiny.fb_in1k",
    "vit_base_patch16_224.augreg_in21k_ft_in1k",
    "convnext_base.fb_in22k_ft_in1k",
]
INTERPOLATION = {"bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC}
HIGH_RES = 288

# Views computed from the same center crop as the single-view baseline.
CROP_VIEWS = {
    "vflip": A.VerticalFlip(p=1),
    "rot90": A.D4(group_element="r90", p=1),
    "rot180": A.D4(group_element="r180", p=1),
    "rot270": A.D4(group_element="r270", p=1),
    "transpose": A.D4(group_element="t", p=1),
    "antitranspose": A.D4(group_element="hvt", p=1),
    "rotate_p10": A.Rotate(angle_range=(10, 10), border_mode=cv2.BORDER_REFLECT_101, p=1),
    "rotate_m10": A.Rotate(angle_range=(-10, -10), border_mode=cv2.BORDER_REFLECT_101, p=1),
    "brightness_up": A.RandomBrightnessContrast(brightness_range=(0.2, 0.2), contrast_range=(0, 0), p=1),
    "brightness_down": A.RandomBrightnessContrast(brightness_range=(-0.2, -0.2), contrast_range=(0, 0), p=1),
    "contrast_up": A.RandomBrightnessContrast(brightness_range=(0, 0), contrast_range=(0.2, 0.2), p=1),
    "contrast_down": A.RandomBrightnessContrast(brightness_range=(0, 0), contrast_range=(-0.2, -0.2), p=1),
    "gamma_80": A.RandomGamma(gamma_range=(80, 80), p=1),
    "gamma_125": A.RandomGamma(gamma_range=(125, 125), p=1),
    "grayscale": A.ToGray(p=1),
    "blur": A.GaussianBlur(blur_range=(5, 5), sigma_range=(1.0, 1.0), p=1),
    "jpeg_50": A.ImageCompression(quality_range=(50, 50), p=1),
    "noise": A.Compose([A.GaussNoise(std_range=(0.04, 0.04), p=1)], seed=137),
}


def resize(short_side: int, interpolation: int) -> A.SmallestMaxSize:
    return A.SmallestMaxSize(max_size=short_side, interpolation=interpolation, area_for_downscale="image", p=1)


class Views(Dataset):
    def __init__(self, paths: list[Path], labels: list[int], cfg: dict, high_res: bool) -> None:
        self.paths, self.labels = paths, labels
        self.size = cfg["input_size"][-1]
        interpolation = INTERPOLATION[cfg["interpolation"]]
        short = int(self.size / cfg["crop_pct"])
        self.resize = resize(short, interpolation)
        self.zoom_in = resize(round(short * 1.15), interpolation)
        self.zoom_out = resize(self.size, interpolation)
        self.resize_high = resize(HIGH_RES, interpolation) if high_res else None
        self.crop = A.CenterCrop(height=self.size, width=self.size, p=1)
        self.crop_high = A.CenterCrop(height=HIGH_RES, width=HIGH_RES, p=1)
        self.flip = A.HorizontalFlip(p=1)

    def __len__(self) -> int:
        return len(self.paths)

    def _views(self, image: np.ndarray) -> dict[str, np.ndarray]:
        size = self.size
        resized = self.resize(image=image)["image"]
        h, w = resized.shape[:2]
        center = self.crop(image=resized)["image"]
        views = {
            "center": center,
            "crop_tl": resized[:size, :size],
            "crop_tr": resized[:size, w - size :],
            "crop_bl": resized[h - size :, :size],
            "crop_br": resized[h - size :, w - size :],
            "zoom_in": self.crop(image=self.zoom_in(image=image)["image"])["image"],
            "zoom_out": self.crop(image=self.zoom_out(image=image)["image"])["image"],
        }
        views |= {f"{name}_hflip": self.flip(image=view)["image"] for name, view in list(views.items())}
        views |= {name: transform(image=center)["image"] for name, transform in CROP_VIEWS.items()}
        return views

    def __getitem__(self, index: int) -> tuple[dict[str, torch.Tensor], int]:
        image = cv2.cvtColor(cv2.imread(str(self.paths[index]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        views = self._views(image)
        if self.resize_high is not None:
            views["res288"] = self.crop_high(image=self.resize_high(image=image)["image"])["image"]
            views["res288_hflip"] = self.flip(image=views["res288"])["image"]
        # uint8 keeps the worker-to-GPU batches 4x smaller; normalization happens on the GPU.
        return {name: torch.from_numpy(view.copy()) for name, view in views.items()}, self.labels[index]


def forward(model: torch.nn.Module, views: dict[str, torch.Tensor], cfg: dict) -> np.ndarray:
    """Return (images, views, classes) logits; views of one size share GPU batches."""
    mean = torch.tensor(cfg["mean"], device="cuda").view(1, 3, 1, 1) * 255
    std = torch.tensor(cfg["std"], device="cuda").view(1, 3, 1, 1) * 255
    names = list(views)
    images = len(views[names[0]])
    outputs: dict[str, torch.Tensor] = {}
    for size in sorted({view.shape[1] for view in views.values()}):
        group = [name for name in names if views[name].shape[1] == size]
        stacked = torch.cat([views[name] for name in group])
        logits = []
        for chunk in stacked.split(256 if size <= 224 else 128):
            x = chunk.cuda(non_blocking=True).permute(0, 3, 1, 2).float()
            logits.append(model(((x - mean) / std).contiguous(memory_format=torch.channels_last)).float())
        outputs |= dict(zip(group, torch.cat(logits).split(images), strict=True))
    return torch.stack([outputs[name] for name in names], dim=1).cpu().numpy().astype(np.float16)


def list_validation(root: Path, labels_file: Path) -> tuple[list[Path], list[int]]:
    paths = sorted(root.rglob("*.JPEG"), key=lambda path: path.name)
    if len(paths) != 50_000:
        raise RuntimeError(f"expected 50000 validation images, found {len(paths)}")
    return paths, json.loads(labels_file.read_text())


def latency_ms(model: torch.nn.Module, size: int, batch: int) -> float:
    x = torch.randn(batch, 3, size, size, device="cuda").contiguous(memory_format=torch.channels_last)
    times = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for step in range(60):
            torch.cuda.synchronize()
            start = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            if step >= 10:
                times.append(time.perf_counter() - start)
    return float(np.median(times) * 1000)


def run(name: str, args: argparse.Namespace) -> None:
    done = args.output / f"{name}.json"
    if done.exists():
        print(f"{name}: already done")
        return
    model = timm.create_model(name, pretrained=True).eval().cuda().to(memory_format=torch.channels_last)
    cfg = timm.data.resolve_model_data_config(model)
    high_res = not name.startswith("vit")
    paths, labels = list_validation(args.data, args.labels)
    if args.limit:
        paths, labels = paths[: args.limit], labels[: args.limit]
    loader = DataLoader(
        Views(paths, labels, cfg, high_res), batch_size=args.batch, num_workers=args.workers, pin_memory=True
    )
    logits, view_names, start, offset = None, [], time.time(), 0
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for views, target in loader:
            outputs = forward(model, views, cfg)
            if logits is None:
                view_names = list(views)
                logits = np.lib.format.open_memmap(
                    args.output / f"{name}.npy", mode="w+", dtype=np.float16, shape=(len(paths), len(view_names), 1000)
                )
            logits[offset : offset + len(target)] = outputs
            offset += len(target)
            if offset % (args.batch * 40) == 0:
                print(f"{name}: {offset}/{len(paths)} {offset / (time.time() - start):.0f} img/s", flush=True)
    logits.flush()
    center = logits[:, view_names.index("center")]
    top1 = float((center.argmax(1) == np.array(labels)).mean())
    print(f"{name}: center-crop top-1 {top1:.4f}", flush=True)
    size = cfg["input_size"][-1]
    latency = {str(batch): latency_ms(model, size, batch) for batch in (1, 2, 5, 8, 10, 16)}
    meta = {
        "model": name,
        "views": view_names,
        "center_top1": top1,
        "input_size": size,
        "crop_pct": cfg["crop_pct"],
        "interpolation": cfg["interpolation"],
        "params_m": sum(p.numel() for p in model.parameters()) / 1e6,
        "latency_ms_by_batch": latency,
        "latency_ms_res288": latency_ms(model, HIGH_RES, 1) if high_res else None,
        "gpu": torch.cuda.get_device_name(0),
        "versions": {"albumentationsx": A.__version__, "timm": timm.__version__, "torch": torch.__version__},
    }
    done.write_text(json.dumps(meta, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--models", nargs="+", default=MODELS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(0)
    for name in args.models:
        run(name, args)


if __name__ == "__main__":
    main()
