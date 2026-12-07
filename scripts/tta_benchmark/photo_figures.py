"""Draw the two photo illustrations of the guide from real model predictions.

Uses `woman.jpeg` and `original_parrot.jpg` from the `images/` folder of this repository.
"""

import argparse
from pathlib import Path

import albumentations as A
import cv2
import matplotlib as mpl
import numpy as np
import timm
import torch
from torchvision.models import ResNet50_Weights
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50

mpl.use("Agg")
import matplotlib.pyplot as plt

IMAGES = Path(__file__).parents[2] / "images"
INK, MUTED, BLUE = "#191919", "#666666", "#257de0"
UPRIGHT = ["original", "horizontal flip", "zoom in", "zoom out"]
BIRD_CLASS = 3
to_array = A.Normalize()


def to_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(to_array(image=np.ascontiguousarray(image))["image"]).permute(2, 0, 1)[None]


def resized_center(image: np.ndarray, short_side: int) -> np.ndarray:
    resize = A.SmallestMaxSize(max_size=short_side, area_for_downscale="image")
    return A.CenterCrop(224, 224)(image=resize(image=image)["image"])["image"]


def classification_figure(path: Path) -> None:
    model = timm.create_model("resnet50.tv_in1k", pretrained=True).eval()
    categories = ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
    image = cv2.imread(str(IMAGES / "woman.jpeg"), cv2.IMREAD_COLOR_RGB)
    base = resized_center(image, 256)
    views = {
        "original": base,
        "horizontal flip": A.HorizontalFlip(p=1)(image=base)["image"],
        "zoom in": resized_center(image, 294),
        "zoom out": resized_center(image, 224),
        "upside down": A.VerticalFlip(p=1)(image=base)["image"],
        "rotated 90°": A.D4(group_element="r90", p=1)(image=base)["image"],
    }
    probabilities = {name: model(to_tensor(view))[0].softmax(-1) for name, view in views.items()}
    average = torch.stack([probabilities[name] for name in UPRIGHT]).mean(0)

    fig, axes = plt.subplots(2, 4, figsize=(12, 7.6), dpi=140)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, view) in zip(axes.flat, views.items(), strict=False):
        ax.imshow(view)
        top, index = probabilities[name].topk(2)
        for y, text, size, color, weight in (
            (-0.04, name, 12, MUTED, "normal"),
            (-0.13, f"{categories[index[0]]} {top[0]:.0%}", 14, INK, "bold"),
            (-0.235, f"{categories[index[1]]} {top[1]:.0%}", 11, MUTED, "normal"),
        ):
            ax.text(
                0.5,
                y,
                text,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=size,
                color=color,
                fontweight=weight,
            )
    card = fig.add_subplot(2, 2, 4)
    card.axis("off")
    card.text(0.5, 0.92, "average of the four upright views", ha="center", fontsize=13, color=MUTED)
    for row, (p, index) in enumerate(zip(*average.topk(3), strict=True)):
        y = 0.68 - row * 0.22
        card.barh(y, float(p), height=0.09, color=BLUE, left=0.34)
        card.text(0.32, y, categories[index], ha="right", va="center", fontsize=13)
        card.text(0.36 + float(p), y, f"{p:.0%}", ha="left", va="center", fontsize=13)
    card.set_xlim(0, 1.25)
    card.set_ylim(0, 1)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.115, hspace=0.36, wspace=0.05)
    fig.savefig(path, format="webp", pil_kwargs={"quality": 88})
    plt.close(fig)


def segmentation_figure(path: Path) -> None:
    model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1).eval()
    source = cv2.imread(str(IMAGES / "original_parrot.jpg"), cv2.IMREAD_COLOR_RGB)
    image = A.SmallestMaxSize(max_size=520, area_for_downscale="image")(image=source)["image"]
    flip = A.HorizontalFlip(p=1)

    def probabilities(view: np.ndarray) -> np.ndarray:
        return model(to_tensor(view))["out"][0].softmax(0).permute(1, 2, 0).numpy()

    original = probabilities(image)
    mirrored = probabilities(flip(image=image)["image"])
    panels = {
        "input": None,
        "averaged without inverse()": (original + mirrored) / 2,
        "averaged after inverse()": (original + flip.inverse()(image=mirrored)["image"]) / 2,
    }
    gray = np.repeat(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2).astype(np.float32)
    tint = np.array([37, 125, 224], np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.35), dpi=140)
    for ax, (title, average) in zip(axes, panels.items(), strict=True):
        ax.axis("off")
        if average is None:
            ax.imshow(image)
        else:
            alpha = np.clip(average[..., BIRD_CLASS], 0, 1)[..., None] * 0.85
            ax.imshow((gray * (1 - alpha) + tint * alpha).astype(np.uint8))
        ax.set_title(title, fontsize=13, color=INK, pad=8)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.01, wspace=0.03)
    fig.savefig(path, format="webp", pil_kwargs={"quality": 88})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    with torch.inference_mode():
        classification_figure(output / "tta-views-of-one-photo.webp")
        segmentation_figure(output / "tta-segmentation-inverse.webp")


if __name__ == "__main__":
    main()
