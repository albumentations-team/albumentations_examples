"""Does D4 test-time augmentation help more when D4 was part of training? ResNet18 from scratch on EuroSAT."""

import argparse
import json
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import EuroSAT

D4_ELEMENTS = ["e", "r90", "r180", "r270", "h", "v", "t", "hvt"]
TRAIN_AUGMENTATIONS = {"none": [], "hflip": [A.HorizontalFlip(p=0.5)], "d4": [A.D4(p=1)]}
TTA = {"single": ["e"], "hflip": ["e", "h"], "d4": D4_ELEMENTS}
PER_CLASS_TRAIN = 200
EPOCHS = 80


class Train(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, augmentation: str, seed: int) -> None:
        self.images, self.labels = images, labels
        self.transform = A.Compose(
            [*TRAIN_AUGMENTATIONS[augmentation], A.RandomCrop(64, 64, p=1), A.Normalize(p=1)],
            seed=seed,
        )
        self.pad = A.Pad(padding=6, border_mode=cv2.BORDER_REFLECT_101, p=1)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        padded = self.pad(image=self.images[index])["image"]
        image = self.transform(image=padded)["image"]
        return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1), int(self.labels[index])


def train(images: np.ndarray, labels: np.ndarray, augmentation: str, seed: int) -> torch.nn.Module:
    torch.manual_seed(seed)
    loader = DataLoader(
        Train(images, labels, augmentation, seed),
        batch_size=128,
        shuffle=True,
        num_workers=8,
        persistent_workers=True,
        drop_last=True,
    )
    model = timm.create_model("resnet18", pretrained=False, num_classes=10).cuda()
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0.0}], lr=1e-3
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=EPOCHS * len(loader))
    for _ in range(EPOCHS):
        for x, y in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x.cuda()), y.cuda())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return model.eval()


def evaluate(model: torch.nn.Module, images: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    normalize = A.Normalize(p=1)
    totals = {}
    with torch.inference_mode():
        for element in D4_ELEMENTS:
            transform = A.D4(group_element=element, p=1)
            outputs = []
            for start in range(0, len(images), 1024):
                batch = np.stack(
                    [
                        normalize(image=np.ascontiguousarray(transform(image=i)["image"]))["image"]
                        for i in images[start : start + 1024]
                    ]
                )
                outputs.append(model(torch.from_numpy(batch).permute(0, 3, 1, 2).cuda()).float().cpu())
            totals[element] = torch.cat(outputs)
    target = torch.from_numpy(labels)
    return {
        name: float((torch.stack([totals[e] for e in elements]).mean(0).argmax(1) == target).float().mean())
        for name, elements in TTA.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    cv2.setNumThreads(0)
    dataset = EuroSAT(root=str(args.root), download=True)
    images = np.stack([np.array(image) for image, _ in dataset])
    labels = np.array([label for _, label in dataset])
    rows = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        train_index = np.concatenate(
            [rng.choice(np.flatnonzero(labels == c), PER_CLASS_TRAIN, replace=False) for c in range(10)]
        )
        test_index = np.setdiff1d(np.arange(len(labels)), train_index)
        for augmentation in TRAIN_AUGMENTATIONS:
            model = train(images[train_index], labels[train_index], augmentation, seed)
            scores = evaluate(model, images[test_index], labels[test_index])
            rows.append({"seed": seed, "train_augmentation": augmentation, **scores})
            print(rows[-1], flush=True)
            args.output.write_text(
                json.dumps(
                    {"train_images": len(train_index), "test_images": len(test_index), "epochs": EPOCHS, "runs": rows},
                    indent=1,
                )
            )


if __name__ == "__main__":
    main()
