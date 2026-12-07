"""Draw the figures of the test-time augmentation guide from `results/`."""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).parent / "results"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
MODELS = {
    "resnet18.tv_in1k": "ResNet18 (torchvision)",
    "resnet18.a1_in1k": "ResNet18 (timm a1)",
    "resnet50.tv_in1k": "ResNet50 (torchvision)",
    "resnet50.a1_in1k": "ResNet50 (timm a1)",
    "convnext_tiny.fb_in1k": "ConvNeXt-T",
    "vit_base_patch16_224.augreg_in21k_ft_in1k": "ViT-B/16 (IN-21k)",
    "convnext_base.fb_in22k_ft_in1k": "ConvNeXt-B (IN-22k)",
}
POLICIES = [
    ("hflip", "flip: 2 passes at 224 px", BLUE),
    ("ten_crop", "ten-crop: 10 passes at 224 px", ORANGE),
    ("res288_hflip", "288 px + flip: cost of 3.3 passes", AQUA),
]
VIEW_GROUPS = {
    "horizontal flip": ["center_hflip"],
    "zoom in 1.15×": ["zoom_in"],
    "zoom out": ["zoom_out"],
    "corner crop": ["crop_tl", "crop_tr", "crop_bl", "crop_br"],
    "gamma": ["gamma_80", "gamma_125"],
    "brightness ±0.2": ["brightness_up", "brightness_down"],
    "contrast ±0.2": ["contrast_up", "contrast_down"],
    "rotate ±10°": ["rotate_p10", "rotate_m10"],
    "Gaussian blur": ["blur"],
    "JPEG quality 50": ["jpeg_50"],
    "Gaussian noise": ["noise"],
    "grayscale": ["grayscale"],
    "rotate 90° / 270°": ["rot90", "rot270"],
    "upside down": ["vflip", "rot180"],
}


def load_imagenet() -> dict[str, dict]:
    return {name: json.loads((RESULTS / "imagenet" / f"{name}.json").read_text()) for name in MODELS}


def style(ax: plt.Axes) -> None:
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=INK)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, format="webp", pil_kwargs={"quality": 90})
    plt.close(fig)


def policy_gains(results: dict[str, dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 8), dpi=140)
    height = 0.26
    for row, (model, label) in enumerate(MODELS.items()):
        policies = results[model]["policies"]
        single = policies["single"]["mean_prob"]["top1"]
        ax.text(-0.04, row, f"{label}\n{single:.1%} with one view", ha="right", va="center", fontsize=11)
        for slot, (policy, _, color) in enumerate(POLICIES):
            y = row + (slot - 1) * (height + 0.02)
            if policy not in policies:
                ax.text(0.03, y, "no 288 px run", va="center", fontsize=9, color=MUTED)
                continue
            gain = 100 * (policies[policy]["mean_prob"]["top1"] - single)
            ax.barh(y, gain, height=height, color=color)
            ax.text(gain + 0.03, y, f"+{gain:.2f}", va="center", fontsize=9.5, color=INK)
    style(ax)
    ax.set_yticks([])
    ax.set_xlim(0, 2.85)
    ax.set_ylim(len(MODELS) - 0.5, -0.6)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel("top-1 gain over one 224 px view, percentage points", color=MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, _, color in POLICIES]
    fig.legend(handles, [label for _, label, _ in POLICIES], loc="upper center", ncols=3, frameon=False, fontsize=10.5)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.93, bottom=0.07)
    save(fig, path)


def single_views(results: dict[str, dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6.4), dpi=140)
    for row, views in enumerate(VIEW_GROUPS.values()):
        deltas = [
            100 * (statistics.mean(r["views"][v]["top1"] for v in views) - r["views"]["center"]["top1"])
            for r in results.values()
        ]
        median = statistics.median(deltas)
        ax.plot([min(deltas), max(deltas)], [row, row], color=BLUE, alpha=0.35, linewidth=5, solid_capstyle="round")
        ax.plot(median, row, "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.text(2, row, f"{median:+.1f}", va="center", ha="left", fontsize=10.5)
    style(ax)
    ax.set_yticks(range(len(VIEW_GROUPS)), list(VIEW_GROUPS), fontsize=11)
    ax.set_ylim(len(VIEW_GROUPS) - 0.5, -0.5)
    ax.set_xlim(-31, 5)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_xlabel(
        "top-1 change when the model sees only this view, percentage points\n"
        "dot: median of 7 ImageNet models, bar: lowest to highest",
        color=MUTED,
    )
    fig.subplots_adjust(left=0.17, right=0.98, top=0.98, bottom=0.13)
    save(fig, path)


def eurosat(path: Path) -> None:
    runs = json.loads((RESULTS / "eurosat.json").read_text())["runs"]
    arms = {"none": "no flips or rotations", "hflip": "horizontal flip", "d4": "D4"}
    series = [("single", "one view", BLUE), ("hflip", "TTA: flip (2 views)", ORANGE), ("d4", "TTA: D4 (8 views)", AQUA)]
    fig, ax = plt.subplots(figsize=(10, 5), dpi=140)
    for column, arm in enumerate(arms):
        for slot, (key, _, color) in enumerate(series):
            values = [100 * run[key] for run in runs if run["train_augmentation"] == arm]
            x = column + (slot - 1) * 0.22
            mean = statistics.mean(values)
            ax.errorbar(x, mean, yerr=statistics.stdev(values), fmt="o", color=color, markersize=9, elinewidth=1.5)
            ax.text(x, mean + 0.42, f"{mean:.1f}", ha="center", fontsize=10.5)
    style(ax)
    ax.set_xticks(range(len(arms)), [f"trained with: {label}" for label in arms.values()], fontsize=11)
    ax.set_ylim(83.5, 90)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_ylabel("EuroSAT test accuracy, %  (mean ± std of 5 seeds)", color=MUTED)
    handles = [plt.Line2D([], [], color=color, marker="o", linestyle="", markersize=9) for _, _, color in series]
    fig.legend(handles, [label for _, label, _ in series], loc="upper center", ncols=3, frameon=False, fontsize=11)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.08)
    save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    results = load_imagenet()
    policy_gains(results, output / "tta-gains-seven-models.webp")
    single_views(results, output / "tta-single-view-accuracy.webp")
    eurosat(output / "tta-d4-eurosat.webp")


if __name__ == "__main__":
    main()
