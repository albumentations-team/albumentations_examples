# Test-time augmentation benchmark

Code and raw results behind the [test-time augmentation guide](https://albumentations.ai/docs/4-advanced-guides/test-time-augmentation/). Run on 2026-12-07 (run id `tta-guide-20261207`), on one NVIDIA L4.

## Questions

1. How much does each kind of test-time view add to pretrained ImageNet classifiers, and does the gain depend on the model?
2. How does multi-view inference compare with spending the compute on a higher input resolution?
3. Which aggregation rule works best, and can extra views be limited to uncertain images?
4. On top-down imagery, how does D4 test-time augmentation interact with D4 training augmentation?

## Experiment `imagenet-tta-views-v1`

- **Data:** the 50,000 ILSVRC2012 validation images.
- **Models (timm weights):** `resnet18.tv_in1k`, `resnet18.a1_in1k`, `resnet50.tv_in1k`, `resnet50.a1_in1k`, `convnext_tiny.fb_in1k`, `vit_base_patch16_224.augreg_in21k_ft_in1k`, `convnext_base.fb_in22k_ft_in1k`.
- **Preprocessing:** `SmallestMaxSize(int(224 / crop_pct), area_for_downscale="image")` and `CenterCrop(224)`, with each model's interpolation, mean, and standard deviation.
- **Views:** center and four corner crops, zoom in (short side × 1.15), zoom out (short side 224), the flips of those seven, six other D4 elements, rotations by ±10°, brightness, contrast, gamma, grayscale, blur, JPEG, noise, and, for the convolutional models, a 288 px crop with its flip.
- **Metrics:** top-1, top-5, log loss, expected calibration error, both before and after temperature scaling, and the numbers of predictions fixed and broken relative to the center crop. Temperature, view weights, and the greedy policy are fitted on every second image of each class and reported on the other half.

`imagenet_logits.py` stores the logits of every view once, and `analyze.py` computes every policy from them. Results are in `results/imagenet/<model>.json`.

## Experiment `eurosat-d4-resnet18-v1`

- **Hypothesis:** D4 test-time augmentation helps on top-down imagery, and helps less when D4 was used in training.
- **Data:** EuroSAT RGB, 200 training images per class, all remaining images for testing.
- **Model and training:** `resnet18` from scratch, 80 epochs, batch 128, AdamW with learning rate 1e-3 under a one-cycle schedule peaking at 3e-3, weight decay 0.05 on weights and 0 on biases and BatchNorm parameters, reflect padding by 6 pixels and a random 64 px crop.
- **Arms:** no flips or rotations, horizontal flip, D4. This is the only difference between them.
- **Evaluation:** one view, flip (2 views), D4 (8 views), logits averaged. Five seeds.

Results are in `results/eurosat.json`. Mean test accuracy over the five seeds, in percent:

| Training augmentation | One view | Flip TTA | D4 TTA |
| --------------------- | -------- | -------- | ------ |
| none                  | 84.5     | 85.8     | 86.8   |
| horizontal flip       | 86.1     | 86.5     | 87.7   |
| D4                    | 88.2     | 88.6     | 88.9   |

## ImageNet results

Top-1 of one 224 px center crop, and the change in points with probabilities averaged:

| Model                  | One view | Flip  | Ten-crop | 288 px + flip | D4    |
| ---------------------- | -------- | ----- | -------- | ------------- | ----- |
| ResNet18 (torchvision) | 69.66    | +0.79 | +2.51    | +2.31         | -4.99 |
| ResNet18 (a1)          | 71.38    | +0.57 | +1.68    | +2.29         | -4.53 |
| ResNet50 (torchvision) | 75.89    | +0.42 | +1.73    | +1.54         | -4.91 |
| ResNet50 (a1)          | 80.35    | +0.28 | +1.05    | +1.23         | -5.16 |
| ConvNeXt-T             | 81.92    | +0.05 | +0.87    | +0.77         | -4.92 |
| ViT-B/16 (IN-21k)      | 84.54    | +0.17 | +0.93    | not run       | -2.30 |
| ConvNeXt-B (IN-22k)    | 85.64    | +0.05 | +0.54    | +0.67         | -3.73 |

## Reproducing

Package versions are pinned in `requirements-lock.txt`.

```bash
pip install -r requirements-lock.txt
```

The labels file is a JSON list of class indices (0 to 999, WordNet ids sorted) ordered by image file name. With a validation folder split into one directory per WordNet id:

```bash
python -c 'import json, pathlib; p = sorted(pathlib.Path("val").rglob("*.JPEG"), key=lambda x: x.name); c = sorted({x.parent.name for x in p}); print(json.dumps([c.index(x.parent.name) for x in p]))' > val_labels.json
```

```bash
python imagenet_logits.py --data val --labels val_labels.json --output logits
```

```bash
python analyze.py --logits logits --labels val_labels.json --output results/imagenet
```

```bash
python eurosat_symmetry.py --root data/eurosat --output results/eurosat.json
```

The figures of the guide:

```bash
python make_figures.py --output figures
```

```bash
python photo_figures.py --output figures
```

`imagenet_logits.py` and `eurosat_symmetry.py` need a GPU. The logits take about 3.4 GB of disk per model.
