# AlbumentationsX example notebooks

Runnable examples for [AlbumentationsX](https://github.com/albumentations-team/AlbumentationsX). Each opens in Google Colab, and its first code cell installs the library and fetches the files it reads. The same pages are on [albumentations.ai](https://albumentations.ai/docs/examples/).

## Start here

- [Define a simple augmentation pipeline](notebooks/example.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example.ipynb)
- [Augmentation showcase: photos, aerial, microscopy and street scenes](notebooks/showcase.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/showcase.ipynb)
- [Debug an augmentation pipeline with ReplayCompose](notebooks/replay.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/replay.ipynb)
- [Save and load an augmentation pipeline](notebooks/serialization.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/serialization.ipynb)
- [Share augmentation pipelines on the Hugging Face Hub](notebooks/example_hfhub.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_hfhub.ipynb)
- [Migrating from torchvision to AlbumentationsX](notebooks/migrating_from_torchvision_to_albumentations.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/migrating_from_torchvision_to_albumentations.ipynb)

## Boxes, keypoints and several targets

- [Augment bounding boxes for object detection](notebooks/example_bboxes.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_bboxes.ipynb)
- [Crop detection images without losing bounding boxes](notebooks/example_bboxes2.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_bboxes2.ipynb)
- [Augment oriented bounding boxes on aerial images of boats](notebooks/example_obb_affine_boats.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_obb_affine_boats.ipynb)
- [Augment keypoints and keep left and right correct](notebooks/example_keypoints.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_keypoints.ipynb)
- [Apply one augmentation to several images, masks and box sets](notebooks/example_multi_target.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_multi_target.ipynb)
- [Instance binding: keep masks, boxes and keypoints of one object together](notebooks/example_instance_binding.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_instance_binding.ipynb)

## Pipelines for a task

- [A YOLO-style training pipeline for instance segmentation](notebooks/example_yolo_style_pipeline.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_yolo_style_pipeline.ipynb)
- [Mosaic augmentation with masks, bounding boxes and keypoints](notebooks/example_mosaic.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_mosaic.ipynb)
- [Choosing augmentations for segmentation: the TGS Salt example](notebooks/example_kaggle_salt.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_kaggle_salt.ipynb)
- [Domain adaptation transforms: HistogramMatching, FDA, PixelDistributionAdaptation](notebooks/example_domain_adaptation.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_domain_adaptation.ipynb)
- [Weather augmentations: rain, snow, fog, sun flare, shadows](notebooks/example_weather_transforms.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_weather_transforms.ipynb)
- [Morphological Augmentation for Documents: Dilation and Erosion](notebooks/example_documents.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_documents.ipynb)
- [OverlayElements: Replace Text and Paste Stamps on Documents](notebooks/example_OverlayElements.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_OverlayElements.ipynb)

## Single transforms

- [D4 Augmentation: All Eight Symmetries of the Square](notebooks/example_d4.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_d4.ipynb)
- [RandomGridShuffle: Break the Global Layout, Keep Local Detail](notebooks/example_gridshuffle.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_gridshuffle.ipynb)
- [Chromatic Aberration Augmentation](notebooks/example_chromatic_aberration.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_chromatic_aberration.ipynb)
- [XYMasking: Time and Frequency Masking for Spectrograms](notebooks/example_xymasking.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_xymasking.ipynb)

## Training with a framework

- [Image classification with PyTorch and AlbumentationsX](notebooks/pytorch_classification.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/pytorch_classification.ipynb)
- [Semantic segmentation with PyTorch and AlbumentationsX](notebooks/pytorch_semantic_segmentation.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/pytorch_semantic_segmentation.ipynb)
- [Face landmarks with AlbumentationsX: keypoints that survive a horizontal flip](notebooks/face_landmarks_tutorial.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/face_landmarks_tutorial.ipynb)
- [Image classification in Keras with AlbumentationsX](notebooks/keras_cats_dogs_classification.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/keras_cats_dogs_classification.ipynb)
- [Pet segmentation in Keras with a pretrained U-Net and AlbumentationsX](notebooks/keras_pretrained_segmentation.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/keras_pretrained_segmentation.ipynb)
- [Custom AlbumentationsX augmentations in Ultralytics YOLO training](notebooks/example_ultralytics.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_ultralytics.ipynb)
- [D4 test-time augmentation for aerial segmentation](notebooks/example_tta_d4_aerial_segmentation.ipynb) · [Open in Colab](https://colab.research.google.com/github/albumentations-team/albumentations_examples/blob/main/notebooks/example_tta_d4_aerial_segmentation.ipynb)

## Found a problem?

Open a pull request with the fix, or an issue in the [AlbumentationsX repository](https://github.com/albumentations-team/AlbumentationsX/issues).
