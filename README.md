# V2-Former Jittor

This repository contains a Jittor implementation of V2-Former for volumetric, ventricle-specific fetal ventriculomegaly analysis on anisotropic fetal MRI.

## Installation

```bash
pip install -r requirements.txt
```

If CUDA is not available to Jittor, prepare the Jittor CUDA environment first:

```bash
python -m jittor_utils.install_cuda
```

## Data Preparation

The model is trained on preprocessed 3D fetal brain MRI volumes and lateral-ventricle annotations. Prepare the dataset as:

```text
dataset_root/
  data/
    case_001.npz
    case_002.npz
    ...
  split_5folds.pkl
```

Each `.npz` file should contain:

- `image`: preprocessed MRI volume with shape `(D, H, W)`.
- `mask`: voxel annotation with shape `(D, H, W)`.
- `label`: case-level label used by the training objective.

During training, the loader maps the raw mask to:

```text
0: background
1: normal ventricle
2: VM ventricle
```

`split_5folds.pkl` should be a list-like object indexed by fold. Each fold item contains `train` and `val` filename lists:

```python
[
    {"train": ["case_001.npz"], "val": ["case_002.npz"]},
    ...
]
```

The training code applies padding, random cropping, flipping, in-plane rotation, and intensity augmentation. The default crop size is kept inside the code and follows the paper training setup.

## Training

Run training from the repository root:

```bash
python -m codes.train.train_v2former \
  --data-root /path/to/dataset_root \
  --output-dir runs/v2former_jittor \
  --epochs 150 \
  --batch-size 4 \
  --use-cuda 1
```

## Repository Layout

```text
codes/
  data/       Dataset reader and augmentation
  models/     V2-Former modules
  train/      Training loop
  util/       Utility functions
requirements.txt
```
