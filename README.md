# Stroke CT Analysis

Research implementation of an integrated non-contrast head CT framework for three-class stroke classification, lesion segmentation and lesion volume estimation.

<p align="center">
  <img src="assets/framework.png" width="80%"
       alt="Overview of the stroke CT analysis framework">
</p>

<p align="center">
  <em>Overview of the integrated stroke CT analysis framework.</em>
</p>

## Overview

StrokeTransformer combines a ResNet18 slice encoder, physical-spacing-aware inter-slice transformer and U-Net-style decoder with two lesion output channels. StrokeMILClassifier transfers segmentation-informed features into an attention-based multiple-instance classifier. Classes are `normal`, `ischemic`, and `hemorrhagic`.

| Item | Description | Link |
|---|---|---|
| Publication | Currently under review | [![medRxiv](https://img.shields.io/badge/medRxiv-Preprint-b31b1b)](https://doi.org/10.64898/2026.08.26.26360026) |
| BGD-SCT | Collected 521 patient cohort | [![DOI](https://zenodo.org/badge/DOI/YOUR_ZENODO_DOI.svg)](https://zenodo.org/records/24966348) |
| StrokeTransformer | Lesion segmentation model | [seg.pt](https://github.com/Zhicheng-Lu/stroke_ct/releases/download/v1.0.0/seg.pt) |
| StrokeMILClassifier | Stroke classification model | [cls.pt](https://github.com/Zhicheng-Lu/stroke_ct/releases/download/v1.0.0/cls.pt) |

## Installation

Python 3.11 is suggested. Install the remaining dependencies:

```bash
git clone https://github.com/Zhicheng-Lu/stroke_ct.git
cd stroke_ct
# Install torch and torchvision for your hardware here.
pip install -r requirements.txt
mkdir -p checkpoints results test_input/images test_input/masks
```

CUDA GPU recommended.

## Data preparation

Inputs must be calibrated Hounsfield units (HU), stored as `.npy`, `.nii` or `.nii.gz` arrays in `(H,W,D)` order, with axial slices on the last axis. DICOM conversion and orientation correction are not implemented. Prepare volumes on the intended in-plane grid (0.5 x 0.5 mm for the study's preprocessed inputs), preserving native axial spacing. Resample masks with nearest-neighbour interpolation and keep image and mask geometry identical. Masks must be binary (0 for background, 1 for lesion). Do not supply pre-normalised PNG/JPEG intensities. The loader internally clips and scales [0,80], [20,50] and [-100,300] HU to [0,1].

The CSV examples are fictional placeholders, not actual study splits. Spacing is in mm. For .npy segmentation evaluation, the default in-plane spacing is 0.5 mm; override with `--spacing-xy` for other isotropic grids. NIfTI evaluation uses header in-plane spacing unless overridden. Ensure manifest z spacing matches actual voxel spacing.

### Segmentation manifest

```csv
dataset,patient_id,image,mask,subtype,split,spacing_z
AISD,example_001,data/images/example_001.npy,data/masks/example_001.npy,ischemic,train,5.0
```

### Classification manifest

```csv
dataset,patient_id,image,subtype,split,spacing_z
CQ500,example_002,data/images/example_002.npy,normal,train,5.0
```

## Model architecture
<p align="center">
  <img src="assets/architecture.png" width="80%"
       alt="Detailed model architectures">
</p>

<p align="center">
  <em>Detailed architectures of StrokeTransformer
  and StrokeMILClassifier.</em>
</p>

## Training

### Stage 1: segmentation

Example starting configuration:

```bash
python -u train.py --task seg --manifest manifest_seg.csv \
  --pretrained --patch 256 --depth 16 --batch-size 1 \
  --epochs 50 --lr 1e-4 --num-workers 0 --chunk-size 2 \
  --checkpoint checkpoints/seg.pt \
  --full-val-output results/seg_validation
```

Use `--resume` with a different output checkpoint to continue segmentation training.

### Stage 2: classification

Example training configuration:

```bash
python -u train.py --task cls --manifest manifest_cls.csv \
  --seg-checkpoint checkpoints/seg.pt \
  --checkpoint checkpoints/cls.pt \
  --cls-output results/classification \
  --cls-sampling adaptive --cls-min-spacing-z 0 \
  --patch 256 --depth 16 --epochs 60 --lr 1e-4 \
  --cls-layer4-lr 1e-5 --cls-transformer-lr 5e-6 \
  --cls-layer3-lr 3e-6 --cls-layer2-lr 1e-6 \
  --cls-fn-weight 0.3 --cls-unfreeze-layer4 6 \
  --cls-unfreeze-bottleneck 6 --cls-unfreeze-transformer 16 \
  --cls-unfreeze-layer3 31 --cls-unfreeze-layer2 46 \
  --cls-warmup-epochs 3 --cls-accum-steps 8 --cls-dropout 0 \
  --chunk-size 2 --num-workers 0 --cls-train-eval-every 5
```

`--cls-init-checkpoint` initialises weights from an earlier classifier; it is not an optimiser-state resume. The legacy `--task both` route is not the proposed two-stage MIL workflow.

## Evaluation

```bash
python -u validate.py --task seg --manifest manifest_seg.csv \
  --checkpoint checkpoints/seg.pt --split test \
  --patch 256 --depth 16 --threshold 0.5 \
  --output results/seg_test --save-overlays 0

python -u validate.py --task cls --manifest manifest_cls.csv \
  --seg-checkpoint checkpoints/seg.pt \
  --checkpoint checkpoints/cls.pt \
  --cls-sampling adaptive --cls-min-spacing-z 0 \
  --patch 256 --depth 16 --split test --output results/cls_test
```

## Integrated inference

Download both checkpoints and place them in the `checkpoints/` directory. Alternatively, download the pretrained weights using:

```bash
mkdir -p checkpoints

wget -P checkpoints/ \
    https://github.com/Zhicheng-Lu/stroke_ct/releases/download/v1.0.0/seg.pt

wget -P checkpoints/ \
    https://github.com/Zhicheng-Lu/stroke_ct/releases/download/v1.0.0/cls.pt
```

Place images in `test_input/images/`, optional matching binary masks in `test_input/masks/` (must be same filename), and for NPY inputs supply `test_input/metadata.csv`:

```csv
filename,spacing_z,spacing_x,spacing_y
example.npy,5.0,0.5,0.5
```

NIfTI spacing is read from its header. For NPY, provide actual spacing; do not rely on assumed defaults for quantitative volume estimation.

```bash
python -u test.py --input test_input --output test_output \
  --seg-checkpoint checkpoints/seg.pt \
  --cls-checkpoint checkpoints/cls.pt \
  --cls-sampling adaptive --cls-min-spacing-z 0 --threshold 0.5
```

Use `--skip-3d` to disable surface rendering. Outputs include `results.csv` with class probabilities and predicted volume (mL), per-case prediction masks, original CT slices, prediction overlays, optional reference overlays and 3D surfaces. The display window is [0,80] HU. In test.py, blue denotes reference-only, vermilion prediction-only and green intersection. The classifier selects the segmentation head; normal predictions produce an empty mask. This differs from reference-guided segmentation evaluation.

## Citation

If you find this repository useful in your research, please cite
our associated preprint:

```bibtex
@article{lu2026clinically,
  title={Clinically Generalisable End-to-End Graph Learning for CT Image-Based Multitask Stroke Diagnosis},
  author={Lu, Zhicheng and Uddin, Shahadat and Uribe, Sergio and White, Sam and Martins, Rodrigo Tomazini and Chau, Shayne and Mosaddek, Abu Syed Md and Islam, Md Siddiqul and Nahar, Nusratun and Azad, AKM and others},
  journal={medRxiv},
  pages={2026--08},
  year={2026},
  publisher={Cold Spring Harbor Laboratory Press}
}
```

## Disclaimer

Research use only. Not validated or approved for clinical diagnosis or treatment decisions.
