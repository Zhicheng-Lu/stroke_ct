# Stroke CT Analysis

Research implementation of an integrated non-contrast head CT framework for three-class stroke classification, pathology-specific lesion segmentation and lesion volume estimation.

## Overview

StrokeTransformer combines a ResNet18 slice encoder, physical-spacing-aware inter-slice transformer and U-Net-style decoder with two lesion output channels. StrokeMILClassifier transfers segmentation-informed features into an attention-based multiple-instance classifier. Classes are `normal`, `ischemic`, and `hemorrhagic`.

## Installation

Python 3.10 or 3.11 is suggested. Install a compatible PyTorch/torchvision pair for your hardware using https://pytorch.org/get-started/locally/, then install the remaining dependencies:

```bash
git clone https://github.com/Zhicheng-Lu/stroke_ct.git
cd stroke_ct
python -m venv .venv
source .venv/bin/activate
# Install torch and torchvision for your hardware here.
pip install -r requirements.txt
mkdir -p checkpoints results test_input/images test_input/masks
```

CUDA GPU recommended. CPU inference is supported but may be slow. Dependency versions are not yet locked to the original experimental environment; record the tested versions before publication.

## Data preparation

Inputs must be calibrated Hounsfield units (HU), stored as `.npy`, `.nii` or `.nii.gz` arrays in `(H,W,D)` order, with axial slices on the last axis. DICOM conversion and orientation correction are not implemented by these six scripts. Prepare volumes on the intended in-plane grid (0.5 x 0.5 mm for the study's preprocessed inputs), preserving native axial spacing. Resample masks with nearest-neighbour interpolation and keep image and mask geometry identical. Masks must be binary (0 background, 1 lesion). Normal controls used for segmentation require empty masks. Do not supply pre-normalised PNG/JPEG intensities. The loader internally clips and scales [0,80], [20,50] and [-100,300] HU to [0,1].

Use patient-disjoint train/val/test splits; check overlapping patients across source datasets independently. The CSV examples are fictional placeholders, not actual study splits. Paths must refer to existing files; relative paths are resolved relative to the manifest (classification also checks the working directory). Spacing is in mm. For NPY segmentation evaluation, the default in-plane spacing is 0.5 mm; override with `--spacing-xy` for other isotropic grids. NIfTI evaluation uses header in-plane spacing unless overridden. Ensure manifest z spacing matches actual voxel spacing.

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

Include all three classes in classification training and appropriate validation/test rows. Copy the example schemas to the repository root and replace all fictional rows with your own data.

## Training

### Stage 1: segmentation

Example starting configuration (not a verified reproduction of the final segmentation training schedule):

```bash
python -u train.py --task seg --manifest manifest_seg.csv \
  --pretrained --patch 256 --depth 16 --batch-size 1 \
  --epochs 50 --lr 1e-4 --num-workers 0 --chunk-size 2 \
  --checkpoint checkpoints/v3_seg.pt \
  --full-val-output results/seg_validation
```

The loss combines binary cross-entropy and Tversky loss. Checkpoint selection uses validation patch Dice; full-volume validation is separately reported. ImageNet initialisation may require an internet connection. Use `--resume` with a different output checkpoint to continue segmentation training.

### Stage 2: classification

V6B training configuration (confirm against the final saved checkpoint arguments):

```bash
python -u train.py --task cls --manifest manifest_cls.csv \
  --seg-checkpoint checkpoints/v3_seg.pt \
  --checkpoint checkpoints/best_v6b_cls.pt \
  --cls-stroke-checkpoint checkpoints/best_v6b_stroke.pt \
  --cls-output results/v6b_classification \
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

Adaptive sampling varies the number of patches with volume depth. The primary classifier checkpoint is selected by validation balanced accuracy. The optional stroke checkpoint uses a weighted validation score. Test data are not used for checkpoint selection. `--cls-init-checkpoint` initialises weights from an earlier classifier; it is not an optimiser-state resume. The legacy `--task both` route is not the proposed two-stage MIL workflow.

## Evaluation

```bash
python -u validate.py --task seg --manifest manifest_seg.csv \
  --checkpoint checkpoints/v3_seg.pt --split test \
  --patch 256 --depth 16 --threshold 0.5 \
  --output results/seg_test --save-overlays 0

python -u validate.py --task cls --manifest manifest_cls.csv \
  --seg-checkpoint checkpoints/v3_seg.pt \
  --checkpoint checkpoints/best_v6b_cls.pt \
  --cls-sampling adaptive --cls-min-spacing-z 0 \
  --patch 256 --depth 16 --split test --output results/cls_test
```

Confirm the segmentation threshold against the final study protocol. Segmentation evaluation uses the reference subtype to select a head and reports patient_metrics.csv and summary.csv. Classification exports patient_predictions.csv and summary.csv. Additional manuscript metrics (surface distances, ROC/AUC, volume agreement), cross-validation split generation, baseline implementations and BGD-SCT multi-series examination aggregation are not included in the six-file core implementation.

## Integrated inference

Place images in `test_input/images/`, optional matching binary masks in `test_input/masks/` (same filename stem), and for NPY inputs supply `test_input/metadata.csv`:

```csv
filename,spacing_z,spacing_x,spacing_y
example.npy,5.0,0.5,0.5
```

NIfTI spacing is read from its header. For NPY, provide actual spacing; do not rely on assumed defaults for quantitative volume estimation.

```bash
python -u test.py --input test_input --output test_output \
  --seg-checkpoint checkpoints/v3_seg.pt \
  --cls-checkpoint checkpoints/best_v6b_cls.pt \
  --cls-sampling adaptive --cls-min-spacing-z 0 --threshold 0.5
```

Use `--skip-3d` to disable surface rendering. Outputs include `results.csv` with class probabilities and predicted volume (mL), per-case prediction masks, original CT slices, prediction overlays, optional reference overlays and 3D surfaces. The display window is [0,80] HU. In test.py, blue denotes reference-only, vermilion prediction-only and green intersection. The classifier selects the segmentation head; normal predictions produce an empty mask. This differs from reference-guided segmentation evaluation. A single input file is classified independently; this is not the multi-series BGD-SCT examination aggregation procedure.

## Data and pretrained weights

BGD-SCT (Bangladesh Stroke CT Dataset) is planned for release following publication, subject to institutional ethics approvals, data-sharing permissions and de-identification requirements. The permanent dataset record and access instructions will be provided here when available. BGD-SCT does not include pixel-level lesion annotations in the current study. Third-party datasets remain subject to their original access terms; obtain them from their respective providers. Model weights and de-identified study split manifests will be linked here if approved for release. No patient data are distributed in this code repository.

## Citation and licence

Manuscript citation and DOI will be added following publication. Code licence will be specified following institutional approval. Dataset and model-weight access terms are separate from the source-code licence.

## Disclaimer

Research use only. Not validated or approved for clinical diagnosis or treatment decisions.
