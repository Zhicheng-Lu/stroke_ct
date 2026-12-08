"""Run CT classification, subtype-specific segmentation and qualitative visualisation.

Run from project root: python test.py
Input: test_input/images/<case>.npy|.nii|.nii.gz
Optional masks: test_input/masks/<same case>.<supported extension>\n2D original, prediction and optional GT overlays; separate transparent 3D PNGs.
Optional test_input/metadata.csv: filename,spacing_z,spacing_x,spacing_y

All input volumes MUST be calibrated HU in (H,W,D) order, with axial slices
along the last axis, matching the training data convention. Masks must be on
exactly the same voxel grid. Outputs are research visualisations, not diagnoses.
"""
import argparse
import csv
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Colour-blind-friendly Okabe-Ito palette, shared by 2D and 3D.
GT_COLOR = '#0072B2'       # blue
PRED_COLOR = '#D55E00'     # vermilion / red-orange
OVERLAP_COLOR = '#009E73'  # green, GT and prediction agree

from dataset import load_volume, normalize_ct, verify_pair_geometry, classification_patch_bag
from model import StrokeTransformer, StrokeMILClassifier
from train import predict_volume

ROOT = Path(__file__).resolve().parent
CLASSES = ('normal', 'ischemic', 'hemorrhagic')
EXTS = ('.nii.gz', '.nii', '.npy')
DISPLAY_WINDOW = (0, 80)


def case_id(path):
    for ext in EXTS:
        if path.name.lower().endswith(ext):
            return path.name[:-len(ext)]
    raise ValueError(f'Unsupported file: {path}')


def read_checkpoint(path):
    obj = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(obj, dict) or 'model' not in obj:
        raise ValueError(f'Expected checkpoint dict containing model state: {path}')
    cfg = obj.get('args') or {}
    if not isinstance(cfg, dict):
        cfg = vars(cfg)
    return obj['model'], cfg


def spacing_for(path, metadata, manifest, default_xy, default_z):
    """Return spacing in array order H,W,D (mm)."""
    if path.name.lower().endswith(('.nii', '.nii.gz')):
        import nibabel as nib
        img = nib.load(str(path))
        if len(img.shape) != 3:
            raise ValueError(f'Expected 3D NIfTI: {path}')
        # The model expects axial slices along array axis 2.
        codes = nib.aff2axcodes(img.affine)
        if codes[2] not in ('S', 'I'):
            raise ValueError(f'NIfTI is not stored H,W,axial-D: orientation={codes}, {path}')
        return tuple(map(float, img.header.get_zooms()[:3]))
    entry = metadata.get(path.name) or metadata.get(case_id(path)) or manifest.get(path.name) or manifest.get(case_id(path)) or {}
    z = entry.get('spacing_z') or default_z
    x = entry.get('spacing_x') or default_xy
    y = entry.get('spacing_y') or default_xy
    if z is None:
        raise ValueError(f'Missing spacing_z for {path.name}. Provide test_input/metadata.csv or --spacing-z')
    if x is None or y is None:
        raise ValueError(f'Missing in-plane spacing for {path.name}. Provide --spacing-xy or metadata.csv')
    spacing = (float(y), float(x), float(z))
    if not all(np.isfinite(v) and v > 0 for v in spacing):
        raise ValueError(f'Invalid spacing for {path}: {spacing}')
    return spacing


def read_metadata(path):
    if not path.exists():
        return {}
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if rows and 'filename' not in rows[0]:
        raise ValueError(f'{path} must contain a filename column')
    return {r['filename']: r for r in rows}


def read_manifest_metadata(path):
    if not path.exists():
        return {}
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        if r.get('image'):
            p = Path(r['image'])
            out.setdefault(p.name, r)
            out.setdefault(case_id(p), r)
    return out


def classify_volume(model, volume, spacing_z, device, patch, depth, n_patches,
                    sampling='legacy', min_spacing_z=0.):
    bag = classification_patch_bag(volume, spacing_z, patch, depth, n_patches,
                                   sampling, min_spacing_z)
    with torch.inference_mode():
        output = model(bag['image'][None], bag['positions'][None], bag['valid'][None])
        return output['cls_logits'].float().softmax(dim=1)[0].cpu().numpy()


def ct_rgb(slice_hu):
    low, high = DISPLAY_WINDOW

    window = np.clip(
        (np.asarray(slice_hu, dtype=np.float32) - low)
        / (high - low),
        0, 1
    )

    grey = np.uint8(np.round(window * 255))
    return np.repeat(grey[..., None], 3, axis=-1)


def _hex_rgb(value):
    return np.array([int(value[i:i+2], 16) for i in (1, 3, 5)], dtype=np.float32)


def overlay(rgb, gt, pred, alpha=.60):
    """Blue=GT only, vermilion=prediction only, green=intersection."""
    base = np.asarray(rgb, dtype=np.float32)
    pred = np.asarray(pred, dtype=bool)
    if gt is None:
        gt_only = np.zeros_like(pred)
        pred_only = pred
        overlap_mask = np.zeros_like(pred)
    else:
        gt = np.asarray(gt, dtype=bool)
        gt_only = gt & ~pred
        pred_only = pred & ~gt
        overlap_mask = gt & pred

    result = base.copy()
    for mask, color in ((gt_only, GT_COLOR),
                        (pred_only, PRED_COLOR),
                        (overlap_mask, OVERLAP_COLOR)):
        if np.any(mask):
            result[mask] = (1 - alpha) * base[mask] + alpha * _hex_rgb(color)
    return np.clip(np.round(result), 0, 255).astype(np.uint8)


def save_slices(volume, pred, gt, out_dir, alpha):
    original_dir = out_dir / 'original_slices'
    seg_dir = out_dir / 'segmentation_slices'
    original_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)
    ov_dir = out_dir / 'overlay_slices'
    if gt is not None:
        ov_dir.mkdir(parents=True, exist_ok=True)
    for z in range(volume.shape[2]):
        rgb = ct_rgb(volume[:, :, z])
        filename = f'slice_{z:04d}.png'
        Image.fromarray(rgb).save(original_dir / filename)
        Image.fromarray(overlay(rgb, None, pred[:, :, z], alpha)).save(seg_dir / filename)
        if gt is not None:
            Image.fromarray(overlay(rgb, gt[:, :, z], pred[:, :, z], alpha)).save(ov_dir / filename)


def save_3d_mask(mask, spacing, out_path, color, view=(24, -65)):
    """Save one lesion surface, tight and transparent, with physical voxel proportions."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from skimage.measure import marching_cubes

    fig = plt.figure(figsize=(5, 5), facecolor='none')
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('none')
    ax.set_axis_off()
    mask = np.asarray(mask, dtype=bool)

    if mask.any():
        padded = np.pad(mask.astype(np.uint8), 1)
        verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=spacing)
        verts -= np.asarray(spacing)
        ax.plot_trisurf(
            verts[:, 1], verts[:, 0], verts[:, 2],
            triangles=faces, color=color, alpha=1.0,
            linewidth=0, antialiased=False, shade=True
        )
        # Use the same full-volume physical coordinate limits for GT and prediction.
        dims = np.asarray(mask.shape, dtype=float) * np.asarray(spacing)
        ax.set_xlim(0, dims[1])
        ax.set_ylim(0, dims[0])
        ax.set_zlim(0, dims[2])
        ax.set_box_aspect((max(dims[1], 1), max(dims[0], 1), max(dims[2], 1)))
    else:
        ax.text2D(.5, .5, 'No lesion', transform=ax.transAxes,
                  ha='center', va='center', fontsize=14, color='#222222')

    ax.view_init(elev=view[0], azim=view[1])
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(out_path, dpi=300, bbox_inches='tight',
                pad_inches=0, transparent=True)
    plt.close(fig)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT / 'test_input')
    p.add_argument('--output', type=Path, default=ROOT / 'test_output')
    p.add_argument('--cls-checkpoint', type=Path, default=ROOT / 'checkpoints/best_v6_cls2.pt')
    p.add_argument('--seg-checkpoint', type=Path, default=ROOT / 'checkpoints/v3_seg.pt')
    p.add_argument('--manifest', type=Path, default=ROOT / 'manifest.csv')
    p.add_argument('--spacing-xy', type=float, default=0.5,
                   help='Assumed in-plane spacing in mm for NPY without metadata')
    p.add_argument('--spacing-z', type=float, default=None,
                   help='Slice thickness/spacing (mm) for NPY without metadata')
    p.add_argument('--cls-patches', type=int, default=None,
                   help='Override patches per scan (default checkpoint value, else 8)')
    p.add_argument('--cls-sampling', choices=['legacy','adaptive'], default=None)
    p.add_argument('--cls-min-spacing-z', type=float, default=None)
    p.add_argument('--threshold', type=float, default=.5)
    p.add_argument('--overlap', type=float, default=.5)
    p.add_argument('--alpha', type=float, default=.60)
    p.add_argument('--skip-3d', action='store_true')
    args = p.parse_args()
    if not 0 <= args.alpha <= 1 or not 0 < args.threshold < 1 or not 0 <= args.overlap < 1:
        p.error('Invalid alpha, threshold or overlap')
    images_dir, masks_dir = args.input / 'images', args.input / 'masks'
    images = sorted(p for p in images_dir.iterdir() if p.is_file() and p.name.lower().endswith(EXTS)) if images_dir.is_dir() else []
    if not images:
        p.error(f'No .npy/.nii/.nii.gz images in {images_dir}')
    masks = {}
    if masks_dir.exists():
        for mask in masks_dir.iterdir():
            if mask.is_file() and mask.name.lower().endswith(EXTS):
                key = case_id(mask)
                if key in masks:
                    raise ValueError(f'Duplicate masks for {key}')
                masks[key] = mask
    keys = [case_id(p) for p in images]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate image stems (e.g. case.npy and case.nii.gz)')
    extras = sorted(set(masks) - set(keys))
    if extras:
        print(f'WARNING: masks without matching images: {extras}', file=sys.stderr)

    metadata = read_metadata(args.input / 'metadata.csv')
    manifest = read_manifest_metadata(args.manifest)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}; cases: {len(images)}', flush=True)
    seg_state, seg_cfg = read_checkpoint(args.seg_checkpoint)
    cls_state, cls_cfg = read_checkpoint(args.cls_checkpoint)
    seg_model = StrokeTransformer(chunk_size=seg_cfg.get('chunk_size', 2)).to(device)
    seg_model.load_state_dict(seg_state, strict=True)
    seg_model.eval()
    cls_backbone = StrokeTransformer(chunk_size=cls_cfg.get('chunk_size', 2)).to(device)
    # The classifier checkpoint normally includes the backbone weights.
    cls_model = StrokeMILClassifier(cls_backbone, finetune_layer4=bool(cls_cfg.get('cls_finetune_layer4', True))).to(device)
    cls_model.load_state_dict(cls_state, strict=True)
    cls_model.eval()
    cls_patch = int(cls_cfg.get('patch', 256))
    cls_depth = int(cls_cfg.get('depth', 16))
    n_patches = int(args.cls_patches or cls_cfg.get('cls_patches', 8))
    sampling = args.cls_sampling or cls_cfg.get("cls_sampling", "legacy")
    min_z = args.cls_min_spacing_z
    if min_z is None:
        min_z = cls_cfg.get("cls_min_spacing_z", 2.0) if sampling == "adaptive" else 0.0
    seg_patch = int(seg_cfg.get('patch', 256))
    seg_depth = int(seg_cfg.get('depth', 16))
    print(f'Classifier: patch={cls_patch}, depth={cls_depth}, patches={n_patches}')
    print(f'Segmenter: tile={seg_patch}, depth={seg_depth}')
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for index, path in enumerate(images, 1):
        name = case_id(path)
        case_out = args.output / name
        case_out.mkdir(parents=True, exist_ok=True)
        print(f'[{index}/{len(images)}] {name}', flush=True)
        try:
            volume = load_volume(path)
            if volume.ndim != 3:
                raise ValueError(f'Expected H,W,D volume, got {volume.shape}')
            spacing = spacing_for(path, metadata, manifest, args.spacing_xy, args.spacing_z)
            mask_path = masks.get(name)
            gt = None
            if mask_path:
                verify_pair_geometry(path, mask_path)
                gt = np.asarray(load_volume(mask_path)) > 0
                if gt.shape != volume.shape:
                    raise ValueError(f'Mask/image shape mismatch: {gt.shape} vs {volume.shape}')
            probs = classify_volume(cls_model, volume, spacing[2], device,
                                    cls_patch, cls_depth, n_patches, sampling, min_z)
            subtype = CLASSES[int(np.argmax(probs))]
            if subtype == 'normal':
                pred = np.zeros(volume.shape, dtype=np.uint8)
            else:
                with torch.inference_mode():
                    pred, _ = predict_volume(seg_model, path, spacing[2],
                        {'ischemic': 1, 'hemorrhagic': 2}[subtype], device,
                        xy_spacing=(spacing[0], spacing[1]), tile=seg_patch,
                        depth=seg_depth, overlap=args.overlap, threshold=args.threshold)
            np.save(case_out / 'prediction_mask.npy', pred)
            save_slices(volume, pred.astype(bool), gt, case_out, args.alpha)
            if not args.skip_3d:
                save_3d_mask(pred.astype(bool), spacing,
                             case_out / 'prediction_3d.png', PRED_COLOR)
                if gt is not None:
                    save_3d_mask(gt, spacing, case_out / 'gt_3d.png', GT_COLOR)
            voxel_ml = np.prod(spacing) / 1000.
            row = dict(filename=path.name, predicted_class=subtype,
                       prob_normal=float(probs[0]), prob_ischemic=float(probs[1]),
                       prob_hemorrhagic=float(probs[2]),
                       predicted_volume_ml=float(pred.sum() * voxel_ml),
                       gt_volume_ml=float(gt.sum() * voxel_ml) if gt is not None else '',
                       spacing_y_mm=spacing[0], spacing_x_mm=spacing[1],
                       spacing_z_mm=spacing[2], mask_provided=bool(mask_path), status='ok', error='')
            print(f'  {subtype} | volume={row["predicted_volume_ml"]:.3f} mL', flush=True)
        except Exception as exc:
            row = dict(filename=path.name, predicted_class='', prob_normal='',
                       prob_ischemic='', prob_hemorrhagic='', predicted_volume_ml='',
                       gt_volume_ml='', spacing_y_mm='', spacing_x_mm='', spacing_z_mm='',
                       mask_provided=bool(masks.get(name)), status='error', error=str(exc))
            traceback.print_exc()
        results.append(row)
        # Save after every case so an interrupted run retains completed results.
        with (args.output / 'results.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    print(f'Completed: {sum(r["status"] == "ok" for r in results)}/{len(results)}')
    print(f'Results: {args.output / "results.csv"}')


if __name__ == '__main__':
    main()
