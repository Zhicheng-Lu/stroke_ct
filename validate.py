"""Full-volume validation for the stroke_ct 2.5D baseline.

Uses the same tiled inference implementation as train.py, reconstructing the
original H x W x D image before computing patient-level metrics.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from dataset import load_manifest
from model import StrokeTransformer
from train import predict_volume


def metrics(pred, truth, spacing_z, spacing_xy=0.5):
    pred = np.asarray(pred, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    if pred.shape != truth.shape:
        raise ValueError(f'Prediction/GT shape mismatch: {pred.shape} vs {truth.shape}')
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    npred, ngt = tp + fp, tp + fn
    dice = 2 * tp / (npred + ngt) if (npred + ngt) else 1.0
    precision = tp / npred if npred else (1.0 if ngt == 0 else 0.0)
    recall = tp / ngt if ngt else (1.0 if npred == 0 else 0.0)
    voxel_ml = spacing_xy ** 2 * spacing_z / 1000.0
    pred_ml, gt_ml = npred * voxel_ml, ngt * voxel_ml
    return dict(dice=dice, precision=precision, sensitivity=recall,
                pred_ml=pred_ml, gt_ml=gt_ml, volume_mae_ml=abs(pred_ml - gt_ml),
                volume_error_ml=pred_ml - gt_ml,
                volume_relative_error=(abs(pred_ml - gt_ml) / gt_ml if gt_ml > 0 else float('nan')),
                gt_voxels=ngt, pred_voxels=npred)



def save_overlay(image_path, gt, pred, output_path, all_slices=False):
    import cv2

    raw = np.load(image_path, mmap_mode='r')
    gt = np.asarray(gt, dtype=bool)
    pred = np.asarray(pred, dtype=bool)

    if raw.shape != gt.shape or gt.shape != pred.shape:
        raise ValueError(f'Overlay shape mismatch: {raw.shape}, {gt.shape}, {pred.shape}')

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if all_slices:
        slices = range(raw.shape[2])
    elif gt.any():
        slices = [int(np.argmax(gt.sum(axis=(0, 1))))]
    elif pred.any():
        slices = [int(np.argmax(pred.sum(axis=(0, 1))))]
    else:
        slices = [raw.shape[2] // 2]

    for z in slices:
        # Brain window [0, 80] HU
        ct = np.asarray(raw[:, :, z], dtype=np.float32)
        ct = np.clip((ct - 0.0) / 80.0, 0, 1)
        rgb = np.repeat((ct * 255).astype(np.uint8)[..., None], 3, axis=2)

        g = gt[:, :, z]
        p = pred[:, :, z]

        # Exclusive GT = green, exclusive prediction = red,
        # overlap = yellow. RGB order.
        gt_only = g & ~p
        pred_only = p & ~g
        overlap = g & p

        rgb[gt_only] = (0.5 * rgb[gt_only] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        rgb[pred_only] = (0.5 * rgb[pred_only] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        rgb[overlap] = (0.5 * rgb[overlap] + 0.5 * np.array([255, 255, 0])).astype(np.uint8)

        filename = (
            output_path.with_name(f'{output_path.stem}_slice_{z:03d}.png')
            if all_slices else output_path
        )

        cv2.imwrite(str(filename), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

def mean_summary(rows):
    fields = ('dice', 'precision', 'sensitivity', 'volume_mae_ml', 'volume_relative_error')
    out = {'n': len(rows)}
    for key in fields:
        arr = np.array([r[key] for r in rows], dtype=float)
        arr = arr[np.isfinite(arr)]
        out[key] = float(np.mean(arr)) if len(arr) else float('nan')
    return out


def evaluate(model, rows, device, output_dir, patch=128, depth=8,
             overlap=0.5, spacing_xy=0.5, save_overlays=0, limit=None, threshold=0.5, dataset=None, all_slices=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    val_rows = [r for r in rows if r['split'] == 'val' and r['subtype'] in ('ischemic', 'hemorrhagic')]
    if dataset is not None:
        val_rows = [r for r in val_rows if r.get('dataset', '').lower() == dataset.lower()]
    if limit is not None:
        val_rows = val_rows[:limit]
    if not val_rows:
        raise ValueError('No segmentation validation rows in manifest')
    results = []
    for i, r in enumerate(val_rows, 1):
        gt = np.load(r['mask'], mmap_mode='r')
        subtype = 1 if r['subtype'] == 'ischemic' else 2
        pred, _ = predict_volume(model, r['image'], r['spacing_z'], subtype,
                                 device, xy_spacing=spacing_xy, tile=patch,
                                 depth=depth, overlap=overlap, threshold=threshold)
        m = metrics(pred, gt > 0, r['spacing_z'], spacing_xy)
        m.update(dataset=r.get('dataset', 'unknown'), patient_id=r['patient_id'],
                 subtype=r['subtype'], spacing_z=r['spacing_z'])
        results.append(m)
        print(f'[{i}/{len(val_rows)}] {m["dataset"]} {m["patient_id"]}: '
              f'Dice={m["dice"]:.4f}, GT={m["gt_ml"]:.2f} mL, '
              f'pred={m["pred_ml"]:.2f} mL', flush=True)
        if i <= save_overlays:
            safe_name = f'{i:03d}_{m["dataset"]}_{m["patient_id"]}.png'
            save_overlay(r['image'], gt > 0, pred, output_dir / safe_name,
                         all_slices=all_slices)

    patient_csv = output_dir / 'patient_metrics.csv'
    with patient_csv.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    grouped = defaultdict(list)
    for r in results:
        grouped[r['dataset']].append(r)
        grouped[r['subtype']].append(r)
        grouped['ALL'].append(r)
    summaries = [dict(group=name, **mean_summary(items)) for name, items in sorted(grouped.items())]
    with (output_dir / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print('\nFull-volume patient-level summary:')
    for s in summaries:
        print(f'{s["group"]:26s} n={s["n"]:3d} '
              f'Dice={s["dice"]:.4f} sensitivity={s["sensitivity"]:.4f} '
              f'precision={s["precision"]:.4f} volume MAE={s["volume_mae_ml"]:.2f} mL')
    print(f'\nSaved {patient_csv} and {output_dir / "summary.csv"}')
    return summaries


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', default='manifest.csv')
    p.add_argument('--checkpoint', default='best.pt')
    p.add_argument('--output', default='validation_results')
    p.add_argument('--patch', type=int, default=None)
    p.add_argument('--depth', type=int, default=None)
    p.add_argument('--overlap', type=float, default=0.5)
    p.add_argument('--spacing-xy', type=float, default=0.5)
    p.add_argument('--save-overlays', type=int, default=8)
    p.add_argument('--limit', type=int, default=None,
                   help='For debugging only: evaluate first N validation scans')
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--dataset', default=None)
    p.add_argument('--all-slices', action='store_true')
    args = p.parse_args()
    if not 0 <= args.overlap < 1:
        p.error('--overlap must be in [0,1)')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = StrokeTransformer(chunk_size=state.get('args',{}).get('chunk_size',2)).to(device)
    model.load_state_dict(state['model'])
    model.eval()
    old_args = state.get('args', {})
    patch = args.patch if args.patch is not None else old_args.get('patch', 256)
    depth = args.depth if args.depth is not None else old_args.get('depth', 16)
    rows = load_manifest(args.manifest)
    evaluate(model, rows, device, args.output, patch=patch, depth=depth,
             overlap=args.overlap, spacing_xy=args.spacing_xy,
             save_overlays=args.save_overlays, limit=args.limit, threshold=args.threshold,
             dataset=args.dataset, all_slices=args.all_slices)


if __name__ == '__main__':
    main()
