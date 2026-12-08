"""Full-volume validation.

Uses the same tiled inference implementation as train.py, reconstructing the
original H x W x D image before computing patient-level metrics.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from dataset import load_manifest, load_volume, verify_pair_geometry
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
    if isinstance(spacing_xy, (tuple, list, np.ndarray)):
        xy_area = float(spacing_xy[0]) * float(spacing_xy[1])
    else:
        xy_area = float(spacing_xy) ** 2
    voxel_ml = xy_area * spacing_z / 1000.0
    pred_ml, gt_ml = npred * voxel_ml, ngt * voxel_ml
    return dict(dice=dice, precision=precision, sensitivity=recall,
                pred_ml=pred_ml, gt_ml=gt_ml, volume_mae_ml=abs(pred_ml - gt_ml),
                volume_error_ml=pred_ml - gt_ml,
                volume_relative_error=(abs(pred_ml - gt_ml) / gt_ml if gt_ml > 0 else float('nan')),
                gt_voxels=ngt, pred_voxels=npred)



def save_overlay(image_path, gt, pred, output_path, all_slices=False):
    import cv2

    raw = load_volume(image_path)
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
             overlap=0.5, spacing_xy=None, save_overlays=0, limit=None, threshold=0.5, dataset=None, all_slices=False, split='val', quiet=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    val_rows = [r for r in rows if r['split'] == split and r['subtype'] in ('ischemic', 'hemorrhagic')]
    if dataset is not None:
        val_rows = [r for r in val_rows if r.get('dataset', '').lower() == dataset.lower()]
    if limit is not None:
        val_rows = val_rows[:limit]
    if not val_rows:
        raise ValueError(f'No segmentation rows for split={split} in manifest')
    results = []
    for i, r in enumerate(val_rows, 1):
        verify_pair_geometry(r['image'], r['mask'])
        gt = load_volume(r['mask'])
        case_xy = spacing_xy
        if case_xy is None:
            if str(r['image']).lower().endswith(('.nii', '.nii.gz')):
                import nibabel as nib
                zooms = nib.load(r['image']).header.get_zooms()
                case_xy = (float(zooms[0]), float(zooms[1]))
            else:
                case_xy = (0.5, 0.5)  # Legacy NPY default; verify against source metadata.
        subtype = 1 if r['subtype'] == 'ischemic' else 2
        pred, _ = predict_volume(model, r['image'], r['spacing_z'], subtype,
                                 device, xy_spacing=case_xy, tile=patch,
                                 depth=depth, overlap=overlap, threshold=threshold)
        m = metrics(pred, gt > 0, r['spacing_z'], case_xy)
        m.update(dataset=r.get('dataset', 'unknown'), patient_id=r['patient_id'],
                 subtype=r['subtype'], spacing_z=r['spacing_z'])
        results.append(m)
        if not quiet:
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
    if not quiet:
        print('\nFull-volume patient-level summary:')
    for s in summaries:
        print(f'{s["group"]:26s} n={s["n"]:3d} '
              f'Dice={s["dice"]:.4f} sensitivity={s["sensitivity"]:.4f} '
              f'precision={s["precision"]:.4f} volume MAE={s["volume_mae_ml"]:.2f} mL')
    print(f'\nSaved {patient_csv} and {output_dir / "summary.csv"}')
    return summaries



# Classification metrics: three-class patient-level evaluation.
CLS_NAMES = ('normal', 'ischemic', 'hemorrhagic')


def classification_summary(patient_rows, epoch=None, split='val'):
    """Dataset-specific metrics; absent classes are excluded from macro averages."""
    groups = defaultdict(list)
    for r in patient_rows:
        groups['ALL'].append(r)
        groups[r['dataset']].append(r)
    summary = []
    for name, items in sorted(groups.items()):
        cm = np.zeros((3, 3), dtype=np.int64)
        for r in items:
            cm[int(r['true_id']), int(r['pred_id'])] += 1
        tp = np.diag(cm).astype(float)
        support = cm.sum(axis=1).astype(float)
        predicted = cm.sum(axis=0).astype(float)
        precision = np.divide(tp, predicted, out=np.full(3, np.nan), where=predicted > 0)
        recall = np.divide(tp, support, out=np.full(3, np.nan), where=support > 0)
        f1 = np.divide(2 * tp, support + predicted, out=np.full(3, np.nan), where=(support + predicted) > 0)
        # A class present in truth but never predicted has precision/F1 = 0.
        for k in range(3):
            if support[k] > 0 and predicted[k] == 0:
                precision[k] = 0.0
                f1[k] = 0.0
        present = support > 0
        record = dict(epoch=epoch if epoch is not None else '', split=split, dataset=name,
                      n=len(items), accuracy=float(tp.sum() / max(1, cm.sum())),
                      balanced_accuracy=float(np.mean(recall[present])) if present.any() else float('nan'),
                      macro_f1=float(np.mean(f1[present])) if present.any() else float('nan'),
                      n_classes=int(present.sum()))
        for k, cls in enumerate(CLS_NAMES):
            record[f'{cls}_n'] = int(support[k])
            record[f'{cls}_precision'] = float(precision[k])
            record[f'{cls}_recall'] = float(recall[k])
            record[f'{cls}_f1'] = float(f1[k])
        for i, true_name in enumerate(CLS_NAMES):
            for j, pred_name in enumerate(CLS_NAMES):
                record[f'cm_{true_name}_to_{pred_name}'] = int(cm[i, j])
        record['missed_strokes'] = int(cm[1:, 0].sum())
        record['stroke_sensitivity'] = float(cm[1:, 1:].sum() / support[1:].sum()) if support[1:].sum() else float('nan')
        record['stroke_specificity'] = float(cm[0, 0] / support[0]) if support[0] else float('nan')
        summary.append(record)
    return summary


def write_classification_csv(output_dir, patient_rows, summary):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, records in [('patient_predictions.csv', patient_rows),
                              ('summary.csv', summary)]:
        if records:
            with (output_dir / filename).open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)


@torch.no_grad()
def evaluate_classification(model, rows, device, output_dir, split='val',
                            patch=256, depth=16, cls_patches=4, seed=42,
                            num_workers=0, epoch=None, deterministic=False,
                            sampling="legacy", min_spacing_z=0.):
    from torch.utils.data import DataLoader
    from dataset import MILClassificationDataset
    selected = [r for r in rows if r['split'] == split]
    if not selected:
        raise ValueError(f'No classification cases in split={split}')
    ds = MILClassificationDataset(rows, split, patch, depth, cls_patches, seed, sampling, min_spacing_z)
    if deterministic and split == 'train':
        ds.split = 'val'  # same patients, fixed validation-style patch sampling
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=num_workers)
    model.eval()
    patients = []
    for batch in loader:
        out = model(batch['image'], batch['positions'], batch['valid'])
        logits = out['cls_logits'].float()
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        true_id = int(batch['label'][0].item())
        pred_id = int(np.argmax(probs))
        patients.append(dict(epoch=epoch if epoch is not None else '', split=split,
                             dataset=batch['dataset'][0], patient_id=batch['patient_id'][0],
                             true_label=CLS_NAMES[true_id], pred_label=CLS_NAMES[pred_id],
                             true_id=true_id, pred_id=pred_id,
                             prob_normal=float(probs[0]), prob_ischemic=float(probs[1]),
                             prob_hemorrhagic=float(probs[2]),
                             correct=int(true_id == pred_id),
                             **{k: batch[k][0].item() for k in ("original_slices", "sampled_slices", "original_spacing_z", "sampled_spacing_z", "n_patches")}))
    summaries = classification_summary(patients, epoch=epoch, split=split)
    write_classification_csv(output_dir, patients, summaries)
    return summaries

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', default='manifest.csv')
    p.add_argument('--task', choices=['seg', 'cls'], default='seg')
    p.add_argument('--seg-checkpoint', default=None, help='Segmentation checkpoint for classifier architecture')
    p.add_argument('--cls-patches', type=int, default=None)
    p.add_argument('--cls-sampling', choices=['legacy','adaptive'], default=None)
    p.add_argument('--cls-min-spacing-z', type=float, default=None)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--checkpoint', default='best.pt')
    p.add_argument('--output', default='validation_results')
    p.add_argument('--patch', type=int, default=None)
    p.add_argument('--depth', type=int, default=None)
    p.add_argument('--overlap', type=float, default=0.5)
    p.add_argument('--spacing-xy', type=float, default=None,
                   help='Override in-plane spacing (mm). NIfTI defaults to header; NPY defaults to 0.5 mm')
    p.add_argument('--save-overlays', type=int, default=8)
    p.add_argument('--limit', type=int, default=None,
                   help='For debugging only: evaluate first N validation scans')
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--dataset', default=None)
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--all-slices', action='store_true')
    args = p.parse_args()
    if not 0 <= args.overlap < 1:
        p.error('--overlap must be in [0,1)')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.task == 'cls':
        from dataset import load_classification_manifest
        from model import StrokeMILClassifier
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        saved_args = state.get('args', {})
        seg_path = args.seg_checkpoint or saved_args.get('seg_checkpoint')
        if not seg_path:
            p.error('Classification checkpoint must contain seg_checkpoint, or supply --seg-checkpoint')
        backbone = StrokeTransformer(pretrained=False,
                                     chunk_size=saved_args.get('chunk_size', 2)).to(device)
        seg_state = torch.load(seg_path, map_location='cpu', weights_only=True)
        backbone.load_state_dict(seg_state['model'])
        model = StrokeMILClassifier(backbone).to(device)
        model.load_state_dict(state['model'])
        rows = load_classification_manifest(args.manifest)
        sampling = args.cls_sampling or saved_args.get("cls_sampling", "legacy")
        min_z = args.cls_min_spacing_z
        if min_z is None:
            min_z = saved_args.get("cls_min_spacing_z", 2.0) if sampling == "adaptive" else 0.0
        result = evaluate_classification(
            model, rows, device, args.output, split=args.split,
            patch=args.patch or saved_args.get('patch', 256),
            depth=args.depth or saved_args.get('depth', 16),
            cls_patches=args.cls_patches or saved_args.get('cls_patches', 4),
            seed=args.seed, num_workers=args.num_workers, sampling=sampling, min_spacing_z=min_z)
        for item in result:
            print(f"{item['dataset']:27s} n={item['n']:3d} "
                  f"accuracy={item['accuracy']:.4f} "
                  f"balanced_accuracy={item['balanced_accuracy']:.4f} "
                  f"macro_f1={item['macro_f1']:.4f}")
        print(f'Classification reports saved to {args.output}')
        return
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
             dataset=args.dataset, all_slices=args.all_slices, split=args.split)


if __name__ == '__main__':
    main()
