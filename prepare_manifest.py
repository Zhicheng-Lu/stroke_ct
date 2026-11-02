import os
import glob
import csv
import argparse
import json
import numpy as np

from collections import defaultdict

parser = argparse.ArgumentParser()
parser.add_argument('--data-root', default='data/segmentation')
parser.add_argument('--output', default='manifest.csv')
parser.add_argument('--split-reference', default='archive/manifest_before_filter.csv',
                    help='Original unfiltered manifest to preserve train/val assignments')
parser.add_argument('--physionet-empty-normal', action='store_true',
                    help='Use ONLY when PhysioNet zero-mask cases are confirmed controls')
args = parser.parse_args()
DATA_ROOT = args.data_root
OUTPUT = args.output
SEED = 42
VAL_RATIO = 0.15

rng = np.random.default_rng(SEED)
prior_splits = {}
if os.path.isfile(args.split_reference):
    with open(args.split_reference, newline='') as f:
        for old in csv.DictReader(f):
            key = (old['dataset'], old['patient_id'])
            if key in prior_splits and prior_splits[key] != old['split']:
                raise ValueError(f'Conflicting previous splits for {key}')
            prior_splits[key] = old['split']
    print(f'Loaded {len(prior_splits)} prior split assignments')
else:
    print('WARNING: split reference missing; generating new splits')
removed = defaultdict(list)
normal_count = defaultdict(int)
rows = []

datasets = sorted(glob.glob(f'{DATA_ROOT}/*'))

for dataset_path in datasets:
    if not os.path.isdir(dataset_path):
        continue

    dataset = os.path.basename(dataset_path)

    if 'ischemic' in dataset.lower():
        subtype = 'ischemic'
    elif 'hemorrhagic' in dataset.lower():
        subtype = 'hemorrhagic'
    else:
        print(f'Skipping unknown dataset: {dataset}')
        continue

    image_paths = sorted(glob.glob(
        f'{dataset_path}/images/*.npy'
    ))

    dataset_rows = []

    for image_path in image_paths:
        patient_id = os.path.basename(
            image_path
        ).replace('.npy', '')

        mask_path = (
            f'{dataset_path}/masks/{patient_id}.npy'
        )

        meta_path = (
            f'{dataset_path}/metadata/{patient_id}.json'
        )

        if not os.path.isfile(mask_path):
            print(f'Missing mask: {image_path}')
            continue

        if not os.path.isfile(meta_path):
            print(f'Missing metadata: {image_path}')
            continue

        with open(meta_path) as f:
            meta = json.load(f)

        spacing = meta.get(
            'target_spacing',
            meta.get('original_spacing')
        )

        if spacing is None:
            print(f'Missing spacing: {meta_path}')
            continue

        spacing_z = float(spacing[2])

        if not np.isfinite(spacing_z) or spacing_z <= 0:
            print(f'Invalid Z spacing: {meta_path}')
            continue

        mask = np.load(mask_path, mmap_mode='r')
        if mask.ndim != 3:
            raise ValueError(f'Expected 3D mask: {mask_path}')
        if not np.any(mask):
            if 'physionet' in dataset.lower() and args.physionet_empty_normal:
                case_subtype = 'normal'
                normal_count[dataset] += 1
            else:
                removed[dataset].append(patient_id)
                continue
        else:
            case_subtype = subtype

        dataset_rows.append({
            'dataset': dataset,
            'patient_id': patient_id,
            'image': image_path,
            'mask': mask_path,
            'subtype': case_subtype,
            'spacing_z': spacing_z
        })

    # Group scans by patient to prevent leakage.
    patient_ids = sorted(set(
        r['patient_id'] for r in dataset_rows
    ))

    rng.shuffle(patient_ids)
    n_val = max(1, round(len(patient_ids) * VAL_RATIO)) if len(patient_ids) > 1 else 0
    val_ids = set(patient_ids[:n_val])

    for row in dataset_rows:
        row['split'] = (
            'val'
            if row['patient_id'] in val_ids
            else 'train'
        )

    for row in dataset_rows:
        key = (row['dataset'], row['patient_id'])
        if key in prior_splits:
            row['split'] = prior_splits[key]

    rows.extend(dataset_rows)

    print(
        f'{dataset}: '
        f'{len(dataset_rows)} scans, '
        f'{len(patient_ids)} patients'
    )

fieldnames = [
    'dataset',
    'patient_id',
    'image',
    'mask',
    'subtype',
    'split',
    'spacing_z'
]

with open(OUTPUT, 'w', newline='') as f:
    writer = csv.DictWriter(
        f, fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(rows)

print(f'\nSaved {OUTPUT}: {len(rows)} scans')

counts = defaultdict(int)

for row in rows:
    counts[(row['subtype'], row['split'])] += 1

for key, count in sorted(counts.items()):
    print(key, count)

print('\nEmpty-mask audit:')
for dataset in sorted(set(removed) | set(normal_count)):
    print(f'{dataset}: relabelled normal={normal_count[dataset]}, excluded={len(removed[dataset])}')
    for pid in removed[dataset]:
        print(f'  excluded: {pid}')
