import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from augmentation import StrokeAugmentation

STROKE_TYPES = {'ischemic': 1, 'hemorrhagic': 2}


def load_manifest(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    required = {'image', 'mask', 'subtype', 'split', 'patient_id', 'spacing_z'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f'Manifest must contain {sorted(required)}')
    root = Path(path).resolve().parent
    for r in rows:
        for key in ('image', 'mask'):
            if r[key]:
                p = Path(r[key])
                r[key] = str(p if p.is_absolute() else root / p)
        r['spacing_z'] = float(r['spacing_z'])
        if r['spacing_z'] <= 0:
            raise ValueError('spacing_z must be positive')
        r['subtype'] = r['subtype'].strip().lower()
        if r['subtype'] not in STROKE_TYPES and r['subtype'] != 'normal':
            raise ValueError(f'Unknown subtype: {r["subtype"]}')
    # A patient may have multiple scans but cannot appear in different splits.
    assignments = {}
    for r in rows:
        patient_key = (r.get('dataset', ''), r['patient_id'])
        if patient_key in assignments and assignments[patient_key] != r['split']:
            raise ValueError(f'Patient split leakage: {patient_key}')
        assignments[patient_key] = r['split']
    return rows


def load_volume(path):
    return np.load(path, mmap_mode='r')


def normalize_ct(image):
    # All stored image arrays are expected to contain clipped or unclipped HU.
    image = np.asarray(image, dtype=np.float32)
    # H,W,D -> H,W,D,3. Input must contain Hounsfield units.
    windows = ((0., 80.), (20., 50.), (-100., 300.))
    return np.stack([np.clip((image - lo) / (hi - lo), 0., 1.)
                     for lo, hi in windows], axis=-1).astype(np.float32)


def _sample_patch(img, mask, patch_xy, depth, rng, lesion_p):
    h, w, d = img.shape
    ph, pw = patch_xy
    positive = rng.random() < lesion_p and np.any(mask)
    if positive:
        coords = np.argwhere(mask > 0)
        cy, cx, cz = coords[rng.integers(len(coords))]
    else:
        cy, cx, cz = rng.integers(h), rng.integers(w), rng.integers(d)
    # Move the centre within the patch to avoid repeatedly centring lesions.
    sy = int(np.clip(cy - rng.integers(ph // 4, 3 * ph // 4 + 1), 0, max(0, h - ph)))
    sx = int(np.clip(cx - rng.integers(pw // 4, 3 * pw // 4 + 1), 0, max(0, w - pw)))
    sz = int(np.clip(cz - rng.integers(max(1, depth // 4), max(2, 3 * depth // 4 + 1)), 0, max(0, d - depth)))
    a = np.asarray(img[sy:sy+ph, sx:sx+pw, sz:sz+depth])
    b = np.asarray(mask[sy:sy+ph, sx:sx+pw, sz:sz+depth])
    pad = ((0, ph-a.shape[0]), (0, pw-a.shape[1]), (0, depth-a.shape[2]))
    return np.pad(a, pad, constant_values=-100), np.pad(b, pad), sz, min(depth, d-sz)


class SegmentationDataset(Dataset):
    def __init__(self, rows, split, patch_xy=256, depth=16, samples_per_scan=8, augment=False, seed=42):
        self.rows = [r for r in rows if r['split'] == split and r['mask'] and r['subtype'] in (*STROKE_TYPES, 'normal')]
        self.patch_xy, self.depth = (patch_xy, patch_xy), depth
        self.samples_per_scan = samples_per_scan
        self.aug = StrokeAugmentation() if augment else None
        self.seed = seed
        if not self.rows:
            raise ValueError(f'No annotated scans for split={split}')

    def __len__(self):
        return len(self.rows) * self.samples_per_scan

    def __getitem__(self, index):
        r = self.rows[index % len(self.rows)]
        rng = np.random.default_rng(self.seed + index) if self.aug is None else np.random.default_rng()
        img, mask = load_volume(r['image']), load_volume(r['mask'])
        if img.shape != mask.shape or img.ndim != 3:
            raise ValueError(f'Image/mask mismatch: {r["image"]}')
        patch, target, sz, valid_depth = _sample_patch(img, mask, self.patch_xy, self.depth, rng, 1.0 if self.aug is None else 0.7)
        patch = normalize_ct(patch)
        if self.aug:
            patch, target = self.aug(patch, target, rng)
        valid = np.zeros((self.depth,), dtype=bool)
        valid[:valid_depth] = True
        return {
            'image': torch.from_numpy(np.ascontiguousarray(patch.transpose(2,3,0,1))).float(),
            'mask': torch.from_numpy(np.ascontiguousarray(target.transpose(2,0,1))).long(),
            'valid': torch.from_numpy(valid),
            'spacing_z': torch.tensor(r['spacing_z'], dtype=torch.float32),
            'subtype': torch.tensor(STROKE_TYPES.get(r['subtype'], 0), dtype=torch.long)
        }


class ClassificationDataset(Dataset):
    """Full scan, uniformly sampled to max_slices; no window-level weak labels."""
    def __init__(self, rows, split, size=128, max_slices=32):
        self.rows = [r for r in rows if r['split'] == split]
        self.size, self.max_slices = size, max_slices
        if not self.rows:
            raise ValueError(f'No classification scans for split={split}')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        import torch.nn.functional as F
        r = self.rows[idx]
        img = load_volume(r['image'])
        if img.ndim != 3:
            raise ValueError(f'Expected H,W,D: {r["image"]}')
        d = img.shape[2]
        # Physical z sampling: choose evenly spaced slices across full scan.
        indices = np.linspace(0, d-1, min(d, self.max_slices)).round().astype(int)
        slices = normalize_ct(np.asarray(img[:, :, indices])).transpose(2,3,0,1).copy()
        x = torch.from_numpy(slices).float()
        x = F.interpolate(x, size=(self.size, self.size), mode='bilinear', align_corners=False)
        positions = torch.tensor(indices * r['spacing_z'], dtype=torch.float32)
        return {'image': x, 'positions': positions,
                'label': torch.tensor({'normal':0, 'ischemic':1, 'hemorrhagic':2}[r['subtype']]),
                'patient_id': r['patient_id']}


def classification_collate(batch):
    max_d = max(x['image'].shape[0] for x in batch)
    b, h, w = len(batch), batch[0]['image'].shape[-2], batch[0]['image'].shape[-1]
    images = torch.zeros((b,max_d,3,h,w), dtype=torch.float32)
    positions = torch.zeros((b,max_d), dtype=torch.float32)
    valid = torch.zeros((b,max_d), dtype=torch.bool)
    for i, item in enumerate(batch):
        d = item['image'].shape[0]
        images[i,:d] = item['image']
        positions[i,:d] = item['positions']
        valid[i,:d] = True
    return {'image': images, 'positions': positions, 'valid': valid,
            'label': torch.stack([x['label'] for x in batch])}
