import csv
import json
from functools import lru_cache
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


@lru_cache(maxsize=4)
def _read_nifti_cached(path):
    import nibabel as nib
    nii = nib.load(path)
    if len(nii.shape) != 3:
        raise ValueError(f'Expected 3D NIfTI: {path}, got {nii.shape}')
    return np.asarray(nii.dataobj)


def load_volume(path):
    """Read HU image or voxel-aligned mask in native array index order (H,W,D).

    NIfTI affine is NOT applied to the array: masks must share the image grid.
    For .nii.gz, nibabel decompresses on access; no disk conversion is performed.
    """
    path = str(path)
    low = path.lower()
    if low.endswith('.npy'):
        return np.load(path, mmap_mode='r')
    if low.endswith(('.nii', '.nii.gz')):
        try:
            import nibabel as nib
        except ImportError as exc:
            raise ImportError('NIfTI support requires: pip install nibabel') from exc
        # Per-worker bounded RAM cache; avoids repeatedly decompressing .nii.gz.
        # dataobj honours NIfTI slope/intercept (critical for calibrated CT HU).
        return _read_nifti_cached(path)
    raise ValueError(f'Unsupported volume extension: {path}')


def verify_pair_geometry(image_path, mask_path, tolerance=1e-3):
    """Reject inconsistent NIfTI grids instead of silently misaligning labels."""
    if not (str(image_path).lower().endswith(('.nii', '.nii.gz')) and
            str(mask_path).lower().endswith(('.nii', '.nii.gz'))):
        return
    import nibabel as nib
    image = nib.load(str(image_path))
    mask = nib.load(str(mask_path))
    if image.shape != mask.shape or not np.allclose(
            image.affine, mask.affine, rtol=0, atol=tolerance):
        raise ValueError(f'Image/mask NIfTI grid mismatch: {image_path} / {mask_path}')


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
        verify_pair_geometry(r['image'], r['mask'])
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
            'subtype': torch.tensor(STROKE_TYPES.get(r['subtype'], 0), dtype=torch.long),
            'dataset': r.get('dataset', 'unknown'),
            'patient_id': r['patient_id']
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


# Classification-only data handling. SegmentationDataset/load_manifest/load_volume
# above remain unchanged for the established segmentation workflow.
def load_classification_manifest(path):
    import os
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError('Empty classification manifest')
    required = {'dataset', 'patient_id', 'image', 'subtype', 'split'}
    if not required.issubset(rows[0]):
        raise ValueError(f'Classification manifest missing: {required - set(rows[0])}')
    root = Path(path).resolve().parent
    assignments = {}
    for row in rows:
        image = Path(row['image'])
        if not image.is_absolute():
            image = image if image.exists() else root / image
        row['image'] = str(image.resolve())
        if not image.is_file():
            raise FileNotFoundError(f'Classification CT not found: {image}')
        row['subtype'] = row['subtype'].strip().lower()
        if row['subtype'] not in ('normal', 'ischemic', 'hemorrhagic'):
            raise ValueError(f'Invalid classification subtype: {row["subtype"]}')
        if row['split'] not in ('train', 'val', 'test'):
            raise ValueError(f'Invalid split: {row["split"]}')
        key = (row['dataset'], row['patient_id'])
        if key in assignments and assignments[key] != row['split']:
            raise ValueError(f'Split leakage for {key}')
        assignments[key] = row['split']
    return rows


def load_classification_volume(path):
    """Return HU volume in H,W,D and NIfTI z-spacing, if available.

    NIfTI array axes are used as stored (first two spatial axes and third z).
    This assumes the files contain calibrated HU; verify before training.
    """
    path = str(path)
    if path.lower().endswith('.npy'):
        return np.load(path, mmap_mode='r'), None
    if path.lower().endswith(('.nii', '.nii.gz')):
        import nibabel as nib
        nii = nib.load(path)
        return load_volume(path), float(nii.header.get_zooms()[2])
    if path.lower().endswith('.dcm'):
        raise ValueError('DICOM series not supported in classification; convert series to NIfTI first')
    raise ValueError(f'Unsupported CT format: {path}')


def classification_patch_bag(volume, spacing_z, patch_size=256, depth=16,
                             patches_per_scan=8, sampling='legacy', min_spacing_z=0.,
                             training=False, rng=None):
    """Shared classification-only sampling for train, validation and demo."""
    if sampling not in ('legacy', 'adaptive') or not np.isfinite(min_spacing_z) or min_spacing_z < 0:
        raise ValueError('Invalid classification sampling configuration')
    if min(patch_size, depth, patches_per_scan) < 1 or volume.ndim != 3 or min(volume.shape) < 1:
        raise ValueError('Invalid patch size or volume shape')
    if not np.isfinite(spacing_z) or spacing_z <= 0:
        raise ValueError('Invalid z spacing')
    if sampling == 'legacy' and min_spacing_z != 0:
        raise ValueError('Legacy sampling requires native spacing (0)')
    rng = np.random.default_rng() if rng is None else rng
    original_depth = volume.shape[2]
    original_spacing = spacing_z
    if sampling == 'adaptive' and 0 < spacing_z < min_spacing_z and original_depth > 1:
        from scipy.ndimage import gaussian_filter1d, zoom
        extent = (original_depth - 1) * spacing_z
        new_depth = max(2, int(round(extent / min_spacing_z)) + 1)
        if new_depth < original_depth:
            ratio = (original_depth - 1) / (new_depth - 1)
            sigma = 0.5 * np.sqrt(max(0., ratio**2 - 1.))
            # Filter HU before windowing; preserve endpoint slice centres.
            volume = gaussian_filter1d(np.asarray(volume, dtype=np.float32), sigma,
                                       axis=2, mode='nearest')
            volume = zoom(volume, (1., 1., new_depth / original_depth),
                          order=1, mode='nearest', prefilter=False, grid_mode=False)
            spacing_z = extent / (volume.shape[2] - 1)
    h, w, d = volume.shape
    def spatial_starts(n):
        if n <= patch_size:
            return [0, 0]
        if n <= 2 * patch_size:
            return [0, n - patch_size]
        start = (n - 2 * patch_size) // 2
        return [start, start + patch_size]
    if sampling == 'adaptive':
        zs = np.linspace(0, max(0, d-depth), max(1, (d+depth-1)//depth)).round().astype(int)
        coords = [(y, x, int(z)) for z in zs for y in spatial_starts(h) for x in spatial_starts(w)]
    else:
        coords = list(_legacy_classification_coords(h, w, d, patch_size, depth,
                                                   patches_per_scan, training, rng))
    bag, pos, valid = [], [], []
    for y0, x0, z0 in coords:
        sub = np.asarray(volume[y0:y0+patch_size, x0:x0+patch_size, z0:z0+depth])
        ph, pw, pd = sub.shape
        sub = np.pad(sub, ((0,patch_size-ph),(0,patch_size-pw),(0,depth-pd)), constant_values=-100)
        bag.append(torch.from_numpy(normalize_ct(sub).transpose(2,3,0,1).copy()))
        pos.append(torch.tensor((z0 + np.arange(depth)) * spacing_z, dtype=torch.float32))
        valid.append(torch.arange(depth) < pd)
    return dict(image=torch.stack(bag), positions=torch.stack(pos), valid=torch.stack(valid),
                original_slices=original_depth, sampled_slices=d,
                original_spacing_z=float(original_spacing), sampled_spacing_z=float(spacing_z),
                n_patches=len(coords))


def _legacy_classification_coords(h, w, d, patch_size, depth, patches_per_scan, training, rng):
    # Sample patch centres from a 2x2 grid, covering the brain rather than
    # assigning the patient label to individual patches.
    for j in range(patches_per_scan):
        gy, gx = divmod(j % 4, 2)
        cy = int((gy + 0.5) * h / 2)
        cx = int((gx + 0.5) * w / 2)
        if training:
            cy += int(rng.integers(-max(1,h//16), max(2,h//16+1)))
            cx += int(rng.integers(-max(1,w//16), max(2,w//16+1)))
        y0 = int(np.clip(cy - patch_size // 2, 0, max(0, h-patch_size)))
        x0 = int(np.clip(cx - patch_size // 2, 0, max(0, w-patch_size)))
        # Spread depth windows over the volume; random jitter in training.
        # For 8 patches: repeat each spatial quadrant at two depth bands.
        # For 4 patches: retain legacy deterministic validation sampling.
        # Uniform depth bands; for >=8 patches, each depth band sees all
        # four spatial quadrants. For four patches, preserve four bands.
        if patches_per_scan >= 8 and patches_per_scan % 4 == 0:
            bands = patches_per_scan // 4
            band = j // 4
        else:
            bands = patches_per_scan
            band = j
        z0 = round((band + 0.5) / bands * max(0, d-depth))
        if training and d > depth:
            z0 += int(rng.integers(-max(1,depth//4), max(2,depth//4+1)))
        z0 = int(np.clip(z0, 0, max(0,d-depth)))
        yield y0, x0, z0


class MILClassificationDataset(Dataset):
    """One patient/exam per item; spatially distributed patches with one label.

    Deterministic validation, randomized train; never uses lesion masks.
    """
    def __init__(self, rows, split, patch=256, depth=16, patches_per_scan=4, seed=42,
                 sampling="legacy", min_spacing_z=0.):
        self.rows = [r for r in rows if r['split'] == split]
        self.split, self.patch, self.depth = split, patch, depth
        self.patches_per_scan, self.seed = patches_per_scan, seed
        self.sampling, self.min_spacing_z = sampling, min_spacing_z
        if patches_per_scan < 1:
            raise ValueError('patches_per_scan must be >= 1')
        if not self.rows:
            raise ValueError(f'No classification scans in split={split}')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        volume, nifti_z = load_classification_volume(row['image'])
        if volume.ndim != 3:
            raise ValueError(f'Expected H,W,D for {row["image"]}, got {volume.shape}')
        h, w, d = volume.shape
        if min(h, w, d) < 1:
            raise ValueError(f'Empty volume: {row["image"]}')
        spacing_str = row.get('spacing_z', '')
        if self.sampling == 'adaptive' and not spacing_str and nifti_z is None:
            raise ValueError(f'Missing z spacing for {row["image"]}')
        spacing_z = float(spacing_str) if spacing_str else (nifti_z or 1.0)
        if not np.isfinite(spacing_z) or spacing_z <= 0:
            raise ValueError(f'Invalid z spacing for {row["image"]}')
        rng = np.random.default_rng() if self.split == 'train' else np.random.default_rng(self.seed + idx)
        bag = classification_patch_bag(volume, spacing_z, self.patch, self.depth,
                                       self.patches_per_scan, self.sampling, self.min_spacing_z,
                                       self.split == 'train', rng)
        return {**bag,
                'label': torch.tensor({'normal':0,'ischemic':1,'hemorrhagic':2}[row['subtype']]),
                'patient_id': row['patient_id'], 'dataset': row['dataset'], 'subtype': row['subtype']}
