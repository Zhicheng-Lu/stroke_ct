"""Prepare V4 segmentation manifest. No classification manifest is modified.

Existing processed datasets: data/segmentation/<dataset>/{images,masks,metadata}/ID.{npy,npy,json}
APIS: data/APIS/train_*/train_*_ncct.nii.gz and train_*/masks/*.nii.gz
Output uses existing .npy files and original APIS .nii.gz files.
A NIfTI-aware dataset.py is REQUIRED to train with this manifest.
"""
import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

AISD_TEST = set('''0073410 0072723 0226290 0537908 0538058 0091415 0538780 0073540 0226188 0226258 0226314 0091507 0226298 0538975 0226257 0226142 0072681 0091538 0538983 0537961 0091646 0072765 0226137 0091621 0091458 0021822 0538319 0226133 0091657 0537925 0073489 0538502 0091476 0226136 0538532 0073312 0539025 0226309 0226307 0091383 0021092 0537990 0226299 0073060 0538505 0073424 0091534 0226125 0072691 0538425 0226199 0226261'''.split())
AISD_EXCLUDE = {'0226134'}
APIS_NEGATIVE = {'train_027', 'train_038', 'train_048', 'train_051', 'train_058', 'train_059'}
FIELDS = ['dataset', 'patient_id', 'image', 'mask', 'subtype', 'split', 'spacing_z']


def spacing_from_metadata(path):
    with path.open() as f:
        meta = json.load(f)
    spacing = meta.get('target_spacing', meta.get('original_spacing'))
    if spacing is None or len(spacing) < 3:
        raise ValueError(f'Missing spacing in {path}')
    z = float(spacing[2])
    if not math.isfinite(z) or z <= 0:
        raise ValueError(f'Invalid z spacing in {path}: {z}')
    return z


def processed_rows(root, folder, subtype, warnings):
    base = root / folder
    if not base.is_dir():
        raise FileNotFoundError(f'Dataset directory missing: {base}')
    rows = []
    for image in sorted((base / 'images').glob('*.npy')):
        pid = image.stem
        if folder == 'ischemic_AISD' and pid in AISD_EXCLUDE:
            warnings.append(f'AISD excluded: {pid}')
            continue
        mask = base / 'masks' / f'{pid}.npy'
        meta = base / 'metadata' / f'{pid}.json'
        if not mask.is_file() or not meta.is_file():
            warnings.append(f'Missing mask/metadata: {folder}/{pid}')
            continue
        z = spacing_from_metadata(meta)
        m = np.load(mask, mmap_mode='r')
        im = np.load(image, mmap_mode='r')
        if im.ndim != 3 or im.shape != m.shape:
            raise ValueError(f'Invalid image/mask shape for {image}: {im.shape} vs {m.shape}')
        if not np.any(m):
            warnings.append(f'Empty lesion mask excluded: {folder}/{pid}')
            continue
        split = 'test' if folder == 'ischemic_AISD' and pid in AISD_TEST else ''
        rows.append(dict(dataset=folder, patient_id=pid, image=str(image), mask=str(mask),
                         subtype=subtype, split=split, spacing_z=z))
    if not rows:
        raise ValueError(f'No usable cases in {base}')
    return rows


def nifti_stem(path):
    name = path.name
    return name[:-7] if name.endswith('.nii.gz') else path.stem


def apis_mask_for(case_dir, case_id):
    """Only accept an unambiguous lesion annotation; never select brain/ADC masks."""
    folder = case_dir / 'masks'
    files = sorted(folder.glob('*.nii.gz')) if folder.is_dir() else []
    lesion = [p for p in files if any(t in nifti_stem(p).lower() for t in ('lesion', 'stroke', 'infarct'))]
    if len(lesion) == 1:
        return lesion[0]
    if len(files) == 1:
        return files[0]
    # Some APIS releases use an exact case name for the lesion mask.
    exact = [p for p in files if nifti_stem(p) in (case_id, f'{case_id}_mask', f'{case_id}_seg')]
    if len(exact) == 1:
        return exact[0]
    raise ValueError(f'Cannot uniquely identify lesion mask for {case_id}: {[p.name for p in files]}')


def apis_rows(apis_root, warnings, include_controls):
    """Reference original APIS NIfTI files; never decompress or save NPY copies.

    A NIfTI-aware dataset loader is required for these manifest entries.
    """
    try:
        import nibabel as nib
    except ImportError as exc:
        raise RuntimeError('Reading APIS NIfTI headers requires: pip install nibabel') from exc
    cases = sorted(p for p in apis_root.glob('train_*') if p.is_dir())
    if not cases:
        raise FileNotFoundError(f'No APIS train_* folders under {apis_root}')
    rows = []
    for folder in cases:
        pid = folder.name
        is_control = pid in APIS_NEGATIVE
        if is_control and not include_controls:
            warnings.append(f'APIS control omitted: {pid}')
            continue
        images = sorted(folder.glob('train_*_ncct.nii.gz'))
        if len(images) != 1:
            raise ValueError(f'Expected one NCCT for {pid}, found {len(images)}')
        source_image = images[0]
        ct = nib.load(str(source_image))  # reads header, not entire volume
        if len(ct.shape) != 3:
            raise ValueError(f'APIS NCCT must be 3D: {source_image}')
        zooms = ct.header.get_zooms()[:3]
        if len(zooms) != 3 or any(not math.isfinite(float(v)) or v <= 0 for v in zooms):
            raise ValueError(f'Invalid APIS spacing: {pid}')
        # Current dataset.py expects H,W,D; NIfTI orientation must be handled by loader.
        if is_control:
            # The present segmentation loader needs a real mask file, so only
            # include controls when a verified empty annotation exists.
            candidates = sorted((folder / 'masks').glob('*.nii.gz'))
            if len(candidates) != 1:
                raise ValueError(f'APIS control {pid} needs one verified empty NIfTI mask; '
                                 'otherwise omit --include-apis-controls')
            source_mask = candidates[0]
        else:
            source_mask = apis_mask_for(folder, pid)
        seg = nib.load(str(source_mask))
        if ct.shape != seg.shape or not np.allclose(ct.affine, seg.affine, atol=1e-3):
            warnings.append(
                f"APIS {pid}: NCCT/mask geometry mismatch; "
                "excluded from segmentation"
            )
            continue
        # Mask values are not read here to avoid unnecessary decompression.
        # Inspect lesion/non-lesion contents separately before training.
        rows.append(dict(dataset='ischemic_APIS', patient_id=pid,
                         image=str(source_image), mask=str(source_mask),
                         subtype='normal' if is_control else 'ischemic',
                         split='', spacing_z=float(zooms[2])))
    return rows


def assign_splits(rows, seed, ratio):
    """Split by dataset AND subtype, grouping all scans from the same patient."""
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r['split'] == 'test':
            continue
        groups[(r['dataset'], r['subtype'])][r['patient_id']].append(r)
    for (dataset, subtype), patients in sorted(groups.items()):
        ids = sorted(patients)
        rng = np.random.default_rng(seed + sum(map(ord, dataset + ':' + subtype)))
        rng.shuffle(ids)
        nval = max(1, round(len(ids) * ratio)) if len(ids) > 1 else 0
        val_ids = set(ids[:nval])
        for pid, scans in patients.items():
            for r in scans:
                r['split'] = 'val' if pid in val_ids else 'train'


def check(rows):
    assignments = {}
    seen = set()
    for r in rows:
        key = (r['dataset'], r['patient_id'])
        if key in assignments and assignments[key] != r['split']:
            raise ValueError(f'Patient split leakage: {key}')
        assignments[key] = r['split']
        rowkey = (r['dataset'], r['patient_id'], r['image'])
        if rowkey in seen:
            raise ValueError(f'Duplicate manifest row: {rowkey}')
        seen.add(rowkey)
        if r['dataset'] == 'ischemic_AISD':
            if r['patient_id'] in AISD_EXCLUDE:
                raise ValueError('Excluded AISD case included')
            if (r['patient_id'] in AISD_TEST) != (r['split'] == 'test'):
                raise ValueError(f'AISD official test assignment incorrect: {r["patient_id"]}')
        if r['dataset'] == 'hemorrhagic_PhysioNet' and r['split'] != 'test':
            raise ValueError('PhysioNet leakage into development')


def _classification_reference(args):
    """Use original segmentation manifest if present, retaining its assignments."""
    path = args.seg_manifest
    if not path.is_file():
        raise FileNotFoundError(f"Classification requires existing segmentation manifest: {path}")
    with path.open(newline='') as f:
        source = list(csv.DictReader(f))
    out = []
    for r in source:
        dataset = r['dataset']
        if dataset == 'hemorrhagic_PhysioNet':
            # Preserve external test cases; don't introduce these into training.
            pass
        elif dataset == 'hemorrhagic_SegCQ500':
            dataset = 'CQ500'
        elif dataset not in ('ischemic_AISD', 'hemorrhagic_BHSD', 'ischemic_APIS'):
            continue
        if r.get('split') not in ('train', 'val', 'test'):
            continue
        if dataset == 'ischemic_APIS':
            continue  # APIS rebuilt below, including controls and train_019.
        r = dict(r)
        r['dataset'] = dataset
        if dataset == 'CQ500':
            canonical = _cq_id(r['patient_id']) or _cq_id(r.get('image', ''))
            if not canonical:
                raise ValueError(f"Cannot map SegCQ500 patient {r['patient_id']} to CQ500CT ID; provide an explicit ID mapping before converting CQ500 to prevent duplicate patients.")
            r['patient_id'] = canonical
        out.append(r)
    return out



def _cq_id(value):
    """Normalise CQ500 patient IDs across naming conventions."""
    text = str(value)

    # Supports CQ500CT10, CQ500-CT-10, CQ500_CT_010, etc.
    m = re.search(r'CQ500[\s_-]*CT[\s_-]*0*(\d+)', text, re.I)

    if not m:
        return None

    return f'CQ500CT{int(m.group(1))}'



def _valid_z(z):
    try:
        return math.isfinite(float(z)) and float(z) > 0
    except (TypeError, ValueError):
        return False


def _add_apis_classification(rows, args, warnings):
    import nibabel as nib
    existing = {(r['dataset'], r['patient_id']) for r in rows}
    for folder in sorted(args.apis_root.glob('train_*')):
        if not folder.is_dir():
            continue
        pid = folder.name
        if ('ischemic_APIS', pid) in existing:
            continue
        images = list(folder.glob(f'{pid}_ncct.nii.gz'))
        if len(images) != 1:
            warnings.append(f'APIS {pid}: no unique NCCT image')
            continue
        ct = nib.load(str(images[0]))
        z = ct.header.get_zooms()[2] if len(ct.shape) == 3 else None
        if not _valid_z(z):
            warnings.append(f'APIS {pid}: invalid z spacing')
            continue
        subtype = 'normal' if pid in APIS_NEGATIVE else 'ischemic'
        rows.append(dict(dataset='ischemic_APIS', patient_id=pid, image=str(images[0]),
                         mask='', subtype=subtype, split='', spacing_z=float(z)))



def _find_unlabelled_bhsd(args, warnings):
    """Find BHSD NIfTI scans with labels inferred from their folders."""
    base = args.bhsd_unlabel_root
    folders = {
        "anybleed": "hemorrhagic",
        "nobleed": "normal",
    }

    if not base.is_dir():
        warnings.append(f"BHSD extra folder not found: {base}")
        return []

    candidates = []
    for folder_name, subtype in folders.items():
        folder = base / folder_name
        if not folder.is_dir():
            warnings.append(f"BHSD folder missing: {folder}")
            continue

        files = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.name.lower().endswith((".nii", ".nii.gz"))
        )
        for path in files:
            candidates.append((path, subtype))

        print(f"BHSD {folder_name}: found {len(files)} scans")

    return candidates


def _bhsd_z(path):
    """Read z-spacing from a 3D NIfTI image."""
    import nibabel as nib
    import math

    img = nib.load(str(path))

    if len(img.shape) != 3:
        raise ValueError(f"Expected 3D image, got {img.shape}")

    z = float(img.header.get_zooms()[2])

    if not math.isfinite(z) or z <= 0:
        raise ValueError(f"Invalid z-spacing: {z}")

    return z

def _add_bhsd_unlabelled(rows, args, warnings):
    """Add randomly selected BHSD extra scans, balancing classes."""
    existing = {
        r["patient_id"]
        for r in rows
        if r["dataset"] == "hemorrhagic_BHSD"
    }

    pools = {"hemorrhagic": [], "normal": []}
    seen = set(existing)

    for path, subtype in _find_unlabelled_bhsd(args, warnings):
        pid = path.name
        if pid.lower().endswith(".nii.gz"):
            pid = pid[:-7]
        elif pid.lower().endswith(".nii"):
            pid = pid[:-4]

        if pid in seen:
            warnings.append(f"BHSD duplicate patient skipped: {pid}")
            continue
        seen.add(pid)

        try:
            z = _bhsd_z(path)
        except Exception as exc:
            warnings.append(f"BHSD spacing read failed: {path}: {exc}")
            continue

        if not _valid_z(z):
            warnings.append(f"BHSD invalid z-spacing skipped: {path}")
            continue

        pools[subtype].append((pid, path, float(z)))

    rng = np.random.default_rng(args.seed + 1051)
    for subtype in pools:
        rng.shuffle(pools[subtype])

    counts = {
        subtype: sum(
            r["subtype"] == subtype and r["split"] != "test"
            for r in rows
        )
        for subtype in pools
    }

    # -1: add enough cases to balance the existing two classes.
    # >=0: add up to this many cases, prioritising the minority class.
    if args.bhsd_unlabel_count < 0:
        remaining = abs(counts["hemorrhagic"] - counts["normal"])
    else:
        remaining = args.bhsd_unlabel_count

    selected = {"hemorrhagic": 0, "normal": 0}

    while remaining > 0:
        available = [
            subtype for subtype in pools
            if selected[subtype] < len(pools[subtype])
        ]
        if not available:
            break

        subtype = min(
            available,
            key=lambda s: (counts[s] + selected[s], s)
        )

        pid, path, z = pools[subtype][selected[subtype]]
        selected[subtype] += 1

        rows.append(dict(
            dataset="hemorrhagic_BHSD",
            patient_id=pid,
            image=str(path),
            mask="",
            subtype=subtype,
            split="",
            spacing_z=z,
        ))
        remaining -= 1

    for subtype in ("hemorrhagic", "normal"):
        print(
            f"BHSD extra {subtype}: "
            f"{selected[subtype]} added / "
            f"{len(pools[subtype])} eligible"
        )



def _cq_label_table(path):
    if not path.is_file():
        raise FileNotFoundError(f'CQ500 labels not found: {path}')
    out = {}
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        if not {'name', 'Sum'}.issubset(set(reader.fieldnames or [])):
            raise ValueError('CQ500-reads.csv must contain name and Sum columns')
        for row in reader:
            pid = _cq_id(row['name'])
            if not pid:
                continue
            try:
                value = float(row['Sum'])
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value) or value < 0:
                continue
            label = 'hemorrhagic' if value > 0 else 'normal'
            if pid in out and out[pid] != label:
                raise ValueError(f'Conflicting CQ500 labels for {pid}')
            out[pid] = label
    return out


def _cq_patient_dirs(root):
    out = defaultdict(list)
    if not root.is_dir():
        raise FileNotFoundError(f'CQ500 raw data not found: {root}')
    for p in root.iterdir():
        if p.is_dir():
            pid = _cq_id(p.name)
            if pid:
                out[pid].append(p)
    return out


def _dicom_series_for_plain(patient_dir, warnings):
    """Return one unambiguous CT Plain DICOM series and slice spacing."""
    import pydicom
    from collections import defaultdict as _dd
    studies = [p for p in patient_dir.rglob('*') if p.is_dir() and p.name.lower() == 'unknown study']
    if not studies:
        studies = [patient_dir]
    folders = []
    for study in studies:
        folders.extend(p for p in study.iterdir() if p.is_dir() and p.name.strip().lower() == 'ct plain')
    if not folders:
        return None
    options = []
    for folder in folders:
        groups = _dd(list)
        for path in folder.rglob('*'):
            if not path.is_file():
                continue
            try:
                ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
            except Exception:
                continue
            if str(ds.get('Modality', '')).upper() != 'CT' or not ds.get('SOPInstanceUID'):
                continue
            # Exclude known contrast-enhanced scans. Empty tags are not proof of NCCT.
            if str(ds.get('ContrastBolusAgent', '')).strip():
                continue
            groups[str(ds.get('SeriesInstanceUID', ''))].append((path, ds))
        for uid, slices in groups.items():
            if not uid or len(slices) < 8:
                continue
            positions = []
            for _, ds in slices:
                if 'ImagePositionPatient' in ds and 'ImageOrientationPatient' in ds:
                    import numpy as _np
                    o = _np.asarray(ds.ImageOrientationPatient, dtype=float)
                    normal = _np.cross(o[:3], o[3:])
                    positions.append(float(_np.dot(_np.asarray(ds.ImagePositionPatient, dtype=float), normal)))
            if len(positions) != len(slices):
                warnings.append(f'CQ500 {folder}: missing image positions')
                continue
            pos = sorted(set(round(x, 4) for x in positions))
            diffs = np.diff(pos)
            diffs = diffs[diffs > 0.01]
            if len(diffs) < 2:
                continue
            z = float(np.median(diffs))
            if not _valid_z(z) or np.max(np.abs(diffs-z)) > max(0.5, 0.2*z):
                warnings.append(f'CQ500 {folder}: inconsistent slice spacing')
                continue
            options.append((len(pos), uid, folder, z))
    if not options:
        return None
    options.sort(reverse=True)
    if len(options) > 1 and options[0][0] == options[1][0]:
        warnings.append(f'CQ500 ambiguous CT Plain series in {patient_dir}; skipped')
        return None
    return options[0][1:]


def _convert_cq500(patient_dir, output, warnings):
    """Read selected DICOM series with SimpleITK, preserve HU and geometry."""
    selected = _dicom_series_for_plain(patient_dir, warnings)
    if selected is None:
        return None
    uid, folder, expected_z = selected
    import SimpleITK as sitk
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), uid)
    if len(files) < 8:
        warnings.append(f'CQ500 too few readable slices: {folder}')
        return None
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    try:
        img = reader.Execute()
    except RuntimeError as exc:
        warnings.append(f'CQ500 failed DICOM conversion {folder}: {exc}')
        return None
    if img.GetDimension() != 3 or img.GetDepth() < 8:
        return None
    z = float(img.GetSpacing()[2])
    if not _valid_z(z) or abs(z-expected_z) > max(0.5, 0.2*expected_z):
        warnings.append(f'CQ500 invalid/changed z spacing {folder}: {z} vs {expected_z}')
        return None
    # SITK writes correctly oriented NIfTI; no resampling or HU normalisation.
    output.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(output), useCompression=True)
    return z


def _add_cq500(rows, args, warnings):
    labels = _cq_label_table(args.cq_reads)
    dirs = _cq_patient_dirs(args.cq_raw)
    known = {_cq_id(r['patient_id']) for r in rows if r['dataset'] == 'CQ500'}
    known.discard(None)
    nnew = 0
    for pid, label in sorted(labels.items()):
        if pid in known:
            continue
        folders = dirs.get(pid, [])
        if len(folders) != 1:
            warnings.append(f'CQ500 {pid}: expected one raw patient directory, found {len(folders)}')
            continue
        target = args.cq_output / f'{pid}.nii.gz'
        if target.is_file():
            import nibabel as nib
            try:
                image = nib.load(str(target))
                z = image.header.get_zooms()[2]
                if len(image.shape) != 3 or not _valid_z(z):
                    raise ValueError('invalid cached NIfTI')
            except Exception as exc:
                warnings.append(f'CQ500 {pid}: cached NIfTI invalid: {exc}')
                continue
        else:
            z = _convert_cq500(folders[0], target, warnings)
            if z is None:
                continue
        rows.append(dict(dataset='CQ500', patient_id=pid, image=str(target),
                         mask='', subtype=label, split='', spacing_z=float(z)))
        nnew += 1
    print(f'CQ500 new cases converted/reused: {nnew}; already in SegCQ500: {len(known)}; labels: {len(labels)}')


def _classification_check(rows):
    keys = set()
    splits = defaultdict(set)
    for r in rows:
        key = (r['dataset'], r['patient_id'])
        if key in keys:
            raise ValueError(f'Duplicate classification patient: {key}')
        keys.add(key)
        splits[key].add(r['split'])
        if r['split'] not in ('train', 'val', 'test') or not _valid_z(r['spacing_z']):
            raise ValueError(f'Invalid split or z spacing: {key}')
        if r['dataset'] == 'ischemic_AISD' and ((r['patient_id'] in AISD_TEST) != (r['split'] == 'test')):
            raise ValueError(f'AISD test split violated: {key}')
        if r['dataset'] == 'hemorrhagic_PhysioNet' and r['split'] != 'test':
            raise ValueError(f'PhysioNet external test leakage: {key}')
    if any(len(s) > 1 for s in splits.values()):
        raise ValueError('Patient leakage across splits')


def prepare_classification_manifest(args):
    """Create classification manifest; do not modify segmentation manifest or logic."""
    if not 0 < args.val_ratio < 1:
        raise ValueError('--val-ratio must be between 0 and 1')
    warnings = []
    rows = _classification_reference(args)
    _add_apis_classification(rows, args, warnings)
    _add_cq500(rows, args, warnings)
    _add_bhsd_unlabelled(rows, args, warnings)
    # Only newly added cases receive splits; original manifest assignments are kept.
    new = [r for r in rows if not r['split']]
    assign_splits(new, args.seed, args.val_ratio)
    _classification_check(rows)
    rows.sort(key=lambda r: (r['dataset'], r['patient_id']))
    args.class_output.parent.mkdir(parents=True, exist_ok=True)
    with args.class_output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote classification manifest: {args.class_output} ({len(rows)} patients)')
    for key, count in sorted(Counter((r['dataset'], r['subtype'], r['split']) for r in rows).items()):
        print(f'  {key[0]:27s} {key[1]:12s} {key[2]:5s} {count:4d}')
    if warnings:
        report = args.class_output.with_suffix('.warnings.txt')
        report.write_text('\n'.join(warnings) + '\n')
        print(f'{len(warnings)} warnings saved to {report}')
        for w in warnings[:15]:
            print('NOTE:', w)
    print('NOTE: classification dataset loader must accept empty mask paths and NIfTI inputs.')
    print('NOTE: APIS train_019 included for classification; confirm case-level diagnosis.')
    print('NOTE: CQ500 Sum>0 means hemorrhage per supplied labels; verify annotation definition.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=Path('data/segmentation'))
    p.add_argument('--apis-root', type=Path, default=Path('data/APIS'))
    p.add_argument('--output', type=Path, default=Path('manifest_seg.csv'))
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--val-ratio', type=float, default=1/7, help='Validation share; 1/7 yields 6:1 train:val')
    p.add_argument('--include-apis-controls', action='store_true', help='Add six verified lesion-negative APIS cases as normal')
    p.add_argument('--physionet-empty-as-normal', action='store_true',
                   help='ONLY if negative PhysioNet cases verified stroke-negative')
    p.add_argument('--classification', action='store_true', help='Prepare classification manifest without changing segmentation')
    p.add_argument('--seg-manifest', type=Path, default=Path('manifest_seg.csv'), help='Existing segmentation manifest to preserve splits')
    p.add_argument('--class-output', type=Path, default=Path('manifest_cls.csv'))
    p.add_argument('--cq-reads', type=Path, default=Path('comprehensive-stroke-ct/data/classification/CQ500-reads.csv'))
    p.add_argument('--cq-raw', type=Path, default=Path('comprehensive-stroke-ct/data/classification/CQ500_raw/raw_data'))
    p.add_argument('--cq-output', type=Path, default=Path('data/CQ500'))
    p.add_argument('--bhsd-unlabel-root', type=Path, default=Path('data/segmentation/raw/BHSD/unlabel_2000'))
    p.add_argument('--bhsd-unlabel-label', choices=['skip', 'normal', 'hemorrhagic'], default='skip',
                   help='Only assign a class to unlabelled BHSD after independent label verification')
    p.add_argument('--bhsd-unlabel-count', type=int, default=-1,
                   help='Number of eligible unlabelled BHSD to add; -1 balances normal/hemorrhagic development counts')
    args = p.parse_args()
    if args.classification:
        return prepare_classification_manifest(args)
    if not 0 < args.val_ratio < 1:
        p.error('--val-ratio must be between 0 and 1')
    warnings = []
    rows = []
    for folder, subtype in [('ischemic_AISD', 'ischemic'),
                            ('hemorrhagic_BHSD', 'hemorrhagic'),
                            ('hemorrhagic_SegCQ500', 'hemorrhagic')]:
        rows.extend(processed_rows(args.data_root, folder, subtype, warnings))
    rows.extend(apis_rows(args.apis_root, warnings, args.include_apis_controls))
    phys = processed_rows(args.data_root, 'hemorrhagic_PhysioNet', 'hemorrhagic', warnings)
    for r in phys:
        r['split'] = 'test'
    rows.extend(phys)
    # For PhysioNet, processed_rows omits empty masks. Only add negatives after clinical verification.
    if args.physionet_empty_as_normal:
        folder = args.data_root / 'hemorrhagic_PhysioNet'
        known = {r['patient_id'] for r in phys}
        for im in sorted((folder / 'images').glob('*.npy')):
            if im.stem in known:
                continue
            mk = folder / 'masks' / im.name
            meta = folder / 'metadata' / f'{im.stem}.json'
            if not mk.is_file() or not meta.is_file():
                continue
            m = np.load(mk, mmap_mode='r')
            if np.any(m):
                continue
            rows.append(dict(dataset='hemorrhagic_PhysioNet', patient_id=im.stem,
                             image=str(im), mask=str(mk), subtype='normal', split='test',
                             spacing_z=spacing_from_metadata(meta)))
    assign_splits(rows, args.seed, args.val_ratio)
    check(rows)
    rows.sort(key=lambda r: (r['dataset'], r['patient_id']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} rows to {args.output}')
    for key, count in sorted(Counter((r['dataset'], r['subtype'], r['split']) for r in rows).items()):
        print(f'  {key[0]:27s} {key[1]:12s} {key[2]:5s} {count:4d}')
    for w in warnings:
        print('NOTE:', w)
    print('IMPORTANT: dataset.py must load .nii.gz, preserve image/mask orientation, and output H,W,D arrays.')
    print('IMPORTANT: verify APIS NCCT HU scale and lesion mask values before training.')
    print('IMPORTANT: update validate.py split filter to evaluate split=test.')


if __name__ == '__main__':
    main()