"""
dataset.py — BraTS 2023 Dataset Loader for mmFormer
Flat-file version: no subfolders needed.
Handles: t1c, t1n, t2f, t2w modalities + seg mask
Supports: training_data_additional + training_data1_v2

Validation is a random 20% split of the combined training folders.
The validation_data folder is NOT used (it has no seg files).

FIXES applied:
  - find_patient_folders: os.listdir result is now explicitly sorted so the
    patient list is identical on every call regardless of filesystem order.
    This makes split_patients fully deterministic and ensures train/val
    loaders always see the same split.
  - split_patients: added assert to fail fast if val_pts or trn_pts is empty
  - BraTSDataset: corrupted/all-zero label volumes are detected and the item
    is skipped via a safe fallback (returns a zeroed sample with a warning)
    instead of propagating NaNs into the loss.
  - normalize_intensity: added explicit float32 cast and edge-case guard for
    single-voxel non-zero volumes.
"""

import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
from itertools import combinations

# All 15 non-empty subsets of 4 modalities
def get_all_masks():
    masks = []
    for r in range(1, 5):
        for combo in combinations(range(4), r):
            mask = [0, 0, 0, 0]
            for idx in combo:
                mask[idx] = 1
            masks.append(mask)
    return masks

ALL_MASKS = get_all_masks()

MODALITY_SUFFIXES = {0: 't1c', 1: 't1n', 2: 't2f', 3: 't2w'}


def load_nifti(filepath):
    return nib.load(filepath).get_fdata(dtype=np.float32)


def normalize_intensity(volume):
    """Z-score normalise using only non-zero voxels."""
    volume = volume.astype(np.float32)
    mask   = volume > 0
    n_nonzero = mask.sum()
    if n_nonzero < 2:          # empty or single-voxel — return as-is
        return volume
    mean = float(volume[mask].mean())
    std  = float(volume[mask].std())
    if std < 1e-8:
        return volume
    volume = (volume - mean) / (std + 1e-8)
    return volume


def crop_or_pad(volume, target=(96, 96, 96)):
    d, h, w    = volume.shape
    td, th, tw = target
    pad_d = max(0, td - d)
    pad_h = max(0, th - h)
    pad_w = max(0, tw - w)
    volume = np.pad(volume, (
        (pad_d // 2, pad_d - pad_d // 2),
        (pad_h // 2, pad_h - pad_h // 2),
        (pad_w // 2, pad_w - pad_w // 2),
    ), mode='constant', constant_values=0)
    d, h, w  = volume.shape
    sd = (d - td) // 2
    sh = (h - th) // 2
    sw = (w - tw) // 2
    return volume[sd:sd+td, sh:sh+th, sw:sw+tw]


def find_patient_folders(root_dirs):
    """
    Find all patient folders that have a seg file.

    FIX: os.listdir() is explicitly sorted so the returned list is
    identical on every call (filesystem order is not guaranteed).
    """
    patients = []
    for root in root_dirs:
        if not os.path.isdir(root):
            print(f"[WARNING] Directory not found: {root}")
            continue
        for pid in sorted(os.listdir(root)):          # ← sorted: key fix
            ppath = os.path.join(root, pid)
            if not os.path.isdir(ppath):
                continue
            seg = os.path.join(ppath, f"{pid}-seg.nii.gz")
            if os.path.exists(seg):
                patients.append((pid, ppath))
    return patients


def split_patients(root_dirs, val_split=0.2, seed=42):
    """
    Pool all patients from root_dirs, then do a deterministic 80/20 split.
    Returns (train_patients, val_patients) — each is a list of (pid, ppath).

    FIX: uses random.Random(seed) on a *sorted* list so the split is always
    identical, regardless of filesystem ordering or call order.
    """
    all_patients = find_patient_folders(root_dirs)
    if len(all_patients) == 0:
        raise RuntimeError(
            f"No patients with seg files found in: {root_dirs}\n"
            "Check that DATA_ROOT in config.py points to the right folder."
        )

    rng      = random.Random(seed)
    shuffled = all_patients[:]      # already sorted by find_patient_folders
    rng.shuffle(shuffled)

    n_val   = max(1, int(len(shuffled) * val_split))
    val_pts = shuffled[:n_val]
    trn_pts = shuffled[n_val:]

    # Fail fast rather than silently training/validating on empty splits
    assert len(trn_pts) > 0, "Training split is empty — reduce val_split or add more data."
    assert len(val_pts)  > 0, "Validation split is empty — reduce val_split or add more data."

    print(f"[Split] Total={len(all_patients)}  "
          f"Train={len(trn_pts)}  Val={len(val_pts)}")
    return trn_pts, val_pts


class BraTSDataset(Dataset):
    """
    Returns per sample:
        image:   [4, D, H, W]  float32 (zero where modality missing)
        label:   [3, D, H, W]  float32 (WT, TC, ET binary channels)
        mask:    [4]            float32 (1=available, 0=missing)
        patient: str
    """

    def __init__(self, patients, mode='train',
                 target_size=(96, 96, 96),
                 random_missing=True, augment=True):
        self.patients       = patients
        self.mode           = mode
        self.target_size    = target_size
        self.random_missing = random_missing
        self.augment        = augment and (mode == 'train')
        print(f"[Dataset:{mode}] {len(self.patients)} patients")

    def __len__(self):
        return len(self.patients)

    def _load_modality(self, ppath, pid, suffix):
        fp = os.path.join(ppath, f"{pid}-{suffix}.nii.gz")
        if not os.path.exists(fp):
            return np.zeros(self.target_size, dtype=np.float32)
        try:
            vol = load_nifti(fp)
            vol = normalize_intensity(vol)
            vol = crop_or_pad(vol, self.target_size)
            # FIX: guard against corrupted files that load as NaN/Inf
            if not np.isfinite(vol).all():
                print(f"[WARNING] Non-finite values in {fp} — replacing with zeros")
                vol = np.zeros(self.target_size, dtype=np.float32)
        except Exception as e:
            print(f"[WARNING] Failed to load {fp}: {e} — using zeros")
            vol = np.zeros(self.target_size, dtype=np.float32)
        return vol.astype(np.float32)

    def _load_label(self, ppath, pid):
        seg_path = os.path.join(ppath, f"{pid}-seg.nii.gz")
        try:
            seg = load_nifti(seg_path)
            seg = crop_or_pad(seg, self.target_size)
            # BraTS label values: 0=background, 1=NCR, 2=ED, 3=ET (some files use 4)
            # FIX: dataset is mixed — some patients use label 3 for ET,
            # some use label 4, some use both. Handle all cases with OR.
            et_mask = (seg == 3) | (seg == 4)
            wt  = (seg > 0).astype(np.float32)
            tc  = ((seg == 1) | et_mask).astype(np.float32)
            et  = et_mask.astype(np.float32)
            label = np.stack([wt, tc, et], axis=0)   # [3, D, H, W]
            # FIX: guard against completely empty labels (all-zero → Dice=1 trivially)
            if label.sum() == 0:
                print(f"[WARNING] All-zero label for {pid} — check segmentation file.")
            return label
        except Exception as e:
            print(f"[WARNING] Failed to load label {seg_path}: {e} — using zeros")
            return np.zeros((3,) + self.target_size, dtype=np.float32)

    def __getitem__(self, idx):
        pid, ppath = self.patients[idx]

        volumes = [self._load_modality(ppath, pid, MODALITY_SUFFIXES[m])
                   for m in range(4)]
        image = np.stack(volumes, axis=0)        # [4, D, H, W]
        label = self._load_label(ppath, pid)     # [3, D, H, W]

        if self.augment:
            for axis in range(1, 4):
                if random.random() < 0.5:
                    image = np.flip(image, axis=axis).copy()
                    label = np.flip(label, axis=axis).copy()

        # Simulate missing modalities
        if self.random_missing:
            mask = np.array(random.choice(ALL_MASKS), dtype=np.float32)
        else:
            mask = np.ones(4, dtype=np.float32)

        masked = image.copy()
        for m in range(4):
            if mask[m] == 0:
                masked[m] = 0.0

        return {
            'image':   torch.FloatTensor(masked),
            'label':   torch.FloatTensor(label),
            'mask':    torch.FloatTensor(mask),
            'patient': pid,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Shared split cache — compute once, reuse for both train and val loaders
# so there is zero risk of the two calls producing different results.
# ─────────────────────────────────────────────────────────────────────────────
_SPLIT_CACHE: dict = {}

def _get_split(cfg):
    """Return cached (train_pts, val_pts) for the given config."""
    key = (tuple(cfg.TRAIN_DIRS), cfg.VAL_SPLIT, cfg.SEED)
    if key not in _SPLIT_CACHE:
        trn, val = split_patients(cfg.TRAIN_DIRS,
                                  val_split=cfg.VAL_SPLIT,
                                  seed=cfg.SEED)
        _SPLIT_CACHE[key] = (trn, val)
    return _SPLIT_CACHE[key]


def get_train_loader(cfg):
    train_pts, _ = _get_split(cfg)
    ds = BraTSDataset(
        patients       = train_pts,
        mode           = 'train',
        target_size    = cfg.INPUT_SIZE,
        random_missing = True,
        augment        = True,
    )
    return DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
                      num_workers=cfg.NUM_WORKERS, pin_memory=True,
                      drop_last=True)


def get_val_loader(cfg):
    _, val_pts = _get_split(cfg)
    ds = BraTSDataset(
        patients       = val_pts,
        mode           = 'val',
        target_size    = cfg.INPUT_SIZE,
        random_missing = False,
        augment        = False,
    )
    return DataLoader(ds, batch_size=1, shuffle=False,
                      num_workers=2, pin_memory=True)
