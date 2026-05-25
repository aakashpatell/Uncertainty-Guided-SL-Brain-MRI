"""
Inference Script for mmFormer
Usage:
    python inference.py --config config.yaml --checkpoint ./runs/exp1/checkpoints/best_model.pth
                        --patient_dir /path/to/patient/folder
                        --output_dir  ./predictions
                        --mc_passes   20

Outputs per patient:
    - pred_wt.nii.gz    — Whole Tumor binary prediction
    - pred_tc.nii.gz    — Tumor Core binary prediction
    - pred_et.nii.gz    — Enhancing Tumor binary prediction
    - uncertainty_wt.nii.gz  — Voxel-wise uncertainty (variance)
    - uncertainty_tc.nii.gz
    - uncertainty_et.nii.gz
    - entropy_wt.nii.gz — Predictive entropy
"""

import os
import argparse
import yaml
import numpy as np
import torch
import nibabel as nib

from dataset import (
    load_nifti, normalize_intensity, crop_or_pad, MODALITY_SUFFIXES
)
from model import mmFormer


def load_patient(patient_dir, patient_id, target_size=(96, 96, 96)):
    """Load all 4 modalities for a single patient. Returns tensor + orig shape."""
    volumes = []
    orig_shape = None

    for mod_idx in range(4):
        suffix   = MODALITY_SUFFIXES[mod_idx]
        filepath = os.path.join(patient_dir, f"{patient_id}-{suffix}.nii.gz")

        if os.path.exists(filepath):
            vol = load_nifti(filepath)
            if orig_shape is None:
                orig_shape = vol.shape
            vol = normalize_intensity(vol)
            vol = crop_or_pad(vol, target_size)
        else:
            print(f"  [MISSING] {suffix} modality — using zeros")
            vol = np.zeros(target_size, dtype=np.float32)

        volumes.append(vol.astype(np.float32))

    image = np.stack(volumes, axis=0)                    # [4, D, H, W]
    image_tensor = torch.FloatTensor(image).unsqueeze(0) # [1, 4, D, H, W]

    # Mask: 1 for available, 0 for missing
    mask = []
    for mod_idx in range(4):
        suffix   = MODALITY_SUFFIXES[mod_idx]
        filepath = os.path.join(patient_dir, f"{patient_id}-{suffix}.nii.gz")
        mask.append(1.0 if os.path.exists(filepath) else 0.0)
    mask_tensor = torch.FloatTensor([mask])              # [1, 4]

    return image_tensor, mask_tensor, orig_shape or target_size


def save_nifti(array, output_path, reference_path=None):
    """Save numpy array as .nii.gz."""
    if reference_path and os.path.exists(reference_path):
        ref  = nib.load(reference_path)
        affine = ref.affine
        header = ref.header
    else:
        affine = np.eye(4)
        header = None

    img = nib.Nifti1Image(array.astype(np.float32), affine, header)
    nib.save(img, output_path)
    print(f"  Saved: {output_path}")


def run_inference(model, image, mask, device, mc_passes=20):
    """Run MC Dropout inference and return predictions + uncertainty."""
    image = image.to(device)
    mask  = mask.to(device)

    mean_pred, uncertainty, entropy = model.predict_with_uncertainty(
        image, mask, n_passes=mc_passes
    )

    # Threshold to binary
    binary_pred = (mean_pred > 0.5).float()

    return (
        binary_pred.squeeze(0).cpu().numpy(),    # [3, D, H, W]
        uncertainty.squeeze(0).cpu().numpy(),     # [3, D, H, W]
        entropy.squeeze(0).cpu().numpy(),          # [3, D, H, W]
        mean_pred.squeeze(0).cpu().numpy(),        # [3, D, H, W] probabilities
    )


def main(args):
    # Load config
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    target_size = tuple(cfg.get('input_size', [96, 96, 96]))
    device      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load model
    model = mmFormer(
        num_classes=3,
        base_ch=cfg.get('base_ch', 32),
        dropout_p=cfg.get('dropout_p', 0.1),
        num_heads=cfg.get('num_heads', 8),
        inter_modal_layers=cfg.get('inter_modal_layers', 2),
    ).to(device)

    try:
        ckpt = torch.load(
            args.checkpoint,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        # Backward compatibility with older PyTorch versions.
        ckpt = torch.load(args.checkpoint, map_location=device)

    state = ckpt.get('model_state', ckpt.get('model', ckpt))
    model.load_state_dict(state)
    print(f"Loaded checkpoint: {args.checkpoint}")

    # Determine patient ID from folder name
    patient_dir = args.patient_dir.rstrip('/')
    patient_id  = os.path.basename(patient_dir)
    print(f"\nProcessing patient: {patient_id}")

    # Load data
    image, mask, orig_shape = load_patient(
        patient_dir, patient_id, target_size
    )

    # Run inference
    binary_pred, uncertainty, entropy, prob = run_inference(
        model, image, mask, device, mc_passes=args.mc_passes
    )

    # Save outputs
    os.makedirs(args.output_dir, exist_ok=True)
    regions = ['wt', 'tc', 'et']
    ref_path = os.path.join(
        patient_dir, f"{patient_id}-t1n.nii.gz"
    )

    for i, region in enumerate(regions):
        save_nifti(
            binary_pred[i],
            os.path.join(args.output_dir, f"pred_{region}.nii.gz"),
            reference_path=ref_path,
        )
        save_nifti(
            uncertainty[i],
            os.path.join(args.output_dir, f"uncertainty_{region}.nii.gz"),
            reference_path=ref_path,
        )
        save_nifti(
            entropy[i],
            os.path.join(args.output_dir, f"entropy_{region}.nii.gz"),
            reference_path=ref_path,
        )
        save_nifti(
            prob[i],
            os.path.join(args.output_dir, f"probability_{region}.nii.gz"),
            reference_path=ref_path,
        )

    print(f"\nDone! Outputs saved to: {args.output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='mmFormer inference')
    parser.add_argument('--config',      type=str,
                        default='config.yaml')
    parser.add_argument('--checkpoint',  type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--patient_dir', type=str, required=True,
                        help='Path to patient folder')
    parser.add_argument('--output_dir',  type=str,
                        default='./predictions')
    parser.add_argument('--mc_passes',   type=int, default=20,
                        help='Number of MC Dropout passes')
    args = parser.parse_args()
    main(args)
