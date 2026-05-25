"""
STEP 3 — Visualize Predictions as PNG Slices
Picks the best, median, and worst patient from the val set
and saves side-by-side PNG comparison images:
    Left  : T1c MRI slice (background)
    Middle: Ground truth overlay  (WT=green, TC=yellow, ET=red)
    Right : Model prediction overlay

Usage:
    python step3_visualize.py
    python step3_visualize.py --checkpoint /path/to/model.pth
    python step3_visualize.py --patient BraTS-GLI-00001-000   # specific patient

Output folder:
    ./visualizations/
        best_patient/    axial_slice_XX.png  (5 evenly spaced axial slices)
        median_patient/
        worst_patient/
        <specific_patient>/
"""

import os
import sys
import argparse
import numpy as np
import torch
from torch.cuda.amp import autocast

# Ensure imports resolve from the mmFormer project root regardless of cwd.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from config  import cfg
from model   import mmFormer
from dataset import get_val_loader, _get_split, BraTSDataset
from metrics import compute_all_metrics

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("[WARNING] matplotlib not found. Install with:  pip install matplotlib")

MODALITY_NAMES = ['t1c', 't1n', 't2f', 't2w']


# ─────────────────────────────────────────────────────────────────────────────
def load_model(checkpoint_path, device):
    model = mmFormer(
        num_classes        = cfg.NUM_CLASSES,
        base_ch            = cfg.BASE_CHANNELS,
        dropout_p          = cfg.DROPOUT_RATE,
        num_heads          = cfg.NUM_HEADS,
        inter_modal_layers = cfg.INTER_MODAL_LAYERS,
        input_size         = cfg.INPUT_SIZE,
    ).to(device)
    try:
        ckpt = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        # Backward compatibility with older PyTorch versions.
        ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get('model', ckpt.get('model_state', ckpt))
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded: {checkpoint_path}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
def get_prediction(model, batch, device):
    image = batch['image'].to(device)
    mask  = batch['mask'].to(device)
    label = batch['label'].to(device)
    with torch.no_grad():
        with autocast():
            seg_out, _ = model(image, mask)
    pred_prob = torch.sigmoid(seg_out)
    pred_bin  = (pred_prob > 0.5).float()
    m = compute_all_metrics(seg_out[0], label[0])
    return (
        image[0].cpu().numpy(),       # [4, D, H, W]
        label[0].cpu().numpy(),       # [3, D, H, W]
        pred_bin[0].cpu().numpy(),    # [3, D, H, W]
        pred_prob[0].cpu().numpy(),   # [3, D, H, W]
        m,
    )


# ─────────────────────────────────────────────────────────────────────────────
def make_overlay(background_2d, wt_2d, tc_2d, et_2d, alpha=0.4):
    """
    Blend segmentation channels onto a greyscale background.
    WT=green(0,200,0), TC=yellow(255,255,0), ET=red(255,0,0)
    ET is drawn last so it shows on top.
    """
    bg = background_2d.copy()
    # Normalise to 0..1
    bg_min, bg_max = bg.min(), bg.max()
    if bg_max > bg_min:
        bg = (bg - bg_min) / (bg_max - bg_min)
    rgb = np.stack([bg, bg, bg], axis=-1)  # [H, W, 3]

    for mask_2d, color in [
        (wt_2d, np.array([0.0,  0.78, 0.0])),   # green  — WT
        (tc_2d, np.array([1.0,  1.0,  0.0])),   # yellow — TC
        (et_2d, np.array([1.0,  0.0,  0.0])),   # red    — ET
    ]:
        m = mask_2d.astype(bool)
        rgb[m] = rgb[m] * (1 - alpha) + color * alpha

    return rgb


def save_slices(patient_id, image, label, pred, metrics, out_dir, n_slices=5):
    if not HAS_MPL:
        print("[SKIP] matplotlib not available — cannot save PNG slices.")
        return

    os.makedirs(out_dir, exist_ok=True)
    D = image.shape[1]

    # Use T1c as background (channel 0); fall back to first non-zero channel
    bg_ch = 0
    for c in range(4):
        if image[c].max() > 0:
            bg_ch = c
            break

    # Pick evenly-spaced axial slices where ground truth has content
    wt_sum_per_slice = label[0].sum(axis=(1, 2))  # [D] — WT voxels per slice
    valid_slices = np.where(wt_sum_per_slice > 0)[0]
    if len(valid_slices) == 0:
        valid_slices = np.arange(D // 4, 3 * D // 4)  # fallback: middle half
    indices = valid_slices[
        np.linspace(0, len(valid_slices) - 1, n_slices, dtype=int)
    ]

    dice_str = (f"WT={metrics['Dice_WT']:.3f}  "
                f"TC={metrics['Dice_TC']:.3f}  "
                f"ET={metrics['Dice_ET']:.3f}  "
                f"Mean={metrics['Dice_Mean']:.3f}")

    for sl_idx in indices:
        bg   = image[bg_ch, sl_idx]        # [H, W]
        gt   = label[:, sl_idx]            # [3, H, W]
        pr   = pred[:, sl_idx]             # [3, H, W]

        gt_rgb = make_overlay(bg, gt[0], gt[1], gt[2])
        pr_rgb = make_overlay(bg, pr[0], pr[1], pr[2])

        # Normalise background for display
        bg_norm = bg.copy()
        if bg_norm.max() > bg_norm.min():
            bg_norm = (bg_norm - bg_norm.min()) / (bg_norm.max() - bg_norm.min())

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle(f"{patient_id} — axial slice {sl_idx}\n{dice_str}", fontsize=11)

        axes[0].imshow(bg_norm, cmap='gray', interpolation='bilinear')
        axes[0].set_title(f'T1c input (ch{bg_ch})')

        axes[1].imshow(gt_rgb, interpolation='bilinear')
        axes[1].set_title('Ground Truth')

        axes[2].imshow(pr_rgb, interpolation='bilinear')
        axes[2].set_title('Prediction')

        for ax in axes:
            ax.axis('off')

        # Legend
        patches = [
            mpatches.Patch(color=(0, 0.78, 0),   label='WT (whole tumour)'),
            mpatches.Patch(color=(1, 1, 0),       label='TC (tumour core)'),
            mpatches.Patch(color=(1, 0, 0),       label='ET (enhancing tumour)'),
        ]
        axes[1].legend(handles=patches, loc='lower left', fontsize=7,
                       framealpha=0.7)

        out_path = os.path.join(out_dir, f"axial_{sl_idx:03d}.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=120, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    ckpt_path = args.checkpoint or os.path.join(cfg.CHECKPOINT_DIR, 'best_model.pth')
    if not os.path.exists(ckpt_path):
        print(f"[ERROR] Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    model      = load_model(ckpt_path, device)
    val_loader = get_val_loader(cfg)
    print(f"Validation set: {len(val_loader)} patients")

    if args.patient:
        # ── Single specific patient ───────────────────────────────────────────
        _, val_pts = _get_split(cfg)
        match = [p for p in val_pts if p[0] == args.patient]
        if not match:
            print(f"[ERROR] Patient '{args.patient}' not in validation split.")
            print("Available patients:")
            for pid, _ in val_pts[:10]:
                print(f"  {pid}")
            sys.exit(1)

        from torch.utils.data import DataLoader
        ds = BraTSDataset([match[0]], mode='val',
                          target_size=cfg.INPUT_SIZE,
                          random_missing=False, augment=False)
        loader = DataLoader(ds, batch_size=1, shuffle=False)
        batch  = next(iter(loader))
        image, label, pred, prob, metrics = get_prediction(model, batch, device)
        print(f"\nPatient: {args.patient}")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
        save_slices(args.patient, image, label, pred, metrics,
                    os.path.join('visualizations', args.patient))

    else:
        # ── Auto: best / median / worst ───────────────────────────────────────
        print("\nScoring all validation patients to find best/median/worst...")
        scored = []
        for batch in val_loader:
            pid   = batch['patient'][0]
            image, label, pred, prob, metrics = get_prediction(model, batch, device)
            scored.append((pid, metrics['Dice_Mean'], image, label, pred, metrics))
            sys.stdout.write(f"\r  {len(scored)}/{len(val_loader)}")
            sys.stdout.flush()

        print()
        scored.sort(key=lambda x: x[1])
        n = len(scored)
        picks = {
            'worst_patient' : scored[0],
            'median_patient': scored[n // 2],
            'best_patient'  : scored[-1],
        }

        for label_str, (pid, dice, image, lbl, pred, metrics) in picks.items():
            print(f"\n  {label_str}: {pid}  Mean Dice={dice:.4f}")
            save_slices(pid, image, lbl, pred, metrics,
                        os.path.join('visualizations', label_str))

    print("\nDone! Open ./visualizations/ to view the PNG slices.")
    print("Use ITK-SNAP or 3D Slicer for full 3D inspection of .nii.gz files.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--patient',    type=str, default=None,
                        help='Specific patient ID to visualize (optional)')
    parser.add_argument('--slices',     type=int, default=5,
                        help='Number of axial slices to save per patient (default: 5)')
    args = parser.parse_args()
    main(args)
