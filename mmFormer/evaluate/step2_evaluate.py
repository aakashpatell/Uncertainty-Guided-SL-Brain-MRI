"""
STEP 2 — Full Model Evaluation
Runs deterministic evaluation + MC Dropout evaluation on the validation split.
Breaks down Dice scores by:
    - Overall (all modality combinations)
    - Per region  (WT, TC, ET)
    - Per modality combination (e.g. all-4 vs missing-1 vs single-modality)

Usage:
    python step2_evaluate.py
    python step2_evaluate.py --checkpoint /path/to/other_checkpoint.pth
    python step2_evaluate.py --mc          # also run MC Dropout passes (slower)
    python step2_evaluate.py --mc --passes 20

Output:
    - Prints a full table to console
    - Saves  eval_results.txt
"""

import os
import sys
import argparse
import numpy as np
import torch
from torch.cuda.amp import autocast
from collections import defaultdict

# Ensure imports resolve from the mmFormer project root regardless of cwd.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from config  import cfg
from model   import mmFormer
from dataset import get_val_loader
from metrics import RunningMetrics, compute_all_metrics, compute_ece, dice_score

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

    # Support both save formats from train.py
    state = ckpt.get('model', ckpt.get('model_state', ckpt))
    model.load_state_dict(state)
    print(f"Loaded: {checkpoint_path}")
    epoch = ckpt.get('epoch', '?')
    best  = ckpt.get('best_dice', '?')
    print(f"  Saved at epoch={epoch}  best_dice={best}")
    return model


def mask_to_label(mask_tensor):
    """[4] float tensor → readable string like 't1c+t2f'"""
    present = [MODALITY_NAMES[i] for i, v in enumerate(mask_tensor.cpu().tolist()) if v > 0.5]
    return '+'.join(present) if present else 'none'


# ─────────────────────────────────────────────────────────────────────────────
def evaluate(model, val_loader, device, use_mc=False, mc_passes=10):
    model.eval()

    overall_metrics  = RunningMetrics()
    per_mask_metrics = defaultdict(RunningMetrics)  # key = mask string
    per_patient_rows = []

    total = len(val_loader)
    print(f"\nEvaluating {total} patients...")

    for idx, batch in enumerate(val_loader):
        image   = batch['image'].to(device)
        label   = batch['label'].to(device)
        mask    = batch['mask'].to(device)
        patient = batch['patient'][0]
        mask_str = mask_to_label(mask[0])

        with torch.no_grad():
            with autocast():
                seg_out, _ = model(image, mask)

            # Compute metrics on deterministic output
            m = compute_all_metrics(seg_out[0], label[0])

            # MC Dropout (optional)
            ece_val = None
            if use_mc:
                mean_pred, variance, entropy = model.predict_with_uncertainty(
                    image, mask, n_passes=mc_passes
                )
                ece_val = compute_ece(mean_pred, label)
                mc_mean_dice = compute_all_metrics(
                    torch.log(mean_pred[0].clamp(1e-6, 1 - 1e-6) /
                              (1 - mean_pred[0]).clamp(1e-6, 1.0)),
                    label[0]
                )['Dice_Mean']
            else:
                mc_mean_dice = None
                mean_pred    = None

        overall_metrics.update(seg_out, label,
                                mean_pred=mean_pred if use_mc else None)
        per_mask_metrics[mask_str].update(seg_out, label,
                                           mean_pred=mean_pred if use_mc else None)

        row = {
            'patient'    : patient,
            'modalities' : mask_str,
            'Dice_WT'    : m['Dice_WT'],
            'Dice_TC'    : m['Dice_TC'],
            'Dice_ET'    : m['Dice_ET'],
            'Dice_Mean'  : m['Dice_Mean'],
            'ECE'        : ece_val,
            'MC_Dice'    : mc_mean_dice,
        }
        per_patient_rows.append(row)

        if (idx + 1) % 10 == 0 or (idx + 1) == total:
            print(f"  [{idx+1}/{total}]  {patient:30s}  "
                  f"WT={m['Dice_WT']:.3f}  TC={m['Dice_TC']:.3f}  "
                  f"ET={m['Dice_ET']:.3f}  Mean={m['Dice_Mean']:.3f}  "
                  f"modalities={mask_str}")

    return overall_metrics, per_mask_metrics, per_patient_rows


# ─────────────────────────────────────────────────────────────────────────────
def print_and_save(overall, per_mask, rows, output_path, use_mc):
    lines = []

    def log(s=''):
        print(s)
        lines.append(s)

    log("=" * 70)
    log("OVERALL RESULTS")
    log("=" * 70)
    avgs = overall.get_averages()
    for k, v in avgs.items():
        log(f"  {k:<20} {v:.4f}")

    log()
    log("=" * 70)
    log("RESULTS BY MODALITY COMBINATION")
    log("=" * 70)
    log(f"  {'Modality Combo':<28}  {'n':>4}  {'Dice_WT':>8}  {'Dice_TC':>8}  {'Dice_ET':>8}  {'Mean':>8}")
    log("  " + "-" * 66)

    # Sort by number of modalities (descending) then name
    sorted_masks = sorted(
        per_mask.items(),
        key=lambda kv: (-kv[0].count('+'), kv[0])
    )
    for mask_str, rm in sorted_masks:
        a  = rm.get_averages()
        n  = len(rm.scores['Dice_Mean'])
        log(f"  {mask_str:<28}  {n:>4}  "
            f"{a.get('Dice_WT', 0):.4f}    "
            f"{a.get('Dice_TC', 0):.4f}    "
            f"{a.get('Dice_ET', 0):.4f}    "
            f"{a.get('Dice_Mean', 0):.4f}")

    log()
    log("=" * 70)
    log("PER-PATIENT RESULTS")
    log("=" * 70)
    header = (f"  {'Patient':<32}  {'Modalities':<28}  "
              f"{'WT':>6}  {'TC':>6}  {'ET':>6}  {'Mean':>6}")
    if use_mc:
        header += f"  {'ECE':>6}  {'MC_Mean':>7}"
    log(header)
    log("  " + "-" * (len(header) - 2))

    for r in sorted(rows, key=lambda x: x['Dice_Mean']):
        line = (f"  {r['patient']:<32}  {r['modalities']:<28}  "
                f"{r['Dice_WT']:>6.3f}  {r['Dice_TC']:>6.3f}  "
                f"{r['Dice_ET']:>6.3f}  {r['Dice_Mean']:>6.3f}")
        if use_mc:
            ece_s = f"{r['ECE']:.4f}" if r['ECE'] is not None else '  N/A'
            mc_s  = f"{r['MC_Dice']:.4f}" if r['MC_Dice'] is not None else '  N/A'
            line += f"  {ece_s:>6}  {mc_s:>7}"
        log(line)

    # Best / worst 5
    log()
    log("TOP 5 PATIENTS (by Mean Dice):")
    for r in sorted(rows, key=lambda x: -x['Dice_Mean'])[:5]:
        log(f"  {r['patient']}  Mean={r['Dice_Mean']:.4f}  mods={r['modalities']}")

    log()
    log("BOTTOM 5 PATIENTS (by Mean Dice):")
    for r in sorted(rows, key=lambda x: x['Dice_Mean'])[:5]:
        log(f"  {r['patient']}  Mean={r['Dice_Mean']:.4f}  mods={r['modalities']}")

    # Diagnosis hints
    wt_mean = avgs.get('Dice_WT', 0)
    log()
    log("=" * 70)
    log("DIAGNOSIS")
    log("=" * 70)
    if wt_mean < 0.3:
        log("  !! Dice_WT is very low. Likely causes:")
        log("     1. Label mapping bug — run step1_check_labels.py to verify")
        log("        unique seg values. If you see value 4 instead of 3 for ET,")
        log("        fix dataset.py and retrain.")
        log("     2. Model outputs near-zero for WT channel — class imbalance.")
        log("     3. Crop size (96³) too small for large WT regions.")
    elif wt_mean < 0.7:
        log(f"  Dice_WT={wt_mean:.4f} — below typical BraTS range (0.85+).")
        log("  Consider: more epochs, larger input size (128³), stronger augmentation.")
    else:
        log(f"  Dice_WT={wt_mean:.4f} — looks reasonable.")

    log()
    log(f"Full results saved to: {output_path}")

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


# ─────────────────────────────────────────────────────────────────────────────
def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    ckpt_path = args.checkpoint or os.path.join(cfg.CHECKPOINT_DIR, 'best_model.pth')
    if not os.path.exists(ckpt_path):
        print(f"[ERROR] Checkpoint not found: {ckpt_path}")
        print("  Set --checkpoint to the correct path.")
        sys.exit(1)

    model      = load_model(ckpt_path, device)
    val_loader = get_val_loader(cfg)
    print(f"Validation set: {len(val_loader)} patients")

    overall, per_mask, rows = evaluate(
        model, val_loader, device,
        use_mc    = args.mc,
        mc_passes = args.passes,
    )

    print_and_save(overall, per_mask, rows, 'eval_results.txt', args.mc)
    print("\nNEXT STEP → Run:  python step3_visualize.py")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to .pth checkpoint (default: checkpoints/best_model.pth)')
    parser.add_argument('--mc',         action='store_true',
                        help='Also run MC Dropout uncertainty estimation')
    parser.add_argument('--passes',     type=int, default=10,
                        help='Number of MC Dropout passes (default: 10)')
    args = parser.parse_args()
    main(args)
