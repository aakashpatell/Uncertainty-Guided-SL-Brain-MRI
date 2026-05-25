"""
metrics.py — Evaluation metrics (flat-file version)
Dice Score (WT, TC, ET) + ECE uncertainty calibration
"""

import numpy as np
import torch
from scipy.spatial.distance import directed_hausdorff


def dice_score(pred, target, threshold=0.5, smooth=1e-5):
    if isinstance(pred,   torch.Tensor): pred   = pred.detach().cpu().numpy()
    if isinstance(target, torch.Tensor): target = target.detach().cpu().numpy()
    pred_b = (pred > threshold).astype(np.float32)
    tgt    = target.astype(np.float32)
    inter  = (pred_b * tgt).sum()
    union  = pred_b.sum() + tgt.sum()
    if union == 0:
        return 1.0
    return float((2 * inter + smooth) / (union + smooth))


def hausdorff95(pred, target, threshold=0.5):
    if isinstance(pred,   torch.Tensor): pred   = pred.detach().cpu().numpy()
    if isinstance(target, torch.Tensor): target = target.detach().cpu().numpy()
    pb = (pred   > threshold).astype(bool)
    tb = (target > 0.5      ).astype(bool)
    if not pb.any() and not tb.any(): return 0.0
    if not pb.any() or  not tb.any(): return 373.0
    pp = np.array(np.where(pb)).T
    tp = np.array(np.where(tb)).T
    from scipy.spatial import cKDTree
    d1 = cKDTree(tp).query(pp)[0]
    d2 = cKDTree(pp).query(tp)[0]
    return float(np.percentile(np.concatenate([d1, d2]), 95))


def compute_all_metrics(pred_logits, target, threshold=0.5):
    """
    pred_logits: [3, D, H, W] or [B, 3, D, H, W]
    target:      same shape
    Returns: dict with Dice_WT, Dice_TC, Dice_ET, Dice_Mean
    """
    if pred_logits.dim() == 5:
        pred_logits = pred_logits[0]
        target      = target[0]
    prob = torch.sigmoid(pred_logits)
    names = ['WT', 'TC', 'ET']
    m = {f'Dice_{n}': dice_score(prob[i], target[i], threshold)
         for i, n in enumerate(names)}
    m['Dice_Mean'] = float(np.mean([m[f'Dice_{n}'] for n in names]))
    return m


def compute_ece(mean_pred, target, n_bins=10):
    """
    ECE from MC Dropout mean prediction vs ground truth.
    mean_pred: [B, C, D, H, W] probabilities
    target:    [B, 3, D, H, W] binary labels
    """
    if isinstance(mean_pred, torch.Tensor):
        mean_pred = torch.sigmoid(mean_pred).detach().cpu().numpy()
    if isinstance(target,    torch.Tensor):
        target    = target.detach().cpu().numpy()

    probs   = mean_pred.flatten()
    labels  = target.flatten().astype(np.float32)
    correct = ((probs > 0.5).astype(float) == labels).astype(float)
    conf    = np.where(probs > 0.5, probs, 1 - probs)

    bins = np.linspace(0, 1, n_bins + 1)
    ece  = 0.0
    N    = len(conf)
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf < bins[i+1])
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / N) * abs(conf[mask].mean() - correct[mask].mean())
    return float(ece)


class RunningMetrics:
    def __init__(self):
        self.reset()

    def reset(self):
        self.scores = {
            'Dice_WT': [], 'Dice_TC': [], 'Dice_ET': [], 'Dice_Mean': [],
            'ECE': [],
        }

    def update(self, pred_logits, target, mean_pred=None):
        B = pred_logits.shape[0]
        for b in range(B):
            m = compute_all_metrics(pred_logits[b], target[b])
            for k in ['Dice_WT', 'Dice_TC', 'Dice_ET', 'Dice_Mean']:
                self.scores[k].append(m[k])
            if mean_pred is not None:
                self.scores['ECE'].append(
                    compute_ece(mean_pred[b:b+1], target[b:b+1])
                )

    def get_averages(self):
        return {k: float(np.mean(v)) for k, v in self.scores.items() if v}

    def summary_string(self):
        return '  |  '.join(
            f"{k}: {v:.4f}" for k, v in self.get_averages().items()
        )
