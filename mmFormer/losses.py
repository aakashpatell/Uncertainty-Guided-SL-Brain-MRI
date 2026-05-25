"""
losses.py — Loss functions for mmFormer (flat-file version)
Dice + CE + Deep Supervision + optional Uncertainty regularization

FIXES applied:
  - DiceLoss smooth raised to 1e-4 (safer for fp16 AMP)
  - NaN/Inf guards on both Dice and CE paths
  - mmFormerLoss skips NaN auxiliary losses instead of propagating them
  - Per-class weights stored as plain list NOT register_buffer
    register_buffer caused weights to stay on CPU while grads on GPU
    → NaN gradients every step → GradScaler scale collapsed to 0
    → AssertionError and loss explosion to 15.x
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-4):
        super().__init__()
        self.smooth = smooth
        # Plain Python list — created as tensor on-the-fly in forward()
        # so it is always on the same device as pred. Never use
        # register_buffer here; it causes GPU/CPU mismatch with AMP.
        self.class_weights = [1.0, 2.0, 2.0]   # [WT, TC, ET]

    def forward(self, pred, target):
        """pred, target: [B, C, D, H, W]  — pred is raw logits"""
        pred  = torch.sigmoid(pred)
        pred  = pred.clamp(1e-6, 1.0 - 1e-6)
        B, C  = pred.shape[:2]
        p     = pred.view(B, C, -1)
        t     = target.view(B, C, -1).clamp(0.0, 1.0)
        inter = (p * t).sum(-1)
        union = p.sum(-1) + t.sum(-1)
        dice  = (2.0 * inter + self.smooth) / (union + self.smooth)  # [B, C]
        w     = torch.tensor(self.class_weights,
                             device=pred.device, dtype=pred.dtype)   # [C]
        loss  = 1.0 - (dice * w).sum(-1) / w.sum()   # [B]
        loss  = loss.mean()
        if not torch.isfinite(loss):
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        return loss


class DiceCELoss(nn.Module):
    def __init__(self, dice_w=0.5, ce_w=0.5):
        super().__init__()
        self.dice   = DiceLoss()
        self.dice_w = dice_w
        self.ce_w   = ce_w

    def forward(self, pred, target):
        dice_l = self.dice(pred, target)
        ce_l   = F.binary_cross_entropy_with_logits(pred, target.clamp(0.0, 1.0))
        if not torch.isfinite(ce_l):
            ce_l = torch.tensor(0.0, device=pred.device, requires_grad=True)
        return self.dice_w * dice_l + self.ce_w * ce_l


class mmFormerLoss(nn.Module):
    AUX_WEIGHTS = [1.0, 0.4, 0.2, 0.1]

    def __init__(self, dice_w=0.5, ce_w=0.5, aux_w=0.4):
        super().__init__()
        self.base  = DiceCELoss(dice_w, ce_w)
        self.aux_w = aux_w

    def forward(self, seg_out, aux_outs, target):
        loss = self.base(seg_out, target)
        for aux, w in zip(aux_outs, self.AUX_WEIGHTS[1:]):
            if aux.shape != target.shape:
                aux = F.interpolate(
                    aux, size=target.shape[2:],
                    mode='trilinear', align_corners=False,
                )
            aux_loss = self.base(aux, target)
            if torch.isfinite(aux_loss):
                loss = loss + self.aux_w * w * aux_loss
        return loss
