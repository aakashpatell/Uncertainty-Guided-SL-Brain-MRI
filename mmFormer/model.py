"""
model.py — mmFormer full model (flat-file version, no subfolders)
Based on: mmFormer MICCAI 2022 + MC Dropout uncertainty

Architecture:
  4 × ModalityEncoder  (CNN stages + IntraModal Transformer)
  1 × InterModalTransformer  (cross-modality fusion)
  1 × Progressive Decoder   (skip connections + aux heads)

Input:
  image: [B, 4, 128, 128, 128]  — zero-filled for missing modalities
  mask:  [B, 4]                 — 1=available, 0=missing

Output (training):
  seg_out:  [B, 3, 128, 128, 128]   — main segmentation logits
  aux_outs: list of 3 aux logits    — for deep supervision

Output (inference):
  predict_with_uncertainty() → mean_pred, variance, entropy

FIXES applied:
  - InterModalTransformer: safe division (clamp n_avail >= 1), nan_to_num guard
  - TransformerBlock: pre-norm attention output clamped to prevent fp16 overflow
  - AuxHead: uses F.interpolate with size= instead of scale_factor= to avoid
    accidental non-integer sizes in fp16 that produce inf
  - enable_mc_dropout: also handles nn.Dropout (not just Dropout3d)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, dropout_p=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout3d(dropout_p) if dropout_p > 0 else None

    def forward(self, x):
        x = self.block(x)
        if self.drop is not None:
            x = self.drop(x)
        return x


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout_p=0.0):
        super().__init__()
        self.c1   = ConvBnRelu(in_ch,  out_ch, dropout_p=dropout_p)
        self.c2   = ConvBnRelu(out_ch, out_ch, dropout_p=0.0)
        self.skip = nn.Conv3d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.bn   = nn.BatchNorm3d(out_ch)

    def forward(self, x):
        r = self.skip(x)
        x = self.c2(self.c1(x))
        return F.relu(x + r, inplace=True)


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout_p=0.0):
        super().__init__()
        self.conv = ConvBnRelu(in_ch, out_ch, stride=2, dropout_p=dropout_p)

    def forward(self, x):
        return self.conv(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.conv = ConvBnRelu(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.up(x))


# ─────────────────────────────────────────────────────────────────────────────
# Transformer blocks
# ─────────────────────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    """Self-attention + FFN on flattened spatial tokens."""
    def __init__(self, dim, num_heads=8, dropout_p=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = nn.MultiheadAttention(dim, num_heads,
                                           dropout=dropout_p, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ff    = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(),
            nn.Dropout(dropout_p),
            nn.Linear(dim * 4, dim), nn.Dropout(dropout_p),
        )
        self.drop  = nn.Dropout(dropout_p)

    def forward(self, x):
        # x: [B, N, C]
        normed = self.norm1(x)
        a, _   = self.attn(normed, normed, normed)
        # FIX: clamp attention output to prevent fp16 overflow → NaN
        a = torch.nan_to_num(a, nan=0.0, posinf=1e4, neginf=-1e4)
        x = x + self.drop(a)
        ff_out = self.ff(self.norm2(x))
        ff_out = torch.nan_to_num(ff_out, nan=0.0, posinf=1e4, neginf=-1e4)
        x = x + ff_out
        return x


def spatial_to_tokens(x):
    """[B, C, D, H, W] → [B, D*H*W, C]"""
    B, C, D, H, W = x.shape
    return x.flatten(2).transpose(1, 2), (B, C, D, H, W)


def tokens_to_spatial(tokens, shape):
    """[B, D*H*W, C] → [B, C, D, H, W]"""
    B, C, D, H, W = shape
    return tokens.transpose(1, 2).view(B, C, D, H, W)


class IntraModalTransformer(nn.Module):
    """Within-modality global context: applied at the deepest encoder stage."""
    def __init__(self, dim, num_heads=8, depth=2, dropout_p=0.1):
        super().__init__()
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, num_heads, dropout_p) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        tokens, shape = spatial_to_tokens(x)
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)
        return tokens_to_spatial(tokens, shape)


class InterModalTransformer(nn.Module):
    """
    Cross-modality fusion at bottleneck.
    Tokens from missing modalities are zeroed before attention.

    FIXES:
      - n_avail clamped to >= 1 to prevent division by zero when all
        modalities happen to be masked (edge case in random_missing)
      - nan_to_num applied to fused output as final safety net
    """
    def __init__(self, dim, num_heads=8, num_layers=2, dropout_p=0.1):
        super().__init__()
        self.mod_embed = nn.Parameter(torch.randn(4, 1, dim) * 0.02)
        self.blocks    = nn.ModuleList([
            TransformerBlock(dim, num_heads, dropout_p) for _ in range(num_layers)
        ])
        self.norm     = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, feat_list, mask):
        """
        feat_list: list of 4 × [B, C, D, H, W]
        mask:      [B, 4]
        Returns:   [B, C, D, H, W] fused
        """
        B, C, D, H, W = feat_list[0].shape
        N = D * H * W

        token_list = []
        for m_idx, feat in enumerate(feat_list):
            tok = feat.flatten(2).transpose(1, 2)     # [B, N, C]
            tok = tok + self.mod_embed[m_idx]          # modality embedding
            m   = mask[:, m_idx].view(B, 1, 1)        # [B, 1, 1]
            tok = tok * m                              # zero missing modalities
            token_list.append(tok)

        all_tokens = torch.cat(token_list, dim=1)     # [B, 4N, C]

        for blk in self.blocks:
            all_tokens = blk(all_tokens)
        all_tokens = self.norm(all_tokens)
        all_tokens = self.out_proj(all_tokens)

        chunks  = all_tokens.split(N, dim=1)           # 4 × [B, N, C]
        # FIX: clamp to 1 so we never divide by zero
        n_avail = mask.sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
        fused   = torch.zeros_like(chunks[0])
        for m_idx, chunk in enumerate(chunks):
            fused = fused + chunk * mask[:, m_idx].view(B, 1, 1)
        fused = fused / n_avail                        # [B, N, C]

        # FIX: safety net — catch any residual NaN/Inf from fp16 attention
        fused = torch.nan_to_num(fused, nan=0.0, posinf=1e4, neginf=-1e4)

        return fused.transpose(1, 2).view(B, C, D, H, W)


# ─────────────────────────────────────────────────────────────────────────────
# Modality-Specific Encoder
# ─────────────────────────────────────────────────────────────────────────────

class ModalityEncoder(nn.Module):
    """
    Hybrid CNN + Transformer encoder for one modality.
    Stage 1: ResBlock  1  → ch    [96³]   → skip1
    Stage 2: Down + ResBlock ch  → ch*2  [48³]   → skip2
    Stage 3: Down + ResBlock ch*2→ ch*4  [24³]   → skip3
    Stage 4: Down + ResBlock ch*4→ ch*8  [12³]
             + IntraModal Transformer             → bottleneck
    """
    def __init__(self, base_ch=32, dropout_p=0.1, num_heads=4):
        super().__init__()
        ch = base_ch
        self.s1   = ResBlock(1,     ch,     dropout_p=dropout_p)
        self.d2   = DownBlock(ch,   ch*2,   dropout_p=dropout_p)
        self.s2   = ResBlock(ch*2,  ch*2,   dropout_p=dropout_p)
        self.d3   = DownBlock(ch*2, ch*4,   dropout_p=dropout_p)
        self.s3   = ResBlock(ch*4,  ch*4,   dropout_p=dropout_p)
        self.d4   = DownBlock(ch*4, ch*8,   dropout_p=dropout_p)
        self.s4   = ResBlock(ch*8,  ch*8,   dropout_p=dropout_p)
        self.trx  = IntraModalTransformer(ch*8, num_heads=num_heads,
                                          depth=2, dropout_p=dropout_p)

    def forward(self, x):
        """x: [B, 1, D, H, W]  →  ([skip1, skip2, skip3], bottleneck)"""
        s1 = self.s1(x)
        s2 = self.s2(self.d2(s1))
        s3 = self.s3(self.d3(s2))
        x4 = self.s4(self.d4(s3))
        bt = self.trx(x4)
        return [s1, s2, s3], bt


# ─────────────────────────────────────────────────────────────────────────────
# Decoder
# ─────────────────────────────────────────────────────────────────────────────

class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, dropout_p=0.1):
        super().__init__()
        self.up   = UpBlock(in_ch, out_ch)
        self.conv = ResBlock(out_ch + skip_ch, out_ch, dropout_p=dropout_p)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class AuxHead(nn.Module):
    """
    FIX: use explicit target_size (int tuple) instead of scale_factor.
    scale_factor on large volumes in fp16 can produce non-finite values.
    target_size is set at build time based on INPUT_SIZE from config.
    """
    def __init__(self, in_ch, num_classes=3, target_size=None):
        super().__init__()
        self.head        = nn.Conv3d(in_ch, num_classes, 1)
        self.target_size = target_size   # e.g. (96, 96, 96)

    def forward(self, x):
        if self.target_size is not None and x.shape[2:] != torch.Size(self.target_size):
            x = F.interpolate(x, size=self.target_size,
                              mode='trilinear', align_corners=False)
        return self.head(x)


# ─────────────────────────────────────────────────────────────────────────────
# Full mmFormer
# ─────────────────────────────────────────────────────────────────────────────

class mmFormer(nn.Module):
    """
    mmFormer: Multimodal Medical Transformer for Incomplete Multimodal
    Brain Tumor Segmentation (MICCAI 2022) + MC Dropout uncertainty.

    Call model(image, mask) during training.
    Call model.predict_with_uncertainty(image, mask) at inference.
    """

    def __init__(self, num_classes=3, base_ch=32, dropout_p=0.1,
                 num_heads=8, inter_modal_layers=2,
                 input_size=(96, 96, 96)):
        super().__init__()
        ch = base_ch
        self.input_size = input_size

        # Compute aux output sizes: 3 decoder levels
        # bottleneck is input/8, dec4=input/4, dec3=input/2, dec2=input
        D, H, W = input_size
        size_bt  = (D // 8,  H // 8,  W // 8)
        size_d4  = (D // 4,  H // 4,  W // 4)
        size_d3  = (D // 2,  H // 2,  W // 2)

        # 4 independent modality encoders
        self.encoders = nn.ModuleList([
            ModalityEncoder(base_ch=ch, dropout_p=dropout_p,
                            num_heads=max(1, num_heads // 2))
            for _ in range(4)
        ])
        # Cross-modality fusion at bottleneck
        self.inter = InterModalTransformer(
            dim=ch*8, num_heads=num_heads,
            num_layers=inter_modal_layers, dropout_p=dropout_p,
        )
        # Skip fusion: concat 4 encoder skips → fuse to single tensor
        self.fuse3 = nn.Sequential(nn.Conv3d(4*ch*4, ch*4, 1, bias=False),
                                   nn.BatchNorm3d(ch*4), nn.ReLU(inplace=True))
        self.fuse2 = nn.Sequential(nn.Conv3d(4*ch*2, ch*2, 1, bias=False),
                                   nn.BatchNorm3d(ch*2), nn.ReLU(inplace=True))
        self.fuse1 = nn.Sequential(nn.Conv3d(4*ch,   ch,   1, bias=False),
                                   nn.BatchNorm3d(ch),   nn.ReLU(inplace=True))
        # Decoder
        self.dec4 = DecoderBlock(ch*8, ch*4, ch*4, dropout_p)
        self.dec3 = DecoderBlock(ch*4, ch*2, ch*2, dropout_p)
        self.dec2 = DecoderBlock(ch*2, ch,   ch,   dropout_p)
        # Segmentation head
        self.seg_head = nn.Conv3d(ch, num_classes, 1)
        # FIX: AuxHead uses explicit target_size, not scale_factor
        self.aux4 = AuxHead(ch*8, num_classes, target_size=input_size)
        self.aux3 = AuxHead(ch*4, num_classes, target_size=input_size)
        self.aux2 = AuxHead(ch*2, num_classes, target_size=input_size)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, image, mask):
        """
        image: [B, 4, D, H, W]
        mask:  [B, 4]
        """
        all_skips, bottlenecks = [], []
        for m in range(4):
            skips, bt = self.encoders[m](image[:, m:m+1])
            all_skips.append(skips)
            bottlenecks.append(bt)

        # Fuse skips
        skip1 = self.fuse1(torch.cat([all_skips[m][0] for m in range(4)], 1))
        skip2 = self.fuse2(torch.cat([all_skips[m][1] for m in range(4)], 1))
        skip3 = self.fuse3(torch.cat([all_skips[m][2] for m in range(4)], 1))

        # Inter-modal transformer
        fused = self.inter(bottlenecks, mask)

        # Auxiliary heads (all upsampled to input_size inside AuxHead)
        aux4 = self.aux4(fused)

        # Decode
        d4   = self.dec4(fused, skip3)
        aux3 = self.aux3(d4)
        d3   = self.dec3(d4, skip2)
        aux2 = self.aux2(d3)
        d2   = self.dec2(d3, skip1)
        seg  = self.seg_head(d2)

        return seg, [aux4, aux3, aux2]

    def enable_mc_dropout(self):
        """Keep ALL dropout layers active at inference for MC sampling."""
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout3d)):
                m.train()

    @torch.no_grad()
    def predict_with_uncertainty(self, image, mask, n_passes=20):
        """
        Monte Carlo Dropout inference.
        Returns:
            mean_pred:   [B, 3, D, H, W]  — mean probability
            uncertainty: [B, 3, D, H, W]  — variance (epistemic uncertainty)
            entropy:     [B, 3, D, H, W]  — predictive entropy
        """
        self.eval()
        self.enable_mc_dropout()
        preds = []
        for _ in range(n_passes):
            seg, _ = self.forward(image, mask)
            preds.append(torch.sigmoid(seg))
        preds       = torch.stack(preds, 0)      # [T, B, 3, D, H, W]
        mean_pred   = preds.mean(0)
        uncertainty = preds.var(0)
        p           = mean_pred.clamp(1e-6, 1 - 1e-6)
        entropy     = -(p * p.log() + (1-p) * (1-p).log())
        return mean_pred, uncertainty, entropy
