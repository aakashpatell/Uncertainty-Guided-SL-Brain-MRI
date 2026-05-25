import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import ChannelAttention

class FusionBlock(nn.Module):
    def __init__(self, channels_per_modality, num_modalities, time_dim=128):
        super().__init__()
        in_ch = channels_per_modality * num_modalities + num_modalities
        
        self.attn = ChannelAttention(in_ch)
        
        self.conv1 = nn.Conv2d(in_ch, in_ch, 3, padding=1)
        self.gn1 = nn.GroupNorm(4, in_ch)
        self.time_mlp = nn.Linear(time_dim, in_ch) if time_dim > 0 else None
        
        self.conv2 = nn.Conv2d(in_ch, channels_per_modality * num_modalities, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, channels_per_modality * num_modalities)

    def forward(self, x, t, mask):
        # x: [B, C*M, H, W], mask: [B, M]
        mask_exp = mask[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        
        h = torch.cat([x, mask_exp], dim=1)
        h = self.attn(h)
        
        h = F.relu(self.gn1(self.conv1(h)))
        
        if self.time_mlp is not None and t is not None:
            t_emb = self.time_mlp(t).view(-1, h.shape[1], 1, 1)
            h = h + t_emb
            
        h = F.relu(self.gn2(self.conv2(h)))
        
        # residual skip over fusion
        return h + x

