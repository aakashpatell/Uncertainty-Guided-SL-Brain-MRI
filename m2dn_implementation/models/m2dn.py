import torch
import torch.nn as nn

from .encoders import Encoder
from .decoders import Decoder
from .attention import ChannelAttention
from .fusion_unet import FusionBlock

class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.embed = nn.Embedding(1000, dim)

    def forward(self, t):
        return self.embed(t)

class M2DN(nn.Module):
    def __init__(self, num_modalities=4, base_ch=32):
        super().__init__()

        self.num_modalities = num_modalities

        # Time embedding
        self.time_embed = nn.Embedding(1000, 128)

        # Encoders
        self.encoders = nn.ModuleList([
            Encoder(1, base_ch) for _ in range(num_modalities)
        ])

        # Fusions at each level
        self.fusion1 = FusionBlock(base_ch, num_modalities, 128)
        self.fusion2 = FusionBlock(base_ch*2, num_modalities, 128)
        self.fusion3 = FusionBlock(base_ch*4, num_modalities, 128)
        self.fusion_b = FusionBlock(base_ch*4, num_modalities, 128)

        # Decoders
        self.decoders = nn.ModuleList([
            Decoder(base_ch, 1, 128) for _ in range(num_modalities)
        ])

    def forward(self, x, t, mask):
        B = x.shape[0]

        # ---- Time embedding ----
        t_emb = self.time_embed(t)

        # ---- Encode ----
        all_x1, all_x2, all_x3, all_p3 = [], [], [], []
        for i in range(self.num_modalities):
            x1, x2, x3, p3 = self.encoders[i](x[:, i:i+1], t_emb)
            all_x1.append(x1)
            all_x2.append(x2)
            all_x3.append(x3)
            all_p3.append(p3)

        # ---- Fuse at Skips and Bottleneck ----
        fuse1 = self.fusion1(torch.cat(all_x1, dim=1), t_emb, mask)
        fuse2 = self.fusion2(torch.cat(all_x2, dim=1), t_emb, mask)
        fuse3 = self.fusion3(torch.cat(all_x3, dim=1), t_emb, mask)
        fuse_b = self.fusion_b(torch.cat(all_p3, dim=1), t_emb, mask)

        # ---- Split fused features ----
        split1 = torch.chunk(fuse1, self.num_modalities, dim=1)
        split2 = torch.chunk(fuse2, self.num_modalities, dim=1)
        split3 = torch.chunk(fuse3, self.num_modalities, dim=1)
        split_b = torch.chunk(fuse_b, self.num_modalities, dim=1)

        # ---- Decode ----
        outputs = []
        for i in range(self.num_modalities):
            out = self.decoders[i](
                split_b[i], 
                skip1=split1[i], 
                skip2=split2[i], 
                skip3=split3[i], 
                t=t_emb
            )
            outputs.append(out)

        return torch.cat(outputs, dim=1)
