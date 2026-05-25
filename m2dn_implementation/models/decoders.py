import torch
import torch.nn as nn
import torch.nn.functional as F

class DecResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim=128):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.gn1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.time_mlp = nn.Linear(time_dim, out_ch) if time_dim > 0 else None
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t=None):
        h = F.relu(self.gn1(self.conv1(x)))
        if self.time_mlp is not None and t is not None:
            h = h + self.time_mlp(t).view(-1, h.shape[1], 1, 1)
        h = self.gn2(self.conv2(h))
        return F.relu(h + self.skip(x))

class Decoder(nn.Module):
    def __init__(self, base_ch=32, out_ch=1, time_dim=128):
        super().__init__()
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        # receives skip3 which has base_ch*4
        self.dec3 = DecResBlock(base_ch*4 + base_ch*4, base_ch*2, time_dim)
        
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec2 = DecResBlock(base_ch*2 + base_ch*2, base_ch, time_dim)
        
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec1 = DecResBlock(base_ch + base_ch, base_ch, time_dim)
        
        self.final = nn.Conv2d(base_ch, out_ch, 3, padding=1)

    def forward(self, x, skip1, skip2, skip3, t):
        h = self.up3(x)
        h = torch.cat([h, skip3], dim=1)
        h = self.dec3(h, t)
        
        h = self.up2(h)
        h = torch.cat([h, skip2], dim=1)
        h = self.dec2(h, t)
        
        h = self.up1(h)
        h = torch.cat([h, skip1], dim=1)
        h = self.dec1(h, t)
        
        return self.final(h)
