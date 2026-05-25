import torch.nn as nn
import torch.nn.functional as F

class EncResBlock(nn.Module):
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

class Encoder(nn.Module):
    def __init__(self, in_ch=1, base_ch=32, time_dim=128):
        super().__init__()
        self.down1 = EncResBlock(in_ch, base_ch, time_dim)
        self.pool1 = nn.Conv2d(base_ch, base_ch, 3, stride=2, padding=1)
        
        self.down2 = EncResBlock(base_ch, base_ch*2, time_dim)
        self.pool2 = nn.Conv2d(base_ch*2, base_ch*2, 3, stride=2, padding=1)
        
        self.down3 = EncResBlock(base_ch*2, base_ch*4, time_dim)
        self.pool3 = nn.Conv2d(base_ch*4, base_ch*4, 3, stride=2, padding=1)

    def forward(self, x, t):
        x1 = self.down1(x, t)
        p1 = self.pool1(x1)
        
        x2 = self.down2(p1, t)
        p2 = self.pool2(x2)
        
        x3 = self.down3(p2, t)
        p3 = self.pool3(x3)
        return x1, x2, x3, p3
