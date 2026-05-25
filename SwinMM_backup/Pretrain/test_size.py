import torch
from models.ssl_head import SSLHead
class DummyArgs:
    def __init__(self):
        self.in_channels = 4
        self.spatial_dims = 3
        self.feature_size = 48
        self.dropout_path_rate = 0.0
        self.use_checkpoint = False
        self.roi_x = 96
        self.roi_y = 96
        self.roi_z = 96
        self.window_size = 16
        self.mask_ratio = 0.5
args = DummyArgs()
model = SSLHead(args)
x = torch.randn(1, 4, 96, 96, 96)
feat = model.swinViT(x.contiguous())
print("Output feature shapes from SwinViT:")
for i, f in enumerate(feat):
    print(f"Layer {i}: {f.shape}")
