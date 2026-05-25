import torch
from utils.mask_utils import generate_random_mask, apply_mask_and_noise

# Fake input
x = torch.randn(2, 4, 128, 128)

mask = generate_random_mask(2)
x_noisy = apply_mask_and_noise(x, mask)

print("Input shape:", x.shape)
print("Mask:\n", mask)
print("Output shape:", x_noisy.shape)

# Check difference
print("Difference:", (x - x_noisy).abs().mean())