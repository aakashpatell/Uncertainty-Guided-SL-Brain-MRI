
import matplotlib
matplotlib.use("Agg")   # 🔥 MUST for nohup (no GUI)

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import time
import sys

from models.m2dn import M2DN
from diffusion.scheduler import DiffusionScheduler
from diffusion.reverse_process import reverse_diffusion
from datasets.monai_dataset import BraTSSliceDataset


device = "cuda" if torch.cuda.is_available() else "cpu"

print("Starting script...", flush=True)

# -------------------------
# Load model
# -------------------------
model = M2DN().to(device)
checkpoint = torch.load("./checkpoints/last.pth", map_location=device)
model.load_state_dict(checkpoint["model_state"])
model.eval()

scheduler = DiffusionScheduler(device=device)

print("Model loaded", flush=True)

# -------------------------
# Load dataset
# -------------------------
dataset = BraTSSliceDataset("/DATA/storage/Group_16/dataset")

idx = 100
x = dataset[idx]                     # [4,H,W]
x = x.unsqueeze(0).to(device)        # [1,4,H,W]

print(f"Loaded sample {idx}", flush=True)

# -------------------------
# Define mask (1 = missing)
# -------------------------
mask = torch.tensor([[0, 1, 0, 1]], device=device).float()

print("Mask:", mask.tolist(), flush=True)
print("0 = Known | 1 = Reconstructed", flush=True)

# -------------------------
# Prepare input
# -------------------------
x_input = x.clone()
x_input[:, 1] = 0   # remove T2
x_input[:, 3] = 0   # remove T1CE

print("Prepared masked input", flush=True)

# -------------------------
# Run inference
# -------------------------
start_time = time.time()

output = reverse_diffusion(model, x_input, mask, scheduler, device)

end_time = time.time()
print(f"Inference done in {end_time - start_time:.2f} sec", flush=True)

# -------------------------
# SAFE CPU TRANSFER
# -------------------------
print("Moving tensors to CPU...", flush=True)

output = output.detach().cpu().squeeze(0)
gt = x.detach().cpu().squeeze(0)

print("CPU transfer done", flush=True)

# -------------------------
# LOSS (only missing)
# -------------------------
print("Computing loss...", flush=True)

mask_exp = mask[:, :, None, None].cpu()

pred_full = output.unsqueeze(0)
gt_full = gt.unsqueeze(0)

loss = ((pred_full - gt_full) ** 2 * mask_exp).mean()

print(f"Total MSE (missing only): {loss.item():.6f}", flush=True)

# Per-modality loss
titles = ["T1", "T2", "FLAIR", "T1CE"]

for i, name in enumerate(titles):
    if mask[0, i] == 1:
        l = F.mse_loss(output[i], gt[i])
        print(f"{name} loss: {l.item():.6f}", flush=True)

# -------------------------
# PLOTTING
# -------------------------
print("Starting plotting...", flush=True)

fig, axes = plt.subplots(2, 4, figsize=(14, 6))

for i in range(4):
    status = "Known" if mask[0, i] == 0 else "Reconstructed"

    # GT
    axes[0, i].imshow(gt[i], cmap="gray")
    axes[0, i].set_title(f"GT {titles[i]}\n({status})")
    axes[0, i].axis("off")

    # Prediction
    axes[1, i].imshow(output[i], cmap="gray")
    axes[1, i].set_title(f"Pred {titles[i]}\n({status})")
    axes[1, i].axis("off")

plt.tight_layout()

# -------------------------
# SAVE IMAGE
# -------------------------
filename = f"output_slice_{idx}_{int(time.time())}.png"

plt.savefig(filename, bbox_inches="tight", dpi=150)
plt.close("all")

print(f"Saved image: {filename}", flush=True)

print("SCRIPT FINISHED SUCCESSFULLY", flush=True)