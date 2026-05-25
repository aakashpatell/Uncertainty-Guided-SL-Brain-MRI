import torch
import numpy as np
import time
import nibabel as nib
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")  # for server
import matplotlib.pyplot as plt

from models.m2dn import M2DN
from diffusion.scheduler import DiffusionScheduler
from diffusion.reverse_process import reverse_diffusion
from datasets.monai_dataset import BraTSSliceDataset

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Starting 3D Inference with Generative Monte Carlo Uncertainty...", flush=True)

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

start_idx = 0
num_slices = 80
N_MC_SAMPLES = 10  # Number of Monte Carlo samples per missing slice

print(f"Processing slices {start_idx} → {start_idx + num_slices}", flush=True)
print(f"Using {N_MC_SAMPLES} Monte Carlo samples per inference step for Uncertainty.", flush=True)

# -------------------------
# Mask (1 = missing)
# -------------------------
mask = torch.tensor([[0, 1, 0, 1]], device=device).float()
mask_exp = mask[:, :, None, None]
print("Mask:", mask.tolist(), flush=True)

# -------------------------
# Storage
# -------------------------
output_volume_mean = []
output_volume_std = []

start_time = time.time()

# -------------------------
# Slice-by-slice MC inference
# -------------------------
for i in tqdm(range(start_idx, start_idx + num_slices), desc="Volume Inference"):
    x = dataset[i]
    x = x.unsqueeze(0).to(device)
    x_input = x * (1 - mask_exp)
    
    mc_slice_samples = []
    
    # Run generative MC sampling
    for n in range(N_MC_SAMPLES):
        sample = reverse_diffusion(model, x_input, mask, scheduler, device)
        mc_slice_samples.append(sample.detach().cpu().squeeze(0).numpy())
        
    # Combine MC samples
    mc_slice_samples = np.stack(mc_slice_samples, axis=0)  # Shape: [N, 4, H, W]
    
    slice_mean = np.mean(mc_slice_samples, axis=0)         # Shape: [4, H, W]
    slice_std = np.std(mc_slice_samples, axis=0)           # Shape: [4, H, W]
    
    slice_mean = np.clip(slice_mean, 0, 1)
    
    output_volume_mean.append(slice_mean)
    output_volume_std.append(slice_std)

# -------------------------
# Stack into 3D
# -------------------------
output_volume_mean = np.stack(output_volume_mean, axis=0)
output_volume_mean = np.transpose(output_volume_mean, (1, 0, 2, 3)) # [4, D, H, W]

output_volume_std = np.stack(output_volume_std, axis=0)
output_volume_std = np.transpose(output_volume_std, (1, 0, 2, 3))   # [4, D, H, W]

print("Mean Volume shape:", output_volume_mean.shape, flush=True)
print("Uncertainty Volume shape:", output_volume_std.shape, flush=True)

# -------------------------
# SAVE VOLUMES
# -------------------------
modalities = ["t1", "t2", "flair", "t1ce"]
affine = np.eye(4)
timestamp = int(time.time())

for i, name in enumerate(modalities):
    # Save the mean reconstruction
    mean_vol = output_volume_mean[i]
    mean_path = f"mean_{name}_output_{timestamp}.nii.gz"
    nib.save(nib.Nifti1Image(mean_vol, affine), mean_path)
    
    # Save the uncertainty (variance/std) projection
    std_vol = output_volume_std[i]
    std_path = f"uncert_{name}_output_{timestamp}.nii.gz"
    nib.save(nib.Nifti1Image(std_vol, affine), std_path)

print(f"Saved Reconstructions and Uncertainty Maps ✅", flush=True)

# -------------------------
# Save Middle Slice Preview
# -------------------------
mid = num_slices // 2
fig, axes = plt.subplots(2, 4, figsize=(12, 6))

for i in range(4):
    axes[0, i].imshow(output_volume_mean[i, mid], cmap="gray")
    axes[0, i].set_title(f"Mean {modalities[i].upper()}")
    axes[0, i].axis("off")
    
    # Plot uncertainty map via hot colormap (brighter = more uncertain)
    axes[1, i].imshow(output_volume_std[i, mid], cmap="hot")
    axes[1, i].set_title(f"Uncertainty {modalities[i].upper()}")
    axes[1, i].axis("off")

plt.tight_layout()
preview_path = f"mc_preview_{timestamp}.png"
plt.savefig(preview_path, dpi=150)
plt.close()

print(f"Saved comprehensive MC preview: {preview_path}", flush=True)

end_time = time.time()
print(f"Total time: {end_time - start_time:.2f} sec", flush=True)
print("MC RECONSTRUCTION & UNCERTAINTY ESTIMATION COMPLETE ✅", flush=True)
