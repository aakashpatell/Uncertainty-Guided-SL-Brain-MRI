# import torch
# import numpy as np
# import time
# import nibabel as nib
# from tqdm import tqdm

# from models.m2dn import M2DN
# from diffusion.scheduler import DiffusionScheduler
# from diffusion.reverse_process import reverse_diffusion
# from datasets.monai_dataset import BraTSSliceDataset


# device = "cuda" if torch.cuda.is_available() else "cpu"

# print("Starting 3D inference...", flush=True)

# # -------------------------
# # Load model
# # -------------------------
# model = M2DN().to(device)
# checkpoint = torch.load("./checkpoints/last.pth", map_location=device)
# model.load_state_dict(checkpoint["model_state"])
# model.eval()

# scheduler = DiffusionScheduler(device=device)

# print("Model loaded", flush=True)

# # -------------------------
# # Load dataset
# # -------------------------
# dataset = BraTSSliceDataset("/DATA/storage/Group_16/dataset")

# #  IMPORTANT:
# # You need slices belonging to SAME volume
# # Adjust this range depending on your dataset indexing

# start_idx = 0
# num_slices = 80   # BraTS uses ~80 central slices

# print(f"Processing slices {start_idx} → {start_idx + num_slices}", flush=True)

# # -------------------------
# # Mask (same as before)
# # -------------------------
# mask = torch.tensor([[0, 1, 0, 1]], device=device).float()

# print("Mask:", mask.tolist(), flush=True)

# # -------------------------
# # Storage for output volume
# # -------------------------
# output_volume = []

# start_time = time.time()

# # -------------------------
# # Slice-by-slice inference
# # -------------------------
# for i in tqdm(range(start_idx, start_idx + num_slices), desc="Volume Inference"):

#     x = dataset[i]                    # [4,H,W]
#     x = x.unsqueeze(0).to(device)    # [1,4,H,W]

#     # Apply mask (remove missing modalities)
#     mask_exp = mask[:, :, None, None]
#     x_input = x * (1 - mask_exp)

#     # Run reverse diffusion
#     output = reverse_diffusion(model, x_input, mask, scheduler, device)

#     # Move to CPU
#     output = output.detach().cpu().squeeze(0).numpy()  # [4,H,W]

#     # Clamp for stability
#     output = np.clip(output, 0, 1)

#     output_volume.append(output)

# # -------------------------
# # Stack into 3D
# # -------------------------
# # shape: [D, 4, H, W] → [4, D, H, W]
# output_volume = np.stack(output_volume, axis=0)
# output_volume = np.transpose(output_volume, (1, 0, 2, 3))

# print("Volume shape:", output_volume.shape, flush=True)

# # -------------------------
# # Save as NIfTI (3D)
# # -------------------------
# save_path = f"output_volume_{int(time.time())}.nii.gz"

# affine = np.eye(4)
# nib.save(nib.Nifti1Image(output_volume, affine), save_path)

# print(f"Saved 3D volume: {save_path}", flush=True)

# # -------------------------
# # Optional: Save middle slice preview
# # -------------------------
# mid = num_slices // 2

# import matplotlib.pyplot as plt

# titles = ["T1", "T2", "FLAIR", "T1CE"]

# fig, axes = plt.subplots(1, 4, figsize=(12, 4))

# for i in range(4):
#     axes[i].imshow(output_volume[i, mid], cmap="gray")
#     axes[i].set_title(titles[i])
#     axes[i].axis("off")

# plt.tight_layout()
# preview_path = f"volume_preview_{int(time.time())}.png"
# plt.savefig(preview_path, dpi=150)
# plt.close()

# print(f"Saved preview: {preview_path}", flush=True)



# end_time = time.time()
# print(f"Total time: {end_time - start_time:.2f} sec", flush=True)

# print("3D RECONSTRUCTION COMPLETE ", flush=True)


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

print("Starting 3D inference...", flush=True)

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

# ⚠️ IMPORTANT:
# Make sure these slices belong to SAME volume
start_idx = 0
num_slices = 80

print(f"Processing slices {start_idx} → {start_idx + num_slices}", flush=True)

# -------------------------
# Mask (1 = missing)
# -------------------------
mask = torch.tensor([[0, 1, 0, 1]], device=device).float()
mask_exp = mask[:, :, None, None]

print("Mask:", mask.tolist(), flush=True)

# -------------------------
# Storage
# -------------------------
output_volume = []

start_time = time.time()

# -------------------------
# Slice-by-slice inference
# -------------------------
for i in tqdm(range(start_idx, start_idx + num_slices), desc="Volume Inference"):

    x = dataset[i]                    # [4,H,W]
    x = x.unsqueeze(0).to(device)    # [1,4,H,W]

    # Remove missing modalities
    x_input = x * (1 - mask_exp)

    # Reverse diffusion
    output = reverse_diffusion(model, x_input, mask, scheduler, device)

    # Move to CPU
    output = output.detach().cpu().squeeze(0).numpy()  # [4,H,W]

    # Clamp for stability
    output = np.clip(output, 0, 1)

    output_volume.append(output)

# -------------------------
# Stack into 3D
# -------------------------
# [D,4,H,W] → [4,D,H,W]
output_volume = np.stack(output_volume, axis=0)
output_volume = np.transpose(output_volume, (1, 0, 2, 3))

print("Volume shape:", output_volume.shape, flush=True)
print("Global min/max:", output_volume.min(), output_volume.max(), flush=True)

# -------------------------
# ✅ SAVE CORRECTLY (FIXED)
# -------------------------
modalities = ["t1", "t2", "flair", "t1ce"]
affine = np.eye(4)

for i, name in enumerate(modalities):

    vol = output_volume[i]   # (D,H,W)

    # 🔥 Convert to (H,W,D)
    vol = np.transpose(vol, (1, 2, 0))

    # 🔥 Normalize for visibility (only foreground)
    fg_mask = vol != 0
    if fg_mask.sum() > 0:
        v_min = np.percentile(vol[fg_mask], 1)
        v_max = np.percentile(vol[fg_mask], 99)
        vol_norm = np.zeros_like(vol)
        vol_norm[fg_mask] = np.clip((vol[fg_mask] - v_min) / (v_max - v_min + 1e-8), 0, 1)
        vol = vol_norm

    print(f"{name} → shape: {vol.shape}, min: {vol.min():.4f}, max: {vol.max():.4f}")

    save_path = f"output_{name}_{int(time.time())}.nii.gz"

    nib.save(nib.Nifti1Image(vol, affine), save_path)

    print(f"[✓] Saved: {save_path}", flush=True)

# -------------------------
# Preview (middle slice)
# -------------------------
mid = num_slices // 2

fig, axes = plt.subplots(1, 4, figsize=(12, 4))
titles = ["T1", "T2", "FLAIR", "T1CE"]

for i in range(4):
    axes[i].imshow(output_volume[i, mid], cmap="gray")
    axes[i].set_title(titles[i])
    axes[i].axis("off")

plt.tight_layout()

preview_path = f"volume_preview_{int(time.time())}.png"
plt.savefig(preview_path, dpi=150)
plt.close()

print(f"Saved preview: {preview_path}", flush=True)

# -------------------------
# Done
# -------------------------
end_time = time.time()
print(f"Total time: {end_time - start_time:.2f} sec", flush=True)

print("3D RECONSTRUCTION COMPLETE ✅", flush=True)