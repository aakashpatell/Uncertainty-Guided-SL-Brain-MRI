

# import os
# import torch
# import numpy as np
# import nibabel as nib
# from tqdm import tqdm
# import time
# import torch.nn.functional as F
# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt

# from models.m2dn import M2DN
# from diffusion.scheduler import DiffusionScheduler
# from diffusion.reverse_process import reverse_diffusion


# device = "cuda" if torch.cuda.is_available() else "cpu"

# DATA_ROOT = "../dataset/validation_data"

# print("Starting FULL volume inference...", flush=True)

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
# # Select case
# # -------------------------
# cases = sorted(os.listdir(DATA_ROOT))
# case = cases[0]

# case_path = os.path.join(DATA_ROOT, case)

# print(f"Processing case: {case}", flush=True)

# # -------------------------
# # Load volume
# # -------------------------
# def load_mod(case_path, case_name, suffix):
#     path = os.path.join(case_path, f"{case_name}-{suffix}.nii.gz")
#     return nib.load(path).get_fdata()


# t1 = load_mod(case_path, case, "t1n")
# t2 = load_mod(case_path, case, "t2w")
# flair = load_mod(case_path, case, "t2f")
# t1ce = load_mod(case_path, case, "t1c")

# # stack → [4, H, W, D]
# volume = np.stack([t1, t2, flair, t1ce], axis=0)

# M, H, W, D = volume.shape   # 🔥 FIXED
# print("Correct shape:", volume.shape)

# # -------------------------
# # Mask
# # -------------------------
# mask = torch.tensor([[0, 1, 0, 1]], device=device).float()
# mask_exp = mask[:, :, None, None]

# # -------------------------
# # Inference
# # -------------------------
# output_slices = []

# start_time = time.time()

# for d in tqdm(range(D), desc="Axial Inference"):

#     # 🔥 FIXED AXIS (critical)
#     slice_gt = volume[:, :, :, d]   # [4, H, W]

#     # 🔥 MATCH TRAINING NORMALIZATION
#     for m in range(4):
#         s = slice_gt[m]
#         slice_gt[m] = (s - s.mean()) / (s.std() + 1e-8)

#     x = torch.from_numpy(slice_gt).float().to(device).unsqueeze(0)

#     orig_H, orig_W = x.shape[-2:]

#     # resize
#     x = F.interpolate(x, size=(192, 192), mode='bilinear', align_corners=False)

#     x_input = x * (1 - mask_exp)

#     out = reverse_diffusion(model, x_input, mask, scheduler, device)

#     # resize back
#     out = F.interpolate(out, size=(orig_H, orig_W), mode='bilinear', align_corners=False)

#     out = out.squeeze(0).cpu().numpy()

#     output_slices.append(out)

# # -------------------------
# # Stack correctly
# # -------------------------
# output_volume = np.stack(output_slices, axis=0)  # [D, 4, H, W]

# # 🔥 FIXED transpose → [4, H, W, D]
# output_volume = np.transpose(output_volume, (1, 2, 3, 0))

# print("Output shape:", output_volume.shape)

# # -------------------------
# # Save
# # -------------------------
# OUTPUT_DIR = "./validation_infer"
# os.makedirs(OUTPUT_DIR, exist_ok=True)

# modalities = ["t1", "t2", "flair", "t1ce"]

# for i, name in enumerate(modalities):

#     vol = output_volume[i]  # [H, W, D]

#     # normalize for visualization only
#     vol = (vol - vol.min()) / (vol.max() - vol.min() + 1e-8)

#     save_path = os.path.join(OUTPUT_DIR, f"{case}_{name}.nii.gz")

#     nib.save(nib.Nifti1Image(vol, np.eye(4)), save_path)

#     print(f"[✓] Saved: {save_path}")

# # -------------------------
# # Preview
# # -------------------------
# mid = D // 2

# fig, axes = plt.subplots(1, 4, figsize=(12, 4))
# titles = ["T1", "T2", "FLAIR", "T1CE"]

# for i in range(4):
#     axes[i].imshow(output_volume[i, :, :, mid], cmap="gray")
#     axes[i].set_title(titles[i])
#     axes[i].axis("off")

# plt.tight_layout()
# plt.savefig(os.path.join(OUTPUT_DIR, f"{case}_preview.png"))
# plt.close()

# print("Done. Total time:", time.time() - start_time)



import os
import torch
import numpy as np
import nibabel as nib
from tqdm import tqdm
import time
import torch.nn.functional as F
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.m2dn import M2DN
from diffusion.scheduler import DiffusionScheduler
from diffusion.reverse_process import reverse_diffusion


device = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = "../dataset/validation_data"

print("Starting FULL volume inference...", flush=True)

# -------------------------
# Load model
# -------------------------
model = M2DN().to(device)
checkpoint = torch.load("./checkpoints/last.pth", map_location=device)
model.load_state_dict(checkpoint["model_state"])
model.eval()

scheduler = DiffusionScheduler(device=device)
scheduler.timesteps = 50  # faster + stable

print("Model loaded", flush=True)

# -------------------------
# Select case
# -------------------------
cases = sorted(os.listdir(DATA_ROOT))
case = cases[0]

case_path = os.path.join(DATA_ROOT, case)
print(f"Processing case: {case}", flush=True)

# -------------------------
# Load volume
# -------------------------
def load_mod(case_path, case_name, suffix):
    path = os.path.join(case_path, f"{case_name}-{suffix}.nii.gz")
    return nib.load(path).get_fdata()

t1 = load_mod(case_path, case, "t1n")
t2 = load_mod(case_path, case, "t2w")
flair = load_mod(case_path, case, "t2f")
t1ce = load_mod(case_path, case, "t1c")

# shape: [4, H, W, D]
volume = np.stack([t1, t2, flair, t1ce], axis=0)
M, H, W, D = volume.shape

print("Volume shape:", volume.shape)

# -------------------------
# Random mask (optional)
# -------------------------
mask_list = [0, 0, 0, 0]
num_missing = random.choice([1, 2])
missing_idx = random.sample(range(4), num_missing)

for idx in missing_idx:
    mask_list[idx] = 1

mask = torch.tensor([mask_list], device=device).float()
mask_exp = mask[:, :, None, None]

print("Mask used:", mask_list)

# -------------------------
# Inference
# -------------------------
output_slices = []

start_time = time.time()

for d in tqdm(range(D), desc="Axial Inference"):

    # correct axial slice
    slice_gt = volume[:, :, :, d]  # [4,H,W]

    # -------------------------
    # Robust background mask (FIXED)
    # -------------------------
    orig_slice = slice_gt.copy()
    bg_mask = np.sum(orig_slice, axis=0) < 1e-6   # [H,W]

    # -------------------------
    # RESTORE TRAINING NORMALIZATION
    # -------------------------
    means = []
    stds = []
    for m in range(4):
        s = slice_gt[m]
        mean_val = s.mean()
        std_val = s.std() + 1e-8
        means.append(mean_val)
        stds.append(std_val)
        
        slice_gt[m] = (s - mean_val) / std_val

    x = torch.from_numpy(slice_gt).float().to(device).unsqueeze(0)

    orig_H, orig_W = x.shape[-2:]

    # resize to model input
    x = F.interpolate(x, size=(192, 192), mode='bilinear', align_corners=False)

    x_input = x * (1 - mask_exp)

    out = reverse_diffusion(model, x_input, mask, scheduler, device)

    # resize back
    out = F.interpolate(out, size=(orig_H, orig_W), mode='bilinear', align_corners=False)

    out = out.squeeze(0).cpu().numpy()

    # -------------------------
    # UN-NORMALIZE
    # -------------------------
    for m in range(4):
        out[m] = out[m] * stds[m] + means[m]

    # -------------------------
    # Apply background mask correctly (FIXED)
    # -------------------------
    for m in range(4):
        out[m][bg_mask] = 0

    output_slices.append(out)

# -------------------------
# Stack
# -------------------------
output_volume = np.stack(output_slices, axis=0)  # [D,4,H,W]
output_volume = np.transpose(output_volume, (1, 2, 3, 0))  # [4,H,W,D]

print("Output shape:", output_volume.shape)

# -------------------------
# Save
# -------------------------
OUTPUT_DIR = "./validation_infer"
os.makedirs(OUTPUT_DIR, exist_ok=True)

modalities = ["t1", "t2", "flair", "t1ce"]

for i, name in enumerate(modalities):

    vol = output_volume[i]

    # normalize only foreground for visualization
    fg_mask = vol != 0
    if fg_mask.sum() > 0:
        v_min = np.percentile(vol[fg_mask], 1)
        v_max = np.percentile(vol[fg_mask], 99)
        vol_norm = np.zeros_like(vol)
        vol_norm[fg_mask] = np.clip((vol[fg_mask] - v_min) / (v_max - v_min + 1e-8), 0, 1)
        vol = vol_norm

    save_path = os.path.join(OUTPUT_DIR, f"{case}_{name}.nii.gz")

    nib.save(nib.Nifti1Image(vol, np.eye(4)), save_path)

    print(f"[✓] Saved: {save_path}")

# -------------------------
# Preview
# -------------------------
mid = D // 2

fig, axes = plt.subplots(1, 4, figsize=(12, 4))
titles = ["T1", "T2", "FLAIR", "T1CE"]

for i in range(4):
    axes[i].imshow(output_volume[i, :, :, mid], cmap="gray")
    axes[i].set_title(titles[i])
    axes[i].axis("off")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, f"{case}_preview.png"))
plt.close()

print("Done. Total time:", time.time() - start_time)