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
from metrics.metrics import compute_psnr_ssim, average_results, save_csv, print_table, plot_metrics

device = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = "../dataset/validation_data"
OUTPUT_DIR = "./validation_infer_multi_mc"
N_MC_SAMPLES = 5 # Set Monte Carlo samples to 5 per slice
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Starting FULL volume inference with Monte Carlo Uncertainty for multiple cases...", flush=True)

model = M2DN().to(device)
checkpoint = torch.load("./checkpoints/last.pth", map_location=device)
model.load_state_dict(checkpoint["model_state"])
model.eval()

scheduler = DiffusionScheduler(device=device)
scheduler.timesteps = 50

print("Model loaded", flush=True)

cases = sorted(os.listdir(DATA_ROOT))[:2] # Running on 2 cases for testing
print("Selected cases:", cases)

all_results = []

for case in cases:
    print(f"\nProcessing case: {case}", flush=True)
    case_path = os.path.join(DATA_ROOT, case)

    def load_mod(case_path, case_name, suffix):
        path = os.path.join(case_path, f"{case_name}-{suffix}.nii.gz")
        return nib.load(path).get_fdata()

    t1 = load_mod(case_path, case, "t1n")
    t2 = load_mod(case_path, case, "t2w")
    flair = load_mod(case_path, case, "t2f")
    t1ce = load_mod(case_path, case, "t1c")

    volume = np.stack([t1, t2, flair, t1ce], axis=0) # [4, H, W, D]
    M, H, W, D = volume.shape

    gt_volume_for_metrics = volume.copy()
    print("Volume shape:", volume.shape)

    mask_list = [0, 0, 0, 0]
    num_missing = random.choice([1, 2])
    missing_idx = random.sample(range(4), num_missing)
    for idx in missing_idx:
        mask_list[idx] = 1

    mask = torch.tensor([mask_list], device=device).float()
    mask_exp = mask[:, :, None, None]

    print("Mask used:", mask_list)

    output_slices_mean = []
    output_slices_std = []
    start_time = time.time()

    for d in tqdm(range(D), desc=f"{case} Inference"):
        slice_gt = volume[:, :, :, d]

        orig_slice = slice_gt.copy()
        bg_mask = np.sum(orig_slice, axis=0) < 1e-6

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
        x = F.interpolate(x, size=(192, 192), mode='bilinear', align_corners=False)
        x_input = x * (1 - mask_exp)

        # MC Sampling
        mc_samples = []
        for _ in range(N_MC_SAMPLES):
            out = reverse_diffusion(model, x_input, mask, scheduler, device)
            out = F.interpolate(out, size=(orig_H, orig_W), mode='bilinear', align_corners=False)
            out = out.squeeze(0).cpu().numpy()
            mc_samples.append(out)

        mc_samples = np.stack(mc_samples, axis=0) # [N_MC, 4, H, W]
        out_mean = np.mean(mc_samples, axis=0)
        out_std = np.std(mc_samples, axis=0)

        for m in range(4):
            out_mean[m] = out_mean[m] * stds[m] + means[m]
            out_mean[m][bg_mask] = 0
            
            out_std[m] = out_std[m] * stds[m]
            out_std[m][bg_mask] = 0

        output_slices_mean.append(out_mean)
        output_slices_std.append(out_std)

    output_volume_mean = np.stack(output_slices_mean, axis=0)
    output_volume_mean = np.transpose(output_volume_mean, (1, 2, 3, 0)) # [4, H, W, D]
    
    output_volume_std = np.stack(output_slices_std, axis=0)
    output_volume_std = np.transpose(output_volume_std, (1, 2, 3, 0)) # [4, H, W, D]

    # Metrics on Mean Volume
    gt_vol_metric = np.transpose(gt_volume_for_metrics, (0, 3, 1, 2))
    pred_vol_metric = np.transpose(output_volume_mean, (0, 3, 1, 2))
    results = compute_psnr_ssim(gt_vol_metric, pred_vol_metric, mask.cpu().numpy())
    all_results.append(results)

    print("\nMetrics for", case)
    for mod, vals in results.items():
        print(f"{mod} → PSNR: {vals['PSNR']:.2f}, SSIM: {vals['SSIM']:.4f}")
    
    modalities = ["t1", "t2", "flair", "t1ce"]
    for i, name in enumerate(modalities):
        # Save Mean
        vol = output_volume_mean[i]
        fg_mask = vol != 0
        if fg_mask.sum() > 0:
            v_min = np.percentile(vol[fg_mask], 1)
            v_max = np.percentile(vol[fg_mask], 99)
            vol_norm = np.zeros_like(vol)
            vol_norm[fg_mask] = np.clip((vol[fg_mask] - v_min) / (v_max - v_min + 1e-8), 0, 1)
            vol = vol_norm
        save_path = os.path.join(OUTPUT_DIR, f"{case}_{name}_mean.nii.gz")
        nib.save(nib.Nifti1Image(vol, np.eye(4)), save_path)
        
        # Save Std (Uncertainty)
        vol_std = output_volume_std[i]
        save_path_std = os.path.join(OUTPUT_DIR, f"{case}_{name}_uncert.nii.gz")
        nib.save(nib.Nifti1Image(vol_std, np.eye(4)), save_path_std)

    print(f"Time: {time.time() - start_time:.2f} sec")


avg_metrics = average_results(all_results)
print_table(avg_metrics)
save_csv(all_results, avg_metrics, os.path.join(OUTPUT_DIR, "report_metrics_mc.csv"))
plot_metrics(avg_metrics, OUTPUT_DIR)

print("\nDONE")
