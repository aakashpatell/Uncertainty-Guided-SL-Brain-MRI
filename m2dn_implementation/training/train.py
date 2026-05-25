import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.monai_dataset import BraTSSliceDataset
from models.m2dn import M2DN
from diffusion.scheduler import DiffusionScheduler
from diffusion.forward_process import forward_diffusion
from utils.mask_utils import generate_random_mask
from utils.checkpoint import save_checkpoint, load_checkpoint

from torch.cuda.amp import autocast, GradScaler


# =========================
# DEVICE
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


# =========================
# DATASET
# =========================
dataset = BraTSSliceDataset("/DATA/storage/Group_16/dataset")

print(f"Dataset size: {len(dataset)}")

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,
    num_workers=8,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2
)
print("Loader created")


# =========================
# MODEL
# =========================
model = M2DN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.MSELoss()

scaler = torch.amp.GradScaler("cuda")

print("Model initialized")


# =========================
# DIFFUSION
# =========================
scheduler = DiffusionScheduler(device=device)
print("Diffusion scheduler initialized")


# =========================
# CHECKPOINT
# =========================
checkpoint_dir = "./checkpoints"
resume_path = os.path.join(checkpoint_dir, "last.pth")

# Because we significantly changed the architecture, we SHOULD NOT load the old state_dict
# We will start from scratch but still save to the checkpoint dir
start_epoch = 0

# If you specifically want to resume a structurally matched checkpoint in the future:
start_epoch = load_checkpoint(resume_path, model, optimizer)


# =========================
# TRAINING
# =========================
epochs = 20
print("Starting training loop")

start_time = time.time()

for epoch in range(start_epoch, epochs):
    model.train()

    pbar = tqdm(loader, desc=f"Epoch {epoch}")

    for step, batch in enumerate(pbar):

        iter_start = time.time()

        # ---- Data ----
        x = batch.to(device, non_blocking=True)
        x = (x - x.mean(dim=(2, 3), keepdim=True)) / (x.std(dim=(2, 3), keepdim=True) + 1e-8)
        x = F.interpolate(x, size=(192, 192), mode='bilinear', align_corners=False)
        B = x.shape[0]

        # ---- Mask + timestep ----
        mask = generate_random_mask(B, device=device).float()
        t = scheduler.sample_timesteps(B)

        # ---- Forward diffusion ----
        x_t, noise = forward_diffusion(x, mask, scheduler, t)

        # ---- Forward (AMP) ----
        with torch.amp.autocast("cuda"):
            pred = model(x_t, t, mask)
            loss = criterion(pred, x)

        # ---- Backprop ----
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # ---- ETA ----
        iter_time = time.time() - iter_start

        total_iters = epochs * len(loader)
        current_iter = epoch * len(loader) + step + 1

        elapsed = time.time() - start_time
        avg_time = elapsed / current_iter
        remaining_iters = total_iters - current_iter
        eta = avg_time * remaining_iters

        eta_h = int(eta // 3600)
        eta_m = int((eta % 3600) // 60)

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "iter": f"{iter_time:.2f}s",
            "ETA": f"{eta_h}h {eta_m}m"
        })

    # ---- Save checkpoint ----
    save_checkpoint({
        "epoch": epoch + 1,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
    }, checkpoint_dir, "last.pth")

    print(f"Epoch {epoch} done | Loss: {loss.item():.4f}", flush=True)

