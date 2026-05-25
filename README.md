# CS-671 Deep Learning — Group 16
## SwinMM for Multi-Modality Brain MRI Reconstruction on BraTS 2024

> **Course:** CS-671 Deep Learning &nbsp;|&nbsp; **Group:** 16  
> A modification of [SwinMM (MICCAI 2023)](https://arxiv.org/abs/2307.12759) adapted for **multi-modality reconstruction** using **modality dropout** pre-training on the [BraTS 2024](https://www.synapse.org/Synapse:syn51514105/wiki/622351) Glioma dataset.

---

## Table of Contents
- [Project Overview](#project-overview)
- [What We Changed](#what-we-changed)
- [Repository Structure](#repository-structure)
- [Setup & Installation](#setup--installation)
- [Dataset](#dataset)
- [Training](#training)
- [Evaluation & Visualization](#evaluation--visualization)
- [Results](#results)
- [Team](#team)
- [References](#references)

---

## Project Overview

The original SwinMM is a self-supervised pre-training framework for 3D medical image segmentation using masked multi-view Swin Transformers. We repurpose it as a **missing modality reconstruction** framework for brain MRI.

In clinical settings, patients often have incomplete MRI scans (e.g., missing T2-FLAIR or T1c due to acquisition cost or time). Our goal is to train a model that can reconstruct any missing MRI modality given the available ones.

**Key idea:** During pre-training, we randomly zero out one or more MRI modalities (`RandDropModalitiesd`) and supervise the model to reconstruct the full 4-channel volume. This teaches the Swin Transformer encoder to learn cross-modal relationships across T1n, T1c, T2w, and T2-FLAIR.

---

## What We Changed

Compared to the original SwinMM codebase:

| Component | Original SwinMM | Our Modification |
|-----------|----------------|-----------------|
| **Dataset** | Multi-dataset CT/MRI (8 datasets, 5833 vols) | BraTS 2024 Glioma only |
| **Input channels** | 1 (single modality) | 4 (T1n, T1c, T2w, T2-FLAIR) |
| **Pre-training task** | Masked patch reconstruction (spatial masking) | **Modality Dropout reconstruction** — randomly zero 1–3 modalities per sample |
| **Data loading** | Redis in-memory DB + multi-dataset JSON | Standard MONAI `Dataset` with BraTS JSON |
| **Loss masking** | Reconstruction loss on masked patches only | MSE over **full volume** (unmasked) to supervise modality recovery |
| **Ground truth** | Reconstructed image = masked input | `label_reconstruction` = clean 4-channel image saved before dropout |
| **Distributed training** | 8-GPU bagua + Redis | Single-node PyTorch, no bagua dependency |
| **Validation** | None | Dedicated val loop tracking per-step reconstruction loss + WandB visualization |
| **Fine-tuning target** | WORD / ACDC segmentation | BraTS 2024 reconstruction evaluation |

### Key Code Changes

- **`utils/data_utils.py`** — Added `RandDropModalitiesd`: a custom MONAI transform that saves the clean 4-channel image as `label_reconstruction`, then randomly zeros 1–N modalities in the training input. Removed Redis/bagua dataset; hardcoded `dataset_BraTS.json` loader.
- **`losses/loss.py`** — Removed spatial mask multiplication from the reconstruction loss. Full-volume MSE is used so the model is penalized for poor reconstruction of dropped modalities everywhere, not just masked patches.
- **`Pretrain/main.py`** — Added `run_validation()` function with WandB image logging (GT vs reconstructed slice side-by-side). Added `--use_wandb`, `--use_normal_dataset`, `--resume` flags. Removed bagua/Redis imports.
- **`Pretrain/run_brats_pretrain.sh`** — BraTS-specific launch script with `--in_channels 4`, single-node training, auto-resume from latest checkpoint.
- **`jsons/dataset_BraTS.json`** — Dataset manifest listing all 4 modality files (T1n, T1c, T2w, T2-FLAIR) per BraTS 2024 subject.
- **`WORD/visualize_reconstruction.py`** — Visualization script to qualitatively evaluate reconstruction: loads a checkpoint, applies modality dropout, runs inference, and plots GT vs reconstructed slices.
- **`Pretrain/Uncertinity.ipynb`** — Notebook for uncertainty analysis of the reconstruction model.

---

## Repository Structure

```
Group-16-DL-Project/
│
├── SwinMM_backup/                  # Group 16's modified SwinMM codebase
│   │
│   ├── Pretrain/                   # Self-supervised pre-training pipeline
│   │   ├── main.py                 # Pre-training entry point (modified)
│   │   ├── run.sh                  # Original multi-GPU run script
│   │   ├── run_brats_pretrain.sh   # BraTS 2024 single-node run script ← use this
│   │   ├── models/
│   │   │   └── ssl_head.py         # SwinViT encoder + VAE-style decoder (4-ch output)
│   │   ├── losses/
│   │   │   └── loss.py             # Modified: full-volume MSE, no spatial masking
│   │   ├── optimizers/
│   │   │   └── lr_scheduler.py     # Warmup cosine LR schedule
│   │   ├── utils/
│   │   │   ├── data_utils.py       # RandDropModalitiesd + BraTS DataLoader
│   │   │   ├── view_ops.py         # Random rotation utilities
│   │   │   └── view_transforms.py  # Spatial rotation transforms
│   │   ├── jsons/
│   │   │   └── dataset_BraTS.json  # BraTS 2024 file manifest (train/val split)
│   │   ├── runs/                   # Training checkpoints (gitignored)
│   │   └── Uncertinity.ipynb       # Uncertainty analysis notebook
│   │
│   ├── WORD/                       # Fine-tuning / reconstruction evaluation
│   │   ├── main.py                 # Fine-tuning entry point
│   │   ├── trainer.py              # Training loop
│   │   ├── inferers.py             # Sliding window inference
│   │   ├── visualize_reconstruction.py  # GT vs reconstructed MRI visualization
│   │   ├── models/
│   │   │   ├── swin_unetr.py       # SwinUNETR with cross-view attention
│   │   │   └── cross_attention.py  # Cross-view attention block
│   │   ├── utils/
│   │   │   ├── data_utils.py       # Imports RandDropModalitiesd from Pretrain
│   │   │   └── view_transforms.py
│   │   └── outputs/recon_viz/      # Sample reconstruction visualizations
│   │
│   ├── figures/                    # Architecture diagrams
│   │   ├── SwinMMArch.png
│   │   ├── pretrain.png
│   │   └── finetune.png
│   │
│   ├── scripts/
│   │   ├── setup_env.sh            # Conda environment setup
│   │   └── start_redis.sh          # Redis (only needed for original multi-dataset run)
│   │
│   ├── requirements.txt            # Python dependencies
│   ├── INSTALL.md                  # Installation guide
│   └── TRAINING.md                 # Training instructions
│
└── README.md                       # This file
```

> **For teammates:** Add your own folder at the root (e.g., `YourName_experiments/`) and update the [Team](#team) table below.

---

## Setup & Installation

### Environment

```bash
conda create -n swinmm_brats python=3.9 -y
conda activate swinmm_brats

# PyTorch (adjust CUDA version as needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Core dependencies
pip install monai==1.2.0 nibabel timm wandb setproctitle
pip install -r SwinMM_backup/requirements.txt
```

> **Note:** `bagua` and `redis` are **not required** for our BraTS version. The original `requirements.txt` lists them but they were patched out.

---

## Dataset

**BraTS 2024 — Glioma (Local Burden of the Disease)**

Each subject contains 4 co-registered MRI modalities:

| Modality | Description |
|----------|-------------|
| `T1n` | T1-weighted native |
| `T1c` | T1-weighted post-contrast |
| `T2w` | T2-weighted |
| `T2-FLAIR` | T2 Fluid Attenuated Inversion Recovery |

Data lives at `/DATA/storage/Group_16/dataset/training_data1_v2/` on the lab server. The JSON manifest `SwinMM_backup/Pretrain/jsons/dataset_BraTS.json` lists all subjects with their 4-file paths and segmentation labels.

> **Datasets are not tracked in Git** — add them to your local server path.

---

## Training

### Pre-training (Modality Dropout Reconstruction)

```bash
cd SwinMM_backup/Pretrain
bash run_brats_pretrain.sh
```

This runs with:
- `--in_channels 4` (T1n, T1c, T2w, T2-FLAIR)
- `--roi_x/y/z 96` — patch size
- `--num_steps 388800` — total training steps
- `--eval_num 1200` — validate every 1200 steps
- `--use_wandb` — log metrics and reconstruction visuals to W&B
- Auto-resume from `runs/brats_pretrain_full/model_latest.pt` if present

### Key Training Logic

```
For each batch:
  1. Load full 4-channel MRI volume            → x_clean
  2. RandDropModalitiesd: zero 1-3 modalities  → x_dropped (model input)
  3. Apply random rotation (0°/90°/180°/270°)  → x_rotated
  4. Apply random spatial patch masking (MAE)  → x_masked
  5. Forward pass through SwinViT encoder
  6. Compute losses:
       - L_rot      : rotation classification (CrossEntropy)
       - L_contrast : contrastive learning (NT-Xent)
       - L_recon    : full-volume MSE(reconstructed, x_clean)  ← main task
  7. Total loss = L_rot + L_contrast + L_recon
```

---

## Evaluation & Visualization

### Reconstruction Visualization

```bash
cd SwinMM_backup/WORD
python visualize_reconstruction.py \
    --pretrained_dir ./runs/brats_recon_full/ \
    --pretrained_model_name model_best.pt \
    --data_dir /DATA/storage/Group_16/dataset/training_data1_v2/ \
    --json_list ../Pretrain/jsons/dataset_BraTS.json
```

Output images (GT vs reconstructed per modality) are saved to `WORD/outputs/recon_viz/`.

Sample reconstructions:

| Axial slice (mid) |
|---|
| `sample_0005_axial_mid.png` |

---

## Results

Results from our pre-trained reconstruction model on the BraTS 2024 validation set:

*(Update this section with your quantitative metrics — SSIM, PSNR, RMSE per modality)*

| Dropped Modality | SSIM ↑ | PSNR ↑ | RMSE ↓ |
|-----------------|--------|--------|--------|
| T1n | — | — | — |
| T1c | — | — | — |
| T2w | — | — | — |
| T2-FLAIR | — | — | — |

---

## Team

**Group 16 — CS-671 Deep Learning**

| Member | Folder | Contribution |
|--------|--------|--------------|
| [Teammate 1] | `SwinMM_backup/` | SwinMM adaptation, modality dropout, BraTS pre-training |
| [Your Name] | *(add your folder)* | *(describe your contribution)* |
| [Teammate 3] | *(add your folder)* | *(describe your contribution)* |

> **For teammates:** Create your folder at the repo root and add your code there. Update this table.

---

## References

```bibtex
@inproceedings{wang2023SwinMM,
  title     = {SwinMM: Masked Multi-view with Swin Transformers for 3D Medical Image Segmentation},
  author    = {Wang, Yiqing and Li, Zihan and Mei, Jieru and Wei, Zihao and Liu, Li and
               Wang, Chen and Sang, Shengtian and Yuille, Alan and Xie, Cihang and Zhou, Yuyin},
  booktitle = {MICCAI},
  year      = {2023}
}

@misc{brats2024,
  title  = {BraTS 2024: Brain Tumor Segmentation Challenge},
  url    = {https://www.synapse.org/Synapse:syn51514105}
}
```

- [SwinUNETR (MONAI)](https://github.com/Project-MONAI/research-contributions/tree/main/SwinUNETR)
- [MONAI Framework](https://monai.io/)
