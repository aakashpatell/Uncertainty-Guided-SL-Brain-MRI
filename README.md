# CS-671 Deep Learning — Group 16
## Missing Modality Brain Tumor Segmentation on BraTS 2024

> **Course:** CS-671 Deep Learning &nbsp;|&nbsp; **Group:** 16  
> Two complementary approaches for robust brain tumor analysis under missing MRI modalities, trained on [BraTS 2024](https://www.synapse.org/Synapse:syn51514105/wiki/622351) Glioma data.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Approaches](#approaches)
  - [SwinMM — Multi-Modality Reconstruction](#swinmm--multi-modality-reconstruction)
  - [mmFormer — Missing-Modality Segmentation](#mmformer--missing-modality-segmentation)
- [Repository Structure](#repository-structure)
- [Dataset](#dataset)
- [Setup & Installation](#setup--installation)
- [Training](#training)
- [Evaluation & Results](#evaluation--results)
- [References](#references)

---

## Project Overview

In clinical settings, patients often have incomplete brain MRI scans — a missing T2-FLAIR or T1c due to acquisition cost, time, or scanner unavailability. This project tackles the problem from two angles:

1. **SwinMM (reconstruction):** Can a self-supervised Swin Transformer learn to *reconstruct* the missing modality from available ones?
2. **mmFormer (segmentation):** Can a cross-modality transformer *segment* brain tumors robustly even when some modalities are missing at inference time?

Both models are trained on the BraTS 2024 Glioma dataset using the same 4 MRI modalities: **T1n, T1c, T2w, T2-FLAIR**.

---

## Approaches

### SwinMM — Multi-Modality Reconstruction

A modification of [SwinMM (MICCAI 2023)](https://arxiv.org/abs/2307.12759) repurposed as a **missing modality reconstruction** framework.

**Key Idea:** During pre-training, randomly zero out 1–3 MRI modalities (`RandDropModalitiesd`) and supervise the Swin Transformer encoder to reconstruct the full 4-channel volume. This teaches the model to learn cross-modal relationships across all four modalities.

**What we changed from the original SwinMM:**

| Component | Original | Our Modification |
|-----------|----------|-----------------|
| Dataset | 8 CT/MRI datasets, 5833 volumes | BraTS 2024 Glioma only |
| Input channels | 1 (single modality) | 4 (T1n, T1c, T2w, T2-FLAIR) |
| Pre-training task | Spatial patch masking (MAE) | **Modality dropout reconstruction** — zero 1–3 channels |
| Reconstruction loss | MSE on masked patches only | Full-volume MSE on all voxels |
| Ground truth | Masked input | Clean 4-channel volume saved before dropout |
| Distributed training | 8-GPU + bagua + Redis | Single-node PyTorch, no bagua dependency |
| Validation | None | Per-step reconstruction loss + WandB slice visualization |

**Code changes:**
- `utils/data_utils.py` — `RandDropModalitiesd`: saves clean volume as `label_reconstruction`, then zeros random modalities
- `losses/loss.py` — Removed spatial mask multiplication; full-volume MSE supervises dropped modality recovery everywhere
- `Pretrain/main.py` — Added `run_validation()` with WandB image logging (GT vs reconstruction side-by-side)
- `run_brats_pretrain.sh` — BraTS-specific launch with `--in_channels 4`, auto-resume support

---

### mmFormer — Missing-Modality Segmentation

An implementation of [mmFormer (MICCAI 2022)](https://arxiv.org/abs/2206.02084) for **brain tumor segmentation** that natively handles any combination of available/missing modalities at inference time.

**Key Idea:** Each MRI modality gets its own CNN encoder. A modality-availability mask (`[B, 4]`) gates the inter-modal transformer fusion, so the model gracefully handles any subset of modalities without retraining.

**Architecture:**
```
4 × ModalityEncoder  (CNN stages + intra-modal transformer blocks)
         ↓
InterModalTransformer  (cross-modality fusion, masked by availability)
         ↓
Progressive Decoder   (skip connections + 3 auxiliary heads)
         ↓
Output: WT / TC / ET segmentation masks
```

**Segmentation targets (BraTS):**

| Label | Description |
|-------|-------------|
| WT | Whole Tumour |
| TC | Tumour Core |
| ET | Enhancing Tumour |

**Key features:**
- **MC Dropout uncertainty** — `predict_with_uncertainty()` runs N forward passes with dropout active to produce variance and entropy maps per region
- **Deep supervision** — 3 auxiliary heads at intermediate decoder stages
- **Missing modality robustness** — trained with 70% probability of random modality dropout (`MISSING_MODALITY_PROB = 0.7`), `MIN_MODALITIES = 1`
- **Gradient accumulation** — effective batch size 4 via `GRAD_ACCUM_STEPS = 4`
- Inference exports: `pred_*.nii.gz`, `uncertainty_*.nii.gz`, `entropy_*.nii.gz`, `probability_*.nii.gz`

---

## Repository Structure

```
Group-16-DL-Project/
│
├── SwinMM_backup/                  # Approach 1: Multi-modality reconstruction
│   ├── Pretrain/
│   │   ├── main.py                 # Pre-training entry point
│   │   ├── run_brats_pretrain.sh   # BraTS launch script ← use this
│   │   ├── models/ssl_head.py      # SwinViT encoder + VAE decoder (4-ch output)
│   │   ├── losses/loss.py          # Full-volume MSE + contrastive + rotation
│   │   ├── utils/data_utils.py     # RandDropModalitiesd + BraTS DataLoader
│   │   ├── jsons/dataset_BraTS.json
│   │   └── Uncertinity.ipynb       # Uncertainty analysis notebook
│   ├── WORD/
│   │   ├── visualize_reconstruction.py  # GT vs reconstructed MRI plots
│   │   ├── models/swin_unetr.py    # SwinUNETR + cross-view attention
│   │   └── outputs/recon_viz/      # Sample reconstruction images
│   ├── figures/                    # Architecture diagrams
│   ├── requirements.txt
│   └── INSTALL.md
│
├── mmFormer/                       # Approach 2: Missing-modality segmentation
│   ├── model.py                    # Full mmFormer architecture (flat-file)
│   ├── train.py                    # Training script with NaN guard + AMP
│   ├── dataset.py                  # BraTS DataLoader with modality dropout
│   ├── losses.py                   # Dice + CE + auxiliary loss
│   ├── metrics.py                  # Dice metrics + ECE calibration
│   ├── config.py                   # All hyperparameters ← edit DATA_ROOT here
│   ├── inference.py                # Single-patient inference + uncertainty maps
│   ├── evaluate/
│   │   ├── step1_check_labels.py   # Validate dataset labels
│   │   ├── step2_evaluate.py       # Compute Dice/ECE on validation set
│   │   └── step3_visualize.py      # Per-patient axial slice visualizations
│   ├── checkpoints/                # Saved model weights (gitignored)
│   ├── logs/                       # TensorBoard + training logs
│   ├── visualizations/             # Best/median/worst patient slice grids
│   └── eval_results.txt            # Validation results summary
│
└── README.md                       # This file
```

---

## Dataset

**BraTS 2024 — Glioma (Local Burden of the Disease)**

Each subject: 4 co-registered MRI volumes + segmentation label.

| Modality | File suffix | Description |
|----------|------------|-------------|
| T1n | `-t1n.nii.gz` | T1-weighted native |
| T1c | `-t1c.nii.gz` | T1-weighted post-contrast |
| T2w | `-t2w.nii.gz` | T2-weighted |
| T2-FLAIR | `-t2f.nii.gz` | T2 Fluid Attenuated Inversion Recovery |

Data is on the lab server at `/DATA/storage/Group_16/dataset/`. Datasets are **not tracked in Git** — too large.

---

## Setup & Installation

### SwinMM environment
```bash
conda create -n swinmm_brats python=3.9 -y
conda activate swinmm_brats
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install monai==1.2.0 nibabel timm wandb setproctitle
pip install -r SwinMM_backup/requirements.txt
```
> `bagua` and `redis` are **not required** — they were patched out for the BraTS version.

### mmFormer environment
```bash
pip install torch numpy nibabel scipy pyyaml matplotlib tensorboard
```

---

## Training

### SwinMM — Pre-training
```bash
cd SwinMM_backup/Pretrain
bash run_brats_pretrain.sh
# Auto-resumes from runs/brats_pretrain_full/model_latest.pt if present
```

**Training loop:**
```
1. Load 4-channel MRI            → x_clean  (T1n, T1c, T2w, T2-FLAIR)
2. RandDropModalitiesd           → x_dropped (1-3 channels zeroed)
3. Random rotation (0/90/180/270°)
4. Random spatial patch masking (MAE)
5. SwinViT encoder → VAE decoder
6. Loss = L_rotation + L_contrastive + L_recon(full-volume MSE)
```

### mmFormer — Segmentation
```bash
cd mmFormer
# Edit DATA_ROOT in config.py first
python train.py
# Resume from checkpoint:
python train.py --resume checkpoints/best_model.pth
```

**Config highlights** (`config.py`):
- `MAX_EPOCHS = 300`, `LR = 2e-4`, `WARMUP_EPOCHS = 20`
- `MISSING_MODALITY_PROB = 0.7` — 70% chance of dropping modalities per sample
- `MIN_MODALITIES = 1` — always at least one modality available
- `GRAD_ACCUM_STEPS = 4` — effective batch size 4

---

## Evaluation & Results

### SwinMM Reconstruction

```bash
cd SwinMM_backup/WORD
python visualize_reconstruction.py \
    --pretrained_dir ./runs/brats_recon_full/ \
    --pretrained_model_name model_best.pt \
    --data_dir /DATA/storage/Group_16/dataset/training_data1_v2/ \
    --json_list ../Pretrain/jsons/dataset_BraTS.json
```

*(Quantitative SSIM/PSNR/RMSE metrics — fill in when available)*

| Dropped Modality | SSIM ↑ | PSNR ↑ | RMSE ↓ |
|-----------------|--------|--------|--------|
| T1n | — | — | — |
| T1c | — | — | — |
| T2w | — | — | — |
| T2-FLAIR | — | — | — |

---

### mmFormer Segmentation

```bash
cd mmFormer
python evaluate/step2_evaluate.py --checkpoint checkpoints/best_model.pth
python evaluate/step3_visualize.py --checkpoint checkpoints/best_model.pth
```

**Validation results** (300 epochs, BraTS 2024 Glioma, 20% val split):

| Metric | Score |
|--------|-------|
| Dice — Whole Tumour (WT) | 0.5670 |
| Dice — Tumour Core (TC) | 0.2560 |
| Dice — Enhancing Tumour (ET) | 0.2704 |
| **Mean Dice** | **0.3645** |
| ECE (calibration) | 0.0965 |

**Single-patient inference with uncertainty:**
```bash
cd mmFormer
python inference.py \
    --checkpoint checkpoints/best_model.pth \
    --patient_dir /path/to/BraTS-GLI-00001-000 \
    --output_dir predictions \
    --mc_passes 20
```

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

@inproceedings{zhang2022mmformer,
  title     = {mmFormer: Multimodal Medical Transformer for Incomplete Multimodal Learning of Brain Tumor Segmentation},
  author    = {Zhang, Yao and He, Nanjun and Yang, Jiawei and Li, Yuexiang and Wei, Dong and
               Huang, Yawen and Zhang, Yang and He, Zhiqiang and Zheng, Yefeng},
  booktitle = {MICCAI},
  year      = {2022}
}

@misc{brats2024,
  title = {BraTS 2024: Brain Tumor Segmentation Challenge},
  url   = {https://www.synapse.org/Synapse:syn51514105}
}
```

- [MONAI Framework](https://monai.io/)
- [SwinUNETR](https://github.com/Project-MONAI/research-contributions/tree/main/SwinUNETR)
