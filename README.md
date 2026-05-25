# CS-671 Deep Learning — Group 16 Project
## SwinMM: Masked Multi-view with Swin Transformers for 3D Medical Image Segmentation

> **Course:** CS-671 Deep Learning | **Group:** 16  
> A reproduction and extension study of [SwinMM (MICCAI 2023)](https://arxiv.org/abs/2307.12759) — a self-supervised pre-training framework for 3D medical image segmentation using masked multi-view Swin Transformers.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Architecture](#architecture)
- [Setup & Installation](#setup--installation)
- [Datasets](#datasets)
- [Training](#training)
- [Evaluation](#evaluation)
- [Results](#results)
- [Team](#team)

---

## Project Overview

SwinMM is a self-supervised pre-training pipeline for 3D medical image segmentation. It leverages **masked multi-view observations** across axial, coronal, and sagittal views of volumetric CT/MRI scans, training a shared Swin Transformer encoder through four proxy tasks:

- **Masked Image Reconstruction** — reconstruct masked patches across views
- **Rotation Prediction** — predict the rotation angle of augmented views
- **Contrastive Learning** — maximize cross-view feature consistency
- **Mutual Learning** — enforce consistency of predictions between views

In the fine-tuning stage, a **cross-view attention decoder** aggregates multi-view encoder features for downstream segmentation.

This project reproduces and extends SwinMM on the **WORD** (Whole abdominal Organ Dataset) and **ACDC** (Automated Cardiac Diagnosis Challenge) benchmarks.

---

## Repository Structure

```
Group-16-DL-Project/
│
├── SwinMM_backup/              # Your teammate's contribution folder (see below)
│   ├── Pretrain/               # Pre-training pipeline
│   │   ├── main.py             # Pre-training entry point
│   │   ├── run.sh              # Launch pre-training
│   │   ├── run_brats_pretrain.sh
│   │   ├── models/             # SSL encoder (ssl_head.py)
│   │   ├── losses/             # Loss functions
│   │   ├── optimizers/         # Optimizer configs
│   │   ├── utils/              # Data loaders, transforms, misc
│   │   ├── jsons/              # Dataset JSON manifests
│   │   └── Uncertinity.ipynb   # Uncertainty analysis notebook
│   │
│   ├── WORD/                   # Fine-tuning on WORD dataset
│   │   ├── main.py             # Fine-tuning entry point
│   │   ├── trainer.py          # Training loop
│   │   ├── inferers.py         # Sliding window inference
│   │   ├── run.sh              # Launch fine-tuning
│   │   ├── run_full.sh         # Full training run
│   │   ├── models/             # SwinUNETR + cross-view attention
│   │   ├── optimizers/         # Optimizer configs
│   │   ├── utils/              # Data utils, view transforms
│   │   └── visualize_reconstruction.py
│   │
│   ├── figures/                # Architecture and result figures
│   │   ├── SwinMMArch.png
│   │   ├── pretrain.png
│   │   ├── finetune.png
│   │   ├── ACDC.png
│   │   └── Result.png
│   │
│   ├── scripts/
│   │   ├── setup_env.sh        # Environment setup script
│   │   └── start_redis.sh      # Launch Redis for fast data loading
│   │
│   ├── requirements.txt        # Python dependencies
│   ├── README.md               # Original SwinMM README
│   ├── INSTALL.md              # Detailed installation guide
│   └── TRAINING.md             # Training instructions
│
└── README.md                   # This file
```

> **Note for teammates:** Each team member should add their own folder at the root level (e.g., `YourName_experiments/`) alongside `SwinMM_backup/`. See the [Team](#team) section below.

---

## Architecture

### Pre-training Stage
A masked multi-view encoder simultaneously trains on axial, coronal, and sagittal views of 3D volumes with multiple proxy tasks:

```
3D Volume
   ├── Axial View    ─┐
   ├── Coronal View  ─┼──► Shared Swin Transformer Encoder
   └── Sagittal View ─┘         │
                         ┌──────┴──────┐
                    Proxy Tasks (4x):
                    • Reconstruction
                    • Rotation
                    • Contrastive
                    • Mutual Learning
```

### Fine-tuning Stage
A **cross-view attention decoder** aggregates features from all three views for dense segmentation.

---

## Setup & Installation

### Option 1 — Docker (Recommended)
```bash
# Download swinmm.tar from the shared drive
docker import - swinmm < swinmm.tar
docker run --runtime=nvidia --gpus=all -m="800g" --shm-size="32g" \
           -itd -v ./:/volume swinmm /bin/bash
docker exec -it swinmm /bin/bash
conda activate SwinMM
```

### Option 2 — Manual Setup
```bash
# 1. Install Redis (Ubuntu)
sudo apt-get install redis

# 2. Install core dependencies manually
pip install bagua==0.9.2
pip install monai==0.9.0

# 3. Install remaining dependencies
pip install -r SwinMM_backup/requirements.txt
```

> For full setup details see [INSTALL.md](SwinMM_backup/INSTALL.md).

---

## Datasets

| Dataset | Usage | Link |
|---------|-------|------|
| WORD | Fine-tuning & Evaluation | [HiLab-git/WORD](https://github.com/HiLab-git/WORD) |
| ACDC | Fine-tuning & Evaluation | [ACDC Challenge](https://www.creatis.insa-lyon.fr/Challenge/acdc/) |
| AbdomenCT-1K | Pre-training | [GitHub](https://github.com/JunMa11/AbdomenCT-1K) |
| BTCV | Pre-training | [Synapse](https://www.synapse.org/#!Synapse:syn3193805) |
| MSD | Pre-training | [medicaldecathlon.com](http://medicaldecathlon.com/) |
| TCIACovid19 | Pre-training | [TCIA](https://wiki.cancerimagingarchive.net/display/Public/CT+Images+in+COVID-19/) |
| LiDC | Pre-training | [TCIA](https://wiki.cancerimagingarchive.net/display/Public/LIDC-IDRI/) |
| HNSCC | Pre-training | [TCIA](https://wiki.cancerimagingarchive.net/display/Public/HNSCC) |

Pre-training uses **5833 volumes** across 8 public datasets. Place datasets under `SwinMM_backup/Pretrain/dataset/` as described in [INSTALL.md](SwinMM_backup/INSTALL.md).

---

## Training

### 1. Launch Redis (for fast data loading)
```bash
bash SwinMM_backup/scripts/start_redis.sh
```

### 2. Pre-training
```bash
cd SwinMM_backup/Pretrain
bash run.sh
```

### 3. Fine-tuning on WORD
```bash
# Copy pre-trained checkpoint to pretrained_models/
cd SwinMM_backup/WORD
bash run.sh
# or for full run:
bash run_full.sh
```

> See [TRAINING.md](SwinMM_backup/TRAINING.md) for detailed arguments and tips.

---

## Evaluation

### Pre-trained Checkpoints
| Checkpoint | Download |
|---|---|
| `pretrained_ckpt.pt` | [Google Drive](https://drive.google.com/file/d/1VFT1Oz5UGjAaXLdWAAdeD0mVeLyCQ0ry/view?usp=sharing) |
| `WORD_finetuned_ckpt.pt` | [Google Drive](https://drive.google.com/file/d/1GXNE_c2PSyklQ8hdL739TowEZ5_HGOK_/view?usp=sharing) |

### Run Evaluation
```bash
cd SwinMM_backup/WORD
python test_parrallel.py \
    --pretrained_dir ./runs/multiview_101616/ \
    --pretrained_model_name model.pt \
    --distributed \
    --data_dir ./dataset/dataset12_WORD/ \
    --json_list dataset12_WORD.json
```

---

## Results

Results on the WORD (Whole abdominal Organ Segmentation) benchmark:

![Results on WORD](SwinMM_backup/figures/Result.png)

Results on ACDC (Cardiac Segmentation):

![Results on ACDC](SwinMM_backup/figures/ACDC.png)

---

## Team

**Group 16 — CS-671 Deep Learning**

| Member | Folder | Contribution |
|--------|--------|--------------|
| [Teammate 1] | `SwinMM_backup/` | Pre-training pipeline, WORD fine-tuning |
| [Your Name] | *(add your folder)* | *(describe your contribution)* |
| [Teammate 3] | *(add your folder)* | *(describe your contribution)* |

> **For teammates:** Create your own folder at the root of this repo (e.g., `Parth_experiments/`) and add your code there. Update this table with your name and contribution.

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
```

- [SwinUNETR](https://github.com/Project-MONAI/research-contributions/tree/main/SwinUNETR)
- [MONAI Framework](https://monai.io/)
- [bagua distributed training](https://github.com/BaguaSys/bagua)
