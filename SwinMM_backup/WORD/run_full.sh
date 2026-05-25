#!/bin/bash
source /home/teaching/miniconda3/etc/profile.d/conda.sh
conda activate swinmm_brats

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

python main.py \
    --batch_size=1 \
    --sw_batch_size=1 \
    --workers=8 \
    --logdir=brats_recon_full \
    --optim_lr=1e-4 \
    --lrschedule=warmup_cosine \
    --infer_overlap=0.5 \
    --save_checkpoint \
    --auto_resume \
    --save_latest_every=1 \
    --early_stop_patience=20 \
    --early_stop_min_delta=0.0005 \
    --max_epochs=300 \
    --val_start=0 \
    --val_every=5 \
    --data_dir=/DATA/storage/Group_16/SwinMM/Pretrain/jsons \
    --json_list=dataset_BraTS.json \
    --pretrained_dir=/DATA/storage/Group_16/SwinMM/Pretrain/runs/runs/brats_pretrain_full \
    --pretrained_model_name=final_model.pth \
    --use_ssl_pretrained \
    --use_normal_dataset \
    --use_normal_dataset_val \
    --val_drop_prob=1.0 \
    --use_wandb \
    --wandb_project=MRI-Modality-Reconstruction \
    --wandb_name=word_recon_full \
    --use_checkpoint \
    --out_channels=4 \
    --in_channels=4
