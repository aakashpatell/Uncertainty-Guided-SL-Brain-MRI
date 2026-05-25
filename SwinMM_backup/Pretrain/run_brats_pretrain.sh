#!/bin/bash

# Define paths and names
WORKSPACE_DIR="/home/teaching/Group_16/SwinMM/Pretrain"
PYTHON_ENV="/home/teaching/miniconda3/envs/swinmm_brats/bin/python"
LOG_DIR="runs/brats_pretrain_full"

mkdir -p "${WORKSPACE_DIR}/${LOG_DIR}"

cd "${WORKSPACE_DIR}"

# Check if a latest checkpoint exists, and if so, append the resume flag
RESUME_FLAG=""
if [ -f "${WORKSPACE_DIR}/runs/${LOG_DIR}/model_latest.pt" ]; then
    echo "==== FOUND EXISTING CHECKPOINT! AUTO-RESUMING... ===="
    RESUME_FLAG="--resume ${WORKSPACE_DIR}/runs/${LOG_DIR}/model_latest.pt"
fi

${PYTHON_ENV} main.py \
    --logdir ${LOG_DIR} \
    --in_channels 4 \
    --num_steps 388800 \
    --eval_num 1200 \
    --batch_size 1 \
    --sw_batch_size 1 \
    --roi_x 96 \
    --roi_y 96 \
    --roi_z 96 \
    --lr 5e-4 \
    --decay 0.1 \
    --lrdecay \
    --norm_pix_loss \
    --workers 4 \
    --space_x 1.0 \
    --space_y 1.0 \
    --space_z 1.0 \
    --use_normal_dataset \
    --use_checkpoint \
    --use_wandb \
    ${RESUME_FLAG}
