"""
config.py — All hyperparameters for mmFormer.
!! Edit DATA_ROOT to match your actual server path !!
"""
import os

class Config:

    BASE_DIR  = os.path.dirname(os.path.abspath(__file__))

    # !! CHANGE THIS to your real dataset parent folder !!
    DATA_ROOT = '/DATA/storage/Group_16/dataset'

    TRAIN_DIRS = [
        os.path.join(DATA_ROOT, 'training_data_additional'),
        os.path.join(DATA_ROOT, 'training_data1_v2'),
    ]
    # VAL_DIR is no longer used — validation is split from TRAIN_DIRS
    VAL_SPLIT = 0.2   # 20% of combined training data used for validation

    CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')
    LOG_DIR        = os.path.join(BASE_DIR, 'logs')

    MODALITIES     = ['t1c', 't1n', 't2f', 't2w']
    SEG_SUFFIX     = 'seg'
    NUM_MODALITIES = 4

    INPUT_SIZE  = (96, 96, 96)  # (D, H, W) — all volumes are resampled to this shape
    NUM_CLASSES = 3   # 3 binary channels: WT, TC, ET

    BATCH_SIZE       = 1
    GRAD_ACCUM_STEPS = 4   # was 2 — effective batch=4, helps TC/ET convergence
    NUM_WORKERS      = 4
    MAX_EPOCHS       = 300
    LR               = 2e-4
    WEIGHT_DECAY     = 1e-5
    WARMUP_EPOCHS    = 20    # was 10 — longer warmup for weighted loss stability
    SEED             = 42

    BASE_CHANNELS      = 32
    DROPOUT_RATE       = 0.1
    NUM_HEADS          = 8
    INTER_MODAL_LAYERS = 2

    MISSING_MODALITY_PROB = 0.7   # was 0.5 — train harder on missing combos
    MIN_MODALITIES        = 1

    MC_PASSES = 10

    DICE_WEIGHT        = 0.5
    CE_WEIGHT          = 0.5
    AUX_WEIGHT         = 0.4
    UNCERTAINTY_LOSS_W = 0.0

    VAL_EVERY_N_EPOCHS  = 5
    SAVE_EVERY_N_EPOCHS = 10
    USE_MC_VAL          = False


cfg = Config()
