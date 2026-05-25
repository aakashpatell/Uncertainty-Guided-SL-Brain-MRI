"""
train.py — mmFormer Training Script (flat-file version)

All imports are from the same directory — no subfolders needed.

Usage:
  python train.py                          # normal run
  python train.py --resume checkpoints/best_model.pth
  python train.py --no-mc-val             # skip MC Dropout in validation (faster)
  python train.py --lr 1e-4 --epochs 200

FIXES applied:
  - NaN loss detection: batch is skipped (optimizer.zero_grad, no step) when
    loss is non-finite. A running counter triggers an early-abort if > 10
    consecutive NaN batches occur (indicates a systemic problem).
  - GradScaler: if scaler detects overflow (inf/nan grads) it skips the step
    automatically; we log this explicitly so you can see it in the log file.
  - mmFormer instantiated with input_size=cfg.INPUT_SIZE so AuxHead uses
    exact integer target sizes rather than scale_factor (prevents fp16 inf).
  - val_epoch: model.eval() is guaranteed; no_grad context is always active.
  - Validation skip logic simplified: only skips if val_loader is None or
    epoch is not a multiple of VAL_EVERY_N_EPOCHS.
"""

import os
import sys
import time
import argparse
import logging
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config  import cfg
from model   import mmFormer
from dataset import get_train_loader, get_val_loader
from losses  import mmFormerLoss
from metrics import RunningMetrics, compute_ece

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TB = True
except ImportError:
    HAS_TB = False


# ─────────────────────────────────────────────────────────────────────────────
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logging():
    os.makedirs(cfg.LOG_DIR, exist_ok=True)
    log_path = os.path.join(cfg.LOG_DIR, 'train.log')
    fmt = '%(asctime)s  %(message)s'
    handlers = [
        logging.FileHandler(log_path),
        logging.StreamHandler(sys.stdout),
    ]
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)
    return logging.getLogger('mmFormer')


# ─────────────────────────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion,
                scaler, device, epoch, writer, logger):
    model.train()
    total_loss    = 0.0
    n_steps       = 0
    nan_count     = 0        # consecutive NaN batches
    MAX_NAN       = 10       # abort epoch if this many consecutive NaNs
    ACCUM         = cfg.GRAD_ACCUM_STEPS
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        image = batch['image'].to(device, non_blocking=True)  # [B,4,D,H,W]
        label = batch['label'].to(device, non_blocking=True)  # [B,3,D,H,W]
        mask  = batch['mask'].to(device,  non_blocking=True)  # [B,4]

        with autocast():
            seg_out, aux_outs = model(image, mask)
            loss = criterion(seg_out, aux_outs, label) / ACCUM

        # ── FIX: detect NaN loss before backward ──────────────────────────
        if not torch.isfinite(loss):
            nan_count += 1
            logger.warning(
                f"Epoch {epoch} | Step {step} | "
                f"Non-finite loss ({loss.item()}) — skipping batch "
                f"[{nan_count}/{MAX_NAN}]"
            )
            optimizer.zero_grad()
            if nan_count >= MAX_NAN:
                logger.error(
                    f"Epoch {epoch}: {MAX_NAN} consecutive NaN losses — "
                    "aborting epoch. Check your data or reduce LR."
                )
                break
            continue
        nan_count = 0   # reset counter on a good batch

        scaler.scale(loss).backward()

        if (step + 1) % ACCUM == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            # Log if gradient norm is very high (precursor to NaN)
            if not torch.isfinite(grad_norm):
                logger.warning(
                    f"Epoch {epoch} | Step {step} | "
                    f"Non-finite grad norm ({grad_norm:.2f}) — scaler will skip step"
                )

            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            new_scale = scaler.get_scale()
            if new_scale < old_scale:
                logger.info(
                    f"Epoch {epoch} | Step {step} | "
                    f"GradScaler reduced scale: {old_scale:.0f} → {new_scale:.0f}"
                )
            optimizer.zero_grad()

        total_loss += loss.item() * ACCUM
        n_steps    += 1

        if step % 20 == 0:
            logger.info(
                f"Epoch {epoch:4d} | Step {step:4d}/{len(loader)} | "
                f"Loss {loss.item() * ACCUM:.4f}"
            )

    avg = total_loss / max(n_steps, 1)
    if writer:
        writer.add_scalar('Loss/train', avg, epoch)
    return avg


# ─────────────────────────────────────────────────────────────────────────────
def val_epoch(model, loader, criterion, device, epoch,
              writer, logger, use_mc=False):
    model.eval()
    val_loss = 0.0
    n_steps  = 0
    metrics  = RunningMetrics()

    with torch.no_grad():
        for batch in loader:
            image = batch['image'].to(device, non_blocking=True)
            label = batch['label'].to(device, non_blocking=True)
            mask  = batch['mask'].to(device,  non_blocking=True)

            with autocast():
                seg_out, aux_outs = model(image, mask)
                loss = criterion(seg_out, aux_outs, label)

            if torch.isfinite(loss):
                val_loss += loss.item()
                n_steps  += 1

            if use_mc:
                mean_pred, _, _ = model.predict_with_uncertainty(
                    image, mask, n_passes=cfg.MC_PASSES
                )
                metrics.update(seg_out, label, mean_pred=mean_pred)
            else:
                metrics.update(seg_out, label)

    avg_loss  = val_loss / max(n_steps, 1)
    avgs      = metrics.get_averages()
    mean_dice = avgs.get('Dice_Mean', 0.0)

    logger.info(
        f"[VAL] Epoch {epoch:4d} | Loss {avg_loss:.4f} | "
        + metrics.summary_string()
    )

    if writer:
        writer.add_scalar('Loss/val', avg_loss, epoch)
        for k, v in avgs.items():
            writer.add_scalar(f'Val/{k}', v, epoch)

    return avg_loss, mean_dice


# ─────────────────────────────────────────────────────────────────────────────
def save_ckpt(path, model, optimizer, scaler, epoch, best_dice):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        'epoch':     epoch,
        'model':     model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scaler':    scaler.state_dict(),
        'best_dice': best_dice,
    }, path)


def load_ckpt(path, model, optimizer, scaler, device, logger):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    # optimizer.load_state_dict(ckpt['optimizer'])
    # scaler.load_state_dict(ckpt['scaler'])
    start = ckpt.get('epoch', 0) + 1
    best  = ckpt.get('best_dice', 0.0)
    logger.info(f"[Resume] epoch={start-1}  best_dice={best:.4f}")
    logger.info("[Resume] Loaded model weights only. Optimizer/scaler reset.")
    return start, best


# ─────────────────────────────────────────────────────────────────────────────
def main(args):
    if args.lr:          cfg.LR         = args.lr
    if args.epochs:      cfg.MAX_EPOCHS = args.epochs
    if args.batch_size:  cfg.BATCH_SIZE = args.batch_size

    set_seed(cfg.SEED)
    logger = setup_logging()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device : {device}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        logger.info(f"GPU    : {props.name}")
        logger.info(f"VRAM   : {props.total_memory / 1e9:.1f} GB")

    writer = None
    if HAS_TB:
        tb_dir = os.path.join(cfg.LOG_DIR, 'tensorboard')
        writer = SummaryWriter(tb_dir)
        logger.info(f"TensorBoard: {tb_dir}")
    else:
        logger.info("[WARNING] tensorboard not installed — no TB logging")

    logger.info("Loading datasets...")
    train_loader = get_train_loader(cfg)
    val_loader   = get_val_loader(cfg)
    logger.info(
        f"Train batches: {len(train_loader)}  |  "
        f"Val batches: {len(val_loader)}"
    )

    # FIX: pass input_size so AuxHead uses explicit sizes, not scale_factor
    model = mmFormer(
        num_classes        = cfg.NUM_CLASSES,
        base_ch            = cfg.BASE_CHANNELS,
        dropout_p          = cfg.DROPOUT_RATE,
        num_heads          = cfg.NUM_HEADS,
        inter_modal_layers = cfg.INTER_MODAL_LAYERS,
        input_size         = cfg.INPUT_SIZE,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Parameters: {n_params / 1e6:.1f}M")

    criterion = mmFormerLoss(
        dice_w = cfg.DICE_WEIGHT,
        ce_w   = cfg.CE_WEIGHT,
        aux_w  = cfg.AUX_WEIGHT,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY,
    )

    def lr_lambda(epoch):
        if epoch < cfg.WARMUP_EPOCHS:
            return (epoch + 1) / cfg.WARMUP_EPOCHS
        p = (epoch - cfg.WARMUP_EPOCHS) / max(cfg.MAX_EPOCHS - cfg.WARMUP_EPOCHS, 1)
        return 0.5 * (1.0 + np.cos(np.pi * p))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler    = GradScaler()

    start_epoch = 1
    best_dice   = 0.0
    if args.resume:
        start_epoch, best_dice = load_ckpt(
            args.resume, model, optimizer, scaler, device, logger
        )

    os.makedirs(cfg.CHECKPOINT_DIR, exist_ok=True)
    logger.info(
        f"Training: epochs {start_epoch}→{cfg.MAX_EPOCHS}  "
        f"LR={cfg.LR}  BS={cfg.BATCH_SIZE}  "
        f"Classes={cfg.NUM_CLASSES}  Input={cfg.INPUT_SIZE}"
    )

    for epoch in range(start_epoch, cfg.MAX_EPOCHS + 1):
        t0 = time.time()

        train_loss = train_epoch(
            model, train_loader, optimizer, criterion,
            scaler, device, epoch, writer, logger,
        )

        # FIX: validate on every VAL_EVERY_N_EPOCHS epoch (including epoch 1)
        use_mc = cfg.USE_MC_VAL and not args.no_mc_val
        do_val = (epoch == 1) or (epoch % cfg.VAL_EVERY_N_EPOCHS == 0)

        if do_val and len(val_loader) > 0:
            val_loss, mean_dice = val_epoch(
                model, val_loader, criterion,
                device, epoch, writer, logger,
                use_mc=use_mc,
            )
            if mean_dice > best_dice:
                best_dice = mean_dice
                save_ckpt(
                    os.path.join(cfg.CHECKPOINT_DIR, 'best_model.pth'),
                    model, optimizer, scaler, epoch, best_dice,
                )
                logger.info(f"  ★ New best! Mean Dice = {best_dice:.4f}")
        elif len(val_loader) == 0:
            logger.warning(
                f"[VAL] Skipped epoch {epoch}: val_loader is empty. "
                "Check DATA_ROOT and VAL_SPLIT in config.py."
            )

        if epoch % cfg.SAVE_EVERY_N_EPOCHS == 0:
            save_ckpt(
                os.path.join(cfg.CHECKPOINT_DIR, f'epoch_{epoch:04d}.pth'),
                model, optimizer, scaler, epoch, best_dice,
            )

        scheduler.step()
        lr = optimizer.param_groups[0]['lr']
        logger.info(
            f"Epoch {epoch:4d}/{cfg.MAX_EPOCHS}  "
            f"TrainLoss={train_loss:.4f}  LR={lr:.2e}  "
            f"Time={time.time()-t0:.1f}s"
        )
        if writer:
            writer.add_scalar('LR', lr, epoch)

    if writer:
        writer.close()
    logger.info(f"Done. Best Mean Dice = {best_dice:.4f}")
    logger.info(
        f"Best checkpoint: "
        f"{os.path.join(cfg.CHECKPOINT_DIR, 'best_model.pth')}"
    )


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume',     type=str,   default=None)
    parser.add_argument('--no-mc-val',  action='store_true')
    parser.add_argument('--lr',         type=float, default=None)
    parser.add_argument('--epochs',     type=int,   default=None)
    parser.add_argument('--batch-size', type=int,   default=None, dest='batch_size')
    args = parser.parse_args()
    main(args)
