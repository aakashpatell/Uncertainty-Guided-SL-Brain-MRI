# Copyright 2020 - 2022 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import os
from functools import partial
import logging

import numpy as np
import timm.optim.optim_factory as optim_factory
from timm.utils import setup_default_logging
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.parallel
import torch.utils.data.distributed

from inferers import double_sliding_window_inference
from models import SwinUNETR
from optimizers.lr_scheduler import LinearWarmupCosineAnnealingLR
from trainer import run_training
from utils.data_utils import get_loader

try:
    import wandb
except ImportError:
    wandb = None

try:
    from utils.dataset_in_memory import hijack_bagua_serialization
except ImportError:
    def hijack_bagua_serialization(*args, **kwargs):
        return None


def _extract_state_dict(ckpt_obj):
    if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj:
        return ckpt_obj["state_dict"]
    if isinstance(ckpt_obj, dict):
        return ckpt_obj
    raise ValueError("Unsupported checkpoint format for pretrained weights")


def _normalize_state_dict_keys(state_dict):
    normalized = dict(state_dict)
    first_key = list(normalized.keys())[0]
    if first_key.startswith("module."):
        logging.info("Tag 'module.' found in state dict - fixing!")
        normalized = {k.replace("module.", ""): v for k, v in normalized.items()}
    first_key = list(normalized.keys())[0]
    if "swin_vit" in first_key:
        logging.info("Tag 'swin_vit' found in state dict - fixing!")
        normalized = {k.replace("swin_vit", "swinViT"): v for k, v in normalized.items()}
    return normalized

parser = argparse.ArgumentParser(description="Swin UNETR missing-modality reconstruction pipeline")
parser.add_argument("--checkpoint", default=None, help="start training from saved checkpoint")
parser.add_argument("--logdir", default="multiview_101616/", type=str, help="directory to save the tensorboard logs")
parser.add_argument(
    "--pretrained_dir", default="../Pretrain/runs/runs/brats_pretrain_full", type=str, help="pretrained checkpoint directory"
)
parser.add_argument("--data_dir", default="../Pretrain/jsons", type=str, help="dataset directory")
parser.add_argument("--json_list", default="dataset_BraTS.json", type=str, help="dataset json file")
parser.add_argument(
    "--pretrained_model_name",
    default="final_model.pth",
    type=str,
    help="pretrained model name",
)
parser.add_argument("--save_checkpoint", action="store_true", help="save checkpoint during training")
parser.add_argument("--auto_resume", action="store_true", help="auto resume from logdir/model_latest.pt when available")
parser.add_argument("--save_latest_every", default=1, type=int, help="save latest checkpoint every N epochs")
parser.add_argument("--early_stop_patience", default=-1, type=int, help="stop if no val improvement for N val checks; <=0 disables")
parser.add_argument("--early_stop_min_delta", default=0.0, type=float, help="minimum val loss decrease to count as improvement")
parser.add_argument("--max_epochs", default=1500, type=int, help="max number of training epochs")
parser.add_argument("--batch_size", default=1, type=int, help="number of batch size")
parser.add_argument("--sw_batch_size", default=16, type=int, help="number of sliding window batch size")
parser.add_argument("--optim_lr", default=1e-4, type=float, help="optimization learning rate")
parser.add_argument("--optim_name", default="adamw", type=str, help="optimization algorithm")
parser.add_argument("--reg_weight", default=1e-5, type=float, help="regularization weight")
parser.add_argument("--layer_decay", default=1.0, type=float, help="layer-wise learning rate decay")
parser.add_argument("--momentum", default=0.99, type=float, help="momentum")
parser.add_argument("--noamp", action="store_true", help="do NOT use amp for training")
parser.add_argument("--val_every", default=100, type=int, help="validation frequency")
parser.add_argument("--val_start", default=1000, type=int, help="val start from epoch")
parser.add_argument("--unsuper_every", default=1, type=int, help="unsupervised training frequency")
parser.add_argument("--unsuper_start", default=100, type=int, help="unsupervised training frequency")
parser.add_argument("--unsupervised", action="store_true", help="start unsupervised training")
parser.add_argument("--distributed", action="store_true", help="start distributed training")
parser.add_argument("--world_size", default=1, type=int, help="number of nodes for distributed training")
parser.add_argument("--rank", default=0, type=int, help="node rank for distributed training")
parser.add_argument("--dist-url", default="tcp://127.0.0.1:23456", type=str, help="distributed url")
parser.add_argument("--dist-backend", default="nccl", type=str, help="distributed backend")
parser.add_argument("--workers", default=4, type=int, help="number of workers")
parser.add_argument("--feature_size", default=48, type=int, help="feature size")
parser.add_argument("--in_channels", default=4, type=int, help="number of input channels")
parser.add_argument("--out_channels", default=4, type=int, help="number of output channels")
parser.add_argument("--use_normal_dataset", action="store_true", help="use monai Dataset class")
parser.add_argument("--use_normal_dataset_val", action="store_true", help="use monai Dataset class for val")
parser.add_argument("--nouse_multi_epochs_loader", action="store_true", help="not use the multi-epochs-loader to save time at the beginning of every epoch")
parser.add_argument("--a_min", default=-1000.0, type=float, help="a_min in ScaleIntensityRanged")
parser.add_argument("--a_max", default=1000.0, type=float, help="a_max in ScaleIntensityRanged")
parser.add_argument("--b_min", default=0.0, type=float, help="b_min in ScaleIntensityRanged")
parser.add_argument("--b_max", default=1.0, type=float, help="b_max in ScaleIntensityRanged")
parser.add_argument("--space_x", default=1.5, type=float, help="spacing in x direction")
parser.add_argument("--space_y", default=1.5, type=float, help="spacing in y direction")
parser.add_argument("--space_z", default=2.0, type=float, help="spacing in z direction")
parser.add_argument("--roi_x", default=96, type=int, help="roi size in x direction")
parser.add_argument("--roi_y", default=96, type=int, help="roi size in y direction")
parser.add_argument("--roi_z", default=96, type=int, help="roi size in z direction")
parser.add_argument("--dropout_rate", default=0.0, type=float, help="dropout rate")
parser.add_argument("--dropout_path_rate", default=0.0, type=float, help="drop path rate")
parser.add_argument("--RandFlipd_prob", default=0.2, type=float, help="RandFlipd aug probability")
parser.add_argument("--RandRotate90d_prob", default=0.2, type=float, help="RandRotate90d aug probability")
parser.add_argument("--RandScaleIntensityd_prob", default=0.1, type=float, help="RandScaleIntensityd aug probability")
parser.add_argument("--RandShiftIntensityd_prob", default=0.1, type=float, help="RandShiftIntensityd aug probability")
parser.add_argument("--infer_overlap", default=0.5, type=float, help="sliding window inference overlap")
parser.add_argument("--lrschedule", default="warmup_cosine", type=str, help="type of learning rate scheduler")
parser.add_argument("--warmup_epochs", default=50, type=int, help="number of warmup epochs")
parser.add_argument("--resume_ckpt", action="store_true", help="resume training from pretrained checkpoint")
parser.add_argument("--smooth_dr", default=1e-6, type=float, help="constant added to dice denominator to avoid nan")
parser.add_argument("--smooth_nr", default=0.0, type=float, help="constant added to dice numerator to avoid zero")
parser.add_argument("--use_checkpoint", action="store_true", help="use gradient checkpointing to save memory")
parser.add_argument("--use_ssl_pretrained", action="store_true", help="use self-supervised pretrained weights")
parser.add_argument("--spatial_dims", default=3, type=int, help="spatial dimension of input data")
parser.add_argument("--squared_dice", action="store_true", help="use squared Dice")
parser.add_argument("--norm_name", default="batch", help="multi gpu use")
parser.add_argument("--cross_attention_in_origin_view", action="store_true", help="Whether compute cross attention in original view")
parser.add_argument("--redis_ports", nargs="+", type=int, help="redis ports")
parser.add_argument("--redis_compression", type=str, default=None, help="compression method for redis.")
parser.add_argument("--val_drop_prob", default=1.0, type=float, help="probability of modality drop during validation")
parser.add_argument("--use_wandb", action="store_true", help="enable Weights & Biases logging")
parser.add_argument("--wandb_project", default="MRI-Modality-Reconstruction", type=str, help="wandb project name")
parser.add_argument("--wandb_name", default="word_reconstruction", type=str, help="wandb run name")


def main():
    args = parser.parse_args()
    args.amp = not args.noamp
    args.logdir = "./runs/" + args.logdir
    if args.distributed:
        args.ngpus_per_node = torch.cuda.device_count()
        print("Found total gpus", args.ngpus_per_node)
        args.world_size = args.ngpus_per_node * args.world_size
        mp.spawn(main_worker, nprocs=args.ngpus_per_node, args=(args,))
    else:
        main_worker(gpu=0, args=args)


def main_worker(gpu, args):
    if args.redis_compression is not None:
        hijack_bagua_serialization(args.redis_compression)

    if args.distributed:
        torch.multiprocessing.set_start_method("fork", force=True)
    np.set_printoptions(formatter={"float": "{: 0.3f}".format}, suppress=True)
    args.gpu = gpu
    if args.distributed:
        args.rank = args.rank * args.ngpus_per_node + gpu
        dist.init_process_group(
            backend=args.dist_backend, init_method=args.dist_url, world_size=args.world_size, rank=args.rank
        )
    torch.cuda.set_device(args.gpu)
    torch.backends.cudnn.benchmark = True
    args.test_mode = False
    if args.auto_resume and args.checkpoint is None:
        auto_ckpt = os.path.join(args.logdir, "model_latest.pt")
        if os.path.exists(auto_ckpt):
            args.checkpoint = auto_ckpt
            logging.info(f"Auto-resume enabled. Found checkpoint: {auto_ckpt}")
    loader = get_loader(args)
    print(args.rank, " gpu", args.gpu)
    if args.rank == 0:
        setup_default_logging()
        logging.info(f"Batch size is: {args.batch_size}, epochs: {args.max_epochs}")
        if args.use_wandb:
            if wandb is None:
                raise RuntimeError("--use_wandb was set but wandb is not installed in this environment")
            wandb.init(project=args.wandb_project, name=args.wandb_name, config=vars(args))
    inf_size = [args.roi_x, args.roi_y, args.roi_z]

    pretrained_dir = args.pretrained_dir
    model = SwinUNETR(
        img_size=(args.roi_x, args.roi_y, args.roi_z),
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        feature_size=args.feature_size,
        fusion_depths=(1, 1, 1, 1, 1, 1),
        drop_rate=0.0,
        attn_drop_rate=0.0,
        dropout_path_rate=args.dropout_path_rate,
        use_checkpoint=args.use_checkpoint,
        cross_attention_in_origin_view=args.cross_attention_in_origin_view,
    )

    if args.resume_ckpt:
        model_ckpt = torch.load(os.path.join(pretrained_dir, args.pretrained_model_name), map_location="cpu")
        model_dict = _extract_state_dict(model_ckpt)
        model_dict = _normalize_state_dict_keys(model_dict)
        model.load_state_dict(model_dict)
        logging.info("Use pretrained weights")

    if args.use_ssl_pretrained:
        try:
            model_ckpt = torch.load(os.path.join(pretrained_dir, args.pretrained_model_name), map_location="cpu")
            state_dict = _extract_state_dict(model_ckpt)
            state_dict = _normalize_state_dict_keys(state_dict)
            # We now load model weights, setting param `strict` to False, i.e.:
            # this load the encoder weights (Swin-ViT, SSL pre-trained), but leaves
            # the decoder weights untouched (CNN UNet decoder).
            model.load_state_dict(state_dict, strict=False)
            logging.info("Using pretrained self-supervised Swin UNETR backbone weights !")
        except ValueError:
            raise ValueError("Self-supervised pre-trained weights not available for" + str(args.model_name))

    if args.squared_dice:
        recon_loss = torch.nn.MSELoss()
    else:
        recon_loss = torch.nn.L1Loss()
    mutual_loss = torch.nn.MSELoss()

    model_inferer = partial(
        double_sliding_window_inference,
        roi_size=inf_size,
        sw_batch_size=args.sw_batch_size,
        predictor=model,
        overlap=args.infer_overlap,
    )

    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Total parameters count: {pytorch_total_params}")

    best_acc = float("inf")
    start_epoch = 0
    pending_optimizer_state = None
    pending_scheduler_state = None

    if args.checkpoint is not None:
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        from collections import OrderedDict

        new_state_dict = OrderedDict()
        for k, v in checkpoint["state_dict"].items():
            new_state_dict[k.replace("backbone.", "")] = v
        model.load_state_dict(new_state_dict, strict=False)
        if "optimizer" in checkpoint:
            pending_optimizer_state = checkpoint["optimizer"]
        if "scheduler" in checkpoint:
            pending_scheduler_state = checkpoint["scheduler"]
        if "epoch" in checkpoint:
            start_epoch = checkpoint["epoch"] + 1
        if "best_acc" in checkpoint:
            best_acc = checkpoint["best_acc"]
        logging.info("=> loaded checkpoint '{}' (epoch {}) (bestacc {})".format(args.checkpoint, start_epoch, best_acc))

    model.cuda(args.gpu)
    model_without_ddp = model
    if args.distributed:
        torch.cuda.set_device(args.gpu)
        if args.norm_name == "batch":
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model.cuda(args.gpu)
        model_without_ddp = model
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], output_device=args.gpu, broadcast_buffers=False, find_unused_parameters=True)

    # build optimizer with layer-wise lr decay (lrd)
    param_groups = optim_factory.param_groups_layer_decay(
        model_without_ddp,
        weight_decay=args.reg_weight,
        no_weight_decay_list=model_without_ddp.no_weight_decay(),
        layer_decay=args.layer_decay,
        verbose=False)
    if args.optim_name == "adam":
        optimizer = torch.optim.Adam(param_groups, lr=args.optim_lr)
    elif args.optim_name == "adamw":
        optimizer = torch.optim.AdamW(param_groups, lr=args.optim_lr)
    elif args.optim_name == "sgd":
        optimizer = torch.optim.SGD(param_groups,
                                    lr=args.optim_lr,
                                    momentum=args.momentum,
                                    nesterov=True)
    else:
        raise ValueError("Unsupported Optimization Procedure: " +
                         str(args.optim_name))

    if args.lrschedule == "warmup_cosine":
        scheduler = LinearWarmupCosineAnnealingLR(
            optimizer, warmup_epochs=args.warmup_epochs, max_epochs=args.max_epochs
        )
    elif args.lrschedule == "cosine_anneal":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs)
        if args.checkpoint is not None:
            scheduler.step(epoch=start_epoch)
    else:
        scheduler = None

    if pending_optimizer_state is not None:
        optimizer.load_state_dict(pending_optimizer_state)
    if pending_scheduler_state is not None and scheduler is not None:
        scheduler.load_state_dict(pending_scheduler_state)

    unsupervised_loader = None
    if args.unsupervised:
        unsupervised_loader = loader[2]
    accuracy = run_training(
        model=model,
        train_loader=loader[0],
        val_loader=loader[1],
        unsupervised_loader=unsupervised_loader,
        optimizer=optimizer,
        self_crit=recon_loss,
        mutual_crit=mutual_loss,
        acc_func=recon_loss,
        args=args,
        model_inferer=model_inferer,
        scheduler=scheduler,
        start_epoch=start_epoch,
        best_metric=best_acc,
    )
    if args.rank == 0 and args.use_wandb and wandb is not None:
        wandb.finish()
    return accuracy


if __name__ == "__main__":
    main()
