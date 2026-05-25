import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from monai import data, transforms
from monai.data import load_decathlon_datalist

from models import SwinUNETR
from utils.data_utils import RandDropModalitiesd
from utils import view_ops


def _extract_state_dict(ckpt_obj):
    if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj:
        return ckpt_obj["state_dict"]
    if isinstance(ckpt_obj, dict):
        return ckpt_obj
    raise ValueError("Unsupported checkpoint format")


def _normalize_state_dict_keys(state_dict):
    normalized = dict(state_dict)
    if not normalized:
        raise ValueError("Empty state dict")
    first_key = list(normalized.keys())[0]
    if first_key.startswith("module."):
        normalized = {k.replace("module.", ""): v for k, v in normalized.items()}
    first_key = list(normalized.keys())[0]
    if "swin_vit" in first_key:
        normalized = {k.replace("swin_vit", "swinViT"): v for k, v in normalized.items()}
    return normalized


def build_val_dataset(args):
    datalist_json = os.path.join(args.data_dir, args.json_list)
    val_transform = transforms.Compose(
        [
            transforms.LoadImaged(keys=["image"]),
            transforms.Orientationd(keys=["image"], axcodes="RAS"),
            transforms.ScaleIntensityRanged(
                keys=["image"],
                a_min=args.a_min,
                a_max=args.a_max,
                b_min=args.b_min,
                b_max=args.b_max,
                clip=True,
            ),
            transforms.SpatialPadd(keys=["image"], spatial_size=(args.roi_x, args.roi_y, args.roi_z)),
            transforms.CenterSpatialCropd(keys=["image"], roi_size=(args.roi_x, args.roi_y, args.roi_z)),
            RandDropModalitiesd(keys=["image"], prob=args.val_drop_prob),
            transforms.ToTensord(keys=["image", "label_reconstruction"]),
        ]
    )

    datalist_full = load_decathlon_datalist(datalist_json, True, "validation", base_dir=args.data_dir)
    datalist = [{"image": item["image"]} for item in datalist_full]
    return data.Dataset(data=datalist, transform=val_transform)


def build_model(args, device):
    model = SwinUNETR(
        img_size=(args.roi_x, args.roi_y, args.roi_z),
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        feature_size=args.feature_size,
        fusion_depths=(1, 1, 1, 1, 1, 1),
        drop_rate=0.0,
        attn_drop_rate=0.0,
        dropout_path_rate=0.0,
        use_checkpoint=args.use_checkpoint,
        cross_attention_in_origin_view=False,
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state_dict = _normalize_state_dict_keys(_extract_state_dict(ckpt))
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model


def save_grid(input_vol, target_vol, recon_vol, out_png):
    channels = input_vol.shape[0]
    z = input_vol.shape[-1] // 2

    fig, axes = plt.subplots(channels, 3, figsize=(10, 3 * channels))
    if channels == 1:
        axes = np.expand_dims(axes, axis=0)

    for c in range(channels):
        inp = input_vol[c, :, :, z]
        tgt = target_vol[c, :, :, z]
        rec = recon_vol[c, :, :, z]

        vmin = float(min(inp.min(), tgt.min(), rec.min()))
        vmax = float(max(inp.max(), tgt.max(), rec.max()))

        axes[c, 0].imshow(inp, cmap="gray", vmin=vmin, vmax=vmax)
        axes[c, 0].set_title(f"ch{c} input (dropped)")
        axes[c, 1].imshow(tgt, cmap="gray", vmin=vmin, vmax=vmax)
        axes[c, 1].set_title(f"ch{c} target")
        axes[c, 2].imshow(rec, cmap="gray", vmin=vmin, vmax=vmax)
        axes[c, 2].set_title(f"ch{c} recon")

        for j in range(3):
            axes[c, j].axis("off")

    plt.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualize WORD reconstruction from checkpoint")
    parser.add_argument("--checkpoint", type=str, default="./runs/brats_recon_full/model_latest.pt")
    parser.add_argument("--data_dir", type=str, default="/DATA/storage/Group_16/SwinMM/Pretrain/jsons")
    parser.add_argument("--json_list", type=str, default="dataset_BraTS.json")
    parser.add_argument("--sample_idx", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default="./outputs/recon_viz")
    parser.add_argument("--val_drop_prob", type=float, default=1.0)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])

    parser.add_argument("--in_channels", type=int, default=4)
    parser.add_argument("--out_channels", type=int, default=4)
    parser.add_argument("--feature_size", type=int, default=48)
    parser.add_argument("--roi_x", type=int, default=96)
    parser.add_argument("--roi_y", type=int, default=96)
    parser.add_argument("--roi_z", type=int, default=96)
    parser.add_argument("--a_min", type=float, default=-1000.0)
    parser.add_argument("--a_max", type=float, default=1000.0)
    parser.add_argument("--b_min", type=float, default=0.0)
    parser.add_argument("--b_max", type=float, default=1.0)
    parser.add_argument("--use_checkpoint", action="store_true")

    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")

    os.makedirs(args.out_dir, exist_ok=True)
    dataset = build_val_dataset(args)
    if args.sample_idx < 0 or args.sample_idx >= len(dataset):
        raise IndexError(f"sample_idx {args.sample_idx} out of range [0, {len(dataset)-1}]")

    sample = dataset[args.sample_idx]
    data_in = sample["image"].unsqueeze(0).to(device)
    target = sample["label_reconstruction"].unsqueeze(0).to(device)

    model = build_model(args, device)

    with torch.no_grad():
        data_list, view_list = view_ops.permute_rand(data_in)
        output1, output2 = model(data_list[0], data_list[1], view_list)
        out_list = view_ops.permute_inverse([output1, output2], view_list)
        recon = (out_list[0] + out_list[1]) / 2.0

    mae = torch.mean(torch.abs(recon - target)).item()
    mse = torch.mean((recon - target) ** 2).item()

    inp_np = data_in[0].detach().cpu().numpy()
    tgt_np = target[0].detach().cpu().numpy()
    rec_np = recon[0].detach().cpu().numpy()

    out_png = str(Path(args.out_dir) / f"sample_{args.sample_idx:04d}_axial_mid.png")
    save_grid(inp_np, tgt_np, rec_np, out_png)

    print(f"Saved: {out_png}")
    print(f"MAE: {mae:.6f}")
    print(f"MSE: {mse:.6f}")


if __name__ == "__main__":
    main()
