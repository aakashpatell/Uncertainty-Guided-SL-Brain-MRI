import numpy as np
import csv
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def normalize(img):
    return (img - img.min()) / (img.max() - img.min() + 1e-8)


def compute_slice_metrics(gt_slice, pred_slice):
    gt = normalize(gt_slice.astype(np.float32))
    pred = normalize(pred_slice.astype(np.float32))

    psnr = peak_signal_noise_ratio(gt, pred, data_range=1.0)
    ssim = structural_similarity(gt, pred, data_range=1.0)
    l1_loss = np.mean(np.abs(gt - pred))
    l2_loss = np.mean((gt - pred)**2)

    return psnr, ssim, l1_loss, l2_loss


def compute_psnr_ssim(gt_volume, pred_volume, mask):
    modalities = ["T1", "T2", "FLAIR", "T1CE"]
    results = {}

    for m in range(4):
        # We calculate metrics for all modalities including known ones
        psnr_list = []
        ssim_list = []
        l1_list = []
        l2_list = []

        for d in range(gt_volume.shape[1]):
            psnr, ssim, l1, l2 = compute_slice_metrics(
                gt_volume[m, d],
                pred_volume[m, d]
            )
            psnr_list.append(psnr)
            ssim_list.append(ssim)
            l1_list.append(l1)
            l2_list.append(l2)

        results[modalities[m]] = {
            "PSNR": float(np.mean(psnr_list)),
            "SSIM": float(np.mean(ssim_list)),
            "L1": float(np.mean(l1_list)),
            "L2": float(np.mean(l2_list))
        }

    return results


def print_results(results, title="Results"):
    print(f"\n {title}")
    print("-" * 60)
    for mod, vals in results.items():
        print(f"{mod:6s} → PSNR: {vals['PSNR']:.2f} | SSIM: {vals['SSIM']:.4f} | L1: {vals['L1']:.4f} | L2: {vals['L2']:.4f}")
    print("-" * 60)


def average_results(all_results):
    modalities = ["T1", "T2", "FLAIR", "T1CE"]
    avg = {}

    for mod in modalities:
        psnr_vals, ssim_vals, l1_vals, l2_vals = [], [], [], []

        for res in all_results:
            if mod in res:
                psnr_vals.append(res[mod]["PSNR"])
                ssim_vals.append(res[mod]["SSIM"])
                l1_vals.append(res[mod]["L1"])
                l2_vals.append(res[mod]["L2"])

        if len(psnr_vals) > 0:
            avg[mod] = {
                "PSNR": float(np.mean(psnr_vals)),
                "SSIM": float(np.mean(ssim_vals)),
                "L1": float(np.mean(l1_vals)),
                "L2": float(np.mean(l2_vals))
            }

    return avg


# --------------------------------------------------
# Save CSV (for report)
# --------------------------------------------------
def save_csv(all_results, avg_results, save_path):
    with open(save_path, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow(["Case", "Modality", "PSNR", "SSIM", "L1", "L2"])

        # per-case
        for i, res in enumerate(all_results):
            for mod, vals in res.items():
                writer.writerow([f"case_{i}", mod, vals["PSNR"], vals["SSIM"], vals["L1"], vals["L2"]])

        # average
        writer.writerow([])
        writer.writerow(["Average Results"])

        for mod, vals in avg_results.items():
            writer.writerow(["AVG", mod, vals["PSNR"], vals["SSIM"], vals["L1"], vals["L2"]])

    print(f"CSV saved: {save_path}")


# --------------------------------------------------
# Pretty table (for report copy-paste)
# --------------------------------------------------
def print_table(avg_results):
    print("\n Table (Report Format)")
    print("-" * 60)
    print(f"{'Modality':<10} {'PSNR':<10} {'SSIM':<10} {'L1':<10} {'L2':<10}")
    print("-" * 60)

    for mod, vals in avg_results.items():
        print(f"{mod:<10} {vals['PSNR']:<10.2f} {vals['SSIM']:<10.4f} {vals['L1']:<10.4f} {vals['L2']:<10.4f}")

    print("-" * 60)


# --------------------------------------------------
# Save metric plot
# --------------------------------------------------
def plot_metrics(avg_results, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import os

    mods = list(avg_results.keys())
    psnr = [avg_results[m]["PSNR"] for m in mods]
    ssim = [avg_results[m]["SSIM"] for m in mods]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    x = np.arange(len(mods))
    width = 0.35

    color1 = 'tab:blue'
    ax1.set_xlabel('Modality')
    ax1.set_ylabel('PSNR', color=color1)
    ax1.bar(x - width/2, psnr, width, color=color1, label='PSNR')
    ax1.tick_params(axis='y', labelcolor=color1)

    ax2 = ax1.twinx()
    color2 = 'tab:red'
    ax2.set_ylabel('SSIM', color=color2)
    ax2.bar(x + width/2, ssim, width, color=color2, label='SSIM')
    ax2.tick_params(axis='y', labelcolor=color2)

    plt.xticks(x, mods)
    fig.tight_layout()

    plt.title("Average PSNR and SSIM across Validation Cases")
    save_path = os.path.join(output_dir, "metrics_plot.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Metrics plot saved: {save_path}")