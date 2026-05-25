import numpy as np
import imageio
import matplotlib.pyplot as plt


# --------------------------------------------------
# Utility: normalize image for visualization
# --------------------------------------------------
def normalize(img):
    return (img - img.min()) / (img.max() - img.min() + 1e-8)


# --------------------------------------------------
# 1. GIF: scroll through slices (single modality)
# --------------------------------------------------
def save_gif(volume, save_path="volume.gif", modality=1, fps=5):
    """
    volume: [4, D, H, W]
    modality: 0=T1, 1=T2, 2=FLAIR, 3=T1CE
    """

    frames = []
    D = volume.shape[1]

    for i in range(D):
        img = normalize(volume[modality, i])

        fig, ax = plt.subplots()
        ax.imshow(img, cmap="gray")
        ax.set_title(f"Modality {modality} | Slice {i}")
        ax.axis("off")

        fig.canvas.draw()

        frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        frame = frame.reshape(fig.canvas.get_width_height()[::-1] + (3,))

        frames.append(frame)
        plt.close(fig)

    imageio.mimsave(save_path, frames, fps=fps)
    print(f"[✓] Saved GIF: {save_path}")


# --------------------------------------------------
# 2. GT vs Prediction GIF
# --------------------------------------------------
def compare_gif(gt_volume, pred_volume, save_path="comparison.gif", modality=1, fps=5):
    """
    Shows GT vs Prediction side-by-side
    """

    frames = []
    D = gt_volume.shape[1]

    for i in range(D):
        gt = normalize(gt_volume[modality, i])
        pred = normalize(pred_volume[modality, i])

        fig, axes = plt.subplots(1, 2, figsize=(6, 3))

        axes[0].imshow(gt, cmap="gray")
        axes[0].set_title(f"GT | Slice {i}")
        axes[0].axis("off")

        axes[1].imshow(pred, cmap="gray")
        axes[1].set_title(f"Pred | Slice {i}")
        axes[1].axis("off")

        fig.canvas.draw()

        frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        frame = frame.reshape(fig.canvas.get_width_height()[::-1] + (3,))

        frames.append(frame)
        plt.close(fig)

    imageio.mimsave(save_path, frames, fps=fps)
    print(f"[✓] Saved comparison GIF: {save_path}")


# --------------------------------------------------
# 3. MIP (Max Intensity Projection)
# --------------------------------------------------
def save_mip(volume, save_path="mip.png"):
    """
    volume: [4, D, H, W]
    Creates 3D-like projection
    """

    mip = np.max(volume, axis=1)  # [4, H, W]

    titles = ["T1", "T2", "FLAIR", "T1CE"]

    fig, axes = plt.subplots(1, 4, figsize=(12, 4))

    for i in range(4):
        img = normalize(mip[i])
        axes[i].imshow(img, cmap="gray")
        axes[i].set_title(titles[i])
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    print(f"[✓] Saved MIP: {save_path}")


# --------------------------------------------------
# 4. Single slice comparison grid (GT vs Pred)
# --------------------------------------------------
def save_slice_grid(gt_volume, pred_volume, slice_idx, save_path="slice_grid.png"):
    """
    Shows all modalities for a single slice
    """

    titles = ["T1", "T2", "FLAIR", "T1CE"]

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))

    for i in range(4):
        gt = normalize(gt_volume[i, slice_idx])
        pred = normalize(pred_volume[i, slice_idx])

        axes[0, i].imshow(gt, cmap="gray")
        axes[0, i].set_title(f"GT {titles[i]}")
        axes[0, i].axis("off")

        axes[1, i].imshow(pred, cmap="gray")
        axes[1, i].set_title(f"Pred {titles[i]}")
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

    print(f"[✓] Saved slice grid: {save_path}")