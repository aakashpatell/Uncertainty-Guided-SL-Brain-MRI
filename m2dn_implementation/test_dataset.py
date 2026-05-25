
import torch
from torch.utils.data import DataLoader

from datasets.monai_dataset import BraTSSliceDataset
from datasets.transforms import ToTensor


def main():
    dataset = BraTSSliceDataset(
        root_dir="/DATA/storage/Group_16/dataset", 
        split="train",
        transform=ToTensor()
    )

    print(f"Total samples (slices): {len(dataset)}")

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=2,   # you can increase later
        pin_memory=True
    )

    for i, batch in enumerate(loader):
        print(f"\nBatch {i}")
        print("Shape:", batch.shape)  # Expected: [B, 4, H, W]
        print("Dtype:", batch.dtype)
        print("Min:", batch.min().item(), "Max:", batch.max().item())
        print("Mean:", batch.mean().item())

        # visualize first sample (optional)
        sample = batch[0]  # [4, H, W]

        import matplotlib.pyplot as plt

        titles = ["T1", "T2", "FLAIR", "T1CE"]
        fig, axes = plt.subplots(1, 4, figsize=(12, 3))

        for j in range(4):
            axes[j].imshow(sample[j].cpu().numpy(), cmap="gray")
            axes[j].set_title(titles[j])
            axes[j].axis("off")

        plt.tight_layout()
        plt.show()

        break  # only check one batch


if __name__ == "__main__":
    main()

