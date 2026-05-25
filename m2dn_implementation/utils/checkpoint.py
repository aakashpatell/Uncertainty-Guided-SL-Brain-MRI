import torch
import os


def save_checkpoint(state, checkpoint_dir, filename="last.pth"):
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, filename)
    torch.save(state, path)


def load_checkpoint(path, model, optimizer=None):
    if not os.path.exists(path):
        print(f"No checkpoint found at {path}")
        return 0

    checkpoint = torch.load(path)

    model.load_state_dict(checkpoint["model_state"])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    epoch = checkpoint["epoch"]
    print(f"Loaded checkpoint from epoch {epoch}")

    return epoch

