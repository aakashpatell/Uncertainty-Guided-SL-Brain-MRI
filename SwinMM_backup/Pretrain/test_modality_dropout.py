import torch
import sys
import gc

class DummyArgs:
    roi_x, roi_y, roi_z = 96, 96, 96
    sw_batch_size = 2
    use_normal_dataset = True
    distributed = False
    nouse_multi_epochs_loader = True
    batch_size = 1
    workers = 0
    a_min = 0.0
    a_max = 1.0
    b_min = 0.0
    b_max = 1.0

from utils.data_utils import get_loader

try:
    args = DummyArgs()
    loader, _ = get_loader(args)
    
    for batch in loader:
        corrupted_image = batch["image"]
        clean_target = batch["label_reconstruction"]
        
        print("Shapes -> Corrupted:", corrupted_image.shape, "Clean:", clean_target.shape)
        
        # Check channel sums to verify some channels in corrupted are purely zero
        for sample_idx in range(corrupted_image.shape[0]):
            print(f"\n--- sample {sample_idx} ---")
            for c in range(4):
                corr_sum = corrupted_image[sample_idx, c].sum().item()
                clean_sum = clean_target[sample_idx, c].sum().item()
                
                status = "DROPPED" if corr_sum == 0.0 and clean_sum != 0.0 else "KEPT"
                print(f"Channel {c} [{status}]: corrupted_sum={corr_sum:.2f}, clean_sum={clean_sum:.2f}")
                
        break # Just need 1 batch
except Exception as e:
    print("Test failed:", e)

