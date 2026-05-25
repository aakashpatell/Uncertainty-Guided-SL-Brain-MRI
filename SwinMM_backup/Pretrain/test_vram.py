import torch
import gc
from models.ssl_head import SSLHead

def test_vram_limits():
    device = torch.device('cuda:0')
    print("Testing SwinMM VRAM limits on:", torch.cuda.get_device_name(device))

    class DummyArgs:
        spatial_dims = 3
        in_channels = 4
        feature_size = 48
        use_checkpoint = True
        drop_rate = 0.0
        attn_drop_rate = 0.0
        dropout_path_rate = 0.0

    args = DummyArgs()
    
    # Needs to match 'vae' or 'deconv' based on the ssl_head.py logic
    try:
        model = SSLHead(args=args, upsample="vae", dim=768).to(device)
        model.train()
        print("Model generated successfully on GPU.")
    except Exception as e:
        print("Model initialization failed:", e)
        return

    test_configs = [
        (64, 1, 2), 
        (96, 1, 2),
        (128, 1, 2),
        (64, 2, 2)
    ]
    
    scaler = torch.cuda.amp.GradScaler()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Simplified mock loss
    def dummy_loss(out_tuple, target):
        x_rot, x_contrastive, x_rec = out_tuple
        return torch.sum(x_rec)

    for config in test_configs:
        roi, b, sw_b = config
        print(f"\n--- Testing Config: ROI {roi}, batch {b}, sw_batch {sw_b} ---")
        
        try:
            gc.collect()
            torch.cuda.empty_cache()
            
            dummy_input = torch.randn(b, sw_b, 4, roi, roi, roi, device=device)
            
            with torch.cuda.amp.autocast():
                step_loss = 0
                for step in range(b):
                    x_i = dummy_input[step]
                    # Model returns tuple: x_rot, x_contrastive, x_rec
                    model_output = model(x_i)
                    loss = dummy_loss(model_output, x_i) 
                    step_loss += loss
            
            scaler.scale(step_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            
            max_mem = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            print(f"SUCCESS: Peak VRAM used: {max_mem:.2f} GB")
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"FAILED (OOM): VRAM crashed at ROI {roi} batch {b}")
                for p in model.parameters():
                    if p.grad is not None:
                        del p.grad
                torch.cuda.empty_cache()
            else:
                print("Error:", e)
                break

if __name__ == '__main__':
    test_vram_limits()
