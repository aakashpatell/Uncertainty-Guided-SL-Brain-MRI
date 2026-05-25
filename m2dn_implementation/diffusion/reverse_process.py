import torch
from tqdm import tqdm
import time

def reverse_diffusion(model, x, mask, scheduler, device):
    """
    DDPM Reverse Step for M2DN
    """
    model.eval()

    B, C, H, W = x.shape
    mask_exp = mask[:, :, None, None]

    # Initialize missing modalities with pure noise
    noise = torch.randn_like(x)
    x_known = x.clone()

    x_t = x * (1 - mask_exp) + noise * mask_exp

    start_time = time.time()
    T = scheduler.timesteps

    for t in tqdm(reversed(range(T)), desc="Reverse Diffusion"):
        t_batch = torch.full((B,), t, device=device, dtype=torch.long)

        with torch.no_grad():
            pred = model(x_t, t_batch, mask)

        # Standard DDPM reverse step
        alpha = scheduler.alpha[t]
        alpha_bar = scheduler.alpha_bar[t]
        
        # Determine if we add noise
        if t > 0:
            z = torch.randn_like(x)
        else:
            z = torch.zeros_like(x)

        # The model predicts the CLEAN image (x0) and we use it to calculate the previous step
        # Reverse sampling formula where model predicts x0:
        # mu = sqrt(alpha_bar_prev)*beta / (1-alpha_bar) * pred_x0 + 
        #      sqrt(alpha)*(1-alpha_bar_prev) / (1-alpha_bar) * x_t
        
        # Wait, if `pred` is predicting the *clean image* (as noted in original code), we use:
        # x_{t-1} = (sqrt(alpha_bar_prev)*beta_t / (1 - alpha_bar_t)) * pred + 
        #           (sqrt(alpha_t)*(1 - alpha_bar_prev) / (1 - alpha_bar_t)) * x_t + sigma * z
        
        # But a simpler and common implementation is just interpreting it like:
        # predict noise -> e_theta = (x_t - sqrt(alpha_bar) * x0) / sqrt(1 - alpha_bar)
        # Using that noise:
        # x_{t-1} = (1/sqrt(alpha)) * (x_t - (1-alpha)/sqrt(1-alpha_bar) * e_theta) + sigma * z
        
        # Here pred is x0.
        if t > 0:
            alpha_bar_prev = scheduler.alpha_bar[t-1]
        else:
            alpha_bar_prev = torch.tensor(1.0, device=device)
            
        beta_t = 1 - alpha

        model_mean = (
            torch.sqrt(alpha_bar_prev) * beta_t / (1 - alpha_bar) * pred +
            torch.sqrt(alpha) * (1 - alpha_bar_prev) / (1 - alpha_bar) * x_t
        )
        
        # Variance = beta_t (or a matched schedule)
        sigma = torch.sqrt(beta_t)
        
        x_t_prev = model_mean + sigma * z
        
        # Keep known modalities fixed! (Data consistency step)
        x_t = x_known * (1 - mask_exp) + x_t_prev * mask_exp

    total_time = time.time() - start_time
    print(f"\nTotal reverse diffusion time: {total_time:.2f} sec")
    
    return x_t
