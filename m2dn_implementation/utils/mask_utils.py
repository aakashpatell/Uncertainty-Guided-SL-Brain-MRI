import torch


# =========================
# Mask Generation
# =========================
def generate_random_mask(batch_size, num_modalities=4, device="cpu"):
    """
    Generate random binary mask:
    0 = available
    1 = missing

    Avoid:
    - all 0 (nothing missing)
    - all 1 (everything missing)
    """
    mask = torch.randint(0, 2, (batch_size, num_modalities), device=device)

    # Fix edge cases
    for i in range(batch_size):
        if torch.all(mask[i] == 0) or torch.all(mask[i] == 1):
            idx = torch.randint(0, num_modalities, (1,))
            mask[i, idx] = 1 - mask[i, idx]

    return mask


# =========================
# Apply Noise to Missing Modalities
# =========================
def apply_mask_and_noise(x, mask):
    """
    x: [B, 4, H, W]
    mask: [B, 4]

    Returns:
    x_noisy: same shape, with noise in missing modalities
    """
    B, C, H, W = x.shape

    # Expand mask to spatial dims
    mask_expanded = mask[:, :, None, None]  # [B, 4, 1, 1]

    # Create Gaussian noise
    noise = torch.randn_like(x)

    # Apply:
    # missing (mask=1) → noise
    # available (mask=0) → original
    x_noisy = x * (1 - mask_expanded) + noise * mask_expanded

    return x_noisy


# =========================
# Add Diffusion Noise (timestep-based)
# =========================
def apply_diffusion_noise(x, mask, alpha_bar_t):
    """
    Apply DDPM-style noise ONLY to missing modalities

    x: [B, 4, H, W]
    mask: [B, 4]
    alpha_bar_t: scalar or [B]

    Returns:
    x_t
    """
    B, C, H, W = x.shape

    mask_expanded = mask[:, :, None, None]

    noise = torch.randn_like(x)

    # Standard diffusion formula:
    # x_t = sqrt(alpha_bar) * x + sqrt(1 - alpha_bar) * noise
    sqrt_alpha_bar = torch.sqrt(alpha_bar_t).view(-1, 1, 1, 1)
    sqrt_one_minus = torch.sqrt(1 - alpha_bar_t).view(-1, 1, 1, 1)

    x_t_missing = sqrt_alpha_bar * x + sqrt_one_minus * noise

    # Only apply to missing
    x_t = x * (1 - mask_expanded) + x_t_missing * mask_expanded

    return x_t