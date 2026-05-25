import torch


def forward_diffusion(x, mask, scheduler, t):
    """
    x: [B,4,H,W]  (clean input)
    mask: [B,4]
    t: [B]

    Returns:
    x_t: noisy input
    noise: ground truth noise
    """

    B, C, H, W = x.shape

    # Get sqrt terms
    sqrt_alpha_bar, sqrt_one_minus = scheduler.get_sqrt_terms(t)

    # Generate noise
    noise = torch.randn_like(x)

    # Expand mask
    mask_exp = mask[:, :, None, None]  # [B,4,1,1]

    # Apply diffusion ONLY to missing modalities
    x_t_missing = (
        sqrt_alpha_bar * x +
        sqrt_one_minus * noise
    )

    # Combine
    x_t = x * (1 - mask_exp) + x_t_missing * mask_exp

    return x_t, noise

