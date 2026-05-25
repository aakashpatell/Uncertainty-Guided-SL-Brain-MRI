import torch


class DiffusionScheduler:
    def __init__(
        self,
        timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        device="cuda"
    ):
        self.timesteps = timesteps
        self.device = device

        # Linear beta schedule
        self.beta = torch.linspace(beta_start, beta_end, timesteps).to(device)
        self.alpha = 1.0 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)

    def sample_timesteps(self, batch_size):
        return torch.randint(
            low=0,
            high=self.timesteps,
            size=(batch_size,),
            device=self.device
        )

    def get_alpha_bar(self, t):
        """
        t: [B]
        returns: [B,1,1,1]
        """
        return self.alpha_bar[t].view(-1, 1, 1, 1)

    def get_sqrt_terms(self, t):
        """
        returns sqrt(alpha_bar) and sqrt(1 - alpha_bar)
        """
        alpha_bar_t = self.get_alpha_bar(t)
        return torch.sqrt(alpha_bar_t), torch.sqrt(1 - alpha_bar_t)

