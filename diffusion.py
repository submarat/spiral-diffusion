"""DDPM noise schedule and forward/reverse process math, shared by train.py and sample.py."""
import torch


class DDPMSchedule:
    def __init__(self, timesteps: int = 200, beta_start: float = 1e-4, beta_end: float = 0.02, device="cpu"):
        self.T = timesteps
        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.alpha_bars_prev = torch.cat([torch.ones(1, device=device), self.alpha_bars[:-1]])
        # posterior variance for x_{t-1} | x_t, x_0
        self.posterior_var = self.betas * (1.0 - self.alpha_bars_prev) / (1.0 - self.alpha_bars)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Forward process: sample x_t given x_0 in closed form."""
        sqrt_ab = self.alpha_bars[t].sqrt()[:, None]
        sqrt_1mab = (1 - self.alpha_bars[t]).sqrt()[:, None]
        return sqrt_ab * x0 + sqrt_1mab * noise

    @torch.no_grad()
    def p_sample_step(self, model, x_t: torch.Tensor, t: int) -> torch.Tensor:
        """One reverse step: x_t -> x_{t-1} using the model's noise prediction."""
        device = x_t.device
        t_batch = torch.full((x_t.shape[0],), t, device=device, dtype=torch.long)
        eps_theta = model(x_t, t_batch)

        alpha_t = self.alphas[t]
        alpha_bar_t = self.alpha_bars[t]
        beta_t = self.betas[t]

        mean = (1.0 / alpha_t.sqrt()) * (x_t - (beta_t / (1 - alpha_bar_t).sqrt()) * eps_theta)

        if t > 0:
            noise = torch.randn_like(x_t)
            var = self.posterior_var[t]
            return mean + var.sqrt() * noise
        return mean

    @torch.no_grad()
    def p_sample_step_deterministic(self, model, x_t: torch.Tensor, t: int) -> torch.Tensor:
        """DDIM step with eta=0: same trained epsilon model, but no stochastic noise
        is injected at any timestep. x_{t-1} is a deterministic function of x_t.
        """
        device = x_t.device
        t_batch = torch.full((x_t.shape[0],), t, device=device, dtype=torch.long)
        eps_theta = model(x_t, t_batch)

        alpha_bar_t = self.alpha_bars[t]
        alpha_bar_prev = self.alpha_bars[t - 1] if t > 0 else torch.tensor(1.0, device=device)

        x0_pred = (x_t - (1 - alpha_bar_t).sqrt() * eps_theta) / alpha_bar_t.sqrt()
        return alpha_bar_prev.sqrt() * x0_pred + (1 - alpha_bar_prev).sqrt() * eps_theta
