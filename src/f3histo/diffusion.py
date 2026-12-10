"""Gaussian diffusion utilities and the U-Net backbone."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _valid_groups(groups: int, *chans: int) -> int:
    """Largest divisor of ``groups`` that divides every given channel count."""
    g = max(1, groups)
    for ch in chans:
        while g > 1 and ch % g != 0:
            g //= 2
    return g


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule of Nichol and Dhariwal (2021)."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64) / timesteps
    alphas_cumprod = torch.cos((x + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.9999).float()


def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4,
                         beta_end: float = 2e-2) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps)


class GaussianDiffusion(nn.Module):
    """Forward process, noise prediction and ancestral sampling."""

    def __init__(self, timesteps: int = 1000, schedule: str = "cosine"):
        super().__init__()
        self.timesteps = timesteps
        if schedule == "cosine":
            betas = cosine_beta_schedule(timesteps)
        elif schedule == "linear":
            betas = linear_beta_schedule(timesteps)
        else:
            raise ValueError(f"unknown schedule: {schedule}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_ac", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        posterior_var = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_var.clamp(min=1e-20))

    def _extract(self, arr: torch.Tensor, t: torch.Tensor, ndim: int) -> torch.Tensor:
        out = arr.gather(0, t)
        return out.reshape(-1, *([1] * (ndim - 1)))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor = None) -> torch.Tensor:
        """Sample x_t from x_0 at timestep t."""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ac = self._extract(self.sqrt_alphas_cumprod, t, x0.dim())
        sqrt_om = self._extract(self.sqrt_one_minus_ac, t, x0.dim())
        return sqrt_ac * x0 + sqrt_om * noise

    def p_losses(self, model, x0: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        eps = model(x_t, t)
        return F.mse_loss(eps, noise)

    @torch.no_grad()
    def sample(self, model, shape, num_steps: int = None,
               classes: torch.Tensor = None, device="cpu") -> torch.Tensor:
        """Ancestral sampling from x_T to x_0."""
        num_steps = num_steps or self.timesteps
        x = torch.randn(shape, device=device)
        for i in reversed(range(num_steps)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            eps = model(x, t, classes) if classes is not None else model(x, t)
            alpha = self._extract(self.sqrt_recip_alphas, t, x.dim())
            beta = self._extract(self.betas, t, x.dim())
            sqrt_om = self._extract(self.sqrt_one_minus_ac, t, x.dim())
            mean = alpha * (x - beta / sqrt_om * eps)
            if i > 0:
                var = self._extract(self.posterior_variance, t, x.dim())
                x = mean + torch.sqrt(var) * torch.randn_like(x)
            else:
                x = mean
        return x.clamp(-1.0, 1.0)


class TimeEmbedding(nn.Module):
    """Sinusoidal timestep embedding followed by a two-layer MLP."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        half = dim // 2
        self.register_buffer("freqs", torch.exp(
            -math.log(10000) * torch.arange(half, dtype=torch.float32)
            / max(half - 1, 1)))
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(),
                                 nn.Linear(dim * 4, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t.float().unsqueeze(1) * self.freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if emb.shape[1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[1]))
        return self.mlp(emb)


class ResBlock(nn.Module):
    """Group-norm residual block with additive timestep conditioning."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, groups: int = 32):
        super().__init__()
        g1 = _valid_groups(groups, in_ch)
        g2 = _valid_groups(groups, out_ch)
        self.norm1 = nn.GroupNorm(g1, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(g2, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_mlp(t_emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """Small U-Net operating on 224x224 patches.

    ``encode`` returns the deepest multi-scale feature map, which the
    classification branch reads at several diffusion timesteps.
    """

    def __init__(self, in_ch: int = 3, base_ch: int = 64, time_dim: int = 256,
                 ch_mult=(1, 2, 4), num_res: int = 1, groups: int = 32):
        super().__init__()
        self.time_dim = time_dim
        self.time_emb = TimeEmbedding(time_dim)
        self.in_conv = nn.Conv2d(in_ch, base_ch, 3, padding=1)

        chans = [base_ch * m for m in ch_mult]
        self.down = nn.ModuleList()
        prev = base_ch
        for i, ch in enumerate(chans):
            blocks = nn.ModuleList(
                [ResBlock(prev if j == 0 else ch, ch, time_dim, groups)
                 for j in range(num_res)])
            self.down.append(nn.ModuleDict({
                "blocks": blocks,
                "pool": nn.AvgPool2d(2) if i < len(chans) - 1 else nn.Identity()}))
            prev = ch

        self.mid = ResBlock(chans[-1], chans[-1], time_dim, groups)

        self.up = nn.ModuleList()
        for i in reversed(range(len(chans))):
            up_ch = chans[i - 1] if i > 0 else base_ch
            cin = up_ch + chans[i]  # concatenation with the matching skip
            self.up.append(nn.ModuleDict({
                "conv": nn.ConvTranspose2d(chans[i], up_ch, 4, stride=2, padding=1),
                "blocks": nn.ModuleList(
                    [ResBlock(cin if j == 0 else up_ch, up_ch, time_dim, groups)
                     for j in range(num_res)])}))
        g = _valid_groups(groups, base_ch)
        self.out_norm = nn.GroupNorm(g, base_ch)
        self.out_conv = nn.Conv2d(base_ch, in_ch, 3, padding=1)

    def encode(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_emb(t)
        h = self.in_conv(x)
        for stage in self.down:
            for blk in stage["blocks"]:
                h = blk(h, t_emb)
            h = stage["pool"](h)
        return self.mid(h, t_emb)

    def forward(self, x: torch.Tensor, t: torch.Tensor,
                classes: torch.Tensor = None) -> torch.Tensor:
        t_emb = self.time_emb(t)
        h = self.in_conv(x)
        skips = []
        for stage in self.down:
            for blk in stage["blocks"]:
                h = blk(h, t_emb)
            skips.append(h)
            h = stage["pool"](h)
        h = self.mid(h, t_emb)
        for i, stage in enumerate(self.up):
            h = stage["conv"](h)
            skip = skips[-1 - i]
            if h.shape[-2:] != skip.shape[-2:]:
                h = F.interpolate(h, size=skip.shape[-2:], mode="nearest")
            h = torch.cat([h, skip], dim=1)
            for blk in stage["blocks"]:
                h = blk(h, t_emb)
        return self.out_conv(F.silu(self.out_norm(h)))
