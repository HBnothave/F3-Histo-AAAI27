"""F3-Histo model: reconstruction branch + classification branch."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffusion import GaussianDiffusion, TimeEmbedding, UNet
from .dgfa import DGFA
from .tmm import TMM


class F3Histo(nn.Module):
    """Feature flow-aware temporal evolution dynamics framework."""

    def __init__(self, num_classes: int, in_ch: int = 3, base_ch: int = 64,
                 chan_dim: int = 512, time_dim: int = 256, timesteps: int = 1000,
                 k_steps: int = 10, feature_size: int = 7, gat_layers: int = 2,
                 gat_heads: int = 8, schedule: str = "cosine",
                 full_reverse: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.timesteps = timesteps
        self.k_steps = k_steps
        self.feature_size = feature_size
        self.full_reverse = full_reverse

        self.diffusion = GaussianDiffusion(timesteps, schedule)
        self.unet = UNet(in_ch=in_ch, base_ch=base_ch, time_dim=time_dim)
        self.time_emb = TimeEmbedding(time_dim)

        feat_ch = base_ch * 4  # deepest U-Net channel count for the default ch_mult
        self.proj = nn.Conv2d(feat_ch, chan_dim, 1)
        self.tmm = TMM(chan_dim, time_dim=time_dim)
        self.dgfa = DGFA(chan_dim, layers=gat_layers, heads=gat_heads)
        self.head = nn.Sequential(nn.LayerNorm(chan_dim), nn.Linear(chan_dim, num_classes))

        # timesteps used by the classification branch: evenly spaced, noisy -> clean
        t_ids = torch.linspace(timesteps - 1, 0, k_steps).round().long()
        self.register_buffer("t_ids", t_ids)
        self.dgfa.timestep_bias = nn.Parameter(torch.linspace(-0.5, 0.5, k_steps))

    # ---------------------------------------------------------------- helpers
    def _features(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        feat = self.unet.encode(x, t)
        feat = F.adaptive_avg_pool2d(feat, self.feature_size)
        feat = self.proj(feat)
        t_emb = self.time_emb(t)
        return self.tmm(feat, t_emb), t_emb

    def classify(self, x0: torch.Tensor, noise: torch.Tensor = None):
        """Multi-timestep feature extraction, TMM, DGFA and classification."""
        nodes, tembs = [], []
        for i, t_scalar in enumerate(self.t_ids):
            t = torch.full((x0.shape[0],), int(t_scalar), device=x0.device,
                           dtype=torch.long)
            if self.full_reverse:
                # one DDPM update towards x_0 keeps the chain causal
                eps = self.unet(x0, t)
                x_t = x0
                with torch.no_grad():
                    alpha = self.diffusion.sqrt_recip_alphas[t].view(-1, 1, 1, 1)
                    beta = self.diffusion.betas[t].view(-1, 1, 1, 1)
                    om = self.diffusion.sqrt_one_minus_ac[t].view(-1, 1, 1, 1)
                    x_t = alpha * (x0 - beta / om * eps)
            else:
                x_t = self.diffusion.q_sample(x0, t, noise)
            feat, t_emb = self._features(x_t, t)
            nodes.append(feat.flatten(2).mean(-1))  # (B, D)
            tembs.append(t_emb)
        nodes = torch.stack(nodes, dim=1)           # (B, K, D)
        agg, weights = self.dgfa(nodes, self.t_ids)
        return self.head(agg), weights

    def forward(self, x: torch.Tensor, t: torch.Tensor = None,
                noise: torch.Tensor = None, mode: str = "classify"):
        if mode == "recon":
            return self.diffusion.p_losses(self.unet, x, t)
        if mode == "eps":
            return self.unet(x, t)
        logits, weights = self.classify(x, noise)
        return logits, weights

    @torch.no_grad()
    def generate(self, n: int, device="cpu", num_steps: int = None) -> torch.Tensor:
        shape = (n, 3, self.feature_size * 32, self.feature_size * 32)
        return self.diffusion.sample(self.unet, shape, num_steps=num_steps, device=device)
