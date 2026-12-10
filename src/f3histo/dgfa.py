"""Dynamic graph feature aggregator (DGFA)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TimestepEncoder(nn.Module):
    """Learnable order-aware encoding of the diffusion timestep."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        half = dim // 2
        self.register_buffer("freqs", torch.exp(
            -math.log(10000) * torch.arange(half, dtype=torch.float32) / max(half - 1, 1)))
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t.float().unsqueeze(-1) * self.freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return self.proj(emb)


class GraphAttentionLayer(nn.Module):
    """Single-head-shared GAT layer evaluated on a batch of K-node graphs."""

    def __init__(self, dim: int, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.head_dim = dim // heads
        self.w_src = nn.Linear(dim, dim, bias=False)
        self.w_dst = nn.Linear(dim, dim, bias=False)
        self.att = nn.Parameter(torch.zeros(heads, 2 * self.head_dim))
        nn.init.xavier_uniform_(self.att)
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """x: (B, K, D); adj: (B, K, K) with adj[i, j] = edge i -> j."""
        b, k, _ = x.shape
        src = self.w_src(x).view(b, k, self.heads, self.head_dim)
        dst = self.w_dst(x).view(b, k, self.heads, self.head_dim)
        e_src = (src * self.att[:, :self.head_dim]).sum(-1)            # (B, K, H)
        e_dst = (dst * self.att[:, self.head_dim:]).sum(-1)            # (B, K, H)
        e = e_src.unsqueeze(2) + e_dst.unsqueeze(1)                    # (B, K, K, H)
        e = F.leaky_relu(e, 0.2).permute(0, 3, 1, 2)                   # (B, H, K, K)
        mask = (adj > 0).unsqueeze(1)
        e = e.masked_fill(~mask, float("-inf"))
        alpha = torch.softmax(e, dim=-1)
        alpha = torch.nan_to_num(alpha, nan=0.0)
        alpha = self.dropout(alpha)
        out = torch.matmul(alpha, src.permute(0, 2, 1, 3))         # (B, H, K, hd)
        out = out.permute(0, 2, 1, 3).reshape(b, k, -1)
        return self.norm(x + self.out(out))


class DGFA(nn.Module):
    """Graph attention aggregation of K timestep features.

    Edges combine temporal adjacency (t_k -> t_{k+1}) with a learnable
    cosine-similarity threshold theta, and the final readout learns how much
    each timestep contributes to the aggregated descriptor.
    """

    def __init__(self, dim: int, layers: int = 2, heads: int = 8,
                 dropout: float = 0.1, init_threshold: float = 0.5):
        super().__init__()
        self.time_enc = TimestepEncoder(dim)
        self.theta = nn.Parameter(torch.tensor(float(init_threshold)))
        self.layers = nn.ModuleList([GraphAttentionLayer(dim, heads, dropout)
                                     for _ in range(layers)])
        self.readout = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(),
                                     nn.Linear(dim // 2, 1))
        # prior: later timesteps (closer to x_0) are more informative
        self.timestep_bias = nn.Parameter(torch.linspace(-0.5, 0.5, 10))

    def _adjacency(self, nodes: torch.Tensor, k: int) -> torch.Tensor:
        norm = F.normalize(nodes, dim=-1)
        sim = torch.matmul(norm, norm.transpose(1, 2))              # (B, K, K)
        sim_edges = torch.sigmoid((sim - self.theta) * 10.0)
        temporal = torch.zeros(k, k, device=nodes.device, dtype=nodes.dtype)
        idx = torch.arange(k - 1, device=nodes.device)
        temporal[idx, idx + 1] = 1.0
        temporal[idx + 1, idx] = 1.0
        adj = sim_edges + temporal.unsqueeze(0) + torch.eye(
            k, device=nodes.device, dtype=nodes.dtype).unsqueeze(0)
        return adj

    def forward(self, nodes: torch.Tensor, t_ids: torch.Tensor):
        """nodes: (B, K, D) features; t_ids: (K,) diffusion timesteps."""
        k = nodes.shape[1]
        h = nodes + self.time_enc(t_ids).unsqueeze(0)
        adj = self._adjacency(h, k)
        for layer in self.layers:
            h = layer(h, adj)
        score = self.readout(h).squeeze(-1)                          # (B, K)
        if k == self.timestep_bias.numel():
            score = score + self.timestep_bias.unsqueeze(0)
        weights = torch.softmax(score, dim=-1)
        agg = torch.einsum("bk,bkd->bd", weights, h)
        return agg, weights
