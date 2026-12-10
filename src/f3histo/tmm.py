"""Timestep-modulated Mamba-style block (TMM)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthSeparableConv(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)
        self.pw = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(F.silu(self.dw(x)))


class DilatedConv(nn.Module):
    def __init__(self, dim: int, dilation: int = 2):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 3, padding=dilation,
                            dilation=dilation, groups=dim)
        self.pw = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(F.silu(self.dw(x)))


class TMSSM(nn.Module):
    """Selective state space scan whose step size is modulated by the timestep.

    The recurrence follows Eq. (4)-(6) of the paper:
        delta' = softplus(Linear(delta) + W_t e_t)
        dA     = exp(delta' * A),  dB = delta' * B
        z_{i+1} = dA_i z_i + dB_i u_i,  y_i = C_i z_i + D u_i
    """

    def __init__(self, d_model: int, d_state: int = 8, d_conv: int = 4,
                 expand: int = 2, dt_rank: int = None, time_dim: int = 256):
        super().__init__()
        d_inner = int(expand * d_model)
        self.d_inner = d_inner
        self.d_state = d_state
        dt_rank = dt_rank or max(1, d_inner // 16)

        self.in_proj = nn.Linear(d_model, 2 * d_inner)
        self.conv1d = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner,
                              padding=d_conv - 1)
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state)
        self.dt_proj = nn.Linear(dt_rank, d_inner)  # bias initialised below
        self.time_proj = nn.Linear(time_dim, d_inner)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1,
                                                         dtype=torch.float32)
                                            .repeat(d_inner, 1)))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model)

        # delta bias so that softplus(delta) starts around 0.1
        with torch.no_grad():
            self.dt_proj.bias.uniform_(-4.0, -2.0)

    def forward(self, u: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """u: (B, L, D); t_emb: (B, time_dim)."""
        b, l, _ = u.shape
        x, z = self.in_proj(u).chunk(2, dim=-1)
        x = self.conv1d(x.transpose(1, 2)).transpose(1, 2)[:, :l]
        x = F.silu(x)

        dt_rank_proj = self.x_proj(x)
        dt, b_mat, c_mat = torch.split(
            dt_rank_proj, [self.dt_proj.in_features, self.d_state, self.d_state],
            dim=-1)
        delta = F.softplus(self.dt_proj(dt) + self.time_proj(t_emb).unsqueeze(1))

        a = -torch.exp(self.A_log)                        # (d_inner, d_state)
        d_a = torch.exp(delta.unsqueeze(-1) * a)           # (B, L, d_inner, d_state)
        d_b = delta.unsqueeze(-1) * b_mat.unsqueeze(2)

        state = x.new_zeros(b, self.d_inner, self.d_state)
        outputs = []
        for i in range(l):
            state = d_a[:, i] * state + d_b[:, i] * x[:, i].unsqueeze(-1)
            outputs.append((state * c_mat[:, i].unsqueeze(1)).sum(-1))
        y = torch.stack(outputs, dim=1) + self.D * x
        y = y * F.silu(z)
        return self.out_proj(y)


class TMM(nn.Module):
    """Local multi-scale convolution followed by timestep-modulated scanning."""

    def __init__(self, dim: int, time_dim: int = 256, d_state: int = 8,
                 use_ssm: bool = True):
        super().__init__()
        self.dsc = DepthSeparableConv(dim)
        self.dilated = DilatedConv(dim, dilation=2)
        self.norm = nn.GroupNorm(1, dim)
        self.use_ssm = use_ssm
        self.ssm = TMSSM(dim, d_state=d_state, time_dim=time_dim)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, f: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """f: (B, D, H, W) -> (B, D, H, W)."""
        h = self.dsc(f) + self.dilated(f)
        h = self.norm(h)
        if self.use_ssm:
            b, c, hh, ww = h.shape
            seq = h.flatten(2).transpose(1, 2)          # (B, HW, D)
            seq = self.ssm(seq, t_emb)
            h = seq.transpose(1, 2).reshape(b, c, hh, ww)
        return self.proj(h) + f
