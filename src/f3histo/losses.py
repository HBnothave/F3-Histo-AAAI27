"""Loss functions: focal classification loss and diffusion MSE."""

import torch
import torch.nn.functional as F


def focal_loss(logits: torch.Tensor, target: torch.Tensor,
               alpha: float = 0.25, gamma: float = 2.0,
               weight: torch.Tensor = None) -> torch.Tensor:
    """Focal loss with the (1 - p_t)^gamma focusing term."""
    log_prob = F.log_softmax(logits, dim=-1)
    log_pt = log_prob.gather(1, target.unsqueeze(1)).squeeze(1)
    pt = log_pt.exp()
    loss = -alpha * (1.0 - pt).pow(gamma) * log_pt
    if weight is not None:
        loss = loss * weight[target]
    return loss.mean()


def total_loss(logits, target, diffusion_mse, lam: float = 0.5,
               alpha: float = 0.25, gamma: float = 2.0):
    """L_total = L_focal + lam * L_diffusion (Eq. 12 in the paper)."""
    return focal_loss(logits, target, alpha, gamma) + lam * diffusion_mse
