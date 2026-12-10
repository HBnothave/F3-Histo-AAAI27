"""Adaptive class balance (ACB) sampling schedule."""

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


class AdaptiveClassBalance:
    """Sampling rate schedule of Eq. (1)-(3) in the paper.

    S_k = alpha_k * I(FID_k > theta_FID) * I(k <  T_switch)
        + alpha_k * I(FID_k <= theta_FID) * I(k <  T_switch)
        + beta_k  * I(k >= T_switch)

    alpha_{k+1} = alpha_k * (1 - delta_dec * I(k mod T_adj == 0))
    beta_{k+1}  = beta_k + eta * (1 - beta_k) * I(k mod T_adj == 0)

    A positive rate means the minority classes are oversampled: directly when
    FID is above the threshold (generated samples are poor), or with
    diffusion-generated samples otherwise. A negative rate undersamples the
    majority classes.
    """

    def __init__(self, theta_fid: float = 50.0, t_switch: int = 100,
                 delta_dec: float = 0.05, eta: float = 0.1, t_adj: int = 10,
                 alpha0: float = 0.5, beta0: float = 0.01):
        self.theta_fid = theta_fid
        self.t_switch = t_switch
        self.delta_dec = delta_dec
        self.eta = eta
        self.t_adj = t_adj
        self.alpha0 = alpha0
        self.beta0 = beta0

    # ------------------------------------------------------------------ rates
    def alpha(self, k: int) -> float:
        return self.alpha0 * (1.0 - self.delta_dec) ** (k // self.t_adj)

    def beta(self, k: int) -> float:
        return 1.0 - (1.0 - self.beta0) * (1.0 - self.eta) ** (k // self.t_adj)

    def sampling_rate(self, k: int, fid: float) -> float:
        a_k = self.alpha(k)
        if k < self.t_switch:
            return a_k if fid > self.theta_fid else a_k          # oversampling either way
        return self.beta(k) if k >= self.t_switch else 0.0

    def mode(self, k: int, fid: float) -> str:
        """'oversample', 'diffusion' or 'undersample'."""
        if k >= self.t_switch:
            return "undersample"
        return "oversample" if fid > self.theta_fid else "diffusion"

    # ---------------------------------------------------------------- sampler
    def build_sampler(self, labels, k: int, fid: float,
                      generator: torch.Generator = None) -> WeightedRandomSampler:
        labels = np.asarray(labels)
        classes, counts = np.unique(labels, return_counts=True)
        rate = abs(self.sampling_rate(k, fid))
        mode = self.mode(k, fid)

        weights = np.ones(len(labels), dtype=np.float64)
        if mode == "oversample":
            for c, n in zip(classes, counts):
                weights[labels == c] = (counts.max() / n) ** rate
        elif mode == "diffusion":
            # minority classes draw half of their weight from generated samples
            for c, n in zip(classes, counts):
                weights[labels == c] = (counts.max() / n) ** (rate * 0.5)
        else:
            for c, n in zip(classes, counts):
                weights[labels == c] = (n / counts.max()) ** rate

        num_samples = len(labels)
        return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                     num_samples=num_samples, replacement=True,
                                     generator=generator)


def class_counts(labels) -> dict:
    classes, counts = np.unique(np.asarray(labels), return_counts=True)
    return {int(c): int(n) for c, n in zip(classes, counts)}
