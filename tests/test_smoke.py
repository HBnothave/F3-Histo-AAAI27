"""Shape and backward smoke tests; run with ``pytest -q``."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from f3histo.model import F3Histo  # noqa: E402


def tiny_model(num_classes=4):
    return F3Histo(num_classes=num_classes, base_ch=8, chan_dim=16,
                   time_dim=32, timesteps=10, k_steps=3, feature_size=4,
                   gat_layers=1, gat_heads=4)


def test_classification_shapes():
    model = tiny_model()
    x = torch.randn(2, 3, 64, 64)
    logits, weights = model(x, mode="classify")
    assert logits.shape == (2, 4)
    assert weights.shape == (2, 3)
    assert torch.allclose(weights.sum(-1), torch.ones(2), atol=1e-5)


def test_reconstruction_and_backward():
    model = tiny_model()
    x = torch.randn(2, 3, 64, 64)
    t = torch.randint(0, 10, (2,))
    mse = model(x, t=t, mode="recon")
    logits, _ = model(x, mode="classify")
    loss = mse + logits.mean()
    loss.backward()
    assert torch.isfinite(loss)


def test_diffusion_sample():
    model = tiny_model()
    out = model.generate(1, device="cpu", num_steps=2)
    assert out.shape[0] == 1
    assert out.shape[1] == 3
