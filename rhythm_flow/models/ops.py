import math

import torch


def temporal_center(x):
    """P0: remove the temporal mean of a (B, C, T, H, W, D) latent."""
    return x - x.mean(dim=2, keepdim=True)


def residual_noise_like(x, generator=None):
    """P0(eps) rescaled to unit marginal variance."""
    noise = temporal_center(torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator))
    t = x.shape[2]
    return noise * math.sqrt(t / (t - 1)) if t > 1 else noise
