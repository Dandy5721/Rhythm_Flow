"""EEG residual D: a low-rank, zero-mean latent trajectory driven by the EEG tokens (Eq. 6)."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from rhythm_flow.models.ops import temporal_center


class EEGResidual(nn.Module):
    """hrf_len > 0 adds a learnable causal kernel of hrf_len tokens per mode, initialised to the identity."""

    def __init__(self, d_eeg, n_channels=32, spatial_rank=16, latent_shape=(10, 10, 6), direct_scale=0.1, hrf_len=0):
        super().__init__()
        self.spatial_rank = spatial_rank
        self.direct_scale = float(direct_scale)
        self.feature_norm = nn.LayerNorm(d_eeg)
        self.feature_proj = nn.Linear(d_eeg, d_eeg)
        self.temporal_mixer = nn.Sequential(
            nn.Conv1d(d_eeg, d_eeg, kernel_size=3, padding=1), nn.SiLU(),
            nn.Conv1d(d_eeg, d_eeg, kernel_size=3, padding=1), nn.SiLU(),
        )
        self.coefficient_head = nn.Linear(d_eeg, spatial_rank)
        self.spatial_basis = nn.Parameter(torch.empty(spatial_rank, n_channels, *latent_shape))
        nn.init.xavier_normal_(self.feature_proj.weight)
        nn.init.zeros_(self.feature_proj.bias)
        nn.init.xavier_normal_(self.coefficient_head.weight)
        nn.init.zeros_(self.coefficient_head.bias)
        nn.init.normal_(self.spatial_basis, std=0.02)
        self.hrf_len = int(hrf_len)
        if self.hrf_len > 0:
            kernel = torch.zeros(spatial_rank, 1, self.hrf_len)
            kernel[:, 0, -1] = 1.0  # conv1d weights are time-reversed: the last tap is lag 0
            self.hrf = nn.Parameter(kernel)

    def _coefficients(self, features):
        h = F.silu(self.feature_proj(self.feature_norm(features)))
        h = h + self.temporal_mixer(h.transpose(1, 2)).transpose(1, 2)
        rate = self.coefficient_head(h)
        c = (rate - rate.mean(dim=1, keepdim=True)).cumsum(dim=1)
        if self.hrf_len > 0:
            x = F.pad(c.transpose(1, 2), (self.hrf_len - 1, 0))
            c = F.conv1d(x, self.hrf.to(x.dtype), groups=self.spatial_rank).transpose(1, 2)
        return c - c.mean(dim=1, keepdim=True)

    def coefficients(self, features):
        # Conv padding makes the biases time-dependent, so the zero-feature response is subtracted.
        return self._coefficients(features) - self._coefficients(torch.zeros_like(features))

    def normalized_basis(self):
        basis = self.spatial_basis
        scale = basis.float().square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
        return basis / scale.to(dtype=basis.dtype).clamp_min(1e-6)

    def forward(self, features):
        d = torch.einsum("btk,kchwd->bcthwd", self.coefficients(features), self.normalized_basis())
        return temporal_center(d * (self.direct_scale / math.sqrt(self.spatial_rank)))

    def orthogonality_loss(self):
        flat = F.normalize(self.spatial_basis.float().flatten(1), dim=1, eps=1e-6)
        gram = flat @ flat.T
        eye = torch.eye(self.spatial_rank, device=gram.device, dtype=gram.dtype)
        return (gram - eye).square().sum() / max(self.spatial_rank * (self.spatial_rank - 1), 1)


def smoothness_loss(d):
    """Mean squared second temporal difference."""
    velocity = d[:, :, 1:] - d[:, :, :-1]
    return (velocity[:, :, 1:] - velocity[:, :, :-1]).float().square().mean()
