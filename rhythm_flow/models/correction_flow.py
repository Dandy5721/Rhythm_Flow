"""Correction flow C: VibeSync over latent nodes, driven by the pooled flow state and the flow time."""

import math

import torch
import torch.nn as nn

from rhythm_flow.models.ops import temporal_center
from rhythm_flow.models.vibesync import (RhythmGatedSpikingRNN, RSPCOscillator, SpikingReadout, coupling_logits,
                                         rhythm_loop)


def time_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / max(half - 1, 1))
    angles = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * math.pi * 2
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class CorrectionFlow(nn.Module):
    """forward(x_t^C, t) -> predicted clean correction with zero temporal mean.

    eeg_dim > 0 adds the EEG tokens to the node drive (single conditional flow baseline, zero-initialised).
    share_phase_across_batch draws the random initial phase once per call and repeats it over the batch.
    """

    def __init__(self, n_channels=32, latent_shape=(10, 10, 6), n_modes=64, osc_dim=4, hidden=64, branch=4,
                 phase_tau=2, out_scale_init=0.1, eeg_dim=0):
        super().__init__()
        self.n_modes = n_modes
        self.osc_dim = osc_dim
        self.phase_tau = phase_tau
        self.share_phase_across_batch = False
        self.spatial_enc = nn.Sequential(nn.Linear(n_channels, hidden), nn.SiLU(), nn.Linear(hidden, n_modes))
        self.eeg_dim = eeg_dim
        if eeg_dim > 0:
            self.eeg_cond = nn.Linear(eeg_dim, n_modes)
            nn.init.zeros_(self.eeg_cond.weight)
            nn.init.zeros_(self.eeg_cond.bias)
        self.time_proj = nn.Sequential(nn.Linear(n_modes, n_modes), nn.SiLU(), nn.Linear(n_modes, n_modes))
        self.sc_logit = nn.Parameter(coupling_logits(n_modes))
        self.akorn = RSPCOscillator(D=osc_dim)
        self.mask_proj = nn.Linear(n_modes, n_modes)
        self.rnn = RhythmGatedSpikingRNN(n_modes, n_modes, branch=branch)
        self.readout = SpikingReadout(n_modes, n_modes)
        self.temporal_mix = nn.Conv1d(n_modes, n_modes, kernel_size=3, padding=1)
        self.spatial_basis = nn.Parameter(torch.empty(n_modes, n_channels, *latent_shape))
        nn.init.normal_(self.spatial_basis, std=0.02)
        self.out_scale = nn.Parameter(torch.full((1,), float(out_scale_init)))

    def forward(self, xt, t, eeg_tokens=None):
        xt = temporal_center(xt)
        B, T = xt.shape[0], xt.shape[2]
        pooled = self.spatial_enc(xt.mean(dim=(-3, -2, -1)).permute(0, 2, 1).contiguous())  # (B, T, K)
        if eeg_tokens is not None and self.eeg_dim > 0:
            pooled = pooled + self.eeg_cond(eeg_tokens.to(pooled.dtype))
        t_emb = self.time_proj(time_embedding(t, self.n_modes))
        drives = (pooled[:, k] + t_emb for k in range(T))
        feats = rhythm_loop(self, drives, B, xt.device, xt.dtype, shared_phase=self.share_phase_across_batch)
        feats = self.temporal_mix(feats).permute(0, 2, 1).contiguous()
        basis = self.spatial_basis
        scale = basis.float().square().mean(dim=(1, 2, 3, 4), keepdim=True).sqrt()
        basis = basis / scale.to(basis.dtype).clamp_min(1e-6)
        out = torch.einsum("btk,kchwd->bcthwd", feats.float(), basis.float().to(xt.device)).to(xt.dtype)
        return temporal_center(out * self.out_scale.abs())
