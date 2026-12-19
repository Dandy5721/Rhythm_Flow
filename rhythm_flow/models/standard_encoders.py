"""Standard EEG encoders for the encoder ablation of RhythmFlow: EEG (B, N, L) -> tokens (B, T, d_out).

BandPowerCNNEncoder      log band power (delta to gamma) per channel and token, plus a temporal CNN on the raw EEG
                         pooled to the same tokens.
PatchTransformerEncoder  four time patches per token (all channels flattened), linear embedding, learned positions,
                         a four-layer Transformer, mean over the patches of each token.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))


class BandPowerCNNEncoder(nn.Module):
    def __init__(self, n_eeg_ch=63, eeg_hz=200, t_fmri=16, d_out=128, hidden=64):
        super().__init__()
        self.eeg_hz, self.t_fmri = eeg_hz, t_fmri
        self.cnn = nn.Sequential(
            nn.Conv1d(n_eeg_ch, 2 * hidden, 25, stride=5, padding=12), nn.GELU(),
            nn.Conv1d(2 * hidden, 2 * hidden, 9, stride=4, padding=4), nn.GELU(),
            nn.Conv1d(2 * hidden, 2 * hidden, 9, stride=2, padding=4), nn.GELU(),
        )
        self.cnn_proj = nn.Linear(2 * hidden, d_out)
        self.bp_proj = nn.Linear(n_eeg_ch * len(BANDS), d_out)
        self.norm = nn.LayerNorm(d_out)

    def band_power(self, eeg):
        B, N, L = eeg.shape
        seg = eeg[..., : (L // self.t_fmri) * self.t_fmri].reshape(B, N, self.t_fmri, -1)
        spec = torch.fft.rfft(seg, dim=-1).abs() ** 2
        freqs = torch.fft.rfftfreq(seg.shape[-1], d=1.0 / self.eeg_hz).to(eeg.device)
        bp = torch.stack([spec[..., (freqs >= lo) & (freqs < hi)].mean(-1) for lo, hi in BANDS], -1)
        return torch.log(bp + 1e-6).permute(0, 2, 1, 3).reshape(B, self.t_fmri, N * len(BANDS))

    def forward(self, eeg):
        h = F.adaptive_avg_pool1d(self.cnn(eeg), self.t_fmri).transpose(1, 2)
        return self.norm(self.cnn_proj(h) + self.bp_proj(self.band_power(eeg)))


class PatchTransformerEncoder(nn.Module):
    def __init__(self, n_eeg_ch=63, eeg_samples=6400, t_fmri=16, d_out=128, d_model=128, n_layers=4, n_heads=4,
                 patches_per_token=4):
        super().__init__()
        self.t_fmri, self.p = t_fmri, patches_per_token
        self.patch_len = eeg_samples // (t_fmri * patches_per_token)
        self.embed = nn.Linear(n_eeg_ch * self.patch_len, d_model)
        self.pos = nn.Parameter(torch.zeros(1, t_fmri * patches_per_token, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.0, batch_first=True,
                                           norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers)
        self.out = nn.Sequential(nn.Linear(d_model, d_out), nn.LayerNorm(d_out))

    def forward(self, eeg):
        B, N, _ = eeg.shape
        P = self.t_fmri * self.p
        x = eeg[..., : P * self.patch_len].reshape(B, N, P, self.patch_len).permute(0, 2, 1, 3).reshape(B, P, -1)
        h = self.transformer(self.embed(x) + self.pos)
        return self.out(h.reshape(B, self.t_fmri, self.p, -1).mean(2))
