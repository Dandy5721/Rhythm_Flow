"""Anatomy branch A: a time-invariant map of the sMRI latent.

KernelAnatomy is the closed-form kernel ridge regression used for every reported result
(fitted by rhythm_flow.train.fit_anatomy). AnatomyBranch is the learned network trained jointly with D and C;
it only shapes training through L_static.
"""

from pathlib import Path

import torch
import torch.nn as nn


class ResBlock3D(nn.Module):
    def __init__(self, channels, groups=8):
        super().__init__()
        groups = min(groups, channels)
        while channels % groups:
            groups -= 1
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.SiLU()

    def forward(self, x):
        h = self.conv1(self.act(self.norm1(x)))
        return x + self.conv2(self.act(self.norm2(h)))


class AnatomyBranch(nn.Module):
    def __init__(self, latent_channels=32, hidden_channels=64, depth=3):
        super().__init__()
        self.in_proj = nn.Conv3d(latent_channels, hidden_channels, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(*(ResBlock3D(hidden_channels) for _ in range(depth)))
        self.out_norm = nn.GroupNorm(8, hidden_channels)
        self.out_act = nn.SiLU()
        self.out_proj = nn.Conv3d(hidden_channels, latent_channels, kernel_size=3, padding=1)

    def forward(self, smri):
        return self.out_proj(self.out_act(self.out_norm(self.blocks(self.in_proj(smri)))))


def squared_distances(a, b):
    return (a.pow(2).sum(1)[:, None] + b.pow(2).sum(1)[None] - 2 * a @ b.T).clamp_min(0)


def rbf_kernel(a, b, gamma, median):
    return torch.exp(-gamma * squared_distances(a, b) / median)


class KernelAnatomy:
    """A = template + k(z, Z_train) (K + lambda I)^-1 Y_train [+ u_subject].

    z is the standardised sMRI feature: "old" the sMRI latent of the cache, "aligned" the T1 resampled into the
    functional grid (read from aligned_smri_dir/<subject>.pt), "both" their concatenation. u_subject is the shrunk
    random effect of a subject whose fMRI entered the fit (temporal generalization on HBN), zero otherwise.
    lambda = inf stores the template alone.
    """

    def __init__(self, path, device, aligned_smri_dir=None):
        kd = torch.load(path, map_location="cpu", weights_only=False)
        self.device = device
        self.features = kd.get("features", "old")
        self.aligned_smri_dir = Path(aligned_smri_dir) if aligned_smri_dir else None
        if self.features != "old" and self.aligned_smri_dir is None:
            raise ValueError(f"{path} uses {self.features!r} sMRI features: give aligned_smri_dir")
        self.template = kd["tmpl"].to(device)
        self.random_effects = {k: v.to(device) for k, v in kd.get("re", {}).items()}
        self.template_only = kd["lam"] == float("inf")
        if not self.template_only:
            self.Zt, self.mu, self.sd, self.gamma = kd["Zt"].to(device), kd["mu"].to(device), kd["sd"].to(device), kd["gamma"]
            self.median = squared_distances(self.Zt, self.Zt).median().clamp_min(1e-6)
            K = rbf_kernel(self.Zt, self.Zt, self.gamma, self.median)
            self.alpha = torch.linalg.solve(K + kd["lam"] * torch.eye(len(self.Zt), device=device), kd["Yt"].to(device))

    def _aligned(self, subject_ids):
        return torch.stack([torch.load(self.aligned_smri_dir / f"{s}.pt", map_location="cpu", weights_only=False)
                            ["smri_bold_enc"].float() for s in subject_ids]).to(self.device).flatten(1)

    def __call__(self, smri, subject_ids=None):
        n = smri.shape[0]
        out = self.template.expand(n, *self.template.shape[1:]).clone()
        if not self.template_only:
            x = smri.flatten(1).float()
            if self.features == "aligned":
                x = self._aligned(subject_ids)
            elif self.features == "both":
                x = torch.cat([x, self._aligned(subject_ids)], 1)
            z = (x - self.mu) / self.sd
            out = out + (rbf_kernel(z, self.Zt, self.gamma, self.median) @ self.alpha).view(n, *self.template.shape[1:])
        if self.random_effects and subject_ids is not None:
            zero = torch.zeros_like(self.template[0])
            out = out + torch.stack([self.random_effects.get(s, zero) for s in subject_ids])
        return out.to(smri.dtype)
