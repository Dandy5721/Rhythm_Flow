"""Anatomy branch A: a time-invariant map of the sMRI latent."""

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
