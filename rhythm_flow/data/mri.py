import numpy as np
import torch
import torch.nn.functional as F

from rhythm_flow.vae import encode_volume

VOLUME_SIZE = (80, 80, 48)
T_WIN = 16


def load_volume(path):
    """NIfTI in canonical orientation, global min-max to [-1, 1]."""
    import nibabel as nib
    vol = torch.from_numpy(nib.as_closest_canonical(nib.load(str(path))).get_fdata(dtype=np.float32).copy())
    lo, hi = vol.min(), vol.max()
    return vol if hi - lo < 1e-8 else (vol - lo) / (hi - lo) * 2 - 1


def resize(vol, size=VOLUME_SIZE):
    return F.interpolate(vol[None, None].float(), size=size, mode="trilinear", align_corners=False)[0, 0]


def encode_window(vae, fmri, start, device):
    """16 frames of a (H, W, D, T) run starting at TR `start` -> (C, 16, h, w, d) latent."""
    frames = fmri[..., start:start + T_WIN].permute(3, 0, 1, 2)
    return torch.stack([encode_volume(vae, resize(frame), device) for frame in frames], dim=1)
