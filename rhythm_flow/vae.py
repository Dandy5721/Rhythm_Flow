"""Frozen 3-D VAE of the NEST benchmark, loaded from NEST_ROOT (VAE_CHECKPOINT overrides the weights)."""

import os
import sys
import types

import torch


def _import_benchmark():
    root = os.environ.get("NEST_ROOT")
    if not root or not os.path.isfile(os.path.join(root, "lib", "latent_diffusion", "vae.py")):
        raise RuntimeError("set NEST_ROOT to the NEST benchmark repository")
    root = os.path.abspath(root)
    if root not in sys.path:
        sys.path.insert(0, root)
    # Import only the VAE modules; the package __init__ pulls in unrelated training code.
    for name in ("lib", "lib.latent_diffusion"):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [os.path.join(root, *name.split("."))]
            sys.modules[name] = module
    return root


def load_vae(device):
    root = _import_benchmark()
    from lib.latent_diffusion.ldm_utils import vae_checkpoints, vae_params
    from lib.latent_diffusion.vae import GeneralAutoEncoder

    vae = GeneralAutoEncoder(**vae_params["brats"]).to(device)
    path = os.environ.get("VAE_CHECKPOINT") or os.path.join(root, vae_checkpoints["brats"])
    vae.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model_state_dict"], strict=True)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae


@torch.no_grad()
def encode_volume(vae, volume, device):
    """(H, W, D) -> (C, h, w, d) float16 latent on the CPU."""
    return vae.encode(volume[None, None].to(device))[0].half().cpu()


@torch.no_grad()
def decode_latents(vae, latents, frame_batch=None):
    """(B, C, T, h, w, d) -> (B, H, W, D, T) on the CPU; frame_batch=None decodes one time point per call."""
    B, C, T = latents.shape[:3]
    if frame_batch is None:
        return torch.stack([vae.decode(latents[:, :, t])[:, 0] for t in range(T)], dim=-1).float().cpu()
    frames = latents.permute(0, 2, 1, 3, 4, 5).contiguous().reshape(B * T, C, *latents.shape[3:])
    out = torch.cat([vae.decode(frames[i:i + frame_batch])[:, 0].float().cpu() for i in range(0, B * T, frame_batch)])
    return out.reshape(B, T, *out.shape[1:]).permute(0, 2, 3, 4, 1).contiguous()
