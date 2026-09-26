"""Rhythm Flow: Z = A(sMRI) (x) 1_T + P0(D(EEG) + C)."""

from types import SimpleNamespace

import torch
import torch.nn as nn

from rhythm_flow.models.anatomy import AnatomyBranch
from rhythm_flow.models.correction_flow import CorrectionFlow
from rhythm_flow.models.eeg_residual import EEGResidual, smoothness_loss
from rhythm_flow.models.ops import temporal_center
from rhythm_flow.models.vibesync import VibeSyncEEGEncoder

VARIANTS = ("full", "no_flow", "no_eeg")
# variant names stored in older checkpoints
LEGACY_VARIANTS = {"full": "full", "direct_only": "no_flow", "correction_only": "no_eeg"}


class RhythmFlow(nn.Module):
    def __init__(self, n_eeg_ch=63, eeg_hz=200, eeg_secs=32, t_fmri=16, d_eeg=128, osc_dim=4, hidden=64,
                 branch=4, n_latent_ch=32, anatomy_hidden=64, anatomy_depth=3, latent_shape=(10, 10, 6),
                 spatial_rank=12, direct_scale=0.1, flow_n_modes=64, variant="full"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.n_eeg_ch = n_eeg_ch
        self.eeg_samples = eeg_hz * eeg_secs
        # Construction order fixes the initialisation for a given seed.
        self.eeg_encoder = VibeSyncEEGEncoder(n_eeg_ch=n_eeg_ch, eeg_hz=eeg_hz, t_fmri=t_fmri, d_out=d_eeg,
                                              osc_dim=osc_dim, hidden=hidden, branch=branch)
        self.anatomy_branch = AnatomyBranch(n_latent_ch, anatomy_hidden, anatomy_depth)
        self.direct_residual = EEGResidual(d_eeg, n_latent_ch, spatial_rank, latent_shape, direct_scale)
        self.correction_flow = CorrectionFlow(n_latent_ch, latent_shape, flow_n_modes, osc_dim, hidden, branch)

    def encode_eeg(self, eeg):
        """Zero-referenced tokens F_E(E) - F_E(0); an all-zero EEG maps to exactly zero."""
        if eeg.shape[1:] != (self.n_eeg_ch, self.eeg_samples):
            raise ValueError(f"expected EEG (B, {self.n_eeg_ch}, {self.eeg_samples}), got {tuple(eeg.shape)}")
        encoded = self.eeg_encoder(torch.cat((eeg, torch.zeros_like(eeg[:1])), dim=0))
        features = encoded[:-1] - encoded[-1:].expand(eeg.shape[0], -1, -1)
        nonzero = eeg.detach().abs().amax(dim=(1, 2)).ne(0).view(-1, 1, 1)
        return torch.where(nonzero, features, torch.zeros_like(features))

    def predict_anatomy(self, smri):
        return self.anatomy_branch(smri)

    def predict_deterministic(self, features):
        d = self.direct_residual(features)
        # Multiplying by zero keeps the parameter graph of the ablations unchanged.
        return d * 0.0 if self.variant == "no_eeg" else d

    def predict_correction(self, xt, t):
        c = self.correction_flow(xt, t)
        return c * 0.0 if self.variant == "no_flow" else c

    def decompose(self, residual_xt, t, features):
        """(P0(D + C), D, C) with C evaluated at the correction coordinate P0(x_t - t sg(D))."""
        d = self.predict_deterministic(features)
        xt_c = temporal_center(residual_xt - t.to(residual_xt.dtype).view(-1, 1, 1, 1, 1, 1) * d.detach())
        c = self.predict_correction(xt_c, t)
        return temporal_center(d + c), d, c

    @staticmethod
    def compose(anatomy, residual):
        return anatomy.unsqueeze(2) + temporal_center(residual)

    def forward(self, residual_xt, t, eeg, smri, negative_eeg=None):
        if negative_eeg is None:
            features = self.encode_eeg(eeg)
        else:
            features, negative_features = self.encode_eeg(torch.cat((eeg, negative_eeg), dim=0)).chunk(2, dim=0)
        anatomy = self.predict_anatomy(smri)
        residual, d, c = self.decompose(residual_xt, t, features)
        out = {"anatomy": anatomy, "residual": residual, "deterministic": d, "correction": c,
               "clean": self.compose(anatomy, residual)}
        if negative_eeg is not None:
            paired = self.predict_deterministic(torch.cat((features, negative_features), dim=0))
            out["positive_deterministic"], out["negative_deterministic"] = paired.chunk(2, dim=0)
        return out

    def regularizers(self, d):
        return self.direct_residual.orthogonality_loss(), smoothness_loss(d)


@torch.no_grad()
def integrate_correction(model, noise, n_steps=20):
    """Euler integration of C from P0(noise); never sees the EEG."""
    c = temporal_center(noise)
    for step in range(n_steps):
        t_value = step / n_steps
        t = torch.full((c.shape[0],), t_value, device=c.device, dtype=c.dtype)
        velocity = (model.predict_correction(c, t) - c) / (1.0 - t_value + 1e-8)
        c = temporal_center(c + velocity / n_steps)
    return c


@torch.no_grad()
def generate(model, noise, features, anatomy, n_steps=20):
    c = integrate_correction(model, noise, n_steps)
    return model.compose(anatomy, temporal_center(model.predict_deterministic(features) + c))


@torch.no_grad()
def paired_predictions(model, condition_features, anatomy, noise, n_steps=20):
    """Integrate C once and reuse it for every EEG condition, so predictions differ only through D."""
    c = integrate_correction(model, noise, n_steps)
    d = model.predict_deterministic(torch.cat(list(condition_features), dim=0)).chunk(len(condition_features), dim=0)
    return [model.compose(anatomy, temporal_center(di + c)) for di in d], c


def build_model(args, device, cohort="simultaneous"):
    """Build from a training namespace or from SimpleNamespace(**checkpoint['args'])."""
    if cohort == "hbn":
        eeg = dict(n_eeg_ch=128, eeg_secs=30)
        variant = "full"
    else:
        eeg = dict(n_eeg_ch=63, eeg_secs=getattr(args, "eeg_secs", 32))
        variant = getattr(args, "variant", None) or LEGACY_VARIANTS[getattr(args, "ablation", "full")]
    return RhythmFlow(**eeg, d_eeg=args.d_eeg, osc_dim=args.osc_dim, branch=args.branch,
                      anatomy_hidden=args.anatomy_hidden, anatomy_depth=args.anatomy_depth,
                      spatial_rank=args.spatial_rank, direct_scale=args.direct_scale, variant=variant).to(device)


def load_model(path, device, cohort="simultaneous"):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(SimpleNamespace(**ckpt["args"]), device, cohort)
    model.load_state_dict({k.removeprefix("module."): v for k, v in ckpt["model"].items()})
    return model.eval(), ckpt
