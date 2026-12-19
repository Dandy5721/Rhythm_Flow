"""RhythmFlow: Z = A(sMRI) (x) 1_T + P0(D(EEG) + C)."""

import torch
import torch.nn as nn

from rhythm_flow.models.anatomy import AnatomyBranch
from rhythm_flow.models.correction_flow import CorrectionFlow
from rhythm_flow.models.eeg_residual import EEGResidual, smoothness_loss
from rhythm_flow.models.kuramoto import KuramotoEEGEncoder
from rhythm_flow.models.ops import temporal_center
from rhythm_flow.models.standard_encoders import BandPowerCNNEncoder, PatchTransformerEncoder
from rhythm_flow.models.vibesync import VibeSyncEEGEncoder

# variant -> model settings; no_leeg changes only the loss weights (see rhythm_flow.train.losses)
VARIANTS = {
    "full": {},
    "smri_only": dict(use_eeg=False),
    "conditional_flow": dict(use_eeg=False, conditional_flow=True),
    "no_leeg": {},
    "kuramoto": dict(encoder="kuramoto"),
    "cnn": dict(encoder="cnn"),
    "transformer": dict(encoder="transformer"),
    "no_rhythm_gate": dict(rhythm_gate=False),
    "no_zero_ref": dict(zero_ref=False),
    "no_stopgrad": dict(stopgrad=False),
    "no_encoder_coupling": dict(encoder_coupling=False),
    "learnable_hrf": dict(hrf_len=6),
}
# EEG channels and window length (s) of each cohort
COHORTS = {"hbn": (128, 30), "ds002336": (63, 32), "ds002338": (63, 16), "multi": (63, 16)}
ENCODERS = ("vibesync", "kuramoto", "cnn", "transformer")


class RhythmFlow(nn.Module):
    """use_eeg=False multiplies D by zero (A + C); conditional_flow feeds the EEG tokens to C instead."""

    def __init__(self, n_eeg_ch=63, eeg_secs=32, d_eeg=128, osc_dim=4, branch=4, anatomy_hidden=64, anatomy_depth=3,
                 spatial_rank=12, direct_scale=0.1, encoder="vibesync", use_eeg=True, conditional_flow=False,
                 zero_ref=True, stopgrad=True, rhythm_gate=True, encoder_coupling=True, hrf_len=0,
                 eeg_hz=200, t_fmri=16, hidden=64, n_latent_ch=32, latent_shape=(10, 10, 6), flow_n_modes=64):
        super().__init__()
        if encoder not in ENCODERS:
            raise ValueError(f"unknown encoder {encoder!r}")
        if encoder != "vibesync" and not (rhythm_gate and encoder_coupling):
            raise ValueError("the rhythm-gate and coupling switches apply to the VibeSync encoder only")
        self.config = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        self.n_eeg_ch = n_eeg_ch
        self.eeg_samples = eeg_hz * eeg_secs
        self.spatial_rank = spatial_rank
        self.uses_eeg = use_eeg
        self.conditional_flow = conditional_flow
        self.zero_ref = zero_ref
        self.stopgrad = stopgrad
        # Construction order fixes the initialisation for a given seed.
        if encoder == "vibesync":
            self.eeg_encoder = VibeSyncEEGEncoder(n_eeg_ch, eeg_hz, t_fmri=t_fmri, d_out=d_eeg, osc_dim=osc_dim,
                                                  hidden=hidden, branch=branch, rhythm_gate=rhythm_gate,
                                                  coupling=encoder_coupling)
        elif encoder == "kuramoto":
            self.eeg_encoder = KuramotoEEGEncoder(n_eeg_ch, eeg_hz, t_fmri=t_fmri, d_out=d_eeg, osc_dim=osc_dim,
                                                  hidden=hidden, branch=branch)
        elif encoder == "cnn":
            self.eeg_encoder = BandPowerCNNEncoder(n_eeg_ch, eeg_hz, t_fmri=t_fmri, d_out=d_eeg, hidden=hidden)
        else:
            self.eeg_encoder = PatchTransformerEncoder(n_eeg_ch, self.eeg_samples, t_fmri=t_fmri, d_out=d_eeg)
        self.anatomy_branch = AnatomyBranch(n_latent_ch, anatomy_hidden, anatomy_depth)
        self.direct_residual = EEGResidual(d_eeg, n_latent_ch, spatial_rank, latent_shape, direct_scale, hrf_len)
        self.correction_flow = CorrectionFlow(n_latent_ch, latent_shape, flow_n_modes, osc_dim, hidden, branch,
                                              eeg_dim=d_eeg if conditional_flow else 0)

    @property
    def variant(self):
        return config_variant(self.config)

    def encode_eeg(self, eeg):
        """Zero-referenced tokens F_E(E) - F_E(0); an all-zero EEG maps to exactly zero."""
        if eeg.shape[1:] != (self.n_eeg_ch, self.eeg_samples):
            raise ValueError(f"expected EEG (B, {self.n_eeg_ch}, {self.eeg_samples}), got {tuple(eeg.shape)}")
        encoded = self.eeg_encoder(torch.cat((eeg, torch.zeros_like(eeg[:1])), dim=0))
        features = encoded[:-1]
        if self.zero_ref:
            features = features - encoded[-1:].expand(eeg.shape[0], -1, -1)
        nonzero = eeg.detach().abs().amax(dim=(1, 2)).ne(0).view(-1, 1, 1)
        return torch.where(nonzero, features, torch.zeros_like(features))

    def predict_anatomy(self, smri):
        return self.anatomy_branch(smri)

    def predict_deterministic(self, features):
        d = self.direct_residual(features)
        # Multiplying by zero keeps the parameter graph of the variants unchanged.
        return d if self.uses_eeg else d * 0.0

    def predict_correction(self, xt, t, features=None):
        """features are read only by the conditional flow."""
        if self.conditional_flow:
            return self.correction_flow(xt, t, eeg_tokens=features)
        return self.correction_flow(xt, t)

    def decompose(self, residual_xt, t, features):
        """(P0(D + C), D, C) with C evaluated at the correction coordinate P0(x_t - t sg(D))."""
        d = self.predict_deterministic(features)
        t_view = t.to(residual_xt.dtype).view(-1, 1, 1, 1, 1, 1)
        xt_c = temporal_center(residual_xt - t_view * (d.detach() if self.stopgrad else d))
        c = self.predict_correction(xt_c, t, features)
        return temporal_center(d + c), d, c

    @staticmethod
    def compose(anatomy, residual):
        return anatomy.unsqueeze(2) + temporal_center(residual)

    def forward(self, residual_xt, t, eeg, smri, negative_eeg, paired_noise):
        """Training pass. The paired pass scores the correct and the control EEG at t = 0 under shared noise,
        as in the EEG-conditioning evaluation; its D terms enter L_EEG."""
        features, negative_features = self.encode_eeg(torch.cat((eeg, negative_eeg), dim=0)).chunk(2, dim=0)
        anatomy = self.predict_anatomy(smri)
        residual, d, c = self.decompose(residual_xt, t, features)
        paired = torch.cat((paired_noise, paired_noise), dim=0)
        t0 = torch.zeros(paired.shape[0], device=paired.device, dtype=t.dtype)
        _, paired_d, _ = self.decompose(paired, t0, torch.cat((features, negative_features), dim=0))
        positive, negative = paired_d.chunk(2, dim=0)
        return {"anatomy": anatomy, "deterministic": d, "correction": c, "clean": self.compose(anatomy, residual),
                "positive_deterministic": positive, "negative_deterministic": negative}

    def regularizers(self, d):
        return self.direct_residual.orthogonality_loss(), smoothness_loss(d)


@torch.no_grad()
def integrate_correction(model, noise, n_steps=20, features=None):
    """Euler integration of C from P0(noise); features are read only by the conditional flow."""
    c = temporal_center(noise)
    for step in range(n_steps):
        t_value = step / n_steps
        t = torch.full((c.shape[0],), t_value, device=c.device, dtype=c.dtype)
        velocity = (model.predict_correction(c, t, features) - c) / (1.0 - t_value + 1e-8)
        c = temporal_center(c + velocity / n_steps)
    return c


@torch.no_grad()
def integrate(model, noise, features, anatomy, n_steps=20):
    d = model.predict_deterministic(features)
    c = integrate_correction(model, noise, n_steps, features)
    residual = temporal_center(d + c)
    return {"anatomy": anatomy, "residual": residual, "deterministic": d, "correction": c,
            "clean": model.compose(anatomy, residual), "eeg_features": features}


@torch.no_grad()
def generate(model, noise, features, anatomy, n_steps=20):
    return integrate(model, noise, features, anatomy, n_steps)["clean"]


@torch.no_grad()
def paired_predictions(model, condition_features, anatomy, noise, n_steps=20):
    """Integrate C once and reuse it for every EEG condition, so predictions differ only through D."""
    if model.conditional_flow:
        raise ValueError("the conditional flow sees the EEG: integrate each condition with integrate()")
    c = integrate_correction(model, noise, n_steps)
    d = model.predict_deterministic(torch.cat(list(condition_features), dim=0)).chunk(len(condition_features), dim=0)
    return [model.compose(anatomy, temporal_center(di + c)) for di in d]


def config_variant(config):
    """Variant name of a model configuration (spatial_rank is reported separately)."""
    for name in ("conditional_flow", "smri_only", "kuramoto", "cnn", "transformer", "no_rhythm_gate", "no_zero_ref",
                 "no_stopgrad", "no_encoder_coupling", "learnable_hrf"):
        if all(config.get(k) == v for k, v in VARIANTS[name].items()):
            return name
    return "full"


def _research_settings(a):
    """Model settings from the arguments stored by the original training scripts."""
    expected = dict(graph_param="softplus", phase_init="random", corr_drive="pool", no_coupling=False)
    for key, value in expected.items():
        if a.get(key, value) != value:
            raise ValueError(f"unsupported checkpoint setting {key}={a[key]!r}")
    ablation = a.get("ablation", "full")
    if ablation not in ("full", "correction_only"):
        raise ValueError(f"unsupported checkpoint ablation {ablation!r}")
    return dict(encoder={"akorn": "vibesync"}.get(a.get("encoder_type", "akorn"), a.get("encoder_type")),
                use_eeg=ablation == "full", conditional_flow=bool(a.get("cond_flow", False)),
                zero_ref=not a.get("no_zero_ref", False), stopgrad=not a.get("no_stopgrad", False),
                rhythm_gate=not a.get("no_rhythm_gate", False), encoder_coupling=not a.get("no_encoder_coupling", False),
                hrf_len=int(a.get("hrf_len", 0)))


def model_config(args, cohort=None):
    """RhythmFlow keyword arguments from a training namespace or dict (release or original checkpoint args)."""
    a = dict(args) if isinstance(args, dict) else dict(vars(args))
    cohort = cohort or a.get("cohort") or ("hbn" if "cache_dir" in a else None)
    if cohort == "hbn":
        n_eeg_ch, eeg_secs = COHORTS["hbn"]
    else:
        n_eeg_ch, eeg_secs = 63, a.get("eeg_secs") or COHORTS[cohort][1]
    settings = VARIANTS[a["variant"]] if "variant" in a else _research_settings(a)
    return dict(n_eeg_ch=n_eeg_ch, eeg_secs=eeg_secs, d_eeg=a["d_eeg"], osc_dim=a["osc_dim"], branch=a["branch"],
                anatomy_hidden=a["anatomy_hidden"], anatomy_depth=a["anatomy_depth"], spatial_rank=a["spatial_rank"],
                direct_scale=a["direct_scale"], **settings)


def build_model(args, device, cohort=None):
    return RhythmFlow(**model_config(args, cohort)).to(device)


def checkpoint_variant(ckpt):
    """Variant of a checkpoint; original checkpoints without L_EEG weights are reported as no_leeg."""
    args = ckpt.get("args", {})
    if "variant" in args:
        return args["variant"]
    name = config_variant(model_config(args, "hbn" if "cache_dir" in args else "ds002336"))
    if name == "full" and args.get("lambda_anchor") == 0 and args.get("lambda_rank") == 0:
        return "no_leeg"
    return name


def load_model(path, device, cohort=None):
    """Model of a release or original checkpoint (strict loading), in eval mode, and the checkpoint dict."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if cohort == "simultaneous":
        cohort = None
    config = ckpt.get("config") or model_config(ckpt["args"], cohort)
    model = RhythmFlow(**config).to(device)
    model.load_state_dict({k.removeprefix("module."): v for k, v in ckpt["model"].items()}, strict=True)
    return model.eval(), ckpt
