"""Paired EEG scores on latent temporal differences."""

from rhythm_flow.models.ops import temporal_center


def _delta(x):
    x = temporal_center(x).float()
    return (x[:, :, 1:] - x[:, :, :-1]).permute(0, 2, 1, 3, 4, 5).flatten(2)


def delta_spatial_cosine(prediction, target, eps=1e-6):
    """Per-frame cosine of the temporal differences, averaged over frames (used in training)."""
    p, q = _delta(prediction), _delta(target)
    cos = (p * q).sum(-1) / (p.norm(dim=-1).clamp_min(eps) * q.norm(dim=-1).clamp_min(eps))
    return cos.clamp(-1, 1).mean(1)


def cosine(a, b, eps=1e-6):
    a, b = a.float().flatten(1), b.float().flatten(1)
    return ((a * b).sum(dim=1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(eps)).clamp(-1.0, 1.0)


def latent_metrics(prediction, target):
    """Per-example latent metrics; latent_delta_cosine is the rho reported by the evaluators."""
    p, q = temporal_center(prediction), temporal_center(target)
    dp, dq = p[:, :, 1:] - p[:, :, :-1], q[:, :, 1:] - q[:, :, :-1]
    return {
        "latent_full_mse": (prediction.float() - target.float()).square().flatten(1).mean(1),
        "latent_residual_mse": (p.float() - q.float()).square().flatten(1).mean(1),
        "latent_delta_mse": (dp.float() - dq.float()).square().flatten(1).mean(1),
        "latent_residual_cosine": cosine(p, q),
        "latent_delta_cosine": cosine(dp, dq),
    }
