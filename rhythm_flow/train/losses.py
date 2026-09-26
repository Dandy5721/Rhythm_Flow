"""Training objective: L_static + L_flow + L_D + L_Delta + lambda_E (L_anchor + L_rank) + L_reg (+ L_fc)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from rhythm_flow.metrics.scores import delta_spatial_cosine
from rhythm_flow.models.ops import residual_noise_like, temporal_center

FLOW_TIME_MU, FLOW_TIME_SIGMA = -0.6, 0.9


def sample_flow_time(batch, device):
    return torch.sigmoid(FLOW_TIME_MU + FLOW_TIME_SIGMA * torch.randn(batch, device=device))


def normalized_mse(prediction, target, eps=1e-6):
    error = (prediction.float() - target.float()).square().flatten(1).mean(1)
    return (error / target.float().square().flatten(1).mean(1).clamp_min(eps)).mean()


def region_similarity(latent, pool):
    """Cosine similarity of pooled pseudo-region time courses, (B, R, R)."""
    b, c, t, h, w, d = latent.shape
    pooled = F.avg_pool3d(latent.permute(0, 2, 1, 3, 4, 5).reshape(b * t, c, h, w, d), kernel_size=pool).mean(dim=1)
    series = pooled.reshape(b, t, -1).transpose(1, 2)
    series = series / series.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.einsum("brt,bst->brs", series, series)


def fc_loss(prediction, target, pool=(2, 2, 2)):
    pred, true = region_similarity(prediction.float(), pool), region_similarity(target.float(), pool)
    off_diagonal = ~torch.eye(pred.shape[-1], dtype=torch.bool, device=pred.device)
    return F.mse_loss(pred[:, off_diagonal], true[:, off_diagonal])


def _unwrap(model):
    return model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model


def _objective(model, residual_target, anatomy_target, noise, t, eeg, negative_eeg, smri, args, fc_target=None):
    t_view = t.view(-1, 1, 1, 1, 1, 1)
    out = model((1.0 - t_view) * noise + t_view * residual_target, t, eeg, smri, negative_eeg=negative_eeg)
    d, c = out["deterministic"], out["correction"]
    # flow matching on the correction coordinate, with D detached
    c_target = residual_target - d.detach()
    c_xt = (1.0 - t_view) * noise + t_view * c_target
    velocity = (c - c_xt) / (1.0 - t_view).clamp_min(1e-3)
    losses = {
        "static": F.mse_loss(out["anatomy"].float(), anatomy_target.float()),
        "flow": F.mse_loss(velocity.float(), (c_target - noise).float()),
        "direct": normalized_mse(d, residual_target),
        "derivative": normalized_mse(d[:, :, 1:] - d[:, :, :-1], residual_target[:, :, 1:] - residual_target[:, :, :-1]),
    }
    if fc_target is not None:
        losses["fc"] = fc_loss(out["clean"][:fc_target.shape[0]], fc_target, pool=tuple(args.fc_pool))
    pos = delta_spatial_cosine(out["positive_deterministic"], residual_target.detach())
    neg = delta_spatial_cosine(out["negative_deterministic"], residual_target.detach())
    tau = args.rank_temperature
    losses["anchor"] = (1.0 - pos).mean()
    losses["rank"] = (tau * F.softplus((neg - pos + args.rank_margin) / tau)).mean()
    losses["orthogonal"], losses["smoothness"] = _unwrap(model).regularizers(d)
    return losses, pos, neg


def _weighted_sum(losses, weights):
    return sum(weights[k] * losses[k] for k in weights)


def compute_losses_simultaneous(model, batch, device, args, epoch, training):
    """Each window is paired with a within-run (+16 TR) and a cross-subject control EEG. epoch is 0-based."""
    eeg, shifted, cross, smri, target = (batch[k].to(device, non_blocking=True) for k in
                                         ("eeg", "shifted_eeg", "cross_eeg", "smri_enc", "fmri_enc"))
    n = target.shape[0]
    residual_target = temporal_center(target)
    noise = residual_noise_like(residual_target)
    t = sample_flow_time(n, device)
    two = lambda x: torch.cat((x, x), dim=0)  # noqa: E731
    losses, pos, neg = _objective(model, two(residual_target), two(target.mean(dim=2)), two(noise), two(t),
                                  two(eeg), torch.cat((shifted, cross), dim=0), two(smri), args, fc_target=target)

    use_d = args.variant != "no_eeg"
    use_c = args.variant != "no_flow"
    weights = {
        "static": args.lambda_static,
        "flow": args.lambda_flow if use_c and not (training and epoch < args.flow_warmup_epochs) else 0.0,
        "direct": args.lambda_direct if use_d else 0.0,
        "derivative": args.lambda_derivative if use_d else 0.0,
        "anchor": args.lambda_anchor if use_d else 0.0,
        "rank": args.lambda_rank if use_d else 0.0,
        "orthogonal": args.lambda_orthogonal if use_d else 0.0,
        "smoothness": args.lambda_direct_smoothness if use_d else 0.0,
        "fc": args.lambda_fc,
    }
    total = _weighted_sum(losses, weights)
    stats = {"total": total, **losses, "positive_score": pos.mean(), "shifted_score": neg[:n].mean(),
             "cross_score": neg[n:].mean(),
             # checkpoint selection on the validation split
             "score_gap": pos.mean() - 0.5 * (neg[:n].mean() + neg[n:].mean())}
    return total, {k: v.detach() for k, v in stats.items()}


def compute_losses_hbn(model, batch, device, args, epoch):
    """One cross-subject control per window (HBN EEG and fMRI are not simultaneous). epoch is 1-based."""
    eeg, cross, smri, target = (batch[k].to(device, non_blocking=True) for k in
                                ("eeg", "cross_eeg", "smri_enc", "fmri_enc"))
    residual_target = temporal_center(target)
    noise = residual_noise_like(residual_target)
    t = sample_flow_time(target.shape[0], device)
    losses, pos, neg = _objective(model, residual_target, target.mean(dim=2), noise, t, eeg, cross, smri, args)
    weights = {
        "static": args.lambda_static,
        "flow": 0.0 if epoch < args.flow_warmup_epochs else args.lambda_flow,
        "direct": args.lambda_direct,
        "derivative": args.lambda_derivative,
        "anchor": args.lambda_anchor,
        "rank": args.lambda_rank,
        "orthogonal": args.lambda_orthogonal,
        "smoothness": args.lambda_direct_smoothness,
    }
    total = _weighted_sum(losses, weights)
    stats = {"total": total, "static": losses["static"], "flow": losses["flow"], "direct": losses["direct"],
             "positive_score": pos.mean(), "cross_score": neg.mean(), "score_gap": pos.mean() - neg.mean()}
    return total, {k: v.detach().item() for k, v in stats.items()}
