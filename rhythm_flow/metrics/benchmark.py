"""Voxel metrics of the HBN benchmark: MSE, PSNR, SSIM (inside a brain mask), RSA-ROI, RSA-Temporal."""

import numpy as np
from skimage.metrics import structural_similarity


def brain_mask(gt, percentile=15.0):
    """gt (H, W, D, T): voxels whose mean |gt| is above the given percentile."""
    amplitude = np.abs(gt).mean(axis=-1)
    return amplitude > max(float(np.percentile(amplitude, percentile)), 1e-6)


def _data_range(pred, target):
    r = float(max(target.max(), pred.max()) - min(target.min(), pred.min()))
    return 1.0 if r < 1e-12 else r


def compute_mse(pred, target, mask=None):
    if mask is not None:
        pred, target = pred[mask], target[mask]
    return float(np.mean((pred - target) ** 2))


def compute_psnr(pred, target, mask=None):
    mse = compute_mse(pred, target, mask)
    if mse < 1e-12:
        return float("inf")
    return float(10 * np.log10(_data_range(pred, target) ** 2 / mse))


def compute_ssim(pred, target, mask=None):
    """3-D SSIM per frame, averaged; pred/target (T, H, W, D)."""
    data_range = _data_range(pred, target)
    min_dim = min(pred.shape[1:])
    win_size = max(min(7, min_dim if min_dim % 2 == 1 else min_dim - 1), 3)
    scores = []
    for t in range(pred.shape[0]):
        _, ssim_map = structural_similarity(pred[t], target[t], data_range=data_range, win_size=win_size, full=True)
        if mask is None:
            scores.append(float(ssim_map.mean()))
        else:
            scores.append(float(ssim_map[mask].mean()) if mask.any() else 0.0)
    return float(np.mean(scores))


def roi_series(volume, n_rois=64):
    """(H, W, D, T) -> (T, n_rois): means of contiguous blocks of the C-order flattened grid."""
    H, W, D, T = volume.shape
    blocks = np.array_split(volume.reshape(-1, T), min(n_rois, H * W * D), axis=0)
    return np.stack([b.mean(axis=0) for b in blocks], axis=0).T


def _correlation(a, b, eps=1e-8):
    """Pearson correlation; 0 when either vector is (numerically) constant."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size < 2:
        return 0.0
    a, b = a - a.mean(), b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom <= eps:
        return 0.0
    r = float(np.dot(a, b) / denom)
    return 0.0 if np.isnan(r) else r


def _cosine_similarity(x):
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    return x @ x.T


def _rsa(pred_rows, gt_rows):
    iu = np.triu_indices(pred_rows.shape[0], k=1)
    return _correlation(_cosine_similarity(pred_rows)[iu], _cosine_similarity(gt_rows)[iu])


def compute_rsa_roi(gt_ts, pred_ts):
    """Correlation of the ROI x ROI similarity matrices of (T, R) series."""
    return _rsa(pred_ts.T, gt_ts.T)


def compute_rsa_temporal(gt_ts, pred_ts):
    """Correlation of the T x T similarity matrices of (T, R) series."""
    return _rsa(pred_ts, gt_ts)


def evaluate_volume(pred, gt, mask_percentile=15.0):
    """All five metrics for one (H, W, D, T) prediction and target."""
    mask = brain_mask(gt, mask_percentile)
    gt_ts, pred_ts = roi_series(gt), roi_series(pred)
    return {
        "mse": compute_mse(pred, gt, mask),
        "psnr": compute_psnr(pred, gt, mask),
        "ssim": compute_ssim(pred.transpose(3, 0, 1, 2), gt.transpose(3, 0, 1, 2), mask),
        "rsa_roi": compute_rsa_roi(gt_ts, pred_ts),
        "rsa_temporal": compute_rsa_temporal(gt_ts, pred_ts),
    }


def aggregate(rows):
    """Mean and population standard deviation over subjects."""
    return {k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows]))}
            for k in rows[0]}
