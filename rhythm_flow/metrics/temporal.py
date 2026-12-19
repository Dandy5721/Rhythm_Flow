"""Regional BOLD correlation of a predicted window and the paired EEG-swap test on it.

The score r of a window is the mean over the 64 regions of the Pearson correlation, over its T frames, between the
target and the predicted region series. Regions where either series is constant are skipped. Every model is scored
by these functions.
"""

import contextlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from rhythm_flow.metrics.benchmark import roi_series
from rhythm_flow.vae import decode_latents

NEAR_CONSTANT_EPS = 1e-7
TARGET_DECODE_BATCH = 4


def near_constant(series, eps=NEAR_CONSTANT_EPS):
    """(T, R) -> (R,) True where a region series is constant over the frames."""
    x = np.asarray(series, dtype=np.float64)
    return x.std(axis=0) <= eps * (1.0 + np.abs(x.mean(axis=0)))


def region_correlations(target, prediction):
    """r of one window: mean, median and fraction of positive regional correlations, and the regions used."""
    y = np.asarray(target, dtype=np.float64)
    p = np.asarray(prediction, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 2:
        raise ValueError(f"target and prediction must share a (T, R) shape, got {y.shape} and {p.shape}")
    use = ~(near_constant(y) | near_constant(p))
    r = np.full(y.shape[1], np.nan)
    if use.any():
        yc = y[:, use] - y[:, use].mean(axis=0)
        pc = p[:, use] - p[:, use].mean(axis=0)
        r[use] = np.clip((yc * pc).sum(axis=0) / np.sqrt((yc * yc).sum(axis=0) * (pc * pc).sum(axis=0)), -1.0, 1.0)
    ru = r[use]
    return {"r": float(ru.mean()) if ru.size else float("nan"),
            "r_median": float(np.median(ru)) if ru.size else float("nan"),
            "frac_pos": float((ru > 0).mean()) if ru.size else float("nan"),
            "n_used": int(use.sum()), "r_regions": r}


@contextlib.contextmanager
def fp32():
    """Disable TF32 inside the block: the decoded fluctuations are ~1e-4 of the static level."""
    old = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old


@torch.no_grad()
def region_series(vae, latents, frame_batch=TARGET_DECODE_BATCH):
    """(B, C, T, h, w, d) latents -> list of B decoded (T, 64) region series, decoded in FP32."""
    with fp32():
        volumes = decode_latents(vae, latents, frame_batch=frame_batch)
    return [roi_series(v.numpy()) for v in volumes]


class TargetSeries:
    """Decoded target series, optionally cached in a directory shared by all models."""

    def __init__(self, vae, cache_dir=None):
        self.vae = vae
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def __call__(self, key, latent):
        path = self.cache_dir / f"{key}.npz" if self.cache_dir else None
        if path is not None and path.is_file():
            with np.load(path) as f:
                return np.array(f["series"], dtype=np.float32)
        series = region_series(self.vae, latent[None])[0].astype(np.float32)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            with open(tmp, "wb") as f:
                np.savez(f, series=series)
            if path.exists():  # another evaluator wrote it first: keep its copy
                tmp.unlink()
                return self(key, latent)
            os.replace(tmp, path)
        return series


def finite(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, bool) and math.isfinite(float(x))


def permutation_null(observed, donors, n_permutations, rng):
    """Null of a subject mean: every draw takes, per window, one value of its donors plus its own observed value."""
    pools = [np.append(np.asarray(d, dtype=np.float64), o) for o, d in zip(observed, donors)]
    null = np.empty(n_permutations)
    for b in range(n_permutations):
        null[b] = np.mean([pool[rng.integers(pool.size)] for pool in pools])
    return null


def p_value(observed, null):
    """One-sided (b + 1) / (M + 1)."""
    return float((1 + np.sum(null >= observed)) / (1 + null.size))


def across_subjects(values, alternative="greater"):
    """Count of positive values, Wilcoxon signed-rank and sign test over subjects."""
    from scipy.stats import binomtest, wilcoxon
    a = np.asarray([v for v in values if finite(v)], dtype=np.float64)
    n_pos, n_neg = int((a > 0).sum()), int((a < 0).sum())
    out = {"n_subjects": int(a.size), "n_positive": n_pos, "wilcoxon_p": float("nan"), "sign_p": float("nan")}
    if n_pos + n_neg > 0:
        out["sign_p"] = float(binomtest(n_pos, n_pos + n_neg, 0.5, alternative=alternative).pvalue)
        with contextlib.suppress(ValueError):  # all differences zero
            out["wilcoxon_p"] = float(wilcoxon(a, alternative=alternative).pvalue)
    return out


def swap_statistics(per_window, n_permutations=5000, seed=17):
    """Per-subject advantage r_correct - mean(r_within) with its permutation p, and the summary over subjects.

    Rows need subject, r_correct and r_within (list); r_zero and r_cross are optional.
    """
    rng = np.random.default_rng(seed)
    per_subject = []
    for subject in sorted({row["subject"] for row in per_window}):
        rows, donors = [], []
        for row in per_window:
            if row["subject"] != subject or not finite(row.get("r_correct")):
                continue
            d = [float(v) for v in row.get("r_within") or [] if finite(v)]
            if d:
                rows.append(row)
                donors.append(d)
        if not rows:
            per_subject.append({"subject": subject, "n_windows": 0})
            continue
        rc = [float(row["r_correct"]) for row in rows]
        within = [float(np.mean(d)) for d in donors]
        observed = float(np.mean(rc))
        entry = {"subject": subject, "n_windows": len(rows), "mean_r_correct": observed,
                 "mean_r_within": float(np.mean(within)),
                 "advantage": float(np.mean([c - w for c, w in zip(rc, within)])),
                 "p_within_perm": p_value(observed, permutation_null(rc, donors, n_permutations, rng))}
        for key in ("zero", "cross"):
            pairs = [(float(row["r_correct"]), float(row[f"r_{key}"])) for row in rows if finite(row.get(f"r_{key}"))]
            if pairs:
                entry[f"mean_r_{key}"] = float(np.mean([v for _, v in pairs]))
                entry[f"advantage_vs_{key}"] = float(np.mean([c - v for c, v in pairs]))
        per_subject.append(entry)
    valid = [s for s in per_subject if s["n_windows"] > 0]
    summary = {"mean_r_correct": float(np.mean([s["mean_r_correct"] for s in valid])),
               "mean_r_within": float(np.mean([s["mean_r_within"] for s in valid])),
               "mean_advantage": float(np.mean([s["advantage"] for s in valid])),
               **across_subjects([s["advantage"] for s in valid]),
               "n_windows": sum(s["n_windows"] for s in valid),
               "subjects_p_below_0p05": sum(s["p_within_perm"] <= 0.05 for s in valid)}
    for key in ("zero", "cross"):
        have = [s for s in valid if f"advantage_vs_{key}" in s]
        if have:
            summary[f"mean_r_{key}"] = float(np.mean([s[f"mean_r_{key}"] for s in have]))
            summary[f"mean_advantage_vs_{key}"] = float(np.mean([s[f"advantage_vs_{key}"] for s in have]))
            summary[f"vs_{key}"] = across_subjects([s[f"advantage_vs_{key}"] for s in have])
    return per_subject, summary


def correct_only_statistics(per_window):
    """Summary of a model whose prediction does not depend on the EEG (no paired test)."""
    per_subject = []
    for subject in sorted({row["subject"] for row in per_window}):
        vals = [float(row["r_correct"]) for row in per_window if row["subject"] == subject and finite(row.get("r_correct"))]
        per_subject.append({"subject": subject, "n_windows": len(vals),
                            "mean_r_correct": float(np.mean(vals)) if vals else float("nan")})
    valid = [s for s in per_subject if s["n_windows"] > 0]
    return per_subject, {"mean_r_correct": float(np.mean([s["mean_r_correct"] for s in valid])),
                         "n_subjects": len(valid), "n_windows": sum(s["n_windows"] for s in valid)}


def json_safe(obj):
    """Strict JSON: non-finite floats become null, numpy values become Python values."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        return json_safe(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(json_safe(payload), indent=1, allow_nan=False))
    os.replace(tmp, path)
