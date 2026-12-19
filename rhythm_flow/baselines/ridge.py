"""Band-power ridge regression from the EEG, the linear baseline on the simultaneous cohorts.

Features: log band power per channel and TR (delta to gamma), centred over the window, scaled by the training SD and
expanded by a 6-s FIR. lambda is chosen by leave-one-training-subject-out.

    regional  ridge to the 64 regional BOLD series, scored by the regional correlation r under the EEG swaps
    latent    ridge to the temporally centred fMRI latent; LinearEEGBranch puts the fit in place of D (C = 0)

    python -m rhythm_flow.baselines.ridge regional --data_root <data_root> --split splits/ds002336_cv_fold0.json \
        --eval_split test --target_series_dir <targets> --output <out>/ridge_ds002336_cv0.json
    python -m rhythm_flow.baselines.ridge latent --data_root <data_root> --split splits/ds002336_cv_fold0.json \
        --output <out>/ridge_latent_ds002336_cv0.npz
"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from rhythm_flow.data.simultaneous_align import EEG_HZ
from rhythm_flow.data.simultaneous_dataset import SimultaneousDataset, read
from rhythm_flow.metrics.temporal import (NEAR_CONSTANT_EPS, TargetSeries, region_correlations, swap_statistics,
                                         write_json)
from rhythm_flow.vae import load_vae

T = 16
BANDS = ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))
EPS = 1e-6
FIR_SECONDS = 6.0
REGIONAL_LAMBDAS = tuple(float(10.0 ** e) for e in np.arange(-1.0, 7.0 + 1e-9, 0.5))
LATENT_LAMBDAS = tuple(float(10.0 ** e) for e in np.arange(-1.0, 9.0 + 1e-9, 0.5))
TRAIN_CROSS_SEED = 12345


# features
def normalize_window(eeg):
    """Per-channel z-score over the window (float32)."""
    e = np.asarray(eeg, dtype=np.float32)
    e = e - e.mean(1, keepdims=True)
    return (e / (e.std(1, keepdims=True) + 1e-6)).astype(np.float32)


def log_band_power(eeg, samples_per_tr):
    """(C, 16 * spt) -> (16, 5C) log band power per TR, feature index 5 * channel + band."""
    spt = samples_per_tr
    seg = np.asarray(eeg, np.float64).reshape(eeg.shape[0], T, spt)
    seg = seg - seg.mean(axis=-1, keepdims=True)
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(spt) / spt)
    psd = np.abs(np.fft.rfft(seg * w, axis=-1)) ** 2 / (EEG_HZ * np.sum(w ** 2))
    psd[..., 1:(spt + 1) // 2] *= 2.0
    f = np.fft.rfftfreq(spt, 1.0 / EEG_HZ)
    bp = np.stack([psd[..., (f >= lo) & (f < hi)].sum(-1) * (EEG_HZ / spt) for lo, hi in BANDS], axis=-1)
    return np.log(bp + EPS).transpose(1, 0, 2).reshape(T, -1)


def window_features(eeg, samples_per_tr):
    return log_band_power(normalize_window(eeg), samples_per_tr)


def center_frames(A):
    """(n, T, q) centred over T; a constant series gives exactly 0."""
    D = A - A[:, :1]
    return D - D.mean(axis=1, keepdims=True)


def fir(A, lags):
    """(n, T, q) -> (n, T, q * (lags + 1)), lag k = A shifted by k frames, zero before the window start."""
    n, t, q = A.shape
    out = np.zeros((n, t, q * (lags + 1)))
    for k in range(lags + 1):
        out[:, k:, k * q:(k + 1) * q] = A[:, :t - k]
    return out


def feature_scale(Fc):
    s = Fc.reshape(-1, Fc.shape[-1]).std(axis=0)
    return np.where(s > 0, s, 1.0)


def design(F, scale, lags):
    return fir(center_frames(F) / scale, lags)


def fir_lags(samples_per_tr):
    return int(round(FIR_SECONDS * EEG_HZ / samples_per_tr))


class RidgePath:
    """Multi-output ridge for every lambda from one eigendecomposition of X'X."""

    def __init__(self, X, Z):
        e, V = np.linalg.eigh(X.T @ X)
        self.e, self.V = np.clip(e, 0.0, None), V
        self.B = V.T @ (X.T.astype(Z.dtype, copy=False) @ Z).astype(np.float64, copy=False)

    def coef(self, lam):
        return self.V @ (self.B / (self.e + lam)[:, None])

    def predict(self, X, lams):
        A = X @ self.V
        for lam in lams:
            yield A @ (self.B / (self.e + lam)[:, None])


# data
class Targets:
    """Target region series of windows; the VAE is loaded only for a window missing from the cache."""

    def __init__(self, cache_dir, device=None):
        self.series = TargetSeries(None, cache_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def __call__(self, windows):
        out = []
        for w in windows:
            key, latent = w.eeg_path.stem, None
            if self.series.cache_dir is None or not (self.series.cache_dir / f"{key}.npz").is_file():
                if self.series.vae is None:
                    self.series.vae = load_vae(self.device)
                latent = read(w.fmri_path, "fmri_enc").float().to(self.device)
            out.append(self.series(key, latent))
        return np.stack(out)


def region_stats(Y):
    """Per-region mean and SD over every frame of the windows."""
    A = np.asarray(Y, dtype=np.float64).reshape(-1, Y.shape[-1])
    return A.mean(0), A.std(0)


def load_eegs(dataset, windows, workers):
    """EEG of the windows as float32 arrays; None gives the all-zero EEG."""
    def load(w):
        return np.zeros((63, dataset.window_samples), np.float32) if w is None else dataset.load_eeg(w).numpy()
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(load, windows))


def eeg_features(dataset, windows, samples_per_tr, workers):
    return np.stack([window_features(x, samples_per_tr) for x in load_eegs(dataset, windows, workers)])


def eeg_swap_rows(data, targets, predict):
    """Per-window r of the matched, within-run, cross-subject and all-zero EEG.
    predict maps a list of windows (None: all-zero EEG) to their (T, R) predictions."""
    by_run = defaultdict(list)
    for w in data.all_windows.values():
        by_run[w.run_key].append(w)
    for run in by_run.values():
        run.sort(key=lambda w: w.window)
    cross = {w: data.cross(w) for w in data.records}
    windows = sorted({c for w in data.records for c in by_run[w.run_key] + [cross[w]]}, key=lambda w: w.eeg_path)
    P = dict(zip(windows + [None], predict(windows + [None])))
    rows = []
    for w, y in zip(data.records, targets(data.records)):
        donors = [c for c in by_run[w.run_key] if c.window != w.window]
        r = {c: region_correlations(y, P[c])["r"] for c in [w, cross[w], None, *donors]}
        rows.append({"subject": w.subject, "task": w.task, "run": w.run, "window": w.window,
                     "source_key": w.eeg_path.stem, "r_correct": r[w], "r_within": [r[c] for c in donors],
                     "within_windows": [c.window for c in donors], "r_cross": r[cross[w]],
                     "cross_source_key": cross[w].eeg_path.stem, "r_zero": r[None]})
    return rows


def training_data(args):
    train = SimultaneousDataset(args.data_root, args.split, "train", cross_seed=TRAIN_CROSS_SEED)
    spt = train.window_samples // T
    F = eeg_features(train, train.records, spt, args.workers)
    subjects = np.array([w.subject for w in train.records])
    return train, F, subjects, spt


# regional ridge
def window_r(Y, P):
    """Regional r of many windows (n, T, R) and the number of prediction regions skipped as constant."""
    y, p = np.asarray(Y, np.float64), np.asarray(P, np.float64)
    skip_p = p.std(axis=1) <= NEAR_CONSTANT_EPS * (1.0 + np.abs(p.mean(axis=1)))
    use = ~((y.std(axis=1) <= NEAR_CONSTANT_EPS * (1.0 + np.abs(y.mean(axis=1)))) | skip_p)
    yc, pc = y - y.mean(axis=1, keepdims=True), p - p.mean(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.clip((yc * pc).sum(axis=1) / np.sqrt((yc * yc).sum(axis=1) * (pc * pc).sum(axis=1)), -1.0, 1.0)
        r = np.where(use, r, 0.0)
        n = use.sum(axis=1)
        return np.where(n > 0, r.sum(axis=1) / np.maximum(n, 1), np.nan), skip_p.sum(axis=1)


def select_regional_lambda(F, Y, subjects, lags):
    """Leave-one-training-subject-out mean window r; a lambda giving a constant region is not eligible."""
    curves, skipped = [], []
    for s in sorted(set(subjects)):
        tr, va = subjects != s, subjects == s
        mu, sd = region_stats(Y[tr])
        Z = (Y.astype(np.float64) - mu) / sd
        scale = feature_scale(center_frames(F[tr]))
        Xtr, Xva = design(F[tr], scale, lags), design(F[va], scale, lags)
        path = RidgePath(Xtr.reshape(-1, Xtr.shape[-1]), center_frames(Z[tr]).reshape(-1, Y.shape[-1]))
        r, n_skip = [], []
        for q in path.predict(Xva.reshape(-1, Xva.shape[-1]), REGIONAL_LAMBDAS):
            rw, sk = window_r(Y[va], q.reshape(-1, T, Y.shape[-1]) * sd + mu)
            r.append(float(np.nanmean(rw)))
            n_skip.append(int(sk.sum()))
        curves.append(r)
        skipped.append(n_skip)
    curve = np.mean(curves, axis=0)
    eligible = np.all(np.array(skipped) == 0, axis=0)
    if not eligible.any():
        raise SystemExit("every lambda gives a constant prediction region")
    return int(np.nanargmax(np.where(eligible, curve, -np.inf))), curve, eligible


def regional(args):
    train, F_tr, subjects, spt = training_data(args)
    lags = fir_lags(spt)
    targets = Targets(args.target_series_dir, args.device)
    Y_tr = targets(train.records)
    best, curve, eligible = select_regional_lambda(F_tr, Y_tr, subjects, lags)
    lam = REGIONAL_LAMBDAS[best]

    mu, sd = region_stats(Y_tr)
    scale = feature_scale(center_frames(F_tr))
    X = design(F_tr, scale, lags).reshape(-1, F_tr.shape[-1] * (lags + 1))
    W = RidgePath(X, center_frames((Y_tr.astype(np.float64) - mu) / sd).reshape(-1, Y_tr.shape[-1])).coef(lam)

    data = SimultaneousDataset(args.data_root, args.split, args.eval_split, cross_seed=args.cross_seed)
    if {w.subject for w in data.records} & set(subjects):
        raise SystemExit("evaluation subjects overlap the training subjects")

    def predict(windows):
        return [(design(f[None], scale, lags)[0] @ W) * sd + mu for f in eeg_features(data, windows, spt, args.workers)]

    rows = eeg_swap_rows(data, targets, predict)
    per_subject, summary = swap_statistics(rows, args.n_permutations, args.perm_seed)
    write_json(args.output, {
        "model": "ridge", "dataset": data.dataset, "split": Path(args.split).name, "eval_split": args.eval_split,
        "lambda": lam, "lambda_grid": list(REGIONAL_LAMBDAS), "lambda_curve": curve.tolist(),
        "lambda_eligible": eligible.tolist(), "fir_lags": lags, "train_subjects": sorted(set(subjects)),
        "n_train_windows": len(train.records), "summary": summary, "per_subject": per_subject, "per_window": rows})
    print(json.dumps({"lambda": lam, **{k: summary[k] for k in ("mean_r_correct", "mean_r_within", "mean_advantage",
                                                                  "n_positive", "n_subjects", "wilcoxon_p")}}))


# latent ridge
def delta_cosine(pred, target):
    """(n, T, m) -> (n,) cosine of the flattened frame-to-frame changes."""
    dp = np.diff(pred, axis=1).reshape(pred.shape[0], -1)
    dt = np.diff(target, axis=1).reshape(target.shape[0], -1)
    den = np.maximum(np.linalg.norm(dp, axis=1) * np.linalg.norm(dt, axis=1), 1e-6)
    return np.clip((dp * dt).sum(1) / den, -1.0, 1.0)


def centred_latent(w):
    """(T, C * h * w * d) temporally centred fMRI latent of a window, and its (C, h, w, d) shape."""
    lat = read(w.fmri_path, "fmri_enc").float()
    lat = lat - lat.mean(dim=1, keepdim=True)
    return lat.permute(1, 0, 2, 3, 4).reshape(T, -1).numpy().astype(np.float32), (lat.shape[0], *lat.shape[2:])


def latent(args):
    train, F, subjects, spt = training_data(args)
    lags = fir_lags(spt)
    latents = [centred_latent(w) for w in train.records]
    Z = np.stack([z for z, _ in latents])
    m, p = Z.shape[-1], F.shape[-1] * (lags + 1)
    sd = Z.reshape(-1, m).std(axis=0)
    sd = np.where(sd > 1e-6, sd, 1e-6).astype(np.float32)
    Z = Z / sd

    # leave one training subject out; criterion: mean delta cosine of the held-out windows
    names = sorted(set(subjects))
    crit = np.zeros((len(names), len(LATENT_LAMBDAS)))
    for i, s in enumerate(names):
        tr, va = subjects != s, subjects == s
        scale = feature_scale(center_frames(F[tr]))
        path = RidgePath(design(F[tr], scale, lags).reshape(-1, p), Z[tr].reshape(-1, m))
        for j, q in enumerate(path.predict(design(F[va], scale, lags).reshape(-1, p), LATENT_LAMBDAS)):
            crit[i, j] = float(delta_cosine(q.reshape(-1, T, m), Z[va]).mean())
    curve = crit.mean(0)
    lam = LATENT_LAMBDAS[int(curve.argmax())]

    scale = feature_scale(center_frames(F))
    W = RidgePath(design(F, scale, lags).reshape(-1, p), Z.reshape(-1, m)).coef(lam).astype(np.float32)
    meta = {"dataset": train.dataset, "split": Path(args.split).name, "n_train_windows": len(train.records),
            "train_subjects": names, "lambda": lam, "lambda_grid": list(LATENT_LAMBDAS),
            "lambda_curve": curve.tolist(), "fir_lags": lags, "samples_per_tr": spt}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, W=W, feature_scale=scale.astype(np.float32), sd_lat=sd, L=np.int64(lags), spt=np.int64(spt),
             latent_shape=np.array(latents[0][1], dtype=np.int64), meta=np.array(json.dumps(meta)))
    print(f"lambda {lam:g}, held-out delta cosine {curve.max():+.6f}, wrote {args.output}")


class LinearEEGBranch:
    """D = linear map of EEG band power, C = 0; anatomy and composition from a RhythmFlow model."""

    conditional_flow = False
    eeg_samples = None  # whole window

    def __init__(self, path, model, device):
        with np.load(path) as z:
            self.W = torch.from_numpy(z["W"].astype(np.float32)).to(device)
            self.scale = z["feature_scale"].astype(np.float64)
            self.sd = torch.from_numpy(z["sd_lat"].astype(np.float32)).to(device)
            self.lags, self.samples_per_tr = int(z["L"]), int(z["spt"])
            self.latent_shape = tuple(int(v) for v in z["latent_shape"])
            self.meta = json.loads(str(z["meta"]))
        self.model, self.device = model, device

    def encode_eeg(self, eeg):
        F = np.stack([window_features(x, self.samples_per_tr) for x in eeg.detach().cpu().numpy()])
        return torch.from_numpy(design(F, self.scale, self.lags).astype(np.float32)).to(self.device)

    def predict_deterministic(self, features):
        y = (features @ self.W) * self.sd
        C, h, w, d = self.latent_shape
        return y.view(y.shape[0], T, C, h, w, d).permute(0, 2, 1, 3, 4, 5).contiguous()

    def predict_anatomy(self, smri):
        return self.model.predict_anatomy(smri)

    def compose(self, anatomy, residual):
        return self.model.compose(anatomy, residual)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("regional", "latent"):
        s = sub.add_parser(name)
        s.add_argument("--data_root", required=True)
        s.add_argument("--split", required=True, help="split file; the ridge is fitted on its training subjects")
        s.add_argument("--workers", type=int, default=8, help="threads reading the EEG windows")
        s.add_argument("--output", required=True)
        if name == "regional":
            s.add_argument("--eval_split", choices=("validation", "test"), default="test")
            s.add_argument("--target_series_dir", default=None, help="cache of decoded target series")
            s.add_argument("--device", default=None, help="device of the VAE for targets missing from the cache")
            s.add_argument("--cross_seed", type=int, default=2027)
            s.add_argument("--n_permutations", type=int, default=5000)
            s.add_argument("--perm_seed", type=int, default=17)
    args = p.parse_args()
    {"regional": regional, "latent": latent}[args.command](args)


if __name__ == "__main__":
    main()
