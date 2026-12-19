"""Effect size of the EEG term.

latent    R2 and rho of the EEG term D against the temporally centred target latent on held-out windows, with the
          matched EEG and with the other windows of the same run.
regional  Variance of regional BOLD explained by the decoded prediction on held-out subjects, with a gain fitted on
          the other held-out subjects. Reads the series files written by rhythm_flow.eval.temporal.
hrf       Peak lag (TR) of the learnable kernel of each spatial mode (--variant learnable_hrf).
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from rhythm_flow.checkpoints import add_checkpoint_arguments, resolve_checkpoint
from rhythm_flow.data.simultaneous_dataset import SimultaneousDataset, read
from rhythm_flow.metrics.scores import latent_metrics
from rhythm_flow.models.ops import temporal_center
from rhythm_flow.models.rhythm_flow import load_model


def latent_effect(args):
    torch.manual_seed(args.torch_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = resolve_checkpoint(args)
    model, ckpt = load_model(checkpoint, device)
    dataset = SimultaneousDataset(args.data_root, args.split, args.eval_split, eeg_samples=model.eeg_samples)
    by_run = defaultdict(list)
    for x in dataset.all_windows.values():
        by_run[x.run_key].append(x)
    acc = defaultdict(lambda: defaultdict(float))
    with torch.inference_mode():
        for w in dataset.records:
            r = temporal_center(read(w.fmri_path, "fmri_enc").float()[None].to(device))[0]
            others = [x for x in by_run[w.run_key] if x.window != w.window]
            eeg = torch.stack([dataset.load_eeg(x) for x in [w] + others]).to(device)
            d = torch.cat([model.predict_deterministic(model.encode_eeg(eeg[i:i + 16]))
                           for i in range(0, len(eeg), 16)]).float()
            rho = latent_metrics(d, r[None].expand_as(d))["latent_delta_cosine"].double().cpu().numpy()
            dr = r[:, 1:] - r[:, :-1]
            s = acc[w.subject]
            for name, ds in (("correct", d[:1]), ("within_run", d[1:])):
                for di in ds:  # mean over the EEG windows of the squared errors
                    s[f"{name}_err"] += float(((r - di) ** 2).sum()) / len(ds)
                    s[f"{name}_derr"] += float(((dr - (di[:, 1:] - di[:, :-1])) ** 2).sum()) / len(ds)
            s["correct_rho"] += float(rho[0])
            s["within_run_rho"] += float(rho[1:].mean())
            s["total"] += float((r ** 2).sum())
            s["dtotal"] += float((dr ** 2).sum())
            s["n"] += 1
    subjects = {}
    for subject, s in sorted(acc.items()):
        subjects[subject] = {"n_windows": int(s["n"]), **{
            k: v for name in ("correct", "within_run") for k, v in (
                (f"{name}_R2", 1 - s[f"{name}_err"] / s["total"]),
                (f"{name}_dR2", 1 - s[f"{name}_derr"] / s["dtotal"]),
                (f"{name}_rho", s[f"{name}_rho"] / s["n"]))}}
    return {"checkpoint": checkpoint, "checkpoint_epoch": ckpt.get("epoch"), "split": args.split,
            "eval_split": args.eval_split, "subjects": subjects}


def load_series(paths):
    """Target and draw-averaged matched-EEG region series of every window, with the window's subject."""
    y, p, subjects = [], [], []
    for path in paths:
        with np.load(path) as f:
            y.append(f["target_series"].astype(np.float64))
            p.append(f["correct_series"].astype(np.float64).mean(1))
            subjects += [key.split("_")[1] for key in f["source_key"]]
    y, p = np.concatenate(y), np.concatenate(p)
    return y - y.mean(1, keepdims=True), p - p.mean(1, keepdims=True), np.array(subjects)


def cross_fitted_r2(y, p, subjects):
    """R2 per subject without and with a gain (global or per region) fitted on the other subjects."""
    out = {"subjects": sorted(set(subjects)), "R2_raw": [], "R2_cal_global": [], "R2_cal_region": []}
    for s in out["subjects"]:
        m, o = subjects == s, subjects != s
        total = (y[m] ** 2).sum()
        gain = (p[o] * y[o]).sum() / (p[o] ** 2).sum()
        gain_region = (p[o] * y[o]).sum((0, 1)) / (p[o] ** 2).sum((0, 1))
        out["R2_raw"].append(float(1 - ((y[m] - p[m]) ** 2).sum() / total))
        out["R2_cal_global"].append(float(1 - ((y[m] - gain * p[m]) ** 2).sum() / total))
        out["R2_cal_region"].append(float(1 - ((y[m] - gain_region * p[m]) ** 2).sum() / total))
    return out


def regional_effect(args):
    full = cross_fitted_r2(*load_series(args.series))
    reference = cross_fitted_r2(*load_series(args.reference_series))
    if full["subjects"] != reference["subjects"]:
        raise SystemExit("the two models were evaluated on different subjects")
    eeg_share = [a - b for a, b in zip(full["R2_cal_global"], reference["R2_cal_global"])]
    return {"full": full, "reference": reference, "full_minus_reference_cal_global": eeg_share,
            "mean_R2_cal_global": float(np.mean(full["R2_cal_global"])), "mean_eeg_share": float(np.mean(eeg_share))}


def hrf_peaks(args):
    models = {}
    for path in args.checkpoints:
        model, _ = load_model(path, torch.device("cpu"))
        (kernel,) = [v for k, v in model.named_parameters() if k.endswith(".hrf")]
        w = kernel.detach()[:, 0]  # (modes, taps); the last tap is lag 0
        models[path] = (w.shape[1] - 1 - w.argmax(1)).tolist()
    lags = [lag for peaks in models.values() for lag in peaks]
    return {"peak_lag_tr": models, "n_models": len(models), "n_modes": len(lags),
            "modes_peaking_at_lag_0": sum(lag == 0 for lag in lags)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("latent", help="R2 and rho of the EEG term in the latent space")
    add_checkpoint_arguments(a)
    a.add_argument("--data_root", required=True)
    a.add_argument("--split", required=True)
    a.add_argument("--eval_split", choices=("validation", "test"), default="validation")
    a.add_argument("--torch_seed", type=int, default=0, help="seed of the random oscillator phases")
    a.add_argument("--output", required=True)
    b = sub.add_parser("regional", help="cross-fitted variance of regional BOLD explained on held-out subjects")
    b.add_argument("--series", nargs="+", required=True, help="series files of RhythmFlow (all folds)")
    b.add_argument("--reference_series", nargs="+", required=True, help="series files of the sMRI-only model")
    b.add_argument("--output", required=True)
    c = sub.add_parser("hrf", help="peak lag of the learnable kernels")
    c.add_argument("--checkpoints", nargs="+", required=True)
    c.add_argument("--output", required=True)
    args = p.parse_args()
    out = {"latent": latent_effect, "regional": regional_effect, "hrf": hrf_peaks}[args.command](args)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=1))
    shown = {"latent": "subjects", "regional": ("mean_R2_cal_global", "mean_eeg_share"),
             "hrf": ("n_models", "n_modes", "modes_peaking_at_lag_0")}[args.command]
    print(json.dumps(out[shown] if isinstance(shown, str) else {k: out[k] for k in shown}, indent=1))


if __name__ == "__main__":
    main()
