"""Paired evaluation on a simultaneous cohort.

    python -m rhythm_flow.eval.evaluate_simultaneous --run_dir runs/ds002336_full --dataset ds002336 \
        --data_root <data_root> --output results/ds002336_full.json

For every window and generation seed the correction C is integrated once from a noise tensor fixed
by the seed and the window, and shared by all EEG conditions (correct, zero, within-run +16 TR,
cross-subject), so conditions differ only through D. Predictions and targets are decoded with the
VAE. Metrics are averaged over seeds, then windows, runs and subjects.
"""

import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from rhythm_flow.checkpoints import add_checkpoint_arguments, resolve_checkpoint  # noqa: E402
from rhythm_flow.data.simultaneous_dataset import SimultaneousDataset  # noqa: E402
from rhythm_flow.metrics.benchmark import (brain_mask, compute_mse, compute_psnr, compute_rsa_roi,  # noqa: E402
                                           compute_rsa_temporal, compute_ssim, roi_series)
from rhythm_flow.metrics.scores import latent_metrics  # noqa: E402
from rhythm_flow.models.ops import residual_noise_like, temporal_center  # noqa: E402
from rhythm_flow.models.rhythm_flow import load_model, paired_predictions  # noqa: E402
from rhythm_flow.vae import decode_latents, load_vae  # noqa: E402

SPLITS = Path(__file__).resolve().parents[2] / "splits"
CONDITIONS = ("correct", "zero", "within_run_shifted", "cross_subject")
ERROR_METRICS = {"voxel_mse", "latent_full_mse", "latent_residual_mse", "latent_delta_mse"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_checkpoint_arguments(p, default_rule="conditioning_gap")
    p.add_argument("--dataset", choices=("ds002336", "ds002338"), required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--split", default=None, help="split file (default splits/<dataset>.json)")
    p.add_argument("--eval_split", choices=("validation", "test"), default="validation")
    p.add_argument("--seeds", default="17,29,43", help="generation seeds")
    p.add_argument("--n_steps", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--max_windows_per_subject", type=int, default=0, help="0 = all")
    p.add_argument("--torch_seed", type=int, default=None, help="seed of the random initial phases")
    p.add_argument("--output", required=True)
    return p.parse_args()


def shared_noise(targets, keys, seed):
    """One noise tensor per window, fixed by the generation seed and the window key."""
    out = []
    for i, key in enumerate(keys):
        g = torch.Generator(device=targets.device)
        g.manual_seed(int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big") % (2 ** 63 - 1))
        out.append(residual_noise_like(targets[i:i + 1], generator=g))
    return torch.cat(out, dim=0)


def condition_features(model, batch, device):
    eeg = batch["eeg"].to(device)
    x = torch.cat((eeg, torch.zeros_like(eeg), batch["shifted_eeg"].to(device), batch["cross_eeg"].to(device)))
    return model.encode_eeg(x).chunk(4, dim=0)


def voxel_metrics(prediction, target):
    """Per-window decoded metrics, prediction and target (B, H, W, D, T)."""
    rows = []
    for p, t in zip(prediction.numpy(), target.numpy()):
        mask = brain_mask(t)
        gt_ts, pred_ts = roi_series(t), roi_series(p)
        rows.append({"voxel_mse": compute_mse(p, t, mask), "voxel_ssim": compute_ssim(p.transpose(3, 0, 1, 2),
                     t.transpose(3, 0, 1, 2), mask), "voxel_psnr": compute_psnr(p, t, mask),
                     "voxel_rsa_roi": compute_rsa_roi(gt_ts, pred_ts),
                     "voxel_rsa_temporal": compute_rsa_temporal(gt_ts, pred_ts)})
    return rows


def average(rows, keys, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return [{**dict(zip(keys, key)), **{m: sum(float(r[m]) for r in members) / len(members) for m in metrics}}
            for key, members in groups.items()]


def by_subject(rows, metrics):
    """Average repeated seeds, then windows, then runs."""
    rows = average(rows, ("subject", "task", "run", "window", "condition"), metrics)
    rows = average(rows, ("subject", "task", "run", "condition"), metrics)
    return average(rows, ("subject", "condition"), metrics)


def summary(values):
    x = torch.tensor(values, dtype=torch.float64)
    sd = float(x.std(unbiased=True)) if x.numel() > 1 else 0.0
    return {"mean": float(x.mean()), "sd": sd, "sem": sd / math.sqrt(x.numel())}


def paired_advantages(rows, metrics):
    """Correct minus control per subject; positive always favours the correct EEG."""
    keyed = {(r["subject"], r["task"], r["run"], r["window"], r["seed"], r["condition"]): r for r in rows}
    out = {}
    for control in CONDITIONS[1:]:
        diffs = []
        for c in (r for r in rows if r["condition"] == "correct"):
            o = keyed[(c["subject"], c["task"], c["run"], c["window"], c["seed"], control)]
            diffs.append({**{k: c[k] for k in ("subject", "task", "run", "window")}, "condition": control,
                          **{m: float(o[m]) - float(c[m]) if m in ERROR_METRICS else float(c[m]) - float(o[m])
                             for m in metrics}})
        subjects = by_subject(diffs, metrics)
        out[control] = {"per_subject": subjects, **{m: {
            "mean": summary([s[m] for s in subjects])["mean"],
            "positive_subjects": sum(s[m] > 0 for s in subjects), "n_subjects": len(subjects)} for m in metrics}}
    return out


def main():
    args = parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    if args.torch_seed is not None:
        torch.manual_seed(args.torch_seed)
        torch.cuda.manual_seed_all(args.torch_seed)
    seeds = [int(s) for s in args.seeds.split(",")]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = resolve_checkpoint(args)
    model, ckpt = load_model(checkpoint, device)
    vae = load_vae(device)

    split = args.split or str(SPLITS / f"{args.dataset}.json")
    dataset = SimultaneousDataset(args.data_root, split, args.eval_split, eeg_samples=model.eeg_samples)
    if args.max_windows_per_subject > 0:
        count, keep = defaultdict(int), []
        for i, w in enumerate(dataset.records):
            if count[w.subject] < args.max_windows_per_subject:
                keep.append(i)
                count[w.subject] += 1
        dataset = Subset(dataset, keep)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                        pin_memory=device.type == "cuda")

    rows = []
    with torch.inference_mode():
        for i, batch in enumerate(loader, 1):
            target = batch["fmri_enc"].to(device)
            anatomy = model.predict_anatomy(batch["smri_enc"].to(device))
            features = condition_features(model, batch, device)
            target_voxels = decode_latents(vae, target, frame_batch=4)
            for seed in seeds:
                noise = shared_noise(temporal_center(target), list(batch["source_key"]), seed)
                predictions, _ = paired_predictions(model, features, anatomy, noise, args.n_steps)
                for condition, prediction in zip(CONDITIONS, predictions):
                    latent = latent_metrics(prediction, target)
                    voxel = voxel_metrics(decode_latents(vae, prediction, frame_batch=4), target_voxels)
                    for b in range(target.shape[0]):
                        rows.append({"subject": batch["subject"][b], "task": batch["task"][b], "run": batch["run"][b],
                                     "window": int(batch["window"][b]), "seed": seed, "condition": condition,
                                     **{k: float(v[b]) for k, v in latent.items()}, **voxel[b]})
            print(f"[{i}/{len(loader)}]", flush=True)

    metrics = [k for k in rows[0] if k.startswith(("voxel_", "latent_"))]
    subjects = by_subject(rows, metrics)
    result = {
        "checkpoint": checkpoint, "checkpoint_epoch": ckpt.get("epoch"), "eval_split": args.eval_split,
        "generation_seeds": seeds,
        "condition_summary": {c: {"n_subjects": sum(s["condition"] == c for s in subjects),
                                  **{m: summary([s[m] for s in subjects if s["condition"] == c]) for m in metrics}}
                              for c in CONDITIONS},
        "paired_advantage_of_correct": paired_advantages(rows, metrics),
        "per_subject": subjects,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps({c: result["condition_summary"][c]["voxel_rsa_roi"]["mean"] for c in CONDITIONS}, indent=2))


if __name__ == "__main__":
    main()
