"""Per-subject permutation test of EEG specificity on a simultaneous cohort.

Anatomy, noise and the correction C are fixed for each window, and only the EEG is swapped. rho is the cosine between
the frame-to-frame changes of the predicted and the target latent. Null EEGs: the other non-overlapping windows of
the same run, windows of other subjects, and an all-zero EEG. p = (b + 1) / (M + 1) over M reassignments.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from rhythm_flow.checkpoints import add_checkpoint_arguments, resolve_checkpoint
from rhythm_flow.data.simultaneous_confounds import CONFOUND_SETS
from rhythm_flow.data.simultaneous_dataset import SimultaneousDataset, read, remove_band
from rhythm_flow.eval.evaluate_simultaneous import shared_noise, stable_seed
from rhythm_flow.metrics.scores import latent_metrics
from rhythm_flow.metrics.temporal import p_value, permutation_null
from rhythm_flow.models.ops import temporal_center
from rhythm_flow.models.rhythm_flow import integrate, load_model


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_checkpoint_arguments(p)
    p.add_argument("--data_root", required=True)
    p.add_argument("--split", required=True, help="split file, e.g. splits/ds002336.json")
    p.add_argument("--aligned_dir", default=None, help="aligned EEG cache (default from the split's lag)")
    p.add_argument("--eval_split", choices=("validation", "test"), default="validation")
    p.add_argument("--n_steps", type=int, default=20)
    p.add_argument("--generation_seed", type=int, default=17, help="seed of the shared noise and the permutations")
    p.add_argument("--cross_seed", type=int, default=2027)
    p.add_argument("--cross_match", choices=("task", "window"), default="task")
    p.add_argument("--max_cross", type=int, default=32)
    p.add_argument("--n_permutations", type=int, default=5000)
    p.add_argument("--chunk", type=int, default=32, help="EEG windows per forward pass")
    p.add_argument("--target_confounds", default=None, help="confound file of rhythm_flow.data.simultaneous_confounds")
    p.add_argument("--confound_set", choices=sorted(CONFOUND_SETS), default="fd")
    p.add_argument("--remove_band", type=float, nargs=2, default=None, metavar=("LOW", "HIGH"),
                   help="remove LOW-HIGH Hz from every EEG (LOW <= 0: high-pass at HIGH, HIGH >= 99: low-pass at LOW)")
    p.add_argument("--linear_branch", default=None, help="ridge fit of rhythm_flow.baselines.ridge latent")
    p.add_argument("--torch_seed", type=int, default=None, help="seed of the random oscillator phases")
    p.add_argument("--output", required=True)
    return p.parse_args()


def stable_choice(token, n):
    return int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big") % n


def regress_out(target, confounds):
    """Residual of every latent voxel after regressing out the standardised regressors, (1, C, T, ...)."""
    x = torch.as_tensor(confounds, dtype=torch.float64)
    x = x[:, x.std(0) > 1e-12]
    x = (x - x.mean(0)) / (x.std(0) + 1e-8)
    z = torch.cat([torch.ones(x.shape[0], 1, dtype=torch.float64), x], 1).to(target.device)
    n_frames = target.shape[2]
    y = target[0].permute(1, 0, 2, 3, 4).reshape(n_frames, -1).double()
    y = y - z @ torch.linalg.lstsq(z, y).solution
    return y.float().reshape(n_frames, target.shape[1], *target.shape[3:]).permute(1, 0, 2, 3, 4)[None]


def null_pools(dataset, cross_match, max_cross, cross_seed):
    """Within-run and cross-subject EEG windows for every evaluation window."""
    by_run, by_task = defaultdict(list), defaultdict(list)
    for x in dataset.all_windows.values():
        by_run[x.run_key].append(x)
        by_task[x.task].append(x)
    for key in by_run:
        by_run[key].sort(key=lambda x: x.window)
    pools = []
    for w in dataset.records:
        within = [x for x in by_run[w.run_key] if x.window != w.window]
        cross = sorted((x for x in by_task[w.task] if x.subject != w.subject
                        and (cross_match == "task" or (x.run, x.window) == (w.run, w.window))),
                       key=lambda x: (x.subject, x.eeg_path.name))
        if len(cross) > max_cross:
            start = stable_choice(f"{cross_seed}:{w.eeg_path.name}", len(cross))
            step = max(1, len(cross) // max_cross)
            cross = [cross[j] for j in sorted({(start + k * step) % len(cross) for k in range(max_cross)})]
        pools.append((within, cross))
    return pools


def window_rhos(model, target, anatomy, noise, eegs, args, phase_seed):
    """rho of every candidate EEG; C is integrated once (or, for a conditional flow, per EEG with shared phases)."""
    device = target.device
    if getattr(model, "conditional_flow", False):
        correction = None
    elif args.linear_branch:
        correction = torch.zeros_like(noise)
    else:
        correction = integrate(model, noise, model.encode_eeg(eegs[0][None].to(device)), anatomy,
                               args.n_steps)["correction"]
    rhos = []
    for start in range(0, len(eegs), args.chunk):
        features = model.encode_eeg(torch.stack(eegs[start:start + args.chunk]).to(device))
        n = features.shape[0]
        if correction is None:
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                torch.manual_seed(phase_seed)
                residual = integrate(model, noise.expand(n, *noise.shape[1:]).contiguous(), features,
                                     anatomy.expand(n, *anatomy.shape[1:]), args.n_steps)["residual"]
        else:
            d = model.predict_deterministic(features)
            residual = temporal_center(d + correction.expand(n, *correction.shape[1:]))
        prediction = model.compose(anatomy.expand(n, *anatomy.shape[1:]), residual)
        rhos += latent_metrics(prediction, target.expand(n, *target.shape[1:]))["latent_delta_cosine"].cpu().tolist()
    if not np.all(np.isfinite(rhos)):
        raise ValueError("non-finite rho")
    return rhos


def subject_statistics(rows, n_permutations, seed):
    """Advantages over the null means and permutation p-values per subject, and their summary."""
    rng = np.random.default_rng(seed)
    per_subject = []
    for subject in sorted({r["subject"] for r in rows}):
        sub = [r for r in rows if r["subject"] == subject]
        with_cross = [r for r in sub if r["rho_cross"]]
        within = [np.array(list(r["rho_within"].values())) for r in sub]
        cross = [np.array(r["rho_cross"]) for r in with_cross]
        correct = [r["rho_correct"] for r in sub]
        observed = float(np.mean(correct))
        p_within = p_value(observed, permutation_null(correct, within, n_permutations, rng))
        p_cross = float("nan")
        if cross:
            correct_cross = [r["rho_correct"] for r in with_cross]
            p_cross = p_value(float(np.mean(correct_cross)), permutation_null(correct_cross, cross, n_permutations, rng))
        shifted = [r["rho_correct"] - r["rho_shift_plus16tr"] for r in sub if r["rho_shift_plus16tr"] is not None]
        per_subject.append({
            "subject": subject, "n_windows": len(sub), "mean_rho_correct": observed,
            "mean_rho_zero": float(np.mean([r["rho_zero"] for r in sub])),
            "mean_rho_within_null": float(np.mean([x.mean() for x in within])),
            "mean_rho_cross_null": float(np.mean([x.mean() for x in cross])) if cross else float("nan"),
            "advantage_vs_within_null": float(np.mean([r["rho_correct"] - x.mean() for r, x in zip(sub, within)])),
            "advantage_vs_cross_null": float(np.mean([r["rho_correct"] - x.mean() for r, x in zip(with_cross, cross)]))
            if cross else float("nan"),
            "advantage_vs_shift_plus16tr": float(np.mean(shifted)) if shifted else float("nan"),
            "p_within_run_permutation": p_within,
            "p_cross_subject_permutation": p_cross,
        })

    def column(key):
        return np.array([s[key] for s in per_subject], dtype=np.float64)

    summary = {
        "n_subjects": len(per_subject),
        "subjects_positive_vs_within": int((column("advantage_vs_within_null") > 0).sum()),
        "subjects_positive_vs_cross": int((column("advantage_vs_cross_null") > 0).sum()),
        "subjects_p_within_below_0p05": int((column("p_within_run_permutation") < 0.05).sum()),
        "subjects_p_cross_below_0p05": int((column("p_cross_subject_permutation") < 0.05).sum()),
        "mean_advantage_vs_within_null_x1e3": 1e3 * float(column("advantage_vs_within_null").mean()),
        "mean_advantage_vs_cross_null_x1e3": 1e3 * float(np.nanmean(column("advantage_vs_cross_null"))),
        "mean_advantage_vs_shift_plus16tr_x1e3": 1e3 * float(np.nanmean(column("advantage_vs_shift_plus16tr"))),
    }
    return per_subject, summary


def main():
    args = parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = resolve_checkpoint(args)
    model, ckpt = load_model(checkpoint, device)
    if args.linear_branch:
        from rhythm_flow.baselines.ridge import LinearEEGBranch
        model = LinearEEGBranch(args.linear_branch, model, device)
    elif model.conditional_flow:
        model.correction_flow.share_phase_across_batch = True
    if args.torch_seed is not None:
        torch.manual_seed(args.torch_seed)
    dataset = SimultaneousDataset(args.data_root, args.split, args.eval_split, eeg_samples=getattr(model, "eeg_samples", None),
                                  cross_seed=args.cross_seed, aligned_dir=args.aligned_dir)
    confounds = torch.load(args.target_confounds, weights_only=False) if args.target_confounds else None
    columns = CONFOUND_SETS[args.confound_set]
    eeg_cache = {}

    def eeg(x):
        if x.eeg_path not in eeg_cache:
            e = dataset.load_eeg(x)
            eeg_cache[x.eeg_path] = remove_band(e, *args.remove_band) if args.remove_band else e
        return eeg_cache[x.eeg_path]

    rows = []
    pools = null_pools(dataset, args.cross_match, args.max_cross, args.cross_seed)
    with torch.inference_mode():
        for i, (w, (within, cross)) in enumerate(zip(dataset.records, pools), 1):
            target = read(w.fmri_path, "fmri_enc").float()[None].to(device)
            if confounds is not None:
                target = regress_out(target, confounds[w.eeg_path.name][:, columns])
            smri = read(dataset.aligned_dir / "smri" / f"{w.subject}.pt", "smri_enc").float()[None].to(device)
            anatomy = model.predict_anatomy(smri)
            noise = shared_noise(temporal_center(target), [w.eeg_path.stem], args.generation_seed)
            eegs = [eeg(x) for x in [w] + within + cross]
            eegs.append(torch.zeros_like(eegs[0]))
            rhos = window_rhos(model, target, anatomy, noise, eegs, args,
                               stable_seed(w.eeg_path.stem, args.generation_seed))
            rho_within = dict(zip((x.window for x in within), rhos[1:1 + len(within)]))
            rows.append({"subject": w.subject, "task": w.task, "run": w.run, "window": w.window,
                         "source_key": w.eeg_path.stem, "rho_correct": rhos[0], "rho_zero": rhos[-1],
                         "rho_within": rho_within, "rho_cross": rhos[1 + len(within):-1],
                         "rho_shift_plus16tr": rho_within.get(w.window + dataset.shift_windows)})
            if i % 10 == 0 or i == len(dataset.records):
                print(f"[{i}/{len(dataset.records)}] {w.run_key} window {w.window}: rho {rhos[0]:+.5f}", flush=True)

    per_subject, summary = subject_statistics(rows, args.n_permutations, args.generation_seed)
    out = {"checkpoint": checkpoint, "checkpoint_epoch": ckpt.get("epoch"), "args": vars(args),
           "summary": summary, "per_subject": per_subject, "per_window": rows}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
