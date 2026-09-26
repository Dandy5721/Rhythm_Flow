"""Per-subject permutation test of EEG specificity.

    python -m rhythm_flow.eval.permutation --run_dir runs/ds002336_full --dataset ds002336 \
        --data_root <data_root> --generation_seed 17 --output results/perm_ds002336_full.json

For each window, C is integrated once (shared noise as in evaluate_simultaneous) and rho =
latent_delta_cosine of compose(A, P0(D + C)) is computed for the correct EEG, every other
non-overlapping window of the same run (within-run null), up to --max_cross same-task windows of
other subjects (cross-subject null) and a zero EEG. The statistic of a subject is its mean rho over
windows; the null redraws one EEG per window from the pool; p = (1 + #{null >= observed}) / (1 + B).
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from rhythm_flow.checkpoints import add_checkpoint_arguments, resolve_checkpoint
from rhythm_flow.data.simultaneous_dataset import SimultaneousDataset, read
from rhythm_flow.eval.evaluate_simultaneous import SPLITS, shared_noise
from rhythm_flow.metrics.scores import latent_metrics
from rhythm_flow.models.ops import temporal_center
from rhythm_flow.models.rhythm_flow import integrate_correction, load_model


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_checkpoint_arguments(p, default_rule="conditioning_gap")
    p.add_argument("--dataset", choices=("ds002336", "ds002338"), required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--split", default=None, help="split file (default splits/<dataset>.json)")
    p.add_argument("--eval_split", choices=("validation", "test"), default="validation")
    p.add_argument("--n_steps", type=int, default=20)
    p.add_argument("--generation_seed", type=int, default=17, help="seed of the shared noise and the permutations")
    p.add_argument("--cross_seed", type=int, default=2027)
    p.add_argument("--max_cross", type=int, default=32)
    p.add_argument("--n_permutations", type=int, default=5000)
    p.add_argument("--chunk", type=int, default=32, help="EEG windows per forward pass")
    p.add_argument("--torch_seed", type=int, default=None, help="seed of the random initial phases")
    p.add_argument("--output", required=True)
    return p.parse_args()


def stable_choice(token, n):
    return int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "big") % n


def subject_null(pools, n_permutations, rng):
    """Mean over windows of one EEG drawn from each window's pool, n_permutations times."""
    null = np.empty(n_permutations)
    for b in range(n_permutations):
        null[b] = np.mean([pool[rng.integers(pool.size)] for pool in pools])
    return null


def p_value(observed, null):
    return float((1 + np.sum(null >= observed)) / (1 + null.size))


def window_rhos(model, dataset, w, pools, args, device, eeg_cache):
    def eeg(x):
        if x.eeg_path not in eeg_cache:
            eeg_cache[x.eeg_path] = dataset.load_eeg(x)
        return eeg_cache[x.eeg_path]

    target = read(w.fmri_path, "fmri_enc").float()[None].to(device)
    anatomy = model.predict_anatomy(read(dataset.aligned_dir / "smri" / f"{w.subject}.pt", "smri_enc").float()[None].to(device))
    noise = shared_noise(temporal_center(target), [w.eeg_path.stem], args.generation_seed)
    model.encode_eeg(eeg(w)[None].to(device))  # draws the same random phases as the original protocol
    c = integrate_correction(model, noise, args.n_steps)
    within, cross = pools
    eegs = [eeg(x) for x in [w] + within + cross]
    eegs.append(torch.zeros_like(eegs[0]))
    rhos = []
    for start in range(0, len(eegs), args.chunk):
        d = model.predict_deterministic(model.encode_eeg(torch.stack(eegs[start:start + args.chunk]).to(device)))
        n = d.shape[0]
        prediction = model.compose(anatomy.expand(n, *anatomy.shape[1:]), temporal_center(d + c.expand(n, *c.shape[1:])))
        rhos += latent_metrics(prediction, target.expand(n, *target.shape[1:]))["latent_delta_cosine"].float().cpu().tolist()
    return rhos


def main():
    args = parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    if args.torch_seed is not None:
        torch.manual_seed(args.torch_seed)
        torch.cuda.manual_seed_all(args.torch_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = resolve_checkpoint(args)
    model, ckpt = load_model(checkpoint, device)
    split = args.split or str(SPLITS / f"{args.dataset}.json")
    dataset = SimultaneousDataset(args.data_root, split, args.eval_split, eeg_samples=model.eeg_samples,
                                  cross_seed=args.cross_seed)
    # null pools may use every non-overlapping window of the split
    by_run, by_task = defaultdict(list), defaultdict(list)
    for x in dataset.all_windows.values():
        by_run[x.run_key].append(x)
        by_task[x.task].append(x)
    for key in by_run:
        by_run[key].sort(key=lambda x: x.window)

    rows, eeg_cache = [], {}
    with torch.inference_mode():
        for i, w in enumerate(dataset.records, 1):
            within = [x for x in by_run[w.run_key] if x.window != w.window]
            cross = sorted((x for x in by_task[w.task] if x.subject != w.subject), key=lambda x: (x.subject, x.eeg_path.name))
            if len(cross) > args.max_cross:
                start = stable_choice(f"{args.cross_seed}:{w.eeg_path.name}", len(cross))
                step = max(1, len(cross) // args.max_cross)
                cross = [cross[j] for j in sorted({(start + k * step) % len(cross) for k in range(args.max_cross)})]
            rhos = window_rhos(model, dataset, w, (within, cross), args, device, eeg_cache)
            rho_within = dict(zip((x.window for x in within), rhos[1:1 + len(within)]))
            rows.append({"subject": w.subject, "task": w.task, "run": w.run, "window": w.window,
                         "rho_correct": rhos[0], "rho_zero": rhos[-1], "rho_within": rho_within,
                         "rho_shift_plus16tr": rho_within.get(w.window + dataset.shift_windows),
                         "rho_cross": rhos[1 + len(within):-1]})
            if i % 10 == 0 or i == len(dataset.records):
                print(f"[{i}/{len(dataset.records)}]", flush=True)

    rng = np.random.default_rng(args.generation_seed)
    per_subject = []
    for subject in sorted({r["subject"] for r in rows}):
        sub = [r for r in rows if r["subject"] == subject]
        observed = float(np.mean([r["rho_correct"] for r in sub]))
        within = [np.array(list(r["rho_within"].values())) for r in sub]
        with_cross = [r for r in sub if r["rho_cross"]]
        cross = [np.array(r["rho_cross"]) for r in with_cross]
        null_within = subject_null(within, args.n_permutations, rng)
        p_cross = float("nan")
        if cross:
            p_cross = p_value(float(np.mean([r["rho_correct"] for r in with_cross])),
                              subject_null(cross, args.n_permutations, rng))
        per_subject.append({
            "subject": subject, "n_windows": len(sub), "mean_rho_correct": observed,
            "mean_rho_zero": float(np.mean([r["rho_zero"] for r in sub])),
            "advantage_vs_within_null": float(np.mean([r["rho_correct"] - x.mean() for r, x in zip(sub, within)])),
            "advantage_vs_cross_null": float(np.mean([r["rho_correct"] - x.mean() for r, x in zip(with_cross, cross)]))
            if cross else float("nan"),
            "advantage_vs_shift_plus16tr": float(np.mean([r["rho_correct"] - r["rho_shift_plus16tr"] for r in sub
                                                          if r["rho_shift_plus16tr"] is not None])),
            "p_within_run_permutation": p_value(observed, null_within),
            "p_cross_subject_permutation": p_cross,
        })
    summary = {
        "n_subjects": len(per_subject),
        "subjects_positive_vs_within": sum(s["advantage_vs_within_null"] > 0 for s in per_subject),
        "subjects_positive_vs_cross": sum(s["advantage_vs_cross_null"] > 0 for s in per_subject),
        "mean_advantage_vs_within_null_x1e3": 1e3 * float(np.mean([s["advantage_vs_within_null"] for s in per_subject])),
        "mean_advantage_vs_cross_null_x1e3": 1e3 * float(np.nanmean([s["advantage_vs_cross_null"] for s in per_subject])),
        "mean_advantage_vs_shift_plus16tr_x1e3": 1e3 * float(np.mean([s["advantage_vs_shift_plus16tr"] for s in per_subject])),
    }
    out = {"checkpoint": checkpoint, "checkpoint_epoch": ckpt.get("epoch"), "args": vars(args),
           "summary": summary, "per_subject": per_subject, "per_window": rows}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
