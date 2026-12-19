"""Regional BOLD correlation of RhythmFlow on a simultaneous cohort and the EEG-swap test on it.

Every window is predicted from its own EEG, the other non-overlapping windows of the same run, the window-matched
EEG of another subject and an all-zero EEG. Each generation seed fixes the noise and phases of a window, so the
candidates differ only in their EEG.

Writes the result JSON and <output>.series.npz (input of `rhythm_flow.eval.effect regional`).
"""

import argparse
import math
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from rhythm_flow.checkpoints import add_checkpoint_arguments, resolve_checkpoint  # noqa: E402
from rhythm_flow.data.simultaneous_dataset import SimultaneousDataset  # noqa: E402
from rhythm_flow.eval.evaluate_simultaneous import shared_noise, stable_seed  # noqa: E402
from rhythm_flow.metrics.temporal import (TargetSeries, correct_only_statistics, region_correlations,  # noqa: E402
                                          region_series, swap_statistics, write_json)
from rhythm_flow.models.anatomy import KernelAnatomy  # noqa: E402
from rhythm_flow.models.ops import temporal_center  # noqa: E402
from rhythm_flow.models.rhythm_flow import integrate, load_model  # noqa: E402
from rhythm_flow.vae import load_vae  # noqa: E402

ENCODER_TAG, FLOW_TAG = "|eeg_encoder_phase", "|flow_phase"
DECODE_GROUP = 4  # candidate windows decoded together


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_checkpoint_arguments(p)
    p.add_argument("--data_root", required=True)
    p.add_argument("--split", required=True, help="split file, e.g. splits/ds002336_cv_fold0.json")
    p.add_argument("--eval_split", choices=("validation", "test"), default="validation")
    p.add_argument("--kernel", default=None, help="anatomy kernel of rhythm_flow.train.fit_anatomy")
    p.add_argument("--seeds", default="17,29,43", help="generation seeds")
    p.add_argument("--n_steps", type=int, default=20)
    p.add_argument("--n_permutations", type=int, default=5000)
    p.add_argument("--permutation_seed", type=int, default=17)
    p.add_argument("--cross_seed", type=int, default=2027)
    p.add_argument("--target_series_dir", default=None, help="cache of decoded target series shared by all models")
    p.add_argument("--output", required=True)
    return p.parse_args()


def fork(device):
    return torch.random.fork_rng(devices=[device] if device.type == "cuda" else [])


def encode_candidates(model, eegs, key, seed, device):
    """Each candidate EEG in its own call, all from the same initial encoder phase."""
    phase_seed = stable_seed(key + ENCODER_TAG, seed)
    features = []
    for eeg in eegs:
        with fork(device):
            torch.manual_seed(phase_seed)
            features.append(model.encode_eeg(eeg[None].to(device)))
    return torch.cat(features)


def candidate_predictions(model, target, anatomy, features, key, seed, n_steps):
    device, n = target.device, features.shape[0]
    noise = shared_noise(temporal_center(target), [key], seed)
    if model.conditional_flow:
        with fork(device):
            torch.manual_seed(stable_seed(key, seed))
            residual = integrate(model, noise.expand(n, *noise.shape[1:]).contiguous(), features,
                                 anatomy.expand(n, *anatomy.shape[1:]), n_steps)["residual"]
    else:
        with fork(device):
            torch.manual_seed(stable_seed(key + FLOW_TAG, seed))
            correction = integrate(model, noise, features[:1], anatomy, n_steps)["correction"]
        d = model.predict_deterministic(features)
        residual = temporal_center(d + correction.expand(n, *correction.shape[1:]))
    return model.compose(anatomy.expand(n, *anatomy.shape[1:]), residual)


def draw_mean(values):
    """Mean over generation seeds, undefined if any seed is."""
    return float(np.mean(values)) if all(math.isfinite(v) for v in values) else float("nan")


def main():
    args = parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = resolve_checkpoint(args)
    model, ckpt = load_model(checkpoint, device)
    if model.conditional_flow:
        model.correction_flow.share_phase_across_batch = True
    eeg_free = not model.uses_eeg and not model.conditional_flow
    anatomy_of = KernelAnatomy(args.kernel, device) if args.kernel else model.predict_anatomy
    vae = load_vae(device)
    targets = TargetSeries(vae, args.target_series_dir)
    dataset = SimultaneousDataset(args.data_root, args.split, args.eval_split, eeg_samples=model.eeg_samples,
                                  cross_seed=args.cross_seed)
    by_run = defaultdict(list)
    for x in dataset.all_windows.values():
        by_run[x.run_key].append(x)
    for key in by_run:
        by_run[key].sort(key=lambda x: x.window)

    rows, target_store, correct_store = [], [], []
    with torch.inference_mode():
        for i, w in enumerate(dataset.records, 1):
            sample = dataset[i - 1]
            key = sample["source_key"]
            within, cross = [x for x in by_run[w.run_key] if x.window != w.window], dataset.cross(w)
            eegs = [sample["eeg"]]
            if not eeg_free:
                eegs += [dataset.load_eeg(x) for x in within] + [sample["cross_eeg"], torch.zeros_like(sample["eeg"])]
            target = sample["fmri_enc"][None].to(device)
            anatomy = anatomy_of(sample["smri_enc"][None].to(device))
            y = targets(key, target[0])
            r_draws, correct_series = [], []
            for seed in seeds:
                features = encode_candidates(model, eegs, key, seed, device)
                predictions = candidate_predictions(model, target, anatomy, features, key, seed, args.n_steps)
                series = []
                for start in range(0, len(eegs), DECODE_GROUP):
                    series += region_series(vae, predictions[start:start + DECODE_GROUP])
                r_draws.append([region_correlations(y, s)["r"] for s in series])
                correct_series.append(series[0].astype(np.float32))
            r = [draw_mean([d[c] for d in r_draws]) for c in range(len(eegs))]
            row = {"subject": w.subject, "task": w.task, "run": w.run, "window": w.window, "source_key": key,
                   "r_correct": r[0], "r_correct_draws": [d[0] for d in r_draws]}
            if not eeg_free:
                row.update({"r_within": r[1:1 + len(within)], "within_windows": [x.window for x in within],
                            "r_cross": r[-2], "cross_source_key": cross.eeg_path.stem, "r_zero": r[-1]})
            rows.append(row)
            target_store.append(y)
            correct_store.append(np.stack(correct_series))
            print(f"[{i}/{len(dataset.records)}] {key} r {r[0]:+.4f}"
                  + ("" if eeg_free else f" within {np.nanmean(row['r_within']):+.4f}"), flush=True)

    if eeg_free:
        per_subject, summary = correct_only_statistics(rows)
    else:
        per_subject, summary = swap_statistics(rows, args.n_permutations, args.permutation_seed)
    output = Path(args.output)
    series_path = output.with_name(output.stem + ".series.npz")
    write_json(output, {"model": "RhythmFlow", "variant": model.variant, "checkpoint": checkpoint,
                        "checkpoint_epoch": ckpt.get("epoch"), "split": args.split, "eval_split": args.eval_split,
                        "kernel": args.kernel, "generation_seeds": seeds, "summary": summary,
                        "per_subject": per_subject, "per_window": rows})
    np.savez_compressed(series_path, source_key=np.array([r["source_key"] for r in rows]),
                        generation_seeds=np.array(seeds), target_series=np.stack(target_store),
                        correct_series=np.stack(correct_store))
    print({k: v for k, v in summary.items() if not isinstance(v, dict)})


if __name__ == "__main__":
    main()
