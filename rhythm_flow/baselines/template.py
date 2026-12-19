"""EEG-free per-frame template on the simultaneous cohorts.

The prediction is the mean training target of each frame, the same for every test window of a fold.

    python -m rhythm_flow.baselines.template --data_root <data_root> --target_series_dir <targets> \
        --splits splits/ds002336_cv_fold{0,1,2,3,4}.json --output <out>/template_ds002336.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from rhythm_flow.baselines.ridge import TRAIN_CROSS_SEED, Targets, region_stats
from rhythm_flow.data.simultaneous_dataset import SimultaneousDataset
from rhythm_flow.metrics.temporal import region_correlations, write_json


def fold(args, split, targets):
    train = SimultaneousDataset(args.data_root, split, "train", cross_seed=TRAIN_CROSS_SEED)
    test = SimultaneousDataset(args.data_root, split, "test", cross_seed=args.cross_seed)
    Y = targets(train.records)
    mu, sd = region_stats(Y)
    template = ((Y.astype(np.float64) - mu) / sd).mean(axis=0) * sd + mu
    return [{"subject": w.subject, "task": w.task, "run": w.run, "window": w.window, "source_key": w.eeg_path.stem,
             "split": Path(split).name, "r": region_correlations(y, template)["r"]}
            for w, y in zip(test.records, targets(test.records))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", required=True)
    p.add_argument("--splits", nargs="+", required=True, help="cross-validation split files of one cohort")
    p.add_argument("--target_series_dir", default=None, help="cache of decoded target series")
    p.add_argument("--device", default=None, help="device of the VAE for targets missing from the cache")
    p.add_argument("--cross_seed", type=int, default=2027)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    targets = Targets(args.target_series_dir, args.device)
    rows = [row for split in args.splits for row in fold(args, split, targets)]
    per_subject, folds = {}, {}
    for row in rows:
        per_subject.setdefault(row["subject"], []).append(row["r"])
        folds.setdefault(row["subject"], set()).add(row["split"])
    if any(len(f) > 1 for f in folds.values()):
        raise SystemExit("a subject is a test subject of two folds")
    per_subject = {s: float(np.mean(v)) for s, v in sorted(per_subject.items())}
    values = np.array(list(per_subject.values()))
    out = {"model": "template", "dataset": json.loads(Path(args.splits[0]).read_text())["dataset"],
           "splits": [Path(s).name for s in args.splits], "mean_r": float(values.mean()),
           "n_subjects": int(values.size), "n_windows": len(rows), "per_subject_r": per_subject, "per_window": rows}
    write_json(args.output, out)
    print(f"{out['dataset']}: template r {out['mean_r']:.4f} over {out['n_subjects']} subjects")


if __name__ == "__main__":
    main()
