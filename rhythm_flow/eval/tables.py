"""Table II and the HBN statistics of Sec. III-E from a manifest of result files (written by scripts/eval_hbn.sh).

Mean and sample SD over seeds; common = mean of per-subject seed means over the subjects every row scores. Paired
tests: two-sided Wilcoxon on the nonzero per-subject differences.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

CONDITIONS = (("temporal_gen", "temp"), ("subject_gen", "subj"), ("joint_gen", "joint"))
ZERO = 1e-9


def load_seed(paths):
    """{condition: {subject_id: row}} merged over the files of one seed."""
    merged = {}
    for path in paths:
        for condition, rows in json.loads(Path(path).read_text())["per_subject"].items():
            if condition in merged:
                raise SystemExit(f"{path}: {condition} is also in another file of the same seed")
            merged[condition] = {r["subject_id"]: r for r in rows}
    return merged


def seed_means(seeds, condition, metric):
    return [float(np.mean([r[metric] for r in s[condition].values()])) for s in seeds if condition in s]


def mean_sd(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else None, "seed_means": a.tolist()}


def per_subject(seeds, condition, metric, subjects):
    return np.array([np.mean([s[condition][k][metric] for s in seeds]) for k in subjects])


def signed_rank(a, b):
    """Subjects with a > b and a < b, and the two-sided Wilcoxon p on the nonzero differences."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[np.abs(d) > 1e-12]
    p = wilcoxon(d, method="exact" if d.size <= 50 else "approx").pvalue if d.size else float("nan")
    return {"higher": int((d > 0).sum()), "lower": int((d < 0).sum()), "n": int(d.size), "wilcoxon_p": float(p)}


def table(manifest, base):
    rows = {}
    for spec in manifest["rows"]:
        seeds = [load_seed([base / f for f in files]) for files in spec["seeds"]]
        row = {"group": spec["group"], "voxel": spec.get("voxel", False), "n_seeds": len(seeds),
               "files": spec["seeds"], "_seeds": seeds}
        for condition, _ in CONDITIONS:
            if all(condition in s for s in seeds):
                row[condition] = mean_sd(seed_means(seeds, condition, "rsa_roi"))
        if row["voxel"]:
            for metric in ("mse", "psnr"):
                row[metric] = mean_sd(seed_means(seeds, "subject_gen", metric))
        undefined = [sum(abs(r["rsa_roi"]) < ZERO for r in s["subject_gen"].values()) for s in seeds]
        row["n_undefined_per_seed"] = undefined
        row["n_undefined"] = float(np.mean(undefined))
        rows[spec["name"]] = row

    subjects = sorted(next(iter(rows.values()))["_seeds"][0]["subject_gen"])
    for name, row in rows.items():
        if any(sorted(s["subject_gen"]) != subjects for s in row["_seeds"]):
            raise SystemExit(f"{name}: the subject-generalization subjects differ from the other rows")
        row["_subject"] = dict(zip(subjects, per_subject(row["_seeds"], "subject_gen", "rsa_roi", subjects)))
    common = [k for k in subjects if all(abs(row["_subject"][k]) >= ZERO for row in rows.values())]
    for row in rows.values():
        row["common"] = float(np.mean([row["_subject"][k] for k in common]))
    return rows, subjects, common


def statistics(spec, rows, subjects, base):
    model, reference = rows[spec["model"]], rows[spec["reference"]]
    out = {}

    def subject_values(row, metric):
        return per_subject(row["_seeds"], "subject_gen", metric, subjects)

    out["rsa_roi_vs_reference"] = signed_rank(subject_values(model, "rsa_roi"), subject_values(reference, "rsa_roi"))
    reference_mse = subject_values(reference, "mse")
    out["mse_vs_reference"] = {spec["model"]: signed_rank(subject_values(model, "mse"), reference_mse)}
    if spec.get("voxel_static"):
        vox = rows[spec["voxel_static"]]
        out["mse_vs_reference"][spec["voxel_static"]] = signed_rank(subject_values(vox, "mse"), reference_mse)
    extra = {}
    for name in (spec["model"], spec["reference"]):
        row = rows[name]
        if all("rsa_roi_centered" in next(iter(s["subject_gen"].values())) for s in row["_seeds"]):
            extra[name] = {k: float(np.mean([np.nanmean([r[k] for r in s["subject_gen"].values()])
                                             for s in row["_seeds"]]))
                           for k in ("rsa_roi_unthresholded", "rsa_roi_centered")}
    if len(extra) == 2:
        extra["centered_reference_vs_model"] = signed_rank(subject_values(reference, "rsa_roi_centered"),
                                                           subject_values(model, "rsa_roi_centered"))
        out["extra_metrics"] = extra
    if spec.get("own_window"):
        own = load_seed([base / spec["own_window"]])
        out["own_window"] = {c: {"own_window": float(np.mean([r["rsa_roi"] for r in own[c].values()])),
                                 spec["model"]: model[c]["mean"]}
                             for c in ("temporal_gen", "joint_gen") if c in own and c in model}
    if spec.get("eeg_input"):
        seeds = [load_seed([base / f]) for f in spec["eeg_input"]]
        keys = {"correct": "validation", "cross": "validation_cross_eeg", "zero": "validation_zero_eeg"}
        eeg = {e: {m: float(np.mean(seed_means(seeds, k, m))) for m in ("rsa_roi", "mse", "ssim", "psnr")}
               for e, k in keys.items() if all(k in s for s in seeds)}
        if "cross" in eeg:
            ids = sorted(seeds[0]["validation"])
            eeg["correct_vs_cross"] = signed_rank(per_subject(seeds, "validation", "rsa_roi", ids),
                                                  per_subject(seeds, "validation_cross_eeg", "rsa_roi", ids))
        out["eeg_input"] = eeg
    return out


def fmt(entry, digits, sd=True):
    if entry is None:
        return "--"
    text = f"{entry['mean']:.{digits}f}"
    return text + (f" ± {entry['sd']:.{digits}f}" if sd and entry["sd"] is not None else "")


def markdown(rows, n_common):
    lines = ["| Model | temp | subj | joint | MSE | PSNR | #undef. | common |", "|---|---|---|---|---|---|---|---|"]
    group = None
    for name, row in rows.items():
        if row["group"] != group:
            group = row["group"]
            lines.append(f"| *{group}* | | | | | | | |")
        cells = [fmt(row.get(c), 3) for c, _ in CONDITIONS]
        cells += [fmt(row.get("mse"), 4, False), fmt(row.get("psnr"), 1, False), f"{row['n_undefined']:.0f}",
                  f"{row['common']:.3f}"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append(f"\ncommon: mean over the {n_common} subjects that every row scores.")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True, help="writes <output>.json and <output>.md")
    args = p.parse_args()
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text())
    rows, subjects, common = table(manifest, manifest_path.parent)
    out = {"n_subjects": len(subjects), "n_common": len(common), "common_subjects": common,
           "rows": {name: {k: v for k, v in row.items() if not k.startswith("_")} for name, row in rows.items()}}
    if manifest.get("statistics"):
        out["statistics"] = statistics(manifest["statistics"], rows, subjects, manifest_path.parent)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.output}.json").write_text(json.dumps(out, indent=1))
    text = markdown(rows, len(common))
    Path(f"{args.output}.md").write_text(text)
    print(text)
    print(json.dumps(out.get("statistics", {}), indent=1))


if __name__ == "__main__":
    main()
