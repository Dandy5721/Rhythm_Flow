"""Statistics of the simultaneous EEG-fMRI results across subjects and seeds (Table I, Figs. 2 and 3).

    python -m rhythm_flow.eval.summary --results results/simultaneous --output results/simultaneous/summary.json

Reads the files written by scripts/eval_simultaneous_*.sh under --results:

    rsa/<ds>_<model>_s<seed>.json            evaluate_simultaneous, validation subjects
    perm/<ds>_<model>_s<seed>.json           permutation, within-run and task-matched nulls
    perm_window/<ds>_<model>_s<seed>.json    permutation, window-matched null
    confounds/<ds>_<set>_<own|borrowed>_s<seed>.json, bands/<ds>_<band>_s<seed>.json
    effect/<ds>_s<seed>.json, effect/regional_<ds>.json, effect/hrf_<ds>.json
    cv/perm[_window]/<ds>_fold<k>_s<seed>.json, cv/perm/<ds>_fold<k>_linear_branch.json
    cv/temporal/<ds>_fold<k>_s<seed>.json
    loso/perm/<ds>_fold<k>.json, loso/rsa/<ds>_fold<k>_<rhythm_flow|smri_only>.json
    baselines/template_<ds>.json, baselines/ridge_<ds>_cv<k>.json, baselines/neurobolt_<ds>_cv<k>_<region|scan>.json

Advantages are stored as computed (the paper reports latent advantages x1e3). Over seeds: mean of the per-seed means
with the sample SD. Over held-out subjects: seed-averaged advantages, one-sided Wilcoxon signed-rank test.
A section whose inputs are missing is skipped.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from rhythm_flow.data.simultaneous_align import MAIN_LAG_TR
from rhythm_flow.metrics.temporal import across_subjects, finite, write_json

COHORTS = ("ds002336", "ds002338")
SEEDS = (2027, 1, 2)
N_FOLDS = 5
N_LOSO = {"ds002336": 10, "ds002338": 17}
TR = {"ds002336": 2.0, "ds002338": 1.0}
LAGS = {"ds002336": (0, 1, 2, 3, 4, 5), "ds002338": (0, 2, 3, 4, 6, 8, 10)}
TABLE_ROWS = ("rhythm_flow", "multi", "smri_only", "no_leeg", "conditional_flow")
ABLATIONS = ("full", "kuramoto", "no_encoder_coupling", "no_rhythm_gate", "no_zero_ref", "k4", "k24", "cnn",
             "transformer", "no_stopgrad", "learnable_hrf", "no_leeg", "conditional_flow")
CONFOUNDS = {"fd": "fd", "motion": "motion6", "cardiac": "cardiac", "global_signal": "global", "tcompcor": "tcompcor"}
BANDS = ("below_1hz", "1_4hz", "below_4hz", "above_4hz", "above_1hz")
RSA_CONDITIONS = ("correct", "within_run_shifted", "cross_subject", "zero")
# null -> (permutation directory, per-subject advantage, per-subject p)
NULLS = {"within_run": ("perm", "advantage_vs_within_null", "p_within_run_permutation"),
         "task_matched": ("perm", "advantage_vs_cross_null", "p_cross_subject_permutation"),
         "window_matched": ("perm_window", "advantage_vs_cross_null", "p_cross_subject_permutation")}


class Missing(Exception):
    pass


def load(path):
    if not path.exists():
        raise Missing(path)
    return json.loads(path.read_text())


def seed_stats(means):
    a = np.asarray(means, dtype=np.float64)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0, "seed_means": a.tolist()}


def one_sided(values):
    return float(wilcoxon(values, alternative="greater").pvalue)


def perm_cell(files, null):
    """Advantage over validation subjects for each seed; mean +- SD over seeds; subject-seed tests with p < 0.05."""
    _, adv_key, p_key = NULLS[null]
    means, hits, tests = [], 0, 0
    for d in files:
        subjects = d["per_subject"]
        means.append(float(np.mean([s[adv_key] for s in subjects])))
        hits += sum(s[p_key] < 0.05 for s in subjects)
        tests += len(subjects)
    return {**seed_stats(means), "n_significant": hits, "n_tests": tests}


def validation_runs(root, directory, ds, model):
    return [load(root / directory / f"{ds}_{model}_s{seed}.json") for seed in SEEDS]


def rsa_mean(d, condition="correct"):
    return d["condition_summary"][condition]["voxel_rsa_roi"]["mean"]


def subject_rsa(d, condition="correct"):
    return {s["subject"]: s["voxel_rsa_roi"] for s in d["per_subject"] if s["condition"] == condition}


def table1(root):
    out = {}
    for model in TABLE_ROWS:
        out[model] = {}
        for ds in COHORTS:
            row = {"rsa_roi": seed_stats([rsa_mean(d) for d in validation_runs(root, "rsa", ds, model)])}
            if model != "smri_only":
                for null, (directory, _, _) in NULLS.items():
                    row[null] = perm_cell(validation_runs(root, directory, ds, model), null)
            out[model][ds] = row
    return out


def rsa_conditions(root):
    out = {}
    for ds in COHORTS:
        full = validation_runs(root, "rsa", ds, "rhythm_flow")
        multi = validation_runs(root, "rsa", ds, "multi")
        pairs = [(subject_rsa(m)[s], v) for f, m in zip(full, multi) for s, v in subject_rsa(f).items()]
        out[ds] = {**{c: float(np.mean([rsa_mean(d, c) for d in full])) for c in RSA_CONDITIONS},
                   "multi_higher": sum(m > f for m, f in pairs), "n_pairs": len(pairs)}
    return out


def ablations(root):
    return {key: {ds: seed_stats(within_seed_means(root, "perm", ds, "rhythm_flow" if key == "full" else key))
                  for ds in COHORTS} for key in ABLATIONS}


def within_seed_means(root, directory, ds, model):
    return [perm_cell([d], "within_run")["mean"] for d in validation_runs(root, directory, ds, model)]


def lag(root):
    out = {}
    for ds in COHORTS:
        rows = [within_seed_means(root, "perm", ds, "rhythm_flow" if L == MAIN_LAG_TR else f"lag{L}") for L in LAGS[ds]]
        out[ds] = {"lag_s": [L * TR[ds] for L in LAGS[ds]], "mean": [float(np.mean(r)) for r in rows],
                   "min": [float(np.min(r)) for r in rows], "max": [float(np.max(r)) for r in rows],
                   "main_lag_s": MAIN_LAG_TR * TR[ds]}
    return out


def confounds(root):
    out = {}
    for ds in COHORTS:
        out[ds] = {"none": float(np.mean(within_seed_means(root, "perm", ds, "rhythm_flow")))}
        for key, name in CONFOUNDS.items():
            cell = {}
            for kind in ("own", "borrowed"):
                try:
                    cell[kind] = float(np.mean(within_seed_means(root, "confounds", ds, f"{name}_{kind}")))
                except Missing:
                    if kind == "own":
                        raise
                    cell[kind] = None
            out[ds][key] = cell
    return out


def bands(root):
    return {ds: {"none": float(np.mean(within_seed_means(root, "perm", ds, "rhythm_flow"))),
                 **{b: float(np.mean(within_seed_means(root, "bands", ds, b))) for b in BANDS}} for ds in COHORTS}


def pooled_subjects(files, adv_key, p_key):
    """Subject -> (advantage, p) over the folds; every subject is tested in exactly one fold."""
    out = {}
    for d in files:
        for s in d["per_subject"]:
            if s["subject"] in out:
                raise SystemExit(f"{s['subject']} is a test subject of two folds")
            out[s["subject"]] = (s[adv_key], s[p_key])
    return out


def cv(root):
    out = {}
    for ds in COHORTS:
        out[ds] = {}
        for null, (directory, adv_key, p_key) in NULLS.items():
            per_seed, by_subject = [], defaultdict(list)
            for seed in SEEDS:
                files = [load(root / "cv" / directory / f"{ds}_fold{k}_s{seed}.json") for k in range(N_FOLDS)]
                subjects = pooled_subjects(files, adv_key, p_key)
                adv = [a for a, _ in subjects.values()]
                per_seed.append({"seed": seed, "mean": float(np.mean(adv)), "n_positive": sum(a > 0 for a in adv),
                                 "n_subjects": len(adv), "wilcoxon_p": one_sided(adv),
                                 "n_p_below_0p05": sum(p < 0.05 for _, p in subjects.values())})
                for s, (a, _) in subjects.items():
                    by_subject[s].append(a)
            avg = {s: float(np.mean(v)) for s, v in sorted(by_subject.items())}
            values = list(avg.values())
            out[ds][null] = {"seed_means": [r["mean"] for r in per_seed], "mean": float(np.mean(values)),
                             "n_positive": sum(v > 0 for v in values), "n_subjects": len(values),
                             "wilcoxon_p": one_sided(values), "per_seed": per_seed, "per_subject": avg}
    return out


def loso(root):
    out = {}
    for ds in COHORTS:
        subjects, advantage, p_run, rf, smri = [], [], [], [], []
        for k in range(N_LOSO[ds]):
            (s,) = load(root / "loso" / "perm" / f"{ds}_fold{k}.json")["per_subject"]
            subjects.append(s["subject"])
            advantage.append(s["advantage_vs_within_null"])
            p_run.append(s["p_within_run_permutation"])
            rf.append(rsa_mean(load(root / "loso" / "rsa" / f"{ds}_fold{k}_rhythm_flow.json")))
            smri.append(rsa_mean(load(root / "loso" / "rsa" / f"{ds}_fold{k}_smri_only.json")))
        out[ds] = {"subjects": subjects, "advantage": advantage, "p_run": p_run, "mean": float(np.mean(advantage)),
                   "n_positive": sum(a > 0 for a in advantage), "n_subjects": len(advantage),
                   "wilcoxon_p": one_sided(advantage),
                   "rsa_roi": {"rhythm_flow": float(np.mean(rf)), "smri_only": float(np.mean(smri)),
                               "rhythm_flow_higher": sum(a > b for a, b in zip(rf, smri)), "n_folds": len(rf)}}
    return out


def window_advantages(files):
    """source_key -> (subject, r_correct - mean r of the within-run donors), averaged over the files."""
    values, subject = defaultdict(list), {}
    for d in files:
        for w in d["per_window"]:
            donors = [v for v in w.get("r_within") or [] if finite(v)]
            if finite(w.get("r_correct")) and donors:
                values[w["source_key"]].append(w["r_correct"] - float(np.mean(donors)))
                subject[w["source_key"]] = w["subject"]
    return {k: (subject[k], float(np.mean(v))) for k, v in values.items()}


def head_to_head(rf_files, other_files):
    """Per subject, RhythmFlow advantage minus that of another model on the shared windows; two-sided exact test."""
    rf, other = window_advantages(rf_files), window_advantages(other_files)
    diffs = defaultdict(list)
    for key in sorted(set(rf) & set(other)):
        diffs[rf[key][0]].append(rf[key][1] - other[key][1])
    d = np.array([np.mean(v) for _, v in sorted(diffs.items())])
    nonzero = d[d != 0]
    return {"rhythm_flow_higher": int((d > 0).sum()), "n_subjects": int(d.size), "mean_difference": float(d.mean()),
            "wilcoxon_p_two_sided": float(wilcoxon(nonzero, alternative="two-sided", method="exact").pvalue)}


def pooled_temporal(files):
    subjects = [s for d in files for s in d["per_subject"] if s.get("n_windows", 0) > 0]
    tests = across_subjects([s["advantage"] for s in subjects])
    return {"r_matched": float(np.mean([s["mean_r_correct"] for s in subjects])),
            "r_other": float(np.mean([s["mean_r_within"] for s in subjects])),
            "advantage": float(np.mean([s["advantage"] for s in subjects])),
            "n_positive": tests["n_positive"], "n_subjects": tests["n_subjects"], "wilcoxon_p": tests["wilcoxon_p"]}


def regional_bold(root):
    out = {}
    for ds in COHORTS:
        per_seed = [[load(root / "cv" / "temporal" / f"{ds}_fold{k}_s{seed}.json") for k in range(N_FOLDS)]
                    for seed in SEEDS]
        by_subject = defaultdict(lambda: defaultdict(list))
        for files in per_seed:
            for s in (s for d in files for s in d["per_subject"] if s.get("n_windows", 0) > 0):
                for key in ("mean_r_correct", "mean_r_within", "advantage", "advantage_vs_cross"):
                    by_subject[s["subject"]][key].append(s[key])
        avg = {s: {k: float(np.mean(v)) for k, v in d.items()} for s, d in sorted(by_subject.items())}
        adv = [a["advantage"] for a in avg.values()]
        cross = [a["advantage_vs_cross"] for a in avg.values()]
        tests, tests_cross = across_subjects(adv), across_subjects(cross)
        rf_files = [d for files in per_seed for d in files]
        entry = {"template_r": load(root / "baselines" / f"template_{ds}.json")["mean_r"],
                 "rhythm_flow": {"r_matched": float(np.mean([a["mean_r_correct"] for a in avg.values()])),
                                 "r_other": float(np.mean([a["mean_r_within"] for a in avg.values()])),
                                 "advantage": float(np.mean(adv)), "n_positive": tests["n_positive"],
                                 "n_subjects": tests["n_subjects"], "wilcoxon_p": tests["wilcoxon_p"],
                                 "vs_cross": {"advantage": float(np.mean(cross)), "n_positive": tests_cross["n_positive"],
                                              "wilcoxon_p": tests_cross["wilcoxon_p"]},
                                 "per_seed": [{"seed": seed, **pooled_temporal(files)}
                                              for seed, files in zip(SEEDS, per_seed)]}}
        for name, pattern in (("neurobolt_region", "neurobolt_{ds}_cv{k}_region"),
                              ("neurobolt_scan", "neurobolt_{ds}_cv{k}_scan"), ("ridge", "ridge_{ds}_cv{k}")):
            files = [load(root / "baselines" / (pattern.format(ds=ds, k=k) + ".json")) for k in range(N_FOLDS)]
            entry[name] = {**pooled_temporal(files), "head_to_head": head_to_head(rf_files, files)}
        out[ds] = entry
    return out


def linear_branch(root):
    out = {}
    for ds in COHORTS:
        files = [load(root / "cv" / "perm" / f"{ds}_fold{k}_linear_branch.json") for k in range(N_FOLDS)]
        adv = [a for a, _ in pooled_subjects(files, "advantage_vs_within_null", "p_within_run_permutation").values()]
        out[ds] = {"mean": float(np.mean(adv)), "n_positive": sum(a > 0 for a in adv), "n_subjects": len(adv),
                   "wilcoxon_p": one_sided(adv)}
    return out


def effect(root):
    out = {}
    for ds in COHORTS:
        runs = [load(root / "effect" / f"{ds}_s{seed}.json")["subjects"] for seed in SEEDS]
        regional = load(root / "effect" / f"regional_{ds}.json")
        hrf = load(root / "effect" / f"hrf_{ds}.json")
        out[ds] = {"rho_matched": float(np.mean([np.mean([s["correct_rho"] for s in r.values()]) for r in runs])),
                   "rho_within_run": float(np.mean([np.mean([s["within_run_rho"] for s in r.values()]) for r in runs])),
                   "regional_r2": regional["mean_R2_cal_global"], "regional_r2_eeg_share": regional["mean_eeg_share"],
                   "hrf": {k: hrf[k] for k in ("n_models", "n_modes", "modes_peaking_at_lag_0")}}
    return out


SECTIONS = {"table1": table1, "rsa_conditions": rsa_conditions, "ablations": ablations, "lag": lag,
            "confounds": confounds, "bands": bands, "cv": cv, "loso": loso, "regional_bold": regional_bold,
            "linear_branch": linear_branch, "effect": effect}


def report(s):
    k = 1e3
    lines = []
    if "table1" in s:
        lines.append("Table I (advantage x1e-3, mean +- SD over seeds, subject-seed tests with p < 0.05)")
        for model, rows in s["table1"].items():
            for ds, row in rows.items():
                cells = [f"{row['rsa_roi']['mean']:.3f}+-{row['rsa_roi']['sd']:.3f}"]
                cells += [f"{k * c['mean']:+.2f}+-{k * c['sd']:.2f} ({c['n_significant']}/{c['n_tests']})"
                          for null, c in row.items() if null in NULLS]
                lines.append(f"  {model:17s} {ds}  " + "  ".join(cells))
    for ds in COHORTS:
        if "cv" in s:
            c = s["cv"][ds]["within_run"]
            seeds = ", ".join(f"p={r['wilcoxon_p']:.3g} {r['n_positive']}/{r['n_subjects']} "
                              f"(p<0.05: {r['n_p_below_0p05']})" for r in c["per_seed"])
            lines.append(f"CV {ds}: {k * c['mean']:+.2f}, {c['n_positive']}/{c['n_subjects']}, p={c['wilcoxon_p']:.2g}; "
                         f"seeds {seeds}")
        if "loso" in s:
            c = s["loso"][ds]
            lines.append(f"LOSO {ds}: {c['n_positive']}/{c['n_subjects']}, p={c['wilcoxon_p']:.2g}; RSA-ROI "
                         f"{c['rsa_roi']['rhythm_flow']:.3f} vs {c['rsa_roi']['smri_only']:.3f} "
                         f"({c['rsa_roi']['rhythm_flow_higher']}/{c['rsa_roi']['n_folds']})")
        if "regional_bold" in s:
            c = s["regional_bold"][ds]
            rf = c["rhythm_flow"]
            lines.append(f"regional BOLD {ds}: RhythmFlow {rf['advantage']:+.3f} {rf['n_positive']}/{rf['n_subjects']} "
                         f"p={rf['wilcoxon_p']:.2g}, vs cross {rf['vs_cross']['n_positive']} "
                         f"p={rf['vs_cross']['wilcoxon_p']:.2g}; template r={c['template_r']:.3f}; " + "; ".join(
                             f"{m} {c[m]['advantage']:+.3f} (RhythmFlow higher {c[m]['head_to_head']['rhythm_flow_higher']}"
                             f"/{c[m]['head_to_head']['n_subjects']}, p={c[m]['head_to_head']['wilcoxon_p_two_sided']:.2g})"
                             for m in ("neurobolt_region", "neurobolt_scan", "ridge")))
        if "linear_branch" in s:
            c = s["linear_branch"][ds]
            lines.append(f"linear EEG branch {ds}: {k * c['mean']:+.2f}, {c['n_positive']}/{c['n_subjects']}, "
                         f"p={c['wilcoxon_p']:.2g}")
        if "effect" in s:
            c = s["effect"][ds]
            lines.append(f"effect {ds}: rho {c['rho_matched']:.4f} vs {c['rho_within_run']:.4f}; regional R2 "
                         f"{c['regional_r2']:.3f}, EEG share {c['regional_r2_eeg_share']:.3f}; learnable HRF peaks at "
                         f"lag 0 in {c['hrf']['modes_peaking_at_lag_0']}/{c['hrf']['n_modes']} modes")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results/simultaneous")
    p.add_argument("--output", default=None, help="default: <results>/summary.json")
    args = p.parse_args()
    root = Path(args.results)
    summary = {}
    for name, build in SECTIONS.items():
        try:
            summary[name] = build(root)
        except Missing as e:
            print(f"skipped {name}: missing {e}")
    write_json(args.output or root / "summary.json", summary)
    print(report(summary))


if __name__ == "__main__":
    main()
