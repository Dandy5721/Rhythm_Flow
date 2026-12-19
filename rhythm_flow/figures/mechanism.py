"""Fig. 3: what the EEG specificity depends on (within-run advantage on the validation subjects, mean over seeds).

    python -m rhythm_flow.figures.mechanism --summary results/summary.json --out figures/Fig_mechanism

(a) ablations inside RhythmFlow (standard deviation over seeds); (b) EEG-fMRI lag, one model per lag, range over
seeds shaded; (c) confounds regressed out of the target with the subject's own or another subject's regressors;
(d) one EEG frequency band removed from every candidate EEG at inference.

Input keys (advantages as computed, plotted in units of 1e-3):
    ablations.<variant>.<cohort>: {mean, sd}, variants as in ABLATIONS
    lag.<cohort>: {lag_s: [...], mean: [...], min: [...], max: [...], main_lag_s}
    confounds.<cohort>: {none, <regressors>: {own, borrowed}}, regressors as in CONFOUNDS, borrowed may be null
    bands.<cohort>.<band>: advantage, bands as in BANDS
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from rhythm_flow.figures.style import ADV, C36, C38, CFAIL, COHORTS, M36, M38, panel_letter, use, zero_line

ABLATIONS = {"full": "full (VibeSync, default)", "kuramoto": "Kuramoto coupling", "no_encoder_coupling": "no coupling",
             "no_rhythm_gate": "no rhythm gate", "no_zero_ref": "no zero-referencing", "k4": "$K=4$ spatial modes",
             "k24": "$K=24$ spatial modes", "cnn": "band-power CNN encoder", "transformer": "Transformer encoder",
             "no_stopgrad": "no stop-gradient", "learnable_hrf": "learnable HRF (6 taps)",
             "no_leeg": r"no $\mathcal{L}_{\rm EEG}$", "conditional_flow": "single conditional flow"}
FAIL = ("no_leeg", "conditional_flow")
CONFOUNDS = {"fd": "framewise displacement", "motion": "six motion parameters", "cardiac": "cardiac (ECG)",
             "global_signal": "global signal", "tcompcor": "tCompCor"}
BANDS = {"none": "none removed", "below_1hz": "< 1 Hz removed", "1_4hz": "1\u20134 Hz removed",
         "below_4hz": "< 4 Hz (delta) removed", "above_4hz": "> 4 Hz removed", "above_1hz": "> 1 Hz removed"}
DY = 0.17
OFFSETS = {"ds002336": DY, "ds002338": -DY}


def label_axis(ax, labels):
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels[::-1], fontsize=6.2)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(ADV)


def panel_ablations(ax, abl):
    n = len(ABLATIONS)
    for i, key in enumerate(ABLATIONS):
        y = n - 1 - i
        if i == 0:
            ax.axhspan(y - 0.5, y + 0.5, color="#e8eef9", zorder=0, lw=0)
        for cohort, (col, mk) in COHORTS.items():
            c = CFAIL if key in FAIL else col
            ax.errorbar(1e3 * abl[key][cohort]["mean"], y + OFFSETS[cohort], xerr=1e3 * abl[key][cohort]["sd"],
                        fmt=mk, ms=3.6, color=c, mfc=c, mec=c, elinewidth=0.7, capsize=1.2, capthick=0.6, zorder=3)
    ax.axhline(len(FAIL) - 0.5, color="#bbbbbb", lw=0.5)
    zero_line(ax, "x")
    label_axis(ax, list(ABLATIONS.values()))
    fail_labels = {ABLATIONS[k] for k in FAIL}
    for t in ax.get_yticklabels():
        if t.get_text() in fail_labels:
            t.set_color(CFAIL)
    ax.set_xlim(-0.5, 4.3)
    ax.set_title("Ablations", loc="left")
    panel_letter(ax, "a", dx=-0.88)


def panel_lag(ax, lag):
    for cohort, (col, mk) in COHORTS.items():
        d = lag[cohort]
        xs = d["lag_s"]
        mean, lo, hi = (1e3 * np.asarray(d[k]) for k in ("mean", "min", "max"))
        ax.fill_between(xs, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(xs, mean, ls="-" if cohort == "ds002336" else "--", marker=mk, ms=3.2, color=col, lw=1.0, label=cohort)
        k = xs.index(d["main_lag_s"])
        ax.scatter(xs[k], mean[k], s=46, facecolor="none", edgecolor="black", linewidth=0.7, zorder=4)
    zero_line(ax)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel("EEG-fMRI lag (s)")
    ax.set_ylabel(ADV)
    ax.set_ylim(-0.4, 6.4)
    ax.set_title("Lag sweep", loc="left")
    panel_letter(ax, "b", dx=-0.22)


def panel_confounds(ax, conf):
    n = len(CONFOUNDS)
    for i, key in enumerate(CONFOUNDS):
        y = n - 1 - i
        for cohort, (col, mk) in COHORTS.items():
            own, borrowed = conf[cohort][key]["own"], conf[cohort][key]["borrowed"]
            yy = y + OFFSETS[cohort]
            if borrowed is not None:
                ax.plot([1e3 * borrowed, 1e3 * own], [yy, yy], color=col, lw=0.7, zorder=1)
                ax.scatter(1e3 * borrowed, yy, s=14, marker=mk, facecolor="white", edgecolor=col, linewidth=0.8,
                           zorder=3)
            ax.scatter(1e3 * own, yy, s=16, marker=mk, color=col, zorder=3)
    for cohort, (col, _) in COHORTS.items():
        ax.axvline(1e3 * conf[cohort]["none"], color=col, lw=0.7, ls="-" if cohort == "ds002336" else "--", alpha=0.7,
                   zorder=0)
    zero_line(ax, "x")
    label_axis(ax, list(CONFOUNDS.values()))
    ax.set_xlim(-0.15, 2.05)
    ax.set_title("Confound regression", loc="left")
    panel_letter(ax, "c", dx=-0.66)


def panel_bands(ax, bands):
    n = len(BANDS)
    for i, key in enumerate(BANDS):
        y = n - 1 - i
        for cohort, (col, mk) in COHORTS.items():
            v = 1e3 * bands[cohort][key]
            ax.hlines(y + OFFSETS[cohort], 0, v, color=col, lw=1.6, alpha=0.35)
            ax.scatter(v, y + OFFSETS[cohort], s=16, marker=mk, color=col, zorder=3)
    zero_line(ax, "x")
    label_axis(ax, list(BANDS.values()))
    ax.set_xlim(-0.15, 2.05)
    ax.set_title("EEG band removed", loc="right")
    panel_letter(ax, "d", dx=-0.74)


def figure(summary):
    fig = plt.figure(figsize=(7.16, 2.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.12, 0.78, 0.92, 0.84], wspace=0.06)
    axa, axb, axc, axd = (fig.add_subplot(gs[i]) for i in range(4))
    panel_ablations(axa, summary["ablations"])
    panel_lag(axb, summary["lag"])
    panel_confounds(axc, summary["confounds"])
    panel_bands(axd, summary["bands"])
    leg = [Line2D([], [], marker=M36, ls="-", color=C36, ms=3.6, lw=1.0, label="ds002336"),
           Line2D([], [], marker=M38, ls="--", color=C38, ms=3.6, lw=1.0, label="ds002338"),
           Line2D([], [], marker="o", ls="", mfc="none", mec="black", ms=6, label="main lag (3 TR)"),
           Line2D([], [], marker="o", ls="", mfc="#444444", mec="#444444", ms=3.6, label="subject's own regressors"),
           Line2D([], [], marker="o", ls="", mfc="white", mec="#444444", ms=3.6, label="another subject's regressors"),
           Line2D([], [], color="#666666", lw=0.8, label="no regression")]
    fig.legend(handles=leg, loc="outside lower center", ncol=6, frameon=False, fontsize=6.2, handletextpad=0.35,
               columnspacing=1.4, handlelength=1.8)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", required=True, help="summary JSON of the simultaneous results")
    p.add_argument("--out", required=True, help="output path without suffix (.pdf and .png are written)")
    a = p.parse_args()
    use()
    fig = figure(json.loads(Path(a.summary).read_text()))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{a.out}.pdf")
    fig.savefig(f"{a.out}.png", dpi=200)


if __name__ == "__main__":
    main()
