"""Fig. 2: EEG specificity on held-out subjects.

    python -m rhythm_flow.figures.heldout --summary results/summary.json --out figures/Fig_heldout

(a) leave-one-subject-out: within-run advantage of each held-out subject, filled when p_run < 0.05;
(b) five-fold cross-validation: mean advantage over the test subjects against the three nulls, per seed and
for the seed average; (c) regional BOLD correlation r with the other windows of the run and with the matched EEG.

Input keys (advantages as computed, plotted in units of 1e-3):
    loso.<cohort>: {advantage: [per subject], p_run: [per subject], wilcoxon_p}
    cv.<cohort>.<null>: {seed_means: [per seed], mean, n_positive, n_subjects}, null in within_run, task_matched,
        window_matched; mean and n_positive refer to the seed-averaged advantage of each subject
    regional_bold.<cohort>: {template_r, <model>: {r_matched, r_other, advantage}}, model in rhythm_flow,
        neurobolt_region, neurobolt_scan, ridge
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from rhythm_flow.figures.style import ADV, CNB, COHORTS, CRIDGE, panel_letter, use, zero_line

NULLS = {"within_run": "within-run", "task_matched": "task-matched", "window_matched": "window-matched"}
MODELS = {"rhythm_flow": "RhythmFlow", "neurobolt_region": "NeuroBOLT (region)", "neurobolt_scan": "NeuroBOLT (scan)",
          "ridge": "Band-power ridge"}


def p_label(p):
    return f"$p$={p:.1g}" if p >= 1e-4 else f"$p$={p:.0e}"


def panel_loso(ax, loso):
    x0 = 0
    for cohort in COHORTS:
        col, mk = COHORTS[cohort]
        d = loso[cohort]
        vals = sorted(zip(1e3 * np.asarray(d["advantage"]), d["p_run"]), key=lambda t: t[0])
        xs = np.arange(len(vals)) + x0
        for x, (v, p) in zip(xs, vals):
            ax.vlines(x, 0, v, color=col, lw=0.7, alpha=0.55, zorder=1)
            ax.scatter(x, v, s=16, marker=mk, color=col if p < 0.05 else "white", edgecolor=col, linewidth=0.8,
                       zorder=3)
        ax.hlines(np.mean([v for v, _ in vals]), xs[0] - 0.4, xs[-1] + 0.4, color=col, lw=1.0, ls="-", zorder=2)
        n_pos = sum(v > 0 for v, _ in vals)
        ax.text((xs[0] + xs[-1]) / 2, -2.75, f"{cohort}\n{n_pos}/{len(vals)}, {p_label(d['wilcoxon_p'])}",
                ha="center", va="top", fontsize=6.5, color=col, fontweight="bold")
        x0 = xs[-1] + 2.2
    zero_line(ax)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylim(-2.5, 7.9)
    ax.set_xlim(-0.8, x0 - 1.4)
    ax.set_ylabel(ADV)
    ax.set_title("Leave-one-subject-out", loc="left")
    leg = [Line2D([], [], marker="o", ls="", mfc="#444444", mec="#444444", ms=4, label="$p_{\\rm run}<0.05$"),
           Line2D([], [], marker="o", ls="", mfc="white", mec="#444444", ms=4, label="$p_{\\rm run}\\geq0.05$"),
           Line2D([], [], color="#444444", lw=1.0, label="cohort mean")]
    ax.legend(handles=leg, loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.25)
    panel_letter(ax, "a", dx=-0.13)


def panel_cv(ax, cv):
    yt, yl, y = [], [], 7.0
    for cohort in COHORTS:
        col, mk = COHORTS[cohort]
        ax.text(0.06, y - 0.1, cohort, ha="left", va="center", fontsize=6.3, color=col, fontweight="bold",
                transform=ax.get_yaxis_transform())
        y -= 1.0
        for key, label in NULLS.items():
            d = cv[cohort][key]
            seeds = 1e3 * np.asarray(d["seed_means"])
            ax.hlines(y, seeds.min(), seeds.max(), color=col, lw=0.6, alpha=0.6, zorder=1)
            ax.scatter(seeds, np.full(len(seeds), y), s=10, marker=mk, facecolor="white", edgecolor=col,
                       linewidth=0.6, zorder=2)
            ax.scatter(1e3 * d["mean"], y, s=30, marker=mk, color=col, edgecolor="black", linewidth=0.4, zorder=3)
            ax.text(1.0, y, f"{d['n_positive']}/{d['n_subjects']}", ha="right", va="center", fontsize=5.8, color=col,
                    transform=ax.get_yaxis_transform())
            yt.append(y)
            yl.append(label)
            y -= 1.0
        y -= 0.3
    ax.text(1.0, 7.05, "$n^{+}$", ha="right", va="center", fontsize=5.8, color="#444444",
            transform=ax.get_yaxis_transform())
    zero_line(ax, "x")
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=6.0)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, 7.5)
    ax.set_xlim(-0.15, 1.75)
    ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.set_xlabel(ADV)
    ax.set_title("Five-fold CV, three seeds", loc="left")
    leg = [Line2D([], [], marker="o", ls="", mfc="white", mec="#444444", ms=3.2, label="single seed"),
           Line2D([], [], marker="o", ls="", mfc="#444444", mec="black", ms=4.6, label="seed average")]
    ax.legend(handles=leg, loc="center right", frameon=False, handletextpad=0.2, borderaxespad=0.0, labelspacing=0.2,
              fontsize=5.8, bbox_to_anchor=(1.0, 0.465))
    panel_letter(ax, "b", dx=-0.62)


def panel_regional(axes, bold):
    for ax, cohort in zip(axes, COHORTS):
        ccoh, mk = COHORTS[cohort]
        colors = {"rhythm_flow": ccoh, "neurobolt_region": CNB, "neurobolt_scan": CNB, "ridge": CRIDGE}
        for i, key in enumerate(MODELS):
            y = len(MODELS) - 1 - i
            d, c = bold[cohort][key], colors[key]
            rm, rw = d["r_matched"], d["r_other"]
            ax.annotate("", xy=(rm, y), xytext=(rw, y),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, shrinkA=2, shrinkB=2.5, mutation_scale=6))
            ax.scatter(rw, y, s=14, marker=mk, facecolor="white", edgecolor=c, linewidth=0.8, zorder=3)
            ax.scatter(rm, y, s=18, marker=mk, color=c, zorder=3)
            ax.text(max(rm, rw) + 0.006, y + 0.12, f"{d['advantage']:+.3f}", fontsize=5.8, color=c, va="bottom",
                    ha="left", bbox=dict(fc="white", ec="none", pad=0.3, alpha=0.85), zorder=4)
        template = bold[cohort]["template_r"]
        ax.axvline(template, color="black", lw=0.6, ls=(0, (1, 1.5)), zorder=0)
        ax.text(template, -0.75, "EEG-free\ntemplate", fontsize=5.5, ha="center", va="bottom", color="#333333",
                bbox=dict(fc="white", ec="none", pad=0.5), zorder=4)
        ax.set_ylim(-0.8, 3.7)
        ax.set_yticks(range(len(MODELS)))
        ax.set_xlabel("Regional BOLD $r$")
        ax.set_title(cohort, loc="left", color=ccoh)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticklabels(list(MODELS.values())[::-1], fontsize=6.2)
    axes[1].set_yticklabels([])
    axes[0].set_xlim(-0.01, 0.255)
    axes[1].set_xlim(-0.01, 0.14)
    axes[0].set_xticks([0, 0.1, 0.2])
    axes[1].set_xticks([0, 0.05, 0.1])
    d = bold["ds002336"]["rhythm_flow"]
    axes[0].text(d["r_other"], 3 - 0.22, "other windows\nof the run", fontsize=5.3, ha="center", va="top",
                 color="#444444")
    axes[0].text(d["r_matched"] + 0.004, 3 - 0.22, "matched\nEEG", fontsize=5.3, ha="left", va="top", color="#444444",
                 bbox=dict(fc="white", ec="none", pad=0.3), zorder=4)
    panel_letter(axes[0], "c", dx=-0.62)


def figure(summary):
    fig = plt.figure(figsize=(7.16, 2.3))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 1.05, 0.8, 0.8], wspace=0.08)
    axes = [fig.add_subplot(gs[i]) for i in range(4)]
    panel_loso(axes[0], summary["loso"])
    panel_cv(axes[1], summary["cv"])
    panel_regional(axes[2:], summary["regional_bold"])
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
