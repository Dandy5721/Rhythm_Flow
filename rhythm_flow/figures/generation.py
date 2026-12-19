"""Fig. 4: generated fMRI for an unseen HBN subject and the RSA-ROI of all development subjects.

    python -m rhythm_flow.figures.generation --data figures/data/generation_SID --sid SID \
        --rf_json rf_s0.json rf_s1.json rf_s2.json --baseline_json kuramoto_s0.json kuramoto_s1.json kuramoto_s2.json \
        --template_json template.json --out figures/Fig_generation

(a) frame 9 of the target, RhythmFlow and the kuramoto single flow (Baseline), with |error| on a shared scale;
(b) region-by-region cosine similarity over the 64 RSA-ROI regions, target above and model below the diagonal;
(c) subject-generalization RSA-ROI of every development subject (seed means). A model is undefined on a subject
when the benchmark sets its score to zero in every seed; undefined scores count as 0, as in Table II.
The panel c statistics are printed.
"""

import argparse
import json
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from scipy import ndimage
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.stats import wilcoxon
from skimage.filters import threshold_otsu

from rhythm_flow.figures.style import use

FRAME = 8
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, GRAY, BLUE_BG, ORANGE = "#2a78d6", "#9a9891", "#eaf2fc", "#eb6834"
FS = 1.16
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
         "font.weight": "bold", "axes.titleweight": "bold", "axes.labelweight": "bold",
         "font.size": 8 * FS, "xtick.labelsize": 7.2 * FS, "ytick.labelsize": 7.2 * FS,
         "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
         "pdf.fonttype": 42, "svg.fonttype": "none", "mathtext.default": "regular"}
KEYS = ("gt", "rhythm_flow", "kuramoto")
LABEL = {"gt": "Target", "rhythm_flow": "RhythmFlow", "kuramoto": "Baseline"}
COLOR = {"gt": INK, "rhythm_flow": BLUE, "kuramoto": GRAY}
FIG_W, FIG_H, H0 = 6.4, 4.45, 4.35
ZERO = 1e-9


def load_subject_gen(path):
    """{subject_id: row} of the subject-generalization rows of a result file."""
    rows = json.load(open(path))["per_subject"]["subject_gen"]
    out = {r["subject_id"]: r for r in rows}
    if len(out) != len(rows):
        raise SystemExit(f"{path}: duplicate subject ids")
    return out


def check_same_subjects(named):
    ref_name, ref = next(iter(named.items()))
    for name, m in named.items():
        if set(m) != set(ref):
            raise SystemExit(f"subject sets differ: {name} ({len(m)}) vs {ref_name} ({len(ref)})")
    return sorted(ref)


def brain_box(gt):
    """Largest connected component of the Otsu mask of the mean target, and the slice positions."""
    gt_mean = gt.mean(-1)
    mask = gt_mean > threshold_otsu(gt_mean)
    lab, _ = ndimage.label(mask)
    mask = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    mask = ndimage.binary_erosion(ndimage.binary_fill_holes(ndimage.binary_closing(mask, iterations=2)), iterations=1)
    coords = np.argwhere(mask)
    lo, hi = coords.min(0), coords.max(0) + 1
    cx, cy = [(a + b) // 2 for a, b in zip(lo[:2], hi[:2])]
    cz = lo[2] + int(0.58 * (hi[2] - lo[2]))
    return mask, lo, hi, (cx, cy, cz)


def views(v, mask, lo, hi, centre):
    """Axial, coronal and sagittal slices of frame FRAME, masked and cropped to the brain."""
    cx, cy, cz = centre
    f = v[..., FRAME] if v.ndim == 4 else v
    sl = [f[lo[0]:hi[0], lo[1]:hi[1], cz], f[lo[0]:hi[0], cy, lo[2]:hi[2]], f[cx, lo[1]:hi[1], lo[2]:hi[2]]]
    ms = [mask[lo[0]:hi[0], lo[1]:hi[1], cz], mask[lo[0]:hi[0], cy, lo[2]:hi[2]], mask[cx, lo[1]:hi[1], lo[2]:hi[2]]]
    return [np.rot90(np.where(m, s, np.nan)) for s, m in zip(sl, ms)]


def panel_a(fig, grid, vols, metrics):
    mask, lo, hi, centre = brain_box(vols["gt"])
    vmin, vmax = np.percentile(vols["gt"][mask], [1, 99.5])
    err = {k: np.abs(vols[k] - vols["gt"]) for k in KEYS[1:]}
    emax = np.percentile(np.concatenate([e[mask] for e in err.values()]), 99)
    bold = plt.get_cmap("magma").copy()
    bold.set_bad((0, 0, 0, 0))
    ecm = LinearSegmentedColormap.from_list("err", ["#ffffff", "#fde7c8", "#f6a15a", "#d9542b", "#8c1d18"])
    ecm.set_bad((0, 0, 0, 0))
    axes = {}
    for r, key in enumerate(KEYS):
        vs = views(vols[key], mask, lo, hi, centre)
        for c in range(4):
            ax = fig.add_subplot(grid[r, c])
            axes[(r, c)] = ax
            ax.set_facecolor((0, 0, 0, 0))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c < 3:
                ax.imshow(vs[c], cmap=bold, vmin=vmin, vmax=vmax, interpolation="bilinear")
            elif key == "gt":
                ax.text(0.5, 0.5, "reference", transform=ax.transAxes, ha="center", va="center", fontsize=7.4 * FS,
                        color=MUTED)
            else:
                im_err = ax.imshow(views(err[key], mask, lo, hi, centre)[0], cmap=ecm, vmin=0, vmax=emax,
                                   interpolation="bilinear")
        m = metrics.get(key)
        axes[(r, 0)].text(-0.08, 0.62 if m else 0.5, LABEL[key], transform=axes[(r, 0)].transAxes, ha="right",
                          va="center", fontsize=9 * FS, color=COLOR[key])
        if m:
            o = metrics["kuramoto" if key == "rhythm_flow" else "rhythm_flow"]
            lines = ((f"MSE {m['mse']:.4f}", m["mse"] <= o["mse"]), (f"SSIM {m['ssim']:.3f}", m["ssim"] >= o["ssim"]))
            for j, (txt, better) in enumerate(lines):
                axes[(r, 0)].text(-0.08, 0.36 - 0.17 * j, txt, transform=axes[(r, 0)].transAxes, ha="right",
                                  va="center", fontsize=7.4 * FS, color=BLUE if better else MUTED)
    fig.canvas.draw()
    ytitle = max(axes[(0, c)].get_position().y1 for c in range(4)) + 0.012
    for c, name in enumerate(["Axial", "Coronal", "Sagittal", "|Error|"]):
        pos = axes[(0, c)].get_position()
        fig.text((pos.x0 + pos.x1) / 2, ytitle, name, ha="center", va="bottom", fontsize=8.6 * FS, color=INK)
    b0, b3 = axes[(1, 0)].get_position(), axes[(1, 3)].get_position()
    fig.patches.append(FancyBboxPatch((0.004, b0.y0 - 0.008), b3.x1, b0.height + 0.016,
                                      boxstyle="round,pad=0.0,rounding_size=0.012", transform=fig.transFigure,
                                      facecolor=BLUE_BG, edgecolor=BLUE, linewidth=1.1, zorder=-1))
    p3 = axes[(2, 3)].get_position()
    cax = fig.add_axes([p3.x1 + 0.012, p3.y0 + 0.1 * p3.height, 0.010, 0.8 * p3.height])
    cb = fig.colorbar(im_err, cax=cax, orientation="vertical")
    cb.outline.set_visible(False)
    cb.set_ticks([0, emax])
    cb.set_ticklabels(["0", f"{emax:.2f}"])
    cb.ax.tick_params(labelsize=6.4 * FS, length=0, pad=1)
    yhead = ytitle + 0.055 * H0 / FIG_H
    fig.text(0.02, yhead, "a", fontsize=12 * FS, fontweight="bold", va="center")
    fig.text(0.05, yhead, "Generated fMRI, frame 9 of 16", fontsize=9.4 * FS, fontweight="bold", va="center")
    return yhead


def cosine_matrix(ts):
    x = ts.T
    n = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
    return n @ n.T


def panel_b(fig, grid, ts, metrics, yhead):
    perm = leaves_list(linkage(ts["gt"].T - ts["gt"].T.mean(1, keepdims=True), "average", metric="correlation"))
    G = cosine_matrix(ts["gt"])[np.ix_(perm, perm)]
    clo, chi = np.percentile(G[np.triu_indices(64, 1)], [3, 99.5])
    iu, il = np.triu_indices(64, 1), np.tril_indices(64, -1)
    for r, key in enumerate(KEYS[1:]):
        ax = fig.add_subplot(grid[r])
        M = cosine_matrix(ts[key])[np.ix_(perm, perm)]
        S = np.full((64, 64), np.nan)
        S[iu], S[il] = G[iu], M[il]
        ax.imshow(S, cmap="cividis", vmin=clo, vmax=chi, interpolation="nearest")
        ax.plot([-0.5, 63.5], [-0.5, 63.5], color="white", lw=1.4)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(COLOR[key] if key == "rhythm_flow" else GRID)
            s.set_linewidth(1.6 if key == "rhythm_flow" else 0.8)
        for x, y, ha, va, txt in ((0.97, 0.90, "right", "top", "target"), (0.03, 0.06, "left", "bottom", LABEL[key])):
            ax.text(x, y, txt, transform=ax.transAxes, ha=ha, va=va, fontsize=6.6 * FS, color="white",
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="#00000055")])
        ax.text(1.06, 0.5, f"RSA-ROI\n{metrics[key]['rsa_roi']:.2f}", transform=ax.transAxes, ha="left", va="center",
                fontsize=8.4 * FS, color=COLOR[key], linespacing=1.05)
    fig.text(0.735, yhead, "b", fontsize=12 * FS, fontweight="bold", va="center")
    fig.text(0.765, yhead, "Region similarity", fontsize=9.4 * FS, fontweight="bold", va="center")


def p_text(p):
    if p >= 0.01:
        return f"p = {p:.2f}"
    if p >= 0.001:
        return f"p = {p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"p = ${m}{{\\times}}10^{{{int(e)}}}$"


def spread(vals, gap):
    """Push sorted label positions apart so neighbours are at least `gap` apart."""
    groups = [[v] for v in sorted(vals)]
    merged = True
    while merged:
        merged = False
        for i in range(len(groups) - 1):
            top_i = np.mean(groups[i]) + (len(groups[i]) - 1) * gap / 2
            bottom_j = np.mean(groups[i + 1]) - (len(groups[i + 1]) - 1) * gap / 2
            if bottom_j - top_i < gap:
                groups[i:i + 2] = [groups[i] + groups[i + 1]]
                merged = True
                break
    return [np.mean(g) + (j - (len(g) - 1) / 2) * gap for g in groups for j in range(len(g))]


def panel_c(fig, sid, rf_files, baseline_files, template_file):
    def rsa(path):
        return {k: r["rsa_roi"] for k, r in load_subject_gen(path).items()}

    tmpl, bls, rfs = rsa(template_file), [rsa(p) for p in baseline_files], [rsa(p) for p in rf_files]
    sids = check_same_subjects({"template": tmpl, **{f"baseline {p}": x for p, x in zip(baseline_files, bls)},
                                **{f"rf {p}": x for p, x in zip(rf_files, rfs)}})
    n_all = len(sids)
    base = {k: 0.0 if all(abs(x[k]) < ZERO for x in bls) else float(np.mean([x[k] for x in bls])) for k in sids}
    rf_of = {k: float(np.mean([x[k] for x in rfs])) for k in sids}
    undefined = [k for k in sids if all(abs(x[k]) < ZERO for x in rfs)]
    defined = sorted(set(sids) - set(undefined), key=lambda k: (rf_of[k], k))
    n_u, n_d = len(undefined), len(defined)
    rf = np.array([rf_of[k] for k in defined])
    tp = np.array([tmpl[k] for k in defined])
    bl = np.array([base[k] for k in defined])
    xs = np.arange(n_d)
    z_tp, z_bl = np.abs(tp) < ZERO, np.abs(bl) < ZERO

    rf_all = np.array([rf_of[k] for k in sids])
    d_t, d_b = rf_all - np.array([tmpl[k] for k in sids]), rf_all - np.array([base[k] for k in sids])
    w_t, l_t = int((d_t > 1e-12).sum()), int((d_t < -1e-12).sum())
    w_b, l_b = int((d_b > 1e-12).sum()), int((d_b < -1e-12).sum())
    p_t, p_b = wilcoxon(d_t[np.abs(d_t) > 1e-12]).pvalue, wilcoxon(d_b[np.abs(d_b) > 1e-12]).pvalue
    means = {"rf": rf_all.mean(), "tp": float(np.mean([tmpl[k] for k in sids])), "bl": float(np.mean([base[k] for k in sids]))}
    k_ex = defined.index(sid) if sid in defined else None

    FW, FH = fig.get_size_inches()
    AX_L, AX_R, AX_B, AX_T = 0.085 * FW, FW - 0.40, 0.22, 1.235
    BOX_W, BOX_GAP = 0.60, 0.025
    ax_w, ax_h = AX_R - AX_L, AX_T - AX_B
    ax = fig.add_axes([AX_L / FW, AX_B / FH, ax_w / FW, ax_h / FH])
    x_lo, x_hi = -0.8, n_d - 0.3
    f0 = (BOX_W + BOX_GAP) / ax_w
    ax.set_xlim(x_lo - f0 / (1 - f0) * (x_hi - x_lo), x_hi)
    ax.set_ylim(-0.31, 1.07)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0.0", "0.5", "1.0"])
    ax.set_xticks([])
    ax.tick_params(axis="y", length=2.5, pad=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_ylabel("RSA-ROI", labelpad=3)

    inset = 0.035 / ax_h
    ax.add_patch(FancyBboxPatch((0.006, inset), BOX_W / ax_w - 0.006, 1 - 2 * inset,
                                boxstyle="round,pad=0,rounding_size=0.018", transform=ax.transAxes,
                                facecolor="#f1f0ec", edgecolor="none", zorder=0.5, mutation_aspect=ax_w / ax_h))
    xc = (0.006 + BOX_W / ax_w) / 2
    ax.text(xc, 0.66, f"{n_u}", transform=ax.transAxes, ha="center", va="center", fontsize=11 * FS, color=INK2)
    ax.text(xc, 0.34, "subjects\nundefined,\nset to 0", transform=ax.transAxes, ha="center", va="center",
            fontsize=6.4 * FS, color=MUTED, linespacing=1.0)

    for x0 in xs:
        ax.plot([x0, x0], [min(bl[x0], tp[x0], rf[x0]), max(bl[x0], tp[x0], rf[x0])], color="#d9d8d2", lw=0.9,
                zorder=1, solid_capstyle="butt")
    dx = 0.24
    s_bl, s_tp, s_rf = 17, 24, 19
    ax.scatter(xs[~z_bl], bl[~z_bl], s=s_bl, color=GRAY, edgecolor="white", linewidth=0.5, zorder=2)
    ax.scatter(xs[z_bl], bl[z_bl], s=s_bl, facecolor="none", edgecolor=GRAY, linewidth=1.0, zorder=3.5)
    ax.scatter(xs[~z_tp] - dx, tp[~z_tp], s=s_tp, marker="D", color=ORANGE, edgecolor="white", linewidth=0.6, zorder=3)
    ax.scatter(xs[z_tp] - dx, tp[z_tp], s=s_tp - 6, marker="D", facecolor="none", edgecolor=ORANGE, linewidth=1.0,
               zorder=3)
    ax.scatter(xs, rf, s=s_rf, color=BLUE, edgecolor="white", linewidth=0.5, zorder=4)
    colors = {"rf": BLUE, "tp": ORANGE, "bl": GRAY}
    for key in ("bl", "tp", "rf"):
        ax.hlines(means[key], x_lo + 0.2, x_hi, color=colors[key], lw=1.1, ls=(0, (3, 1.6)), zorder=1.5)
    if k_ex is not None:
        ax.scatter([k_ex], [rf[k_ex]], s=74, facecolor="none", edgecolor=INK, linewidth=1.1, zorder=5)

    hollow = (Line2D([], [], ls="none", marker="o", ms=4.2, mfc="none", mec=GRAY, mew=1.0),
              Line2D([], [], ls="none", marker="D", ms=3.8, mfc="none", mec=ORANGE, mew=1.0))
    ax.legend([hollow], [f"hollow: undefined, set to 0 and counted as 0 (Baseline {int(z_bl.sum())}, "
                         f"template {int(z_tp.sum())})"],
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)}, loc="lower right", bbox_to_anchor=(1.0, 0.01),
              frameon=False, fontsize=6.4 * FS, handletextpad=0.35, handlelength=2.0, borderaxespad=0, borderpad=0,
              labelcolor=MUTED)

    fig.canvas.draw()
    y_true = {k: fig.transFigure.inverted().transform(ax.transData.transform((0, means[k])))[1] for k in means}
    order = sorted(means, key=lambda k: means[k])
    placed = dict(zip(order, spread([y_true[k] for k in order], 8.6 / 72 / FH)))
    xr = AX_R / FW + 0.003
    for k in order:
        fig.text(xr + 0.009, placed[k], f"{means[k]:.2f}", ha="left", va="center", fontsize=6.9 * FS, color=colors[k])
        fig.add_artist(Line2D([AX_R / FW - 0.002, xr + 0.002, xr + 0.007], [y_true[k], y_true[k], placed[k]],
                              color=colors[k], lw=0.7))
    fig.text(xr + 0.009, max(placed.values()) + 0.072 * 1.6 / FH, "mean", ha="left", va="center", fontsize=6.2 * FS,
             color=MUTED)
    ax.text(f0 + (1 - f0) / 2, -0.03, f"{n_d} subjects where RhythmFlow is defined, sorted by its RSA-ROI",
            transform=ax.transAxes, ha="center", va="top", fontsize=8 * FS, color=INK)

    y_head, y_sub = 1.515 / FH, 1.275 / FH
    fig.text(0.02, y_head, "c", fontsize=12 * FS, fontweight="bold", va="center")
    fig.text(0.05, y_head, f"All {n_all} development subjects", fontsize=9.4 * FS, fontweight="bold", va="center")
    fig.text(0.05, y_sub, f"RhythmFlow higher / lower than template in {w_t} / {l_t} ({p_text(p_t)}), "
                          f"than Baseline in {w_b} / {l_b} ({p_text(p_b)})", fontsize=6.6 * FS, color=INK2,
             va="baseline")
    handles = [Line2D([], [], ls="none", marker="o", ms=5.0, color=BLUE, mec="white", mew=0.5),
               Line2D([], [], ls="none", marker="D", ms=4.6, color=ORANGE, mec="white", mew=0.5),
               Line2D([], [], ls="none", marker="o", ms=4.6, color=GRAY, mec="white", mew=0.5)]
    labels = ["RhythmFlow", "Mean template", "Baseline"]
    if k_ex is not None:
        handles.append(Line2D([], [], ls="none", marker="o", ms=6.5, mfc="none", mec=INK, mew=1.1))
        labels.append("shown in a, b")
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(AX_R / FW + 0.01, y_head), frameon=False,
               fontsize=6.5 * FS, handletextpad=0.1, ncol=len(labels), columnspacing=0.45, borderaxespad=0,
               borderpad=0)

    print(f"{n_all} subjects, RhythmFlow undefined on {n_u}; means RhythmFlow {means['rf']:.3f}, "
          f"template {means['tp']:.3f}, Baseline {means['bl']:.3f}")
    print(f"RhythmFlow vs template: {w_t} higher, {l_t} lower, Wilcoxon p = {p_t:.3g}; "
          f"vs Baseline: {w_b} higher, {l_b} lower, p = {p_b:.3g}")
    print(f"hollow (undefined) among the defined subjects: Baseline {int(z_bl.sum())}, template {int(z_tp.sum())}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="<prefix>.npz/.json written by rhythm_flow.figures.generation_data")
    p.add_argument("--sid", required=True, help="example subject of panels a and b")
    p.add_argument("--rf_json", nargs="+", required=True, help="RhythmFlow result files, one per seed")
    p.add_argument("--baseline_json", nargs="+", required=True, help="kuramoto single-flow result files, one per seed")
    p.add_argument("--template_json", required=True, help="mean-template result file")
    p.add_argument("--out", required=True, help="output path without suffix (.pdf and .png are written)")
    a = p.parse_args()

    use(STYLE)
    d = np.load(f"{a.data}.npz")
    meta = json.load(open(f"{a.data}.json"))
    vols = {k: d[k] for k in KEYS}
    ts = {k: d[f"ts_{k}"] for k in KEYS}
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    top = fig.add_gridspec(1, 2, width_ratios=[2.25, 1.0], wspace=0.08, left=0.15, right=0.985,
                           top=1 - 0.095 * H0 / FIG_H, bottom=(0.40 * H0 + FIG_H - H0) / FIG_H)
    yhead = panel_a(fig, top[0].subgridspec(3, 4, wspace=0.03, hspace=0.06), vols, meta["metrics"])
    panel_b(fig, top[1].subgridspec(2, 1, hspace=0.30), ts, meta["metrics"], yhead)
    panel_c(fig, a.sid, a.rf_json, a.baseline_json, a.template_json)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(f"{out}.{suffix}", dpi=300 if suffix == "png" else None, bbox_inches="tight", pad_inches=0.03)
    print(f"saved {out}.pdf")


if __name__ == "__main__":
    main()
