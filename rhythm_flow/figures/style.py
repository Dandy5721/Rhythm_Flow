"""Matplotlib settings and colors shared by the result figures (IEEE double column, 7.16 in)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

RESULTS = {
    "font.size": 7,
    "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "lines.linewidth": 1.0, "lines.markersize": 4,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.titleweight": "bold", "axes.labelweight": "bold", "axes.unicode_minus": False,
    "figure.dpi": 150, "savefig.dpi": 600, "figure.constrained_layout.use": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
}

C36 = "#9A89B5"                  # ds002336, purple
C38 = "#789E91"                  # ds002338, sage
L36, L38 = "#D0C1DF", "#B5CEC0"  # light tints of C36 and C38
CHI = "#EAF1E9"                  # highlighted row
CSAND = "#DFC996"                # variants without EEG specificity, band-power ridge
CSAND_E = "#A8894A"              # edges and lines of CSAND
CNB = "#8C8C8C"                  # NeuroBOLT
LIGHT = {C36: L36, C38: L38}
TXT = {C36: "#6E5C93", C38: "#4E7366", CSAND: "#957837", CSAND_E: "#957837", CNB: "#6E6E6E"}  # text shades
M36, M38 = "o", "^"
COHORTS = {"ds002336": (C36, M36), "ds002338": (C38, M38)}
ADV = r"Advantage ($\times10^{-3}$)"


def font():
    """Arial when installed, otherwise DejaVu Sans."""
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
        return "Arial"
    except ValueError:
        return "DejaVu Sans"


def use(params=RESULTS):
    plt.rcdefaults()
    plt.rcParams.update({"font.family": font(), **params})


def zero_line(ax, axis="y"):
    (ax.axhline if axis == "y" else ax.axvline)(0, color="#555555", lw=0.6, ls=(0, (3, 2)), zorder=0)


def panel_letter(ax, s, dx=-0.02):
    ax.text(dx, 1.0, s, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")
