"""Build the graphical abstract at final print size (13.0 x 5.2 cm, 300 dpi)."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "003_manuscript")
RES = os.path.join(HERE, "results")

K = "#1a1a1a"
LIGHT = "#e9ecef"
ACC = "#b3261e"

# 13.0 x 5.2 cm, so the point sizes below are the printed sizes
fig = plt.figure(figsize=(5.118, 2.047), dpi=300)
fig.patch.set_facecolor("white")

# ---------------------------------------------------------------- panel A: the wall
axA = fig.add_axes([0.004, 0.13, 0.305, 0.74])
axA.set_xlim(-2.62, 2.62)
axA.set_ylim(-1.15, 1.45)
axA.set_aspect("equal")
axA.axis("off")

RO, RL, T = 1.0, 0.76, 0.24


def wall(cx, phi, label):
    axA.add_patch(Circle((cx, 0), RO, facecolor=LIGHT, edgecolor="#8d939a", lw=0.5, zorder=1))
    axA.add_patch(Circle((cx, 0), RL, facecolor="white", edgecolor="#8d939a", lw=0.5, zorder=2))
    k = 3
    span = 360.0 * phi / k
    gap = (360.0 - 360.0 * phi) / k
    start = 58.0
    for _ in range(k):
        axA.add_patch(Wedge((cx, 0), RO, start, start + span, width=T,
                            facecolor=K, edgecolor="none", zorder=3))
        start += span + gap
    axA.text(cx, -1.10, label, ha="center", va="top", fontsize=7.0, color=K)


wall(-1.34, 0.15, "15%")
wall(1.02, 0.45, "45%")

axA.text(0.0, 1.42, "wall replaced by amyloid", fontsize=6.8, ha="center",
         va="top", color="#3f444a")

# ---------------------------------------------------------------- panel B: the contour
axB = fig.add_axes([0.392, 0.265, 0.262, 0.525])
phi, cs = [], []
with open(os.path.join(RES, "Table_threshold_curve.csv"), newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        phi.append(float(row["burden_phi"]))
        cs.append(float(row["Cstar_ug_per_mL"]))
axB.plot(phi, cs, color=K, lw=1.0, zorder=3)
axB.set_yscale("log")
axB.set_xlim(0.135, 0.525)
axB.set_ylim(42, 560)
axB.set_xlabel("\u03c6 replaced", fontsize=6.8, labelpad=0.8)
axB.set_ylabel("threshold, \u00b5g/mL", fontsize=6.8, labelpad=1.2)
axB.set_yticks([50, 100, 200, 400])
axB.set_yticklabels(["50", "100", "200", "400"], fontsize=6.2)
axB.set_xticks([0.15, 0.25, 0.35, 0.45])
axB.set_xticklabels(["0.15", "0.25", "0.35", "0.45"], fontsize=6.2)
axB.yaxis.set_minor_formatter(NullFormatter())
axB.tick_params(which="minor", length=0, labelleft=False)
axB.tick_params(which="major", length=1.6, width=0.4, pad=0.9)
for sp in ("top", "right"):
    axB.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    axB.spines[sp].set_linewidth(0.45)
axB.grid(axis="y", lw=0.28, color="#e2e5e8", zorder=0)

axB.axhline(317, color="#8a8f94", lw=0.5, ls=(0, (3, 2)), zorder=2)
axB.text(0.515, 303, "standard C$_{max}$", fontsize=5.9, ha="right", va="top",
         color="#5a5f64")

pts = [(0.15, 404, "non-carrier", 0.038, 46, "left"),
       (0.21, 308, "\u03b54 het", -0.012, -46, "right"),
       (0.339, 118, "\u03b54/\u03b54", -0.012, -42, "right")]
for x, y, lab, dx, dy, ha in pts:
    axB.plot([x], [y], "o", ms=3.0, mfc=ACC, mec="white", mew=0.5, zorder=5)
    axB.annotate(lab, xy=(x, y), xytext=(x + dx, y + dy), fontsize=6.0, color=K,
                 va="center", ha=ha,
                 arrowprops=dict(arrowstyle="-", lw=0.3, color="#9aa0a6"))

axB.set_title("one contour, one constant", fontsize=6.8, pad=2.5, color=K)

# ---------------------------------------------------------------- panel C: the claim
axC = fig.add_axes([0.678, 0.10, 0.318, 0.80])
axC.set_xlim(0, 1)
axC.set_ylim(0, 1)
axC.axis("off")
axC.text(0.0, 0.95, "The threshold", fontsize=7.6, color=K, va="top")
axC.text(0.0, 0.755, "follows the wall,", fontsize=7.6, color=K, va="top")
axC.text(0.0, 0.56, "not the gene.", fontsize=7.6, color=ACC, va="top")
axC.text(0.0, 0.315,
         "Same genotype,\ndifferent wall burden:\na different threshold.",
         fontsize=6.2, color="#33383d", va="top", linespacing=1.45)
axC.text(0.0, 0.0, "210 solved wall states", fontsize=5.9, color="#6b7075",
         va="bottom")

png = os.path.join(OUT, "04_Graphical_Abstract.png")
fig.savefig(png, dpi=300, facecolor="white")
fig.savefig(os.path.join(OUT, "04_Graphical_Abstract.pdf"), facecolor="white")
print("saved", png)