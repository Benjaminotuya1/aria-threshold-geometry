"""Supplementary figure: all fifteen conditions on one axis."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                     "axes.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400})

D = json.load(open(os.path.join(RES, "sweep.json")))
M = np.load(os.path.join(RES, "master.npz"))

fig, ax = plt.subplots(figsize=(4.2, 3.0))
COL = {0.08: "#c98a2e", 0.15: "#3f9e8c", 0.22: "#a8452f"}
for k, v in D.items():
    ph = np.array([r["phi"] for r in v["rows"]])
    g = np.array([r["G"] for r in v["rows"]])
    with np.errstate(divide="ignore", invalid="ignore"):
        y = g / ph
    m = (ph > 0.05) & (y > 1e-2) & np.isfinite(y)
    ax.plot(ph[m], y[m], "-", lw=0.9, alpha=0.9, color=COL[v["rd_frac"]])

mg = M["master"] > 1e-2
ax.plot(M["grid"][mg], M["master"][mg], lw=2.4, color="#1b3a6b",
        label="master contour", zorder=5)
for rd, c in COL.items():
    ax.plot([], [], lw=1.2, color=c, label=f"$r_d/t$ = {rd:.2f}")
ax.set_yscale("log")
ax.set_xlim(0, 0.85)
ax.set_ylim(1e-2, 5)
ax.set_xlabel("wall replacement  $\\phi$")
ax.set_ylabel("$G/\\phi$")
ax.legend(fontsize=6.8, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "FigS1_all_conditions.png"), bbox_inches="tight")
print("ok")