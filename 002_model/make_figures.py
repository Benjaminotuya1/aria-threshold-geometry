"""010 figures."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "legend.frameon": False, "savefig.dpi": 400,
})

D = json.load(open(os.path.join(RES, "sweep.json")))
DEC = json.load(open(os.path.join(RES, "decomposition.json")))
M = np.load(os.path.join(RES, "master.npz"))
grid, master, cstar_abs = M["grid"], M["master"], M["cstar_abs"]

FS = [0.20, 0.30, 0.37, 0.45, 0.53]
COL = dict(zip(FS, ["#1b3a6b", "#2f6f9f", "#3f9e8c", "#c98a2e", "#a8452f"]))


def thin(f, rd=0.15):
    return D[f"f{f:.2f}_rd{rd:.2f}"]


# ---------------- Fig 1 ----------------
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))

for f in FS:
    v = thin(f)
    ph = [r["phi"] for r in v["rows"]]
    g = [r["G"] for r in v["rows"]]
    ax[0].plot(ph, g, "-o", ms=2.4, lw=1.2, color=COL[f],
               label=f"$f$ = {f:.2f}")
ax[0].set_xlabel("wall replacement  $\\phi$")
ax[0].set_ylabel("escape conductance  $G/G_0$")
ax[0].set_xlim(0, 0.8)
ax[0].set_ylim(0, 1.02)
ax[0].legend(fontsize=6.5, loc="upper right")
ax[0].set_title("A   residual matrix conducts", loc="left", fontsize=8.5)

for f in FS:
    v = thin(f)
    ph = np.array([r["phi"] for r in v["rows"]])
    g = np.array([r["G"] for r in v["rows"]])
    m = (ph > 0.03) & ((g / ph) > 1e-2)
    ax[1].plot(ph[m], g[m] / ph[m], "-o", ms=2.4, lw=1.2, color=COL[f])
ax[1].set_yscale("log")
ax[1].set_xlabel("wall replacement  $\\phi$")
ax[1].set_ylabel("$G/\\phi$   (threshold, arbitrary units)")
ax[1].set_xlim(0, 0.8)
ax[1].set_ylim(1e-2, 8)
ax[1].set_title("B   all five thicknesses collapse", loc="left", fontsize=8.5)
ax[1].axvspan(0.14, 0.32, color="#dddddd", alpha=0.6, lw=0)
ax[1].text(0.23, 0.016, "genotype\ninterval", ha="center", fontsize=6.5, color="#444444")

for rd, c in zip([0.08, 0.15, 0.22], ["#7f7f7f", "#3f9e8c", "#a8452f"]):
    v = D[f"f0.37_rd{rd:.2f}"]
    ph = np.array([r["phi"] for r in v["rows"]])
    g = np.array([r["G"] for r in v["rows"]])
    m = (ph > 0.03) & ((g / ph) > 1e-2)
    ax[2].plot(ph[m], g[m] / ph[m], "-o", ms=2.2, lw=1.2, color=c,
               label=f"$r_d/t$ = {rd:.2f}")
ax[2].set_yscale("log")
ax[2].set_xlabel("wall replacement  $\\phi$")
ax[2].set_ylabel("$G/\\phi$")
ax[2].set_xlim(0, 0.8)
ax[2].set_ylim(1e-2, 8)
ax[2].legend(fontsize=6.5, loc="upper right")
ax[2].set_title("C   granularity at $f$ = 0.37", loc="left", fontsize=8.5)

fig.tight_layout()
fig.savefig(os.path.join(FIG, "Fig1_geometry.png"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "Fig1_geometry.pdf"), bbox_inches="tight")
plt.close(fig)

# ---------------- Fig 2 ----------------
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))

ax[0].plot(grid, cstar_abs, lw=1.8, color="#1b3a6b")
ax[0].set_yscale("log")
ax[0].set_xlabel("wall replacement  $\\phi$")
ax[0].set_ylabel("10% ARIA-E contour  $C^*$  ($\\mu$g mL$^{-1}$)")
ax[0].set_xlim(0.12, 0.62)
ax[0].set_ylim(5, 600)

targets = [(404, 0.150, "$\\epsilon4$ non-carrier", "#2f6f9f"),
           (308, 0.209, "heterozygote", "#3f9e8c"),
           (118, 0.337, "$\\epsilon4/\\epsilon4$", "#a8452f")]
for y, x, lab, c in targets:
    ax[0].plot([0.12, x], [y, y], ":", lw=1.0, color=c,
               label=f"{lab}   $\\phi$ = {x:.2f}")
    ax[0].plot([x, x], [5, y], ":", lw=0.9, color=c)
    ax[0].plot([x], [y], "o", ms=5.5, color=c, zorder=5)
ax[0].axhline(317, color="#666666", lw=0.8, ls="--")
ax[0].text(0.60, 335, "standard dose $C_{max}$ 317", fontsize=6.2,
           color="#666666", ha="right")
ax[0].legend(fontsize=6.2, loc="lower left")
ax[0].set_title("A   one contour, three genotypes", loc="left", fontsize=8.5)

phig = np.array(DEC["phi_grid"])
for name, c, lab in [("non-carrier", "#2f6f9f", "non-carrier"),
                     ("heterozygote", "#3f9e8c", "heterozygote"),
                     ("homozygote", "#a8452f", "$\\epsilon4/\\epsilon4$")]:
    g = np.array(DEC["bands"][name])
    m = g <= 1.03
    ax[1].plot(phig[m], g[m], lw=1.8, color=c, label=lab)
    ax[1].plot(phig[m][-1], g[m][-1], "o", ms=4, color=c)
ax[1].set_xlabel("wall replacement  $\\phi$")
ax[1].set_ylabel("drainage factor  $g$")
ax[1].set_xlim(0.13, 0.42)
ax[1].set_ylim(0.18, 1.05)
ax[1].legend(fontsize=6.5, loc="lower right")
ax[1].set_title("B   what the exposure data cannot resolve", loc="left", fontsize=8.5)
ax[1].annotate("same threshold,\ntwo different patients", xy=(0.245, 0.45),
               xytext=(0.285, 0.66), fontsize=6.2, color="#444444",
               arrowprops=dict(arrowstyle="->", lw=0.7, color="#777777"))

fig.tight_layout()
fig.savefig(os.path.join(FIG, "Fig2_contour.png"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "Fig2_contour.pdf"), bbox_inches="tight")
plt.close(fig)

# ---------------- Fig 3 ----------------
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7))

for f in FS:
    v = thin(f)
    ph = [r["phi"] for r in v["rows"]]
    rg = [r["ring"] for r in v["rows"]]
    ax[0].plot(ph, rg, "-o", ms=2.4, lw=1.2, color=COL[f], label=f"$f$ = {f:.2f}")
ax[0].axhline(0.5, color="#888888", lw=0.7, ls=":")
ax[0].set_xlabel("wall replacement  $\\phi$")
ax[0].set_ylabel("intact circumferential ring")
ax[0].set_xlim(0, 0.75)
ax[0].set_ylim(-0.03, 1.03)
ax[0].legend(fontsize=6.5, loc="lower left")
ax[0].set_title("A   structural integrity fails later", loc="left", fontsize=8.5)

ring = json.load(open(os.path.join(RES, "Table_ring_threshold.csv"))) if False else None
import csv
rt = list(csv.DictReader(open(os.path.join(RES, "Table_ring_threshold.csv"))))
for rd, c in zip([0.08, 0.15, 0.22], ["#7f7f7f", "#3f9e8c", "#a8452f"]):
    xs = [float(r["proportional_thickness"]) for r in rt if abs(float(r["deposit_size_fraction"]) - rd) < 1e-6]
    ys = [float(r["burden_at_ring_loss"]) for r in rt if abs(float(r["deposit_size_fraction"]) - rd) < 1e-6]
    ax[1].plot(xs, ys, "-o", ms=3, lw=1.2, color=c, label=f"$r_d/t$ = {rd:.2f}")
ax[1].set_xlabel("proportional wall thickness  $f$")
ax[1].set_ylabel("$\\phi$ at loss of ring")
ax[1].set_ylim(0.25, 0.62)
ax[1].legend(fontsize=6.5, loc="lower right")
ax[1].set_title("B   thickness moves the structural axis", loc="left", fontsize=8.5)

fig.tight_layout()
fig.savefig(os.path.join(FIG, "Fig3_structure.png"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "Fig3_structure.pdf"), bbox_inches="tight")
plt.close(fig)
print("figures written")

