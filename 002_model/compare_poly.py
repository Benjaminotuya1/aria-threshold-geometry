"""Compare the polydisperse sensitivity sweep with the monodisperse master contour."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")

M = np.load(os.path.join(RES, "master.npz"))
grid, master = M["grid"], M["master"]
mono = json.load(open(os.path.join(RES, "sweep.json")))
poly = json.load(open(os.path.join(RES, "poly.json")))

print(f"{'phi':>5} {'master':>8} {'poly':>8} {'ratio':>7}")
ratios = []
for p in (0.20, 0.25, 0.30, 0.34, 0.40, 0.50, 0.60):
    ref = float(np.interp(p, grid, master))
    vals = []
    for v in poly.values():
        ph = np.array([r["phi"] for r in v["rows"]])
        gp = np.array([r["G"] / r["phi"] for r in v["rows"]])
        vals.append(np.interp(p, ph, gp))
    pred = float(np.median(vals))
    ratios.append((p, ref, pred, pred / ref, max(vals) / min(vals)))
    print(f"{p:5.2f} {ref:8.3f} {pred:8.3f} {pred/ref:7.2f}  (poly spread {max(vals)/min(vals):.2f})")

json.dump([dict(phi=r[0], master=r[1], poly=r[2], ratio=r[3], spread=r[4]) for r in ratios],
          open(os.path.join(RES, "poly_compare.json"), "w"), indent=1)

fig, ax = plt.subplots(figsize=(4.3, 3.1))
for v in mono.values():
    ph = np.array([r["phi"] for r in v["rows"]])
    g = np.array([r["G"] for r in v["rows"]])
    with np.errstate(divide="ignore", invalid="ignore"):
        y = g / ph
    m = (ph > 0.05) & (y > 1e-2) & np.isfinite(y)
    ax.plot(ph[m], y[m], "-", lw=0.7, color="#b9b9b9", zorder=2)
for v in poly.values():
    ph = np.array([r["phi"] for r in v["rows"]])
    g = np.array([r["G"] for r in v["rows"]])
    with np.errstate(divide="ignore", invalid="ignore"):
        y = g / ph
    m = (ph > 0.05) & (y > 1e-2) & np.isfinite(y)
    ax.plot(ph[m], y[m], "-", lw=1.2, color="#1b6ca8", zorder=3)
mg = master > 1e-2
ax.plot(grid[mg], master[mg], lw=2.2, color="#1b3a6b", label="master contour", zorder=5)
ax.plot([], [], lw=0.8, color="#b9b9b9", label="monodisperse")
ax.plot([], [], lw=1.2, color="#1b6ca8", label="polydisperse, $\\sigma$ = 0.45")
ax.set_yscale("log")
ax.set_xlim(0, 0.85)
ax.set_ylim(1e-2, 5)
ax.set_xlabel("wall replacement  $\\phi$")
ax.set_ylabel("$G/\\phi$")
ax.legend(fontsize=6.8, loc="upper right")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"FigS2_polydisperse.{ext}"), dpi=400)
print("figure written")