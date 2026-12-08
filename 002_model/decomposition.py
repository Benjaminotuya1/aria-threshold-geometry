"""
010 part 2: the genotype decomposition.

The published 10%-probability Cmax thresholds are 404 / 308 / 118 ug/mL for
APOE non-carriers, heterozygotes and homozygotes.  The geometry model gives the
contour shape C*(phi) = g * G(phi)/phi.  Two parameters can move a patient along
that contour: burden phi, and a burden-independent drainage defect g.

This script maps the locus of (phi, g) pairs that reproduce each published
threshold, i.e. shows what the exposure data alone cannot resolve.
"""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
M = np.load(os.path.join(RES, "master.npz"))
grid, master = M["grid"], M["master"]

PHI_REF = 0.15
C_REF = 404.0
TARGETS = {"non-carrier": 404.0, "heterozygote": 308.0, "homozygote": 118.0}

y_ref = float(np.interp(PHI_REF, grid, master))


def contour_phi(target, g=1.0):
    """burden at which g*G(phi)/phi equals target, holding drainage at g."""
    ratio = (target / C_REF) / g
    vals = master / y_ref
    idx = np.where(vals <= ratio)[0]
    return float(grid[idx[0]]) if len(idx) else float("nan")


rows = []
for name, t in TARGETS.items():
    rows.append(dict(genotype=name, cmax_threshold=t,
                     phi_if_drainage_normal=contour_phi(t, 1.0),
                     g_if_burden_normal=t / C_REF))

print(f"{'genotype':>14} {'Cmax':>7} {'phi if g=1':>11} {'g if phi=0.15':>14}")
for r in rows:
    print(f"{r['genotype']:>14} {r['cmax_threshold']:7.0f} "
          f"{r['phi_if_drainage_normal']:11.3f} {r['g_if_burden_normal']:14.3f}")

# degeneracy band: for each target, phi on a grid x, required g
phig = np.linspace(0.15, 0.55, 81)
bands = {}
for name, t in TARGETS.items():
    g = (t / C_REF) / (np.interp(phig, grid, master) / y_ref)
    bands[name] = g

with open(os.path.join(RES, "Table_genotype_decomposition.csv"), "w", encoding="utf-8") as fh:
    fh.write("genotype,cmax_threshold_ug_per_mL,burden_if_drainage_normal,"
             "drainage_factor_if_burden_normal\n")
    for r in rows:
        fh.write(f"{r['genotype']},{r['cmax_threshold']:.0f},"
                 f"{r['phi_if_drainage_normal']:.3f},{r['g_if_burden_normal']:.3f}\n")

json.dump(dict(rows=rows, phi_grid=phig.tolist(),
               bands={k: v.tolist() for k, v in bands.items()}),
          open(os.path.join(RES, "decomposition.json"), "w"), indent=1)

# residual: burden alone explains how much of the gradient?
phi_n = rows[0]["phi_if_drainage_normal"]
phi_h = rows[2]["phi_if_drainage_normal"]
print(f"\nburden required for the homozygote contour: {phi_h:.3f} "
      f"({phi_h/phi_n:.2f}x the non-carrier burden)")
print(f"if burden is held equal, the homozygote needs drainage g = {rows[2]['g_if_burden_normal']:.3f}")
print(f"heterozygote: phi {rows[1]['phi_if_drainage_normal']:.3f} or g {rows[1]['g_if_burden_normal']:.3f}")
print("\nwritten decomposition table")