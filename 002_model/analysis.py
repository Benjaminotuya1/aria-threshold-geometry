"""
010 analysis: reduce the sweep to (i) a universal threshold curve, (ii) the
burden interval that reproduces the published genotype-specific Cmax thresholds,
(iii) the structural (ring) threshold for the haemorrhagic axis.
"""
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
D = json.load(open(os.path.join(RES, "sweep.json")))

PHI_REF = 0.15          # reference: mild CAA, burden of a non-carrier-typical wall
C_REF = 404.0           # ug/mL, published non-carrier 10% ARIA-E threshold
C_STD = 317.0           # ug/mL, steady-state Cmax at 10 mg/kg q2w (Clarity AD)


def collect():
    xs, ys, ws = [], [], []
    for k, v in D.items():
        for r in v["rows"]:
            g = r["G"]
            if not np.isfinite(g) or g <= 0:
                continue          # disconnected matrix: G = 0, log-undefined
            if r["phi"] <= 0.02:
                continue          # G/phi diverges at vanishing burden
            xs.append(r["phi"])
            ys.append(g / r["phi"])
            ws.append((v["f"], v["rd_frac"], g, r["ring"]))
    return np.array(xs), np.array(ys), ws


def binned(xs, ys, width=0.05, lo=0.05, hi=0.85):
    out = []
    edges = np.arange(lo, hi + width, width)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (xs >= a) & (xs < b)
        if m.sum() < 3:
            continue
        out.append((0.5 * (a + b), ys[m].mean(), ys[m].std(), int(m.sum())))
    return out


def loginterp(x, xs, ys):
    """interpolate y at x using log-linear interpolation on sorted xs"""
    lx = np.log(xs)
    ly = np.log(ys)
    return float(np.exp(np.interp(np.log(x), lx, ly)))


xs, ys, meta = collect()
order = np.argsort(xs)
xs, ys = xs[order], ys[order]

# master curve: median of G/phi in 0.03-wide burden bins, lightly smoothed in
# log space and then made monotone.  No parametric fit: no simple form captures
# both the 1/phi divergence at low burden and the percolation collapse at high
# burden.
edges = np.arange(0.075, 0.875, 0.03)
bx, by = [], []
for a, b in zip(edges[:-1], edges[1:]):
    m = (xs >= a) & (xs < b)
    if m.sum() >= 3:
        bx.append(0.5 * (a + b))
        by.append(float(np.median(ys[m])))
bx, by = np.array(bx), np.array(by)
from scipy.signal import savgol_filter
ly = savgol_filter(np.log(by), 7, 2)
ly = np.minimum.accumulate(ly)           # enforce monotone decrease
grid = np.linspace(PHI_REF, min(float(bx[-1]), 0.75), 141)
master = np.exp(np.interp(grid, bx, ly))
assert np.all(np.diff(master) <= 1e-12), "master curve must decrease with burden"
y_ref = float(np.exp(np.interp(PHI_REF, bx, ly)))
cstar_rel = master / y_ref
cstar_abs = C_REF * cstar_rel


def phi_at_ratio(ratio):
    """burden at which C*/C*(ref) = ratio"""
    idx = np.where(cstar_rel <= ratio)[0]
    return float(grid[idx[0]]) if len(idx) else float("nan")


amp = -np.gradient(np.log(master), grid)

print("=== master curve ===")
print(f"{'phi':>5} {'G/phi':>8} {'C*/C*ref':>9} {'C* ug/mL':>9} {'dlnC*/dphi':>10}")
for p in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70):
    k = int(np.argmin(abs(grid - p)))
    print(f"{grid[k]:5.2f} {master[k]:8.3f} {cstar_rel[k]:9.3f} {cstar_abs[k]:9.1f} {-amp[k]:10.2f}")

print("\nburden at which the threshold falls by")
for r in (0.5, 1 / 3.4, 0.1, 0.05):
    print(f"  ratio {r:6.3f} -> phi = {phi_at_ratio(r):.3f}")

phi_std = float(grid[np.argmax(cstar_abs <= C_STD)]) if (cstar_abs <= C_STD).any() else np.nan
print(f"\nphi at which C* equals the standard 10 mg/kg Cmax ({C_STD}): {phi_std:.3f}")
print(f"genotype interval: 0.14 -> {phi_at_ratio(1/3.4):.3f} "
      f"(x{phi_at_ratio(1/3.4)/0.14:.2f})")

# ---- structural threshold ----
print("\n=== residual-ring integrity ===")
ring_tab = []
for f in sorted({v["f"] for v in D.values()}):
    for rd in sorted({v["rd_frac"] for v in D.values()}):
        v = D[f"f{f:.2f}_rd{rd:.2f}"]
        ph = np.array([r["phi"] for r in v["rows"]])
        rg = np.array([r["ring"] for r in v["rows"]])
        below = np.where(rg < 0.5)[0]
        if len(below) and below[0] > 0:
            i = int(below[0])
            phi50 = float(ph[i - 1] + (rg[i - 1] - 0.5) / (rg[i - 1] - rg[i])
                          * (ph[i] - ph[i - 1]))
        else:
            phi50 = float(ph[below[0]]) if len(below) else np.nan
        ring_tab.append(dict(f=f, rd=rd, phi_ring=phi50))
        print(f"f={f:.2f} rd={rd:.2f}  ring lost at phi = {phi50:.3f}")

# ---- tables ----
with open(os.path.join(RES, "Table_threshold_curve.csv"), "w", encoding="utf-8") as fh:
    fh.write("burden_phi,G_over_phi,Cstar_relative,Cstar_ug_per_mL,amplification_per_unit_phi\n")
    for p, m, r, c, a in zip(grid, master, cstar_rel, cstar_abs, amp):
        fh.write(f"{p:.3f},{m:.4f},{r:.4f},{c:.2f},{-a:.3f}\n")

with open(os.path.join(RES, "Table_ring_threshold.csv"), "w", encoding="utf-8") as fh:
    fh.write("proportional_thickness,deposit_size_fraction,burden_at_ring_loss\n")
    for r in ring_tab:
        fh.write(f"{r['f']:.2f},{r['rd']:.2f},{r['phi_ring']:.3f}\n")

summary = dict(
    phi_ref=PHI_REF, c_ref=C_REF, c_std=C_STD,
    phi_fall_2x=phi_at_ratio(0.5),
    phi_fall_3p4x=phi_at_ratio(1 / 3.4),
    phi_fall_10x=phi_at_ratio(0.1),
    phi_at_standard_dose=phi_std,
    amplification_at_025=float(-amp[int(np.argmin(abs(grid - 0.25)))]),
    amplification_at_035=float(-amp[int(np.argmin(abs(grid - 0.35)))]),
    ring_phi50=[r["phi_ring"] for r in ring_tab],
)
json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1)
np.savez(os.path.join(RES, "master.npz"), grid=grid, master=master,
         cstar_rel=cstar_rel, cstar_abs=cstar_abs, amp=amp, xs=xs, ys=ys)
print("\nwritten tables and summary")


