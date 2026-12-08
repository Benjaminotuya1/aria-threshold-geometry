"""
010 sweep: for each (wall thickness, deposit granularity) grow amyloid and record
phi, normalised escape conductance G/G0, and residual-ring integrity.
"""
import json
import os
import time
import numpy as np

import wall_model as wm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

FS = (0.20, 0.30, 0.37, 0.45, 0.53)
RDS = (0.08, 0.15, 0.22)
N_REAL = 10
N_STEPS = 14


def run(f, rd_frac, seed):
    rng = np.random.default_rng(seed)
    a, b = 1.0 - f, 1.0
    t = b - a
    rd = rd_frac * t
    R, T, wall, r_c, r_face, dr, dth = wm.polar_grid(a, b)
    wall_area = np.pi * (b ** 2 - a ** 2)
    nmax = max(30, int(2.4 * wall_area / (np.pi * rd ** 2)))
    steps = np.unique(np.linspace(2, nmax, N_STEPS).astype(int))

    G0 = wm.escape_conductance(np.zeros_like(wall), wall, r_c, r_face, dr, dth, a, b)

    acc = {int(s): [] for s in steps}
    for _ in range(N_REAL):
        idmap = wm.build_idmap(R, T, wall, a, b, rd, nmax, rng)
        for s in steps:
            dep = idmap < s
            phi = float((dep & wall).sum() / wall.sum())
            G = wm.escape_conductance(dep, wall, r_c, r_face, dr, dth, a, b) / G0
            ring = wm.ring_intact((~dep) & wall, wall)
            acc[int(s)].append((phi, G, float(ring)))

    rows = []
    for s in steps:
        v = np.array(acc[int(s)], dtype=float)
        rows.append(dict(N=int(s), phi=float(v[:, 0].mean()),
                         G=float(v[:, 1].mean()), G_sd=float(v[:, 1].std()),
                         ring=float(v[:, 2].mean())))
    return dict(f=f, rd_frac=rd_frac, rd=rd, a=a, b=b, nmax=nmax,
                n_real=N_REAL, G0=G0, rows=rows)


if __name__ == "__main__":
    out = {}
    t0 = time.time()
    for f in FS:
        for rd_frac in RDS:
            key = f"f{f:.2f}_rd{rd_frac:.2f}"
            seed = int(round(f * 100)) * 1000 + int(round(rd_frac * 100))
            res = run(f, rd_frac, seed)
            out[key] = res
            if rd_frac == 0.15:
                print(f"\nf={f:.2f} rd={rd_frac:.2f}  ({time.time()-t0:.0f}s)")
                for r in res["rows"]:
                    cstar = (r["G"] / r["phi"]) if r["phi"] > 0 else np.nan
                    print(f"  N={r['N']:4d} phi={r['phi']:.3f} G={r['G']:.4f} "
                          f"ring={r['ring']:.2f} G/phi={cstar:.3f}")
            else:
                print(f"done {key} ({time.time()-t0:.0f}s)", flush=True)

    json.dump(out, open(os.path.join(OUT, "sweep.json"), "w"), indent=1)
    print("\nwritten", os.path.join(OUT, "sweep.json"))