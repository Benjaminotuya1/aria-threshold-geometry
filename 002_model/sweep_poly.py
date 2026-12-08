"""
010 sensitivity: does the G/phi collapse survive a realistic, polydisperse
deposit-size distribution?

Each deposit draws its radius from a log-normal centred on r_d/t = 0.15 with
sigma = 0.45 (coefficient of variation about 0.5), truncated to 0.5-2.0 times
the median. Five thicknesses, ten realisations, fourteen growth steps, same
grid and solver as the main sweep. Writes results/poly.json.
"""
import json
import os
import sys
import time
import numpy as np

import wall_model as wm

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

FS = (0.20, 0.30, 0.37, 0.45, 0.53)
RD_MED = 0.15
SIGMA = 0.45
N_REAL = 10
N_STEPS = 14


def build_poly_idmap(R, T, wall, a, b, rd_med, nmax, rng, sigma=SIGMA):
    t = b - a
    idmap = np.full(R.shape, nmax, dtype=np.int32)
    for k in range(nmax):
        rd = rd_med * np.exp(sigma * rng.standard_normal())
        rd = float(np.clip(rd, 0.5 * rd_med, 2.0 * rd_med))
        u = rng.random()
        rc = a - rd + u * (t + 2 * rd)
        tc = rng.random() * 2 * np.pi
        dth = ((T - tc + np.pi) % (2 * np.pi)) - np.pi
        d2 = (R - rc) ** 2 + (rc * dth) ** 2
        hit = (d2 < rd ** 2) & wall & (idmap > k)
        idmap[hit] = k
    return idmap


def run(f, seed):
    rng = np.random.default_rng(seed)
    a, b = 1.0 - f, 1.0
    t = b - a
    rd = RD_MED * t
    R, T, wall, r_c, r_face, dr, dth = wm.polar_grid(a, b)
    wall_area = np.pi * (b ** 2 - a ** 2)
    nmax = max(30, int(2.4 * wall_area / (np.pi * rd ** 2)))
    steps = np.unique(np.linspace(2, nmax, N_STEPS).astype(int))
    G0 = wm.escape_conductance(np.zeros_like(wall), wall, r_c, r_face, dr, dth, a, b)

    acc = {int(s): [] for s in steps}
    for _ in range(N_REAL):
        idmap = build_poly_idmap(R, T, wall, a, b, rd, nmax, rng)
        for s in steps:
            dep = idmap < s
            phi = float((dep & wall).sum() / wall.sum())
            G = wm.escape_conductance(dep, wall, r_c, r_face, dr, dth, a, b) / G0
            ring = wm.ring_intact((~dep) & wall, wall)
            acc[int(s)].append((phi, G, float(ring)))

    rows = []
    for s in steps:
        v = np.array(acc[int(s)], dtype=float)
        rows.append(dict(N=int(s), phi=float(v[:, 0].mean()), G=float(v[:, 1].mean()),
                         G_sd=float(v[:, 1].std()), ring=float(v[:, 2].mean())))
    return dict(f=f, rd_frac=RD_MED, sigma=SIGMA, n_real=N_REAL, rows=rows)


if __name__ == "__main__":
    t0 = time.time()
    out = {}
    for f in FS:
        seed = 700000 + int(round(f * 100))
        out[f"f{f:.2f}_poly"] = run(f, seed)
        print(f"done f={f:.2f} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open(os.path.join(RES, "poly.json"), "w"), indent=1)
    print("written poly.json")