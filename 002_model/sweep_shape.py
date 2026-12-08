"""
010 sensitivity: deposit shape.

Deposits are ellipses with the major axis along the wall (circumferential),
each of the same area as a disc of radius r_d/t = 0.15. Aspect ratio 3 (moderate)
and 6 (strongly elongated) bracket the appearance of CAA deposits on sections.
Five thicknesses, ten realisations, fourteen growth steps. Writes shape.json.
"""
import json
import os
import time
import numpy as np

import wall_model as wm

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

FS = (0.20, 0.30, 0.37, 0.45, 0.53)
RD_MED = 0.15
ASPECTS = (3.0, 6.0)
N_REAL = 10
N_STEPS = 14


def build_ellipse_idmap(R, T, wall, a, b, rd, nmax, rng, aspect):
    """Ellipses elongated in theta, area equal to a disc of radius rd."""
    ard = rd / np.sqrt(aspect)      # radial semi-axis
    atd = rd * np.sqrt(aspect)      # tangential semi-axis
    t = b - a
    idmap = np.full(R.shape, nmax, dtype=np.int32)
    for k in range(nmax):
        u = rng.random()
        rc = a - ard + u * (t + 2 * ard)
        tc = rng.random() * 2 * np.pi
        dth = ((T - tc + np.pi) % (2 * np.pi)) - np.pi
        d2 = ((R - rc) / ard) ** 2 + ((rc * dth) / atd) ** 2
        hit = (d2 < 1.0) & wall & (idmap > k)
        idmap[hit] = k
    return idmap


def run(f, aspect, seed):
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
        idmap = build_ellipse_idmap(R, T, wall, a, b, rd, nmax, rng, aspect)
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
    return dict(f=f, rd_frac=RD_MED, aspect=aspect, n_real=N_REAL, rows=rows)


if __name__ == "__main__":
    t0 = time.time()
    out = {}
    for aspect in ASPECTS:
        for f in FS:
            seed = 810000 + int(aspect * 10) * 100 + int(round(f * 100))
            out[f"f{f:.2f}_asp{aspect:g}"] = run(f, aspect, seed)
            print(f"done f={f:.2f} aspect={aspect:g} ({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open(os.path.join(RES, "shape.json"), "w"), indent=1)
    print("written shape.json")