"""
010 - training data for the gradient-boosted surrogate.

Samples wall geometry from a Latin hypercube over
    f        relative wall thickness        [0.12, 0.60]
    rd_frac  deposit radius / wall thickness [0.05, 0.35]
    aspect   circumferential elongation      [1, 6]   (1 = disc)

and grows amyloid in that geometry to seven burden levels. Each row is one
solved state:

    phi   area fraction of wall replaced by deposit
    G     trans-wall escape conductance / intact wall
    ring  1 if residual matrix still forms a closed circumferential ring
    Ac    fraction of deposit connected to the luminal surface

Saves results/surrogate_data.csv. Usage:
    py build_surrogate_data.py [n_geom]
"""
import os
import sys
import time
import numpy as np
from scipy.stats import qmc

import wall_model as wm

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

FRACS = (0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00)


def build_ellipse_idmap(R, T, wall, a, b, rd, nmax, rng, aspect):
    """Ellipses elongated in theta, area equal to a disc of radius rd."""
    ard = rd / np.sqrt(aspect)
    atd = rd * np.sqrt(aspect)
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


def one_geometry(f, rd_frac, aspect, seed):
    rng = np.random.default_rng(seed)
    a, b = 1.0 - f, 1.0
    t = b - a
    rd = rd_frac * t
    R, T, wall, r_c, r_face, dr, dth = wm.polar_grid(a, b)
    wall_area = np.pi * (b ** 2 - a ** 2)
    nmax = max(30, int(2.4 * wall_area / (np.pi * rd ** 2)))
    steps = np.unique((np.array(FRACS) * nmax).astype(int))
    steps = steps[steps >= 2]

    G0 = wm.escape_conductance(np.zeros_like(wall), wall, r_c, r_face, dr, dth, a, b)
    idmap = build_ellipse_idmap(R, T, wall, a, b, rd, nmax, rng, aspect)

    rows = []
    for s in steps:
        dep = idmap < int(s)
        phi = float((dep & wall).sum() / wall.sum())
        G = wm.escape_conductance(dep, wall, r_c, r_face, dr, dth, a, b) / G0
        ring = float(wm.ring_intact((~dep) & wall, wall))
        Ac = float(wm.contact_fraction(dep, wall))
        rows.append((f, rd_frac, aspect, phi, G, ring, Ac))
    return rows


if __name__ == "__main__":
    n_geom = int(sys.argv[1]) if len(sys.argv) > 1 else 280
    sampler = qmc.LatinHypercube(d=3, seed=20261208)
    u = sampler.random(n=n_geom)
    f_l = 0.12 + u[:, 0] * (0.60 - 0.12)
    rd_l = 0.05 + u[:, 1] * (0.35 - 0.05)
    asp_l = 1.0 + u[:, 2] * (6.0 - 1.0)

    allrows = []
    t0 = time.time()
    for i in range(n_geom):
        rows = one_geometry(float(f_l[i]), float(rd_l[i]), float(asp_l[i]),
                            seed=910000 + i)
        allrows += rows
        if (i + 1) % 10 == 0:
            el = time.time() - t0
            eta = el / (i + 1) * (n_geom - i - 1)
            print(f"{i+1}/{n_geom} geometries, {len(allrows)} states, "
                  f"{el:.0f}s elapsed, ETA {eta:.0f}s", flush=True)

    arr = np.array(allrows)
    path = os.path.join(OUT, "surrogate_data.csv")
    np.savetxt(path, arr, delimiter=",", fmt="%.6f",
               header="f,rd_frac,aspect,phi,G,ring,Ac", comments="")
    print(f"written {path}  ({arr.shape[0]} rows)")