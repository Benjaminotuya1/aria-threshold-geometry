"""Grid-convergence check: does G depend on mesh resolution?"""
import numpy as np
import wall_model as wm

f, rd_frac = 0.37, 0.15
a, b = 1.0 - f, 1.0
t = b - a
rd = rd_frac * t

print(f"{'NR':>5} {'NTH':>5} {'phi':>7} {'G/G0':>8}")
for NR, NTH in [(100, 360), (150, 540), (200, 720), (260, 936)]:
    wm.NR, wm.NTH = NR, NTH
    R, T, wall, r_c, r_face, dr, dth = wm.polar_grid(a, b)
    rng = np.random.default_rng(7)
    wall_area = np.pi * (b ** 2 - a ** 2)
    nmax = int(2.4 * wall_area / (np.pi * rd ** 2))
    idmap = wm.build_idmap(R, T, wall, a, b, rd, nmax, rng)
    G0 = wm.escape_conductance(np.zeros_like(wall), wall, r_c, r_face, dr, dth, a, b)
    # pick the step that lands nearest phi = 0.35
    best = None
    for s in range(10, nmax, max(1, nmax // 120)):
        dep = idmap < s
        phi = (dep & wall).sum() / wall.sum()
        if best is None or abs(phi - 0.35) < abs(best[0] - 0.35):
            best = (phi, s)
    phi, s = best
    dep = idmap < s
    G = wm.escape_conductance(dep, wall, r_c, r_face, dr, dth, a, b) / G0
    print(f"{NR:5d} {NTH:5d} {phi:7.3f} {G:8.4f}")