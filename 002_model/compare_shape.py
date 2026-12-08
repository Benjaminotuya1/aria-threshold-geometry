import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.load(open("results/shape.json"))
P = json.load(open("results/poly.json"))
M = np.load("results/master.npz")
grid, master = M["grid"], M["master"]
FIG = "figures"

bad = 0
for k, v in S.items():
    for r in v["rows"]:
        if not np.isfinite(r["G"]) or not np.isfinite(r["phi"]):
            bad += 1
print("non-finite rows:", bad)

targets = (0.20, 0.25, 0.30, 0.34, 0.40, 0.50, 0.60)
print("%5s %8s %8s %8s %8s" % ("phi", "master", "asp3", "asp6", "poly"))
for p in targets:
    ref = float(np.interp(p, grid, master))
    out = []
    for asp in (3.0, 6.0):
        vals = []
        for v in S.values():
            if v["aspect"] != asp:
                continue
            ph = np.array([r["phi"] for r in v["rows"]])
            gp = np.array([r["G"] / r["phi"] for r in v["rows"]])
            m = ph > 0.05
            vals.append(np.exp(np.interp(np.log(p), np.log(ph[m]), np.log(gp[m]))))
        out.append(float(np.median(vals)) / ref)
    pv = []
    for v in P.values():
        ph = np.array([r["phi"] for r in v["rows"]])
        gp = np.array([r["G"] / r["phi"] for r in v["rows"]])
        m = ph > 0.05
        pv.append(np.exp(np.interp(np.log(p), np.log(ph[m]), np.log(gp[m]))))
    print("%5.2f %8.3f %8.2f %8.2f %8.2f" % (p, ref, out[0], out[1],
                                             float(np.median(pv)) / ref))


def ladder(store, aspect=None):
    g = np.linspace(0.15, 0.72, 400)
    stack = []
    for v in store.values():
        if aspect is not None and v.get("aspect") != aspect:
            continue
        ph = np.array([r["phi"] for r in v["rows"]])
        gp = np.array([r["G"] / r["phi"] for r in v["rows"]])
        m = ph > 0.05
        stack.append(np.exp(np.interp(np.log(g), np.log(ph[m]), np.log(gp[m]))))
    med = np.minimum.accumulate(np.median(np.array(stack), axis=0))
    k = 404.0 / float(np.interp(0.15, g, med))
    c = k * med

    def at(cs):
        return float(g[np.where(c <= cs)[0][0]])
    a, b_, c_ = at(404), at(308), at(118)
    return a, b_, c_, b_ / a, c_ / a


for asp in (3.0, 6.0):
    a, b_, c_, r1, r2 = ladder(S, asp)
    print("aspect %g: %.3f %.3f %.3f  ratios %.2f %.2f" % (asp, a, b_, c_, r1, r2))
a, b_, c_, r1, r2 = ladder(P)
print("poly    : %.3f %.3f %.3f  ratios %.2f %.2f" % (a, b_, c_, r1, r2))

fig, ax = plt.subplots(figsize=(4.3, 3.1))
for v in P.values():
    ph = np.array([r["phi"] for r in v["rows"]])
    y = np.array([r["G"] / r["phi"] for r in v["rows"]])
    m = (ph > 0.05) & (y > 1e-2) & np.isfinite(y)
    ax.plot(ph[m], y[m], "-", lw=0.8, color="#b9b9b9", zorder=2)
for v in S.values():
    ph = np.array([r["phi"] for r in v["rows"]])
    y = np.array([r["G"] / r["phi"] for r in v["rows"]])
    m = (ph > 0.05) & (y > 1e-2) & np.isfinite(y)
    ax.plot(ph[m], y[m], "-", lw=1.0, color="#a8452f" if v["aspect"] == 3 else "#6a2f8a",
            zorder=3)
mg = master > 1e-2
ax.plot(grid[mg], master[mg], lw=2.2, color="#1b3a6b", label="master contour (discs)",
        zorder=5)
ax.plot([], [], lw=1.0, color="#a8452f", label="aspect 3")
ax.plot([], [], lw=1.0, color="#6a2f8a", label="aspect 6")
ax.set_yscale("log")
ax.set_xlim(0, 0.85)
ax.set_ylim(1e-2, 5)
ax.set_xlabel("wall replacement  $\\phi$")
ax.set_ylabel("$G/\\phi$")
ax.legend(fontsize=6.8, loc="upper right")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig("%s/FigS3_shape.%s" % (FIG, ext), dpi=400)
print("figure written")