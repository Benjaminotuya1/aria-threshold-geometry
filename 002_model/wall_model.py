"""
010 - ARIA-E threshold from vessel-wall geometry.

A vessel wall is an annulus (lumen radius a, outer radius b, proportional
thickness f = t/b). Amyloid deposits are discs of radius rd placed at random in
the wall and grown cumulatively, exactly as in the 009 model.

Three quantities are computed on the same geometry:

    phi        area fraction of the wall replaced by amyloid
    A_contact  fraction of the wall that is deposit AND connected to the luminal
               surface -> the amyloid an intravenously delivered antibody can
               reach without crossing matrix
    G          trans-wall escape conductance of the residual matrix, normalised
               to the intact wall of the same thickness
    ring       whether the residual matrix still forms a closed circumferential
               ring (load-bearing continuity)

The ARIA-E threshold follows from a steady-state balance: immune complexes are
produced on lumen-connected amyloid at a rate proportional to A_contact * C and
removed at a rate proportional to G * L. Hence

    C*(phi) proportional to G(phi) / A_contact(phi)

so the threshold concentration is a pure function of wall geometry.
"""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

NR, NTH = 150, 540
CONN = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])  # 4-connectivity, matches the stencil
RMAX = 1.15


def polar_grid(a, b):
    r_face = np.linspace(0.0, RMAX, NR + 1)
    dr = RMAX / NR
    r_c = 0.5 * (r_face[:-1] + r_face[1:])
    th = np.linspace(0.0, 2 * np.pi, NTH, endpoint=False)
    dth = 2 * np.pi / NTH
    R = r_c[:, None] * np.ones((1, NTH))
    T = th[None, :] * np.ones((NR, 1))
    wall = (R >= a) & (R < b)
    return R, T, wall, r_c, r_face, dr, dth


def build_idmap(R, T, wall, a, b, rd, nmax, rng):
    """idmap[i,j] = index of first disc covering the cell (nmax if none).

    Disc centres are drawn across the full wall, so deposits can abut the
    luminal surface; anything outside the wall is masked away.
    """
    idmap = np.full((NR, NTH), nmax, dtype=np.int32)
    for k in range(nmax):
        u = rng.random()
        rc = a - rd + u * (b - a + 2 * rd)
        tc = rng.random() * 2 * np.pi
        dth = ((T - tc + np.pi) % (2 * np.pi)) - np.pi
        d2 = (R - rc) ** 2 + (rc * dth) ** 2
        hit = (d2 < rd ** 2) & wall & (idmap > k)
        idmap[hit] = k
    return idmap


def contact_fraction(dep, wall):
    """Fraction of the deposit phase connected to the luminal surface."""
    if not dep.any():
        return 0.0
    lab, n = ndimage.label(dep, structure=CONN)
    rows = np.where(wall.any(axis=1))[0]
    inner = set(np.unique(lab[rows[0]])) - {0}
    if not inner:
        return 0.0
    m = np.isin(lab, list(inner))
    return float((dep & m).sum() / dep.sum())


def escape_conductance(dep, wall, r_c, r_face, dr, dth, a, b):
    """Effective conductance of the residual matrix between lumen and outer
    surface, from a finite-volume Laplace solve on the polar grid."""
    dom = wall & (~dep)
    rows_wall = np.where(wall.any(axis=1))[0]
    lo, hi = rows_wall[0], rows_wall[-1]

    # keep only matrix connected to a boundary; floating islands conduct nothing
    tiled = np.concatenate([dom, dom], axis=1)
    lab_t, _ = ndimage.label(tiled, structure=CONN)
    lab = lab_t[:, :NTH]
    keep = np.unique(np.concatenate([lab[lo], lab[hi]]))
    keep = keep[keep > 0]
    if keep.size == 0:
        return 0.0
    dom = np.isin(lab, keep)

    ii, jj = np.where(dom)
    n = ii.size
    if n == 0:
        return 0.0
    idx = -np.ones((NR, NTH), dtype=np.int64)
    idx[ii, jj] = np.arange(n)

    # radial transmissibility between i and i+1
    g_r = r_face[1:-1] * dth / dr          # length NR-1, index by i (face i+1)
    # angular transmissibility at row i
    g_t = (1.0 / r_c) * dr / dth

    rows, cols, vals = [], [], []
    diag = np.zeros(n)
    rhs = np.zeros(n)

    k0 = idx[ii, jj]
    # radial neighbour i+1
    m = ii < (NR - 1)
    k1 = idx[ii + 1, jj]
    ok = m & (k1 >= 0)
    g = g_r[ii[ok]]
    rows += [k0[ok], k1[ok], k0[ok], k1[ok]]
    cols += [k1[ok], k0[ok], k0[ok], k1[ok]]
    vals += [-g, -g, g, g]
    # radial face to lumen at the first wall row
    m = ii == lo
    g = a * dth / dr * np.ones(m.sum())
    rows += [k0[m]]
    cols += [k0[m]]
    vals += [g]              # diagonal only; rhs += g*1 below
    rhs[k0[m]] += g
    # radial face to outer surface at the last wall row
    m = ii == hi
    g = b * dth / dr * np.ones(m.sum())
    rows += [k0[m]]
    cols += [k0[m]]
    vals += [g]
    # angular neighbour j+1 (periodic)
    jn = (jj + 1) % NTH
    k2 = idx[ii, jn]
    ok = k2 >= 0
    g = g_t[ii[ok]]
    rows += [k0[ok], k2[ok], k0[ok], k2[ok]]
    cols += [k2[ok], k0[ok], k0[ok], k2[ok]]
    vals += [-g, -g, g, g]

    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(n, n)).tocsr()
    u = spsolve(A, rhs)
    if np.isscalar(u) or u.size == 0:
        return 0.0
    # total flux entering across the luminal face
    m = ii == lo
    g_in = a * dth / dr
    F = float(np.sum(g_in * (1.0 - u[k0[m]])))
    return max(F, 0.0)


def ring_intact(res, wall):
    """Does the residual matrix contain a closed circumferential ring?"""
    if not res.any():
        return False
    lab, n = ndimage.label(res, structure=CONN)
    if n == 0:
        return False
    # tile in theta so a ring that wraps is one component
    tiled = np.concatenate([lab, lab], axis=1)
    lab2, n2 = ndimage.label(tiled, structure=CONN)
    for k in range(1, n2 + 1):
        cols = np.unique(np.where(lab2 == k)[1] % NTH)
        if cols.size == NTH:
            return True
    return False
