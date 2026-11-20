"""One-time extraction of Lebedev-Laikov orbit generators.

Builds each rule with PySCF's generator, reduces the point set to one
generator per octahedral orbit, re-expands it independently, and checks the
re-expansion against the original set. Emits a Rust table of
(orbit kind, a, b, weight).
"""
import itertools
import os
import numpy as np
from pyscf.dft import LebedevGrid, gen_grid

OUT = os.path.dirname(os.path.abspath(__file__))
ORDER = dict(gen_grid.LEBEDEV_ORDER)
ORDER.pop(0)


def expand(kind, a, b):
    pts = set()
    if kind == 1:
        base = (0.0, 0.0, 1.0)
    elif kind == 2:
        s = np.sqrt(0.5)
        base = (0.0, s, s)
    elif kind == 3:
        s = np.sqrt(1.0 / 3.0)
        base = (s, s, s)
    elif kind == 4:
        base = (a, a, np.sqrt(1.0 - 2.0 * a * a))
    elif kind == 5:
        base = (0.0, a, np.sqrt(1.0 - a * a))
    else:
        base = (a, b, np.sqrt(1.0 - a * a - b * b))
    for perm in itertools.permutations(base):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            pts.add(tuple(s * c + 0.0 for s, c in zip(signs, perm)))
    return sorted(pts)


def reduce(grid):
    orbits = {}
    for x, y, z, w in grid:
        key = tuple(sorted((abs(x), abs(y), abs(z))))
        rk = tuple(round(v, 11) for v in key)
        orbits.setdefault(rk, []).append((key, w))
    out = []
    for rk, members in sorted(orbits.items()):
        ws = [m[1] for m in members]
        assert max(ws) - min(ws) < 1e-17, (rk, ws)
        w = ws[0]
        los = sorted(m[0][0] for m in members)
        mids = sorted(m[0][1] for m in members)
        his = sorted(m[0][2] for m in members)
        # the median member: the stored constant appears verbatim in most
        lo, mid, hi = los[len(los) // 2], mids[len(mids) // 2], his[len(his) // 2]
        tol = 1e-10
        if lo < tol and mid < tol:
            kind, a, b = 1, 0.0, 0.0
        elif lo < tol and abs(mid - hi) < tol:
            kind, a, b = 2, 0.0, 0.0
        elif abs(lo - hi) < tol:
            kind, a, b = 3, 0.0, 0.0
        elif lo < tol:
            kind, a, b = 5, mid, 0.0
        elif abs(lo - mid) < tol:
            kind, a, b = 4, lo, 0.0
        elif abs(mid - hi) < tol:
            kind, a, b = 4, mid, 0.0
        else:
            kind, a, b = 6, lo, mid
        n = {1: 6, 2: 12, 3: 8, 4: 24, 5: 24, 6: 48}[kind]
        assert len(members) == n, (rk, len(members), n)
        out.append((kind, a, b, w))
    return out


lines = []
for degree, npts in sorted(ORDER.items()):
    grid = LebedevGrid.MakeAngularGrid(npts)
    assert grid.shape == (npts, 4)
    orbits = reduce(grid)
    pts, ws = [], []
    for kind, a, b, w in orbits:
        e = expand(kind, a, b)
        pts += e
        ws += [w] * len(e)
    pts = np.array(pts)
    ws = np.array(ws)
    assert len(pts) == npts
    ref = grid[np.lexsort(np.round(grid[:, :3], 10).T[::-1])]
    mine = np.c_[pts, ws]
    mine = mine[np.lexsort(np.round(mine[:, :3], 10).T[::-1])]
    dev = np.abs(ref - mine).max()
    assert dev < 1e-15, (npts, dev)
    assert abs(ws.sum() - 1) < 1e-13
    print(degree, npts, len(orbits), "min weight %.3e" % ws.min(), "dev %.1e" % dev)
    lines.append(f"rule {degree} {npts}")
    for kind, a, b, w in orbits:
        if kind == 1:
            lines.append(f"vertex {float(w)!r}")
        elif kind == 2:
            lines.append(f"edge {float(w)!r}")
        elif kind == 3:
            lines.append(f"corner {float(w)!r}")
        elif kind == 4:
            lines.append(f"face {float(a)!r} {float(w)!r}")
        elif kind == 5:
            lines.append(f"plane {float(a)!r} {float(w)!r}")
        else:
            lines.append(f"general {float(a)!r} {float(b)!r} {float(w)!r}")
with open(os.path.join(OUT, "lebedev-laikov-body.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
