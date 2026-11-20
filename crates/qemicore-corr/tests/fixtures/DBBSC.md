# Density-based basis-set correction reference values (`dbbsc_pyscf.rs`)

Reference values for `tests/dbbsc.rs`, written with **PySCF 2.13.0** (NumPy
2.4.5, macOS), generated once, offline, on **2026-11-17** from a
local PySCF installation by the script below:

```sh
python -I dbbsc_reference.py <repository root>
```

The script prints the constants of `dbbsc_pyscf.rs`. No test runs Python.

## What this is, and what it is not

PySCF has no density-based basis-set correction, and no published absolute
correction for a small system was found to compare with. The script is an
**independent evaluation of the published working equations** (Loos et al.,
arXiv:1904.10913, Eqs. 4-6, 9, 13-16; Giner et al., arXiv:2001.11832,
Eqs. 22, 31, 32; Gori-Giorgi and Savin, arXiv:cond-mat/0511221, Eq. 46) in
NumPy, from PySCF's orbitals, its `ao2mo` integrals, its Becke grid (level 9,
unpruned) and libxc's PBE correlation. It shares no code, grid or functional
implementation with qemicore, so agreement checks the integral
transformation, the orbital and density evaluation on the grid, the
quadrature, the PBE correlation and the algebra of the functional. It does
not check that the equations were read correctly: both sides were written
from the same reading of the papers.

## What is in it

Per system: the SCF total energy, the PBE-UEG and PBE-OT corrections, the
mean of mu weighted by the opposite-spin on-top pair density, and the number
of correlated electrons on the grid. The trailing comment of each line counts
the grid points above the floors where `f <= 0` (none).

* He (origin) and H2 (1.4 bohr) in cc-pVDZ and cc-pVTZ, RHF, all electrons.
* LiH (3.015 bohr) in cc-pVDZ, RHF, all electrons and with one frozen orbital.
* H2O (O at the origin, H at (0, +-1.430429, 1.107157) bohr) in cc-pVDZ, RHF,
  one frozen orbital.
* The lithium atom in cc-pVDZ, ROHF and UHF, all electrons.

The basis sets are read from this repository's `data/basis/*.qbas` and handed
to PySCF explicitly. With PySCF's own cc-pVDZ the LiH SCF energy differs by
1.1e-4 Eh (different lithium polarisation functions).

The floors (correlated density below 1e-10, on-top pair density `2 n_a n_b`
at or below 1e-12) and the rule that `f <= 0` means an infinite interaction
are the conventions of `qemicore_corr::dbbsc`, taken from Quantum Package.

## The script

```python
"""One-time reference numbers for qemicore_corr::dbbsc.

PySCF has no density-based basis-set correction. This script evaluates the
published working equations (Loos et al., arXiv:1904.10913, Eqs. 4-6, 9,
13-16; Giner et al., arXiv:2001.11832, Eqs. 22, 31, 32; Gori-Giorgi and
Savin, arXiv:cond-mat/0511221, Eq. 46) with PySCF's integrals, orbitals,
Becke grid and libxc's PBE correlation, in numpy. It shares no code with
qemicore. The basis sets are read from the repository's data/basis/*.qbas.

    python -I dbbsc_reference.py <repository root>
"""
import sys
import numpy as np
import pyscf
from pyscf import gto, scf, dft, ao2mo

SQRT_PI = np.sqrt(np.pi)
REPO = sys.argv[1]
LVAL = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}


def repo_basis(name, symbols):
    """PySCF basis dict from the repository's data/basis/<name>.qbas, so that
    no difference between the two basis libraries can enter."""
    out, cur, shell = {}, None, None
    for line in open(f"{REPO}/data/basis/{name}.qbas"):
        t = line.split()
        if not t:
            continue
        if t[0] == "element":
            cur = t[1] if t[1] in symbols else None
            if cur:
                out[cur] = []
        elif t[0] == "shell" and cur:
            shell = [LVAL[t[1]]]
            out[cur].append(shell)
        elif cur and shell is not None and len(t) == 2 and t[0][0] in "0123456789.":
            shell.append((float(t[0]), float(t[1])))
    assert set(out) == set(symbols)
    return out


def g0(n):
    alpha = (4.0 / (9.0 * np.pi)) ** (1.0 / 3.0)
    ahd = -alpha * (np.pi**2 + 6.0 * np.log(2.0) - 3.0) / (5.0 * np.pi)
    d = 0.7524
    b = -2.0 * ahd - d
    c, dd, e = 0.08193, -0.01277, 0.001859
    rs = (3.0 / (4.0 * np.pi * n)) ** (1.0 / 3.0)
    return 0.5 * (1.0 - b * rs + c * rs**2 + dd * rs**3 + e * rs**4) * np.exp(-d * rs)


def correction(mol, ca, cb, na, nb, frozen, level=9):
    grids = dft.gen_grid.Grids(mol)
    grids.level = level
    grids.prune = None
    grids.build()
    coords, weights = grids.coords, grids.weights
    ao = dft.numint.eval_ao(mol, coords, deriv=1)
    oa = ca[:, frozen:na]
    ob = cb[:, frozen:nb]
    nmo = ca.shape[1]
    g = ao2mo.general(mol, (ca, oa, cb, ob), compact=False).reshape(
        nmo, oa.shape[1], nmo, ob.shape[1]
    )
    pa, pb = ao[0] @ ca, ao[0] @ cb
    ia, ib = ao[0] @ oa, ao[0] @ ob
    rho_a = np.zeros((4, len(weights)))
    rho_b = np.zeros((4, len(weights)))
    rho_a[0] = np.einsum("ri,ri->r", ia, ia)
    rho_b[0] = np.einsum("ri,ri->r", ib, ib)
    for x in range(3):
        rho_a[x + 1] = 2.0 * np.einsum("ri,ri->r", ia, ao[x + 1] @ oa)
        rho_b[x + 1] = 2.0 * np.einsum("ri,ri->r", ib, ao[x + 1] @ ob)
    f = np.zeros(len(weights))
    step = 4096
    for s in range(0, len(weights), step):
        e = slice(s, s + step)
        half = np.einsum("rp,ri,piqj->rqj", pa[e], ia[e], g, optimize=True)
        f[e] = np.einsum("rqj,rq,rj->r", half, pb[e], ib[e], optimize=True)
    n = rho_a[0] + rho_b[0]
    pair = rho_a[0] * rho_b[0]
    out = {}
    eps = dft.libxc.eval_xc(",PBE", (rho_a, rho_b), spin=1)[0]
    # Floors and the f <= 0 rule (W = infinity) as in Quantum Package's
    # mu_of_r_hf and ec_md_pbe_on_top_general.
    ok = (2.0 * pair > 1e-12) & (n >= 1e-10)
    negative = int(np.sum(f[ok] <= 0.0))
    ok &= f > 0.0
    mu = np.zeros_like(n)
    mu[ok] = 0.5 * SQRT_PI * f[ok] / pair[ok]
    zeta = np.zeros_like(n)
    zeta[ok] = (rho_a[0][ok] - rho_b[0][ok]) / n[ok]
    for name in ("ueg", "ot"):
        n2 = np.zeros_like(n)
        if name == "ueg":
            n2[ok] = n[ok] ** 2 * (1.0 - zeta[ok] ** 2) * g0(n[ok])
        else:
            m = ok & (mu > 0.0)
            n2[m] = 2.0 * pair[m] / (1.0 + 2.0 / (SQRT_PI * mu[m]))
        e = np.zeros_like(n)
        m = ok & (n2 > 0.0)
        beta = 3.0 * eps[m] * n[m] / (2.0 * SQRT_PI * (1.0 - np.sqrt(2.0)) * n2[m])
        e[m] = n[m] * eps[m] / (1.0 + beta * mu[m] ** 3)
        out[name] = float(np.dot(weights, e))
    out["electrons"] = float(np.dot(weights, n))
    # Mean of mu weighted by the opposite-spin on-top pair density.
    out["mu"] = float(np.dot(weights[ok], pair[ok] * mu[ok]) / np.dot(weights[ok], pair[ok]))
    out["negative"] = negative
    out["points"] = len(weights)
    return out


CASES = [
    ("HE_DZ", "He 0 0 0", "cc-pvdz", 0, 0),
    ("HE_TZ", "He 0 0 0", "cc-pvtz", 0, 0),
    ("H2_DZ", "H 0 0 0; H 0 0 1.4", "cc-pvdz", 0, 0),
    ("H2_TZ", "H 0 0 0; H 0 0 1.4", "cc-pvtz", 0, 0),
    ("LIH_DZ", "Li 0 0 0; H 0 0 3.015", "cc-pvdz", 0, 0),
    ("LIH_DZ_FC", "Li 0 0 0; H 0 0 3.015", "cc-pvdz", 0, 1),
    (
        "H2O_DZ_FC",
        "O 0 0 0; H 0 1.430429 1.107157; H 0 -1.430429 1.107157",
        "cc-pvdz",
        0,
        1,
    ),
    ("LI_DZ_ROHF", "Li 0 0 0", "cc-pvdz", 1, 0),
    ("LI_DZ_UHF", "Li 0 0 0", "cc-pvdz", 1, 0),
]

print(f"// PySCF {pyscf.__version__}, numpy {np.__version__}, grid level 9 unpruned")
for name, atoms, basis, spin, frozen in CASES:
    mol = gto.M(atom=atoms, unit="bohr", spin=spin, verbose=0, basis="sto-3g")
    mol.basis = repo_basis(basis, {mol.atom_symbol(i) for i in range(mol.natm)})
    mol.build()
    if name.endswith("UHF"):
        mf = scf.UHF(mol)
    elif spin:
        mf = scf.ROHF(mol)
    else:
        mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    assert mf.converged
    na, nb = mol.nelec
    if name.endswith("UHF"):
        ca, cb = mf.mo_coeff
    else:
        ca = cb = mf.mo_coeff
    r = correction(mol, ca, cb, na, nb, frozen)
    print(
        f"pub(crate) const {name}: (f64, f64, f64, f64, f64) = "
        f"({mf.e_tot:.12f}, {r['ueg']:.12e}, {r['ot']:.12e}, {r['mu']:.10f}, {r['electrons']:.10f});"
        f" // f <= 0 points {r['negative']} of {r['points']}"
    )
    sys.stdout.flush()
```
