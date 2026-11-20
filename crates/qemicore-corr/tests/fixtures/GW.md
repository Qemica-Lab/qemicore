# G₀W₀ reference quasiparticle energies (`gw_pyscf.rs`)

Reference values for `tests/gw.rs`, written by **PySCF 2.13.0** (libcint as
bundled; NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11, macOS), generated once,
offline, on **2026-10-18** from a local PySCF installation by the
script below (`python -I gw_fixture.py`, two OpenMP threads). The printed
output was transcribed into `gw_pyscf.rs` unchanged. No test runs Python.

## What is in it

Water (O at the origin, H at (0, ±0.757, 0.587) Å) in cc-pVDZ, PySCF's own
basis library (`cc-pvdz`, auxiliary `cc-pvdz-ri` = cc-pVDZ-RIFIT, 84
functions). For a Hartree–Fock start (`dft.RKS` with `xc = 'hf'`, which is
what `gw_exact` requires) and a PBE start (grid level 9), each converged to
`conv_tol = 1e-12`:

- the SCF energy, the HOMO (MO 4) and LUMO (MO 5) orbital energies and the
  lowest direct-RPA excitation;
- `pyscf.gw.gw_exact.GWExact` HOMO/LUMO, iterative and linearised, over the
  exact four-centre integrals;
- `pyscf.gw.gw_ac.GWAC` HOMO/LUMO over cc-pVDZ-RIFIT with every default
  (100 Legendre points, x₀ = 0.5, cutoff 5, 18 Padé points, step ratio 2/3,
  exact exchange), iterative (`qpe_tol = 1e-10`) and linearised (with the
  `Z` clamp switched off), and iterative with `frozen = 1`;
- `ac_iter_standard_thiele`: the iterative AC solution re-solved on PySCF's
  own Padé coefficients with the continued fraction evaluated in its
  standard form (below).

## How PySCF was run, and the two deviations from a plain call

1. **The RPA eigenvectors.** `GWExact.kernel` would solve the dRPA with
   PySCF's Davidson at its default tolerance. The script instead builds
   `A = Δ + 2(ia|jb)`, `B = 2(ia|jb)` from PySCF's own MO integrals,
   diagonalises `Δ^{1/2}(A+B)Δ^{1/2}` densely with NumPy, normalises to
   PySCF's restricted convention `X·X − Y·Y = ½`, and hands `td_e`, `td_xy`
   to the kernel. The fixture therefore does not depend on a Davidson
   tolerance; the kernel itself is unmodified.
2. **The Padé evaluation.** PySCF's `pade_thiele_ndarray` starts the
   continued fraction from `X = a_{N−1}(z − z_{N−2})` and then applies level
   `N−1` again inside the loop, so the last coefficient enters twice and the
   approximant does not interpolate the last fitted point. The script
   recomputes the quasiparticle equation (SciPy `newton`, `tol = 1e-12`) on
   `GWAC.acobj`'s coefficients with the standard evaluation
   `a₀/(1 + a₁(z−z₀)/(1 + … a_{N−1}(z−z_{N−2})))`, which is what
   `qemicore_corr::gw::ac::Pade` does. At the Hartree–Fock start the two
   agree to 1e-11 Ha; at the PBE start the HOMO, 0.19 Ha from the Fermi
   level, differs by 1.42e-5 Ha. The tests compare with both.

## Script (`gw_fixture.py`)

```python
"""One-time generator of the G0W0 fixture for crates/qemicore-corr/tests/gw.rs.

PySCF 2.13 (pyscf.gw.gw_exact.GWExact and pyscf.gw.gw_ac.GWAC), water in
cc-pVDZ, G0W0@HF and G0W0@PBE. The exact variant runs over exact four-centre
integrals, with the dRPA eigenvectors computed here by a dense numpy
diagonalisation (A = D + 2(ia|jb), B = 2(ia|jb)) and handed to the kernel, so
the fixture does not depend on a Davidson tolerance. The AC variant runs over
density fitting with cc-pVDZ-RIFIT ('cc-pvdz-ri' in PySCF) and PySCF's default
frequency grid and Pade settings; its exchange self-energy is exact (PySCF's
vhf_df = False default).
"""
import sys
import numpy as np
import pyscf
from pyscf import gto, scf, dft, ao2mo
from pyscf.gw import gw_exact, gw_ac
from scipy.optimize import newton

np.set_printoptions(precision=12)

mol = gto.M(
    atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
    unit="Angstrom",
    basis="cc-pvdz",
    verbose=0,
)
nocc = mol.nelectron // 2
homo, lumo = nocc - 1, nocc


def drpa_vectors(mf):
    c = mf.mo_coeff
    e = mf.mo_energy
    nmo = c.shape[1]
    nvir = nmo - nocc
    eri = ao2mo.restore(1, ao2mo.full(mol, c), nmo)
    ovov = eri[:nocc, nocc:, :nocc, nocc:].reshape(nocc * nvir, nocc * nvir)
    d = (e[None, nocc:] - e[:nocc, None]).ravel()
    a = np.diag(d) + 2 * ovov
    b = 2 * ovov
    # (A-B)^(1/2)(A+B)(A-B)^(1/2) with A-B = D diagonal
    s = np.sqrt(d)
    m = s[:, None] * (a + b) * s[None, :]
    w2, f = np.linalg.eigh(m)
    w = np.sqrt(w2)
    xpy = (s[:, None] * f) / np.sqrt(w)[None, :]
    xmy = (f / s[:, None]) * np.sqrt(w)[None, :]
    x = 0.5 * (xpy + xmy)
    y = 0.5 * (xpy - xmy)
    # PySCF normalisation for restricted singlets: X.X - Y.Y = 1/2
    x *= np.sqrt(0.5)
    y *= np.sqrt(0.5)
    xy = [(x[:, k].reshape(nocc, nvir), y[:, k].reshape(nocc, nvir)) for k in range(len(w))]
    return w, xy


def standard_thiele(mf, gw):
    """Re-solve the AC quasiparticle equation on PySCF's own Pade coefficients,
    evaluating the continued fraction in its standard form
    a0/(1 + a1(z-z0)/(1 + ... a_{n-1}(z-z_{n-2}))). PySCF's pade_thiele_ndarray
    applies the last level twice; this isolates that difference."""
    ac = gw.acobj
    z = ac.omega[ac.idx]
    levels = []
    for ip, p in enumerate([homo, lumo]):
        a = ac.coeff[:, ip]

        def value(w):
            n = len(a)
            x = a[-1] * (w - z[-2])
            for k in range(n - 2, 0, -1):
                x = a[k] * (w - z[k - 1]) / (1 + x)
            return a[0] / (1 + x)

        def f(w):
            return w - mf.mo_energy[p] - (value(w).real + gw.vk[p, p] - gw.vxc[p, p])

        levels.append(newton(f, mf.mo_energy[p], tol=1e-12, maxiter=100))
    return tuple(levels)


def run(xc):
    mf = dft.RKS(mol)
    mf.xc = xc
    if xc != "hf":
        mf.grids.level = 9
    mf.conv_tol = 1e-12
    mf.kernel()
    out = {"energy": mf.e_tot, "mo_homo": mf.mo_energy[homo], "mo_lumo": mf.mo_energy[lumo]}
    td_e, td_xy = drpa_vectors(mf)
    out["rpa_lowest"] = td_e[0]
    for lin in (False, True):
        gw = gw_exact.GWExact(mf)
        gw.linearized = lin
        e = gw.kernel(td_e=td_e, td_xy=td_xy, orbs=[homo, lumo])
        tag = "lin" if lin else "iter"
        out[f"exact_{tag}"] = (e[homo], e[lumo])
    for lin in (False, True):
        gw = gw_ac.GWAC(mf, auxbasis="cc-pvdz-ri")
        gw.orbs = [homo, lumo]
        gw.qpe_linearized = lin
        gw.qpe_linearized_range = None
        gw.qpe_tol = 1e-10
        gw.kernel()
        tag = "lin" if lin else "iter"
        out[f"ac_{tag}"] = (gw.mo_energy[homo], gw.mo_energy[lumo])
        if not lin:
            out["naux"] = gw.with_df.get_naoaux()
            out["ac_iter_standard_thiele"] = standard_thiele(mf, gw)
    # Frozen core (one orbital), AC, iterative.
    gw = gw_ac.GWAC(mf, frozen=1, auxbasis="cc-pvdz-ri")
    gw.orbs = [homo, lumo]
    gw.qpe_tol = 1e-10
    gw.kernel()
    out["ac_frozen1_iter"] = (gw.mo_energy[homo], gw.mo_energy[lumo])
    return out


print(f"# PySCF {pyscf.__version__}, numpy {np.__version__}, python {sys.version.split()[0]}")
for xc in ("hf", "pbe"):
    r = run(xc)
    print(f"[{xc}]")
    for k, v in r.items():
        if isinstance(v, tuple):
            print(f"{k} = ({v[0]:.12f}, {v[1]:.12f})")
        else:
            print(f"{k} = {v!r}")
```

## Output

```text
# PySCF 2.13.0, numpy 2.4.5, python 3.13.11
[hf]
energy = np.float64(-76.02676567312002)
mo_homo = np.float64(-0.493132526187674)
mo_lumo = np.float64(0.18543667779933504)
rpa_lowest = np.float64(0.6972511959638328)
exact_iter = (-0.446798198865, 0.172919817415)
exact_lin = (-0.446840579563, 0.172920275556)
ac_iter = (-0.446773936649, 0.172906258406)
naux = 84
ac_iter_standard_thiele = (-0.446773936641, 0.172906258401)
ac_lin = (-0.446816379929, 0.172906718582)
ac_frozen1_iter = (-0.446873386303, 0.172882590345)
[pbe]
energy = np.float64(-76.33345764564044)
mo_homo = np.float64(-0.22486543821943217)
mo_lumo = np.float64(0.03410839472901195)
rpa_lowest = np.float64(0.28115623771884474)
exact_iter = (-0.410491596210, 0.172907958350)
exact_lin = (-0.413862023484, 0.173149714278)
ac_iter = (-0.410447515282, 0.172884179200)
naux = 84
ac_iter_standard_thiele = (-0.410461716691, 0.172884180831)
ac_lin = (-0.413826297750, 0.173126850965)
ac_frozen1_iter = (-0.410544561809, 0.172838343321)
```
