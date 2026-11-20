# Direct-RPA and σ-functional reference numbers (`rpa_pyscf.rs`)

Reference values for `tests/rpa.rs`, generated once, offline, on
**2026-11-17** from a local **PySCF 2.13.0** (NumPy 2.4.5, Python
3.13, macOS) by the script below (`python -I rpa_fixture.py params.json
cc-pvdz.qbas cc-pvdz-rifit.qbas`, two OpenMP threads). The printed output is
`rpa_pyscf.rs`, unchanged. No test runs Python.

## What is in it, and what each number is worth

He, H₂ (0.74 Å), LiH (1.5957 Å) and water (O at the origin, H at
(0, ±0.757, 0.587) Å) in cc-pVDZ over cc-pVDZ-RIFIT. Both basis sets are read
from **qemicore's own basis files** (`data/basis/cc-pvdz.qbas`,
`data/basis/cc-pvdz-rifit.qbas`) and handed to PySCF, so the two programs run
over the same functions (9, 28, 70 and 84 auxiliary functions).

**External reference (PySCF's `pyscf.gw.rpa.RPA`):**

- the RHF energy (`conv_tol = 1e-12`, exact integrals);
- `RPA.e_hf`, the Hartree–Fock energy fitted in the RPA's auxiliary basis;
- the direct-RPA correlation energy on three Gauss–Legendre rules
  (40 points with x₀ = 0.5, PySCF's defaults; 50 with x₀ = 2.5; 200 with
  x₀ = 0.5), and with the lowest orbital frozen (LiH, water);
- H₂ on PBE orbitals (grid level 9): the Kohn–Sham energy, HOMO and LUMO,
  `RPA.e_hf` and the direct-RPA correlation energy.

**Not an external reference (the `sigma` fields, `H2_PBE_SIGMA`,
`SPLINE_INTEGRALS`):** no σ-functional program is installed here, and the
method authors' reference implementation (sigma4pyscf) was not run. These
numbers are an independent NumPy evaluation written in the script: PySCF's
dielectric matrix, NumPy's eigenvalues, and `H(σ) = ∫₀^σ S(x) dx` by
eight-point Gauss–Legendre quadrature of the piecewise spline on each piece,
with the knots and coefficients read as data from sigma4pyscf's
`sigma/json/params.json` (see `src/rpa/parameters.rs` for that file's
provenance). The Rust module integrates the pieces in closed form from
precomputed cumulative sums. The two therefore share the published tables
and the definition of the functional, and nothing else: agreement shows the
Rust evaluation is a faithful implementation of that definition, not that
the definition was read correctly. That reading (first interval linear
through the origin, constant beyond the last knot, the correction
`−(1/2π)∫Σ_σ H(σ)` added to the direct RPA) was taken from two
implementations, sigma4pyscf's `cspline_integr` and CP2K's
`rpa_sigma_functional.F`, which agree with each other.

The σ numbers on Hartree–Fock orbitals are implementation checks only: no
parametrisation was fitted for Hartree–Fock orbitals.

## Two details of the PySCF run

- PySCF 2.13's `RPA` takes no `auxbasis` argument; the script sets
  `rpa.with_df.auxbasis` after construction.
- NumPy's `det` printed divide-by-zero, overflow and invalid-value warnings
  during the run (PySCF's kernel takes `log(det(1 − Π))`; which call raised
  them was not traced). Every energy printed is finite, and the 200-point
  values agree with the 50-point ones to 8·10⁻¹² Ha on all four molecules.
- The generated items are `pub(crate)`, as in `gw_pyscf.rs`; that visibility was
  put into the script and into the already generated file alike, after the run.

## Agreement reached (2026-11-17, debug build)

- Direct RPA against PySCF, Hartree–Fock orbitals, all three rules and the
  frozen-core runs: He 7·10⁻¹², H₂ 1.2·10⁻¹¹, LiH 2.6·10⁻¹¹, water
  1.6·10⁻¹⁰ Ha. The fitted reference energy: 1·10⁻¹² Ha.
- H₂ on PBE orbitals: the Kohn–Sham references agree to 3·10⁻¹⁰ Ha; the
  fitted EXX energy to 4·10⁻¹³ and RPA@PBE to 9·10⁻¹² Ha.
- σ-functionals against the NumPy evaluation: at most 1.1·10⁻¹⁰ Ha.

## Script (`rpa_fixture.py`)

```python
"""One-time generator of the RPA / sigma-functional fixture for
crates/qemicore-corr/tests/rpa.rs.

Usage: python -I rpa_fixture.py <params.json of sigma4pyscf> <cc-pvdz.qbas>
           <cc-pvdz-rifit.qbas>

PySCF 2.13 `pyscf.gw.rpa.RPA` gives the direct-RPA correlation energy and the
density-fitted Hartree-Fock ("EXX") energy: an external reference.

The sigma-functional numbers are NOT from an external program. They are an
independent NumPy evaluation written here: PySCF's dielectric matrix, NumPy's
eigenvalues, and the correction H(sigma) obtained by Gauss-Legendre
quadrature of the piecewise spline S(x) read from the published parameter
file (data only; no code of sigma4pyscf is run or copied). The Rust module
integrates the pieces in closed form, so the two share the tables and the
definition and nothing else.

The orbital and auxiliary basis sets are read from qemicore's own basis
files, so both programs run over the same functions.
"""
import json
import sys

import numpy as np
import pyscf
from pyscf import dft, gto, scf
from pyscf.gw.rpa import RPA, _get_scaled_legendre_roots

PARAMS = json.load(open(sys.argv[1]))
ANGULAR = "spdfghi"


def read_qbas(path):
    """qemicore-basis/0.2 text -> {symbol: pyscf basis list}."""
    out, symbol, shell = {}, None, None
    for line in open(path):
        words = line.split()
        if not words:
            continue
        if words[0] == "element":
            symbol = words[1]
            out[symbol] = []
        elif words[0] == "shell" and symbol is not None:
            shell = [ANGULAR.index(words[1])]
            out[symbol].append(shell)
        elif symbol is not None and shell is not None:
            shell.append([float(words[0]), float(words[1])])
    return out


ORBITAL = read_qbas(sys.argv[2])
AUXILIARY = read_qbas(sys.argv[3])

MOLECULES = {
    "HE": "He 0 0 0",
    "H2": "H 0 0 0; H 0 0 0.74",
    "LIH": "Li 0 0 0; H 0 0 1.5957",
    "H2O": "O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587",
}
SETS = [
    "pbe_P1",
    "pbe_W1",
    "pbe0_W1",
    "b3lyp_W1",
    "tpss_W1",
    "pbe_S1",
    "pbe_S2",
    "pbe0_S1",
    "pbe0_S2",
]
SIGMAS = [1e-6, 5e-5, 3e-3, 0.02, 0.3, 1.7, 8.0, 50.0]
GL_T, GL_W = np.polynomial.legendre.leggauss(8)


def s_of(x, knots, c):
    """The correction function: a line through the origin on the first
    interval, a cubic on each interior one, constant beyond the last knot."""
    n = len(knots)
    if x <= knots[1]:
        return c[1][0] * x
    if x > knots[-1]:
        return c[0][n - 1]
    m = max(k for k in range(n) if knots[k] < x)
    h = x - knots[m]
    return c[0][m] + c[1][m] * h + c[2][m] * h**2 + c[3][m] * h**3


def h_of(sigma, key):
    """H(sigma) = int_0^sigma S(x) dx by 8-point Gauss-Legendre on each piece
    (exact for a cubic up to rounding)."""
    knots, c = PARAMS[key]["x"], PARAMS[key]["c"]
    edges = [0.0] + [k for k in knots[1:] if k < sigma] + [sigma]
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        total += half * sum(w * s_of(mid + half * t, knots, c) for t, w in zip(GL_T, GL_W))
    return total


def sigma_energies(rpa, nw, x0):
    """(dRPA from eigenvalues, [sigma-functional correlation energy per set])."""
    eris = rpa.ao2mo()
    e_ov, f_ov = rpa.make_e_ov(), rpa.make_f_ov()
    e_rpa, corr = 0.0, np.zeros(len(SETS))
    for omega, weight in zip(*_get_scaled_legendre_roots(nw, x0)):
        pi = rpa.make_dielectric_matrix(omega, e_ov, f_ov, eris)
        sig = np.linalg.eigvalsh(-pi)
        sig = sig[sig > 0.0]
        e_rpa += weight / (2 * np.pi) * np.sum(np.log1p(sig) - sig)
        for k, key in enumerate(SETS):
            corr[k] -= weight / (2 * np.pi) * sum(h_of(s, key) for s in sig)
    return e_rpa, [e_rpa + c for c in corr]


def build(atom):
    symbols = {a.split()[0] for a in atom.split(";")}
    mol = gto.M(
        atom=atom,
        unit="Angstrom",
        basis={s: ORBITAL[s] for s in symbols},
        verbose=0,
    )
    aux = {s: AUXILIARY[s] for s in symbols}
    return mol, aux


def make(mf, aux, frozen=None):
    """PySCF's RPA over the given auxiliary basis."""
    rpa = RPA(mf, frozen=frozen)
    rpa.with_df.auxbasis = aux
    rpa.verbose = 0
    return rpa


def rust(values):
    return "[" + ", ".join(repr(float(v)) for v in values) + "]"


print(f"// PySCF {pyscf.__version__}, NumPy {np.__version__}.")
print("// Generated by rpa_fixture.py (fixtures/RPA.md); do not edit.")
print()
print("pub(crate) struct Case {")
print("    /// RHF energy over exact integrals.")
print("    pub(crate) scf: f64,")
print("    /// Naux of the fit PySCF built.")
print("    pub(crate) naux: usize,")
print("    /// PySCF `RPA.e_hf`: the Hartree-Fock energy fitted in the RPA auxiliary basis.")
print("    pub(crate) exx_fitted: f64,")
print("    /// PySCF dRPA correlation energy, nw = 40, x0 = 0.5 (PySCF's defaults).")
print("    pub(crate) rpa_40: f64,")
print("    /// PySCF dRPA correlation energy, nw = 50, x0 = 2.5.")
print("    pub(crate) rpa_50: f64,")
print("    /// PySCF dRPA correlation energy, nw = 200, x0 = 0.5.")
print("    pub(crate) rpa_200: f64,")
print("    /// PySCF dRPA correlation energy with the lowest orbital frozen, nw = 50, x0 = 2.5.")
print("    pub(crate) rpa_frozen: Option<f64>,")
print("    /// Independent NumPy sigma-functional correlation energies on these")
print("    /// (Hartree-Fock) orbitals, nw = 50, x0 = 2.5, in the order of")
print("    /// `Parametrisation::ALL`. Not an external program's numbers.")
print("    pub(crate) sigma: [f64; 9],")
print("}")
print()

for name, atom in MOLECULES.items():
    mol, aux = build(atom)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    rpa = make(mf, aux)
    e40 = rpa.kernel(nw=40, x0=0.5)
    exx = rpa.e_hf
    naux = rpa.with_df.get_naoaux()
    e50 = make(mf, aux).kernel(nw=50, x0=2.5)
    e200 = make(mf, aux).kernel(nw=200, x0=0.5)
    frozen = None
    if mol.nelectron > 2:
        frozen = make(mf, aux, frozen=1).kernel(nw=50, x0=2.5)
    e_eig, sig = sigma_energies(make(mf, aux), 50, 2.5)
    assert abs(e_eig - e50) < 1e-9, (name, e_eig, e50)
    print(f"// {name}: eigenvalue sum minus log-determinant {float(e_eig - e50):.1e} Ha", file=sys.stderr)
    print(f"pub(crate) const {name}: Case = Case {{")
    print(f"    scf: {float(mf.e_tot)!r},")
    print(f"    naux: {naux},")
    print(f"    exx_fitted: {float(exx)!r},")
    print(f"    rpa_40: {float(e40)!r},")
    print(f"    rpa_50: {float(e50)!r},")
    print(f"    rpa_200: {float(e200)!r},")
    print(f"    rpa_frozen: {'None' if frozen is None else f'Some({float(frozen)!r})'},")
    print(f"    sigma: {rust(sig)},")
    print("};")
    print()

# --- Kohn-Sham start: H2 with PBE orbitals, the use the parametrisations are made for
mol, aux = build(MOLECULES["H2"])
ks = dft.RKS(mol)
ks.xc = "pbe"
ks.grids.level = 9
ks.conv_tol = 1e-12
ks.kernel()
assert ks.converged
rpa = make(ks, aux)
e50 = rpa.kernel(nw=50, x0=2.5)
e_eig, sig = sigma_energies(make(ks, aux), 50, 2.5)
assert abs(e_eig - e50) < 1e-9
print("/// H2 on PBE orbitals (grid level 9): KS energy, HOMO, LUMO, PySCF's fitted EXX")
print("/// energy and dRPA correlation energy, and the independent NumPy")
print("/// sigma(P1, W1, S1, S2)@PBE correlation energies; nw = 50, x0 = 2.5.")
print(f"pub(crate) const H2_PBE_ENERGY: f64 = {float(ks.e_tot)!r};")
print(f"pub(crate) const H2_PBE_HOMO: f64 = {float(ks.mo_energy[0])!r};")
print(f"pub(crate) const H2_PBE_LUMO: f64 = {float(ks.mo_energy[1])!r};")
print(f"pub(crate) const H2_PBE_EXX_FITTED: f64 = {float(rpa.e_hf)!r};")
print(f"pub(crate) const H2_PBE_RPA: f64 = {float(e50)!r};")
print(f"pub(crate) const H2_PBE_SIGMA: [f64; 4] = {rust([sig[0], sig[1], sig[5], sig[6]])};")
print()

# --- the spline integral H(sigma) itself
print("/// Eigenvalues at which H(sigma) was evaluated by quadrature of S(x).")
print(f"pub(crate) const SPLINE_POINTS: [f64; {len(SIGMAS)}] = {rust(SIGMAS)};")
print("/// H(sigma) at those points, one row per parametrisation in the order of")
print("/// `Parametrisation::ALL`.")
print(f"pub(crate) const SPLINE_INTEGRALS: [[f64; {len(SIGMAS)}]; 9] = [")
for key in SETS:
    print(f"    {rust([h_of(s, key) for s in SIGMAS])}, // {key}")
print("];")
```
