# Multireference and correlated nuclear derivatives: PySCF references (`pyscf-reference.json`)

Reference values for `tests/tests/mr_derivatives.rs` (numerical CASSCF,
NEVPT2 and CASPT2 gradients, optimizations and frequencies, all-electron and
on ECP references, and ECP-MP2 optimizations and frequencies), written by
**PySCF 2.13.0** (NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11, macOS),
generated once, offline, on **2026-11-07** from a local PySCF
installation by the script below, run beside `sa_casscf.py` (the script of
`tests/fixtures/sa-casscf/README.md`, unchanged, whose basis/ECP readers and
SCF settings it reuses), in about ten minutes on one thread:

```sh
python -I mr_gradient.py <repo root> tests/fixtures/mr-derivatives/pyscf-reference.json
```

No test runs Python. A second run on the generation date reproduced the file
byte for byte. Nothing in this directory came from any other program.

## What is computed

- **Gradients** (`gradients`): water (CASSCF and SC-NEVPT2, (4,4)) and the
  NH ³Σ⁻ triplet (CASSCF on ROHF orbitals, (4,4)) on 6-31G; AgH on def2-SVP
  (ECP-CASSCF and ECP-NEVPT2, (2,2)) at the geometry of
  `tests/fixtures/ecp-corr-gradient`; NaH at 1.887 Å on LANL2DZ+6-31G
  (ECP-CASSCF, (2,2)). Qemicore's own basis and ECP numbers; no frozen core
  (PySCF's CASSCF rotates and its NEVPT2 correlates every orbital).
- **SCF**: core guess, 1e-13 in the energy and 1e-10 in the orbital
  gradient, checked internally stable.
- **CASSCF**: from the SCF's canonical orbitals in the frontier window (the
  qemicore jobs' `window` selection) and from four rotations of them,
  PySCF's one-step CASSCF to 1e-6 in the orbital gradient with its FCI
  solver; the lowest converged point is polished by exact-CI Newton steps
  to an orbital gradient below 1e-8 (`casscf_gradient_norm`, with every
  converged start's energy in `casscf_stationary_points`). PySCF's one-step
  CASSCF stalls near 6e-7, and NEVPT2 is not stationary in the orbitals, so
  the polish is what puts the NEVPT2 references within 1e-10 of a converged
  point. Every case reaches its lowest point from the canonical window too,
  as qemicore's jobs start from it.
- **CASSCF gradients**: PySCF's analytic ones (`pyscf.grad.casscf`, ECP
  derivative integrals included). **SC-NEVPT2 gradients**: PySCF's central
  differences of its own NEVPT2 total energy at 1e-3 bohr, CASSCF re-found
  and re-polished at every displacement (PySCF has no NEVPT2 gradient).
  PySCF has no CASPT2; the tests check its gradient against central
  differences of qemicore's own CASPT2 energy jobs.
- **Stationary points** (`stationary_points`): LiH CASSCF(2,2)/6-31G and HI
  ECP-MP2/def2-SVP (frozen core 4). The bond length where PySCF's analytic
  gradient along the bond vanishes (Newton with central-difference
  curvature, to |g| < 1e-10), the energy there, and the harmonic
  wavenumbers there: the Cartesian Hessian by central differences of
  analytic gradients at 5e-3 bohr (qemicore's default
  `engine.hessian_step`), symmetrised, analysed by
  `pyscf.hessian.thermo.harmonic_analysis` with PySCF's most-abundant-isotope
  masses (`masses_u`; the qemicore jobs pass them as
  `engine.thermo.masses_u`).
- Gradients in Hartree per bohr, atoms in input order; geometries in
  angstrom, handed to PySCF in bohr with qemicore's CODATA 2018 factor;
  wavenumbers in cm⁻¹.

## Cases that were tried and dropped

- **Bent radicals** (NH₂ ²B₁, BH₂, H₂O⁺ with (3,3), CH₂ ³B₁ with (4,4)): the
  window holds a b₂ bonding orbital without its antibonding partner, and the
  lowest CASSCF point breaks the mirror symmetry (NH₂: 8 mEh below the
  symmetric point PySCF reaches from the canonical window, and where
  qemicore lands). PySCF's analytic gradient on one broken branch has a
  transverse force on N that a central difference over both mirror branches
  cannot have, so these test nothing about the derivative.
- **HI (2,2)**: the window takes one of iodine's two degenerate 5p π
  orbitals; the canonical start stops 12 mEh above the minimum the rotated
  starts reach. AgH's window is the Ag–H σ pair.

## Provenance and licence scope

The basis and ECP numbers are the repository's vendored Basis Set Exchange
def2, 6-31G and LANL2DZ data (BSD-3-Clause, `data/basis/LICENSE.BSE`); the
numbers are PySCF's output (PySCF is Apache-2.0). They are test-only records
and certify no physical accuracy.

## Script

```python
"""Multireference and correlated nuclear derivatives: reference values for
qemicore's tests/tests/mr_derivatives.rs (numerical CASSCF, NEVPT2 and
CASPT2 gradients, optimizations and frequencies, all-electron and on ECP
references, and ECP-MP2 optimizations and frequencies), from PySCF.

Run once, offline, beside sa_casscf.py (tests/fixtures/sa-casscf/README.md,
whose basis/ECP readers and SCF settings it reuses):

    python -I mr_gradient.py <repo root> <output .json path>

PySCF is fed qemicore's own basis and ECP numbers. Every SCF starts from the
core guess, is converged to 1e-13 in the energy and 1e-10 in the orbital
gradient and is checked internally stable. CASSCF starts from the SCF's
canonical orbitals in the frontier window (the qemicore jobs' "window"
selection) and from four rotations of them, PySCF's one-step CASSCF to 1e-6
in the orbital gradient with its FCI solver (lowest root); the lowest
converged point is polished by exact-CI Newton steps to an orbital gradient
below 1e-8 (recorded, with every converged start's energy). Every case
here reaches its lowest point from the canonical window too, as qemicore's
jobs start from it.

Gradients, Hartree per bohr, atoms in input order:
- CASSCF: PySCF's analytic gradient (pyscf.grad.casscf, ECP derivative
  integrals included);
- SC-NEVPT2: PySCF's own central differences of its NEVPT2 total energy at
  1e-3 bohr, CASSCF re-run from the displaced SCF's window at every
  displacement (PySCF has no NEVPT2 gradient);
- MP2: PySCF's analytic relaxed gradient.

Optimizations of a diatomic: the bond length where the analytic gradient
along the bond vanishes (Newton on the analytic gradient with
central-difference curvature, to |g| < 1e-10). Harmonic frequencies there:
the Cartesian Hessian by central differences of the analytic gradients at
5e-3 bohr (qemicore's default engine.hessian_step), symmetrised, analysed
by pyscf.hessian.thermo.harmonic_analysis with PySCF's most-abundant-isotope
masses (pyscf.data.elements.COMMON_ISOTOPE_MASSES, recorded; the qemicore
jobs pass them as engine.thermo.masses_u).
"""

import json
import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy
import scipy
import pyscf
from pyscf import fci, mcscf, mp, mrpt, scf
from pyscf.data import elements
from pyscf.hessian import thermo

import sa_casscf as base

STEP = 1e-3  # bohr, numerical gradient
HESSIAN_STEP = 5e-3  # bohr


STARTS = 4


def one_casscf(mf, no, nelecas, start):
    mc = mcscf.CASSCF(mf, no, nelecas)
    mc.fcisolver.conv_tol = 1e-13
    mc.conv_tol = 1e-12
    mc.conv_tol_grad = 1e-6
    mc.max_cycle_macro = 200
    mc.verbose = 0
    mc.kernel(start)
    return mc


def polish(mf, no, nelecas, C, tol=1e-9, maxit=50):
    """Exact-CI Newton steps on PySCF's orbital gradient and fixed-CI
    orbital Hessian (gen_g_hop with the state's densities): PySCF's one-step
    CASSCF stalls near 6e-7 on these molecules, and NEVPT2 is not stationary
    in the orbitals. Keeps the point of smallest gradient, below 1e-8."""
    m = mcscf.CASSCF(mf, no, nelecas)
    best = None
    for _ in range(maxit):
        ci = mcscf.CASCI(mf, no, nelecas)
        ci.fcisolver.conv_tol = 1e-15
        ci.verbose = 0
        ci.kernel(C)
        dm1, dm2 = ci.fcisolver.make_rdm12(ci.ci, no, nelecas)
        g, _, hop, _ = m.gen_g_hop(C, 1, dm1, dm2, m.ao2mo(C))
        norm = numpy.linalg.norm(g)
        if best is None or norm < best[1]:
            best = (C, norm)
        if norm < tol or norm > 10 * best[1]:
            break
        x, _ = base.cg(base.LinearOperator((g.size, g.size), matvec=hop), -g, rtol=1e-12, maxiter=2000)
        C = C @ base.expm(m.unpack_uniq_var(x))
    assert best[1] < 1e-8, best[1]
    return best


def casscf(mf, no, ne, start=None):
    """The lowest CASSCF point from the canonical window and STARTS rotations
    of it (PySCF's one-step CASSCF to 1e-6), polished, as a CASCI in the
    polished orbitals with the polished gradient norm on it. With `start`,
    from those orbitals alone (a displaced geometry of a numerical
    gradient, which follows the undisplaced point)."""
    spin = mf.mol.spin
    nelecas = ((ne + spin) // 2, (ne - spin) // 2)
    if start is not None:
        starts = [start]
    else:
        starts = [mf.mo_coeff] + [base.kicked(mf.mo_coeff, seed) for seed in range(STARTS)]
    runs = [one_casscf(mf, no, nelecas, c) for c in starts]
    lowest = min((mc for mc in runs if mc.converged), key=lambda mc: mc.e_tot)
    C, norm = polish(mf, no, nelecas, lowest.mo_coeff)
    mc = mcscf.CASSCF(mf, no, nelecas)
    mc.fcisolver.conv_tol = 1e-15
    mc.verbose = 0
    mc.mo_coeff = C
    ci = mcscf.CASCI(mf, no, nelecas)
    ci.fcisolver.conv_tol = 1e-15
    ci.verbose = 0
    ci.kernel(C)
    mc.ci, mc.e_tot, mc.e_cas, mc.converged = ci.ci, ci.e_tot, ci.e_cas, True
    mc.gradient_norm = float(norm)
    mc.starts = sorted(float(r.e_tot) for r in runs if r.converged)
    return mc


def nevpt2_energy(mc):
    n = mrpt.NEVPT(mc)
    n.verbose = 0
    return float(mc.e_tot + n.kernel())


class System:
    def __init__(self, build, atoms, reference):
        self.build, self.atoms, self.reference = build, atoms, reference

    def scf(self, atoms=None):
        mol = self.build(atoms or self.atoms)
        return base.converge({"rhf": scf.RHF, "rohf": scf.ROHF}[self.reference](mol))

    def moved(self, a, x, h, atoms=None):
        out = [[s, list(r)] for s, r in (atoms or self.atoms)]
        out[a][1][x] += h / base.ANGSTROM_TO_BOHR
        return out


def numerical(system, energy):
    g = numpy.zeros((len(system.atoms), 3))
    for a in range(len(system.atoms)):
        for x in range(3):
            plus = energy(system.scf(system.moved(a, x, STEP)))
            minus = energy(system.scf(system.moved(a, x, -STEP)))
            g[a, x] = (plus - minus) / (2.0 * STEP)
    return g


def casscf_gradient(no, ne):
    def run(mf):
        mc = casscf(mf, no, ne)
        return float(mc.e_tot), mc.nuc_grad_method().kernel()
    return run


def mp2_gradient(frozen):
    def run(mf):
        m = mp.MP2(mf, frozen=frozen or None)
        m.kernel()
        return float(m.e_tot), m.nuc_grad_method().kernel()
    return run


def optimise(system, gradient):
    """Bond length (angstrom) of a diatomic with atom 0 at the origin and
    atom 1 on the +z axis, where the analytic gradient vanishes."""
    r = system.atoms[1][1][2]
    for _ in range(40):
        def along(rr):
            atoms = [[system.atoms[0][0], [0.0, 0.0, 0.0]], [system.atoms[1][0], [0.0, 0.0, rr]]]
            return gradient(system.scf(atoms))[1][1][2]
        g = along(r)
        if abs(g) < 1e-10:
            break
        h = 1e-3 / base.ANGSTROM_TO_BOHR
        k = (along(r + h) - along(r - h)) / (2 * h)  # Eh/bohr per angstrom
        r -= g / k
    atoms = [[system.atoms[0][0], [0.0, 0.0, 0.0]], [system.atoms[1][0], [0.0, 0.0, r]]]
    energy, g = gradient(system.scf(atoms))
    assert numpy.abs(g).max() < 1e-9, g
    return atoms, energy, g


def harmonic(system, atoms, gradient):
    n = len(atoms)
    H = numpy.zeros((3 * n, 3 * n))
    for a in range(n):
        for x in range(3):
            gp = gradient(system.scf(system.moved(a, x, HESSIAN_STEP, atoms)))[1]
            gm = gradient(system.scf(system.moved(a, x, -HESSIAN_STEP, atoms)))[1]
            H[3 * a + x] = ((gp - gm) / (2 * HESSIAN_STEP)).ravel()
    H = 0.5 * (H + H.T)
    mol = system.build(atoms)
    # atom_charges() is the ECP-reduced charge; Z is the symbol's.
    masses = numpy.array([elements.COMMON_ISOTOPE_MASSES[elements.charge(mol.atom_symbol(i))]
                          for i in range(mol.natm)])
    result = thermo.harmonic_analysis(mol, H.reshape(n, 3, n, 3).transpose(0, 2, 1, 3), mass=masses)
    return [float(w) for w in numpy.real(result["freq_wavenumber"])], [float(m) for m in masses]


def main():
    root, out = sys.argv[1], sys.argv[2]
    pairs = {"def2-SVP": base.pair(root, "def2-SVP")}
    hi_fixture = json.load(open(f"{root}/tests/fixtures/ecp-corr-gradient/pyscf-reference.json"))
    agh = [[s, list(r)] for s, r in next(x for x in hi_fixture["systems"] if x["label"] == "AgH def2-SVP")["atoms"]]

    def all_electron(family, charge=0, spin=0):
        return lambda atoms: base.all_electron_molecule(root, family, atoms, charge, spin)

    def def2(family, charge=0, spin=0):
        return lambda atoms: base.molecule(pairs, family, atoms, charge, spin)

    def lanl2dz(charge=0, spin=0):
        return lambda atoms: base.lanl2dz_molecule(root, atoms, charge, spin)

    # NH (3Sigma-) at 1.036 A: the (4,4) window holds 3sigma, both pi and
    # 4sigma*, complete under the molecule's symmetry. (The bent radicals'
    # (3,3) windows -- NH2, BH2, H2O+, and CH2's (4,4) -- hold a b2 bonding
    # orbital without its antibonding partner, and their lowest CASSCF point
    # breaks the mirror symmetry: PySCF's analytic gradient there has a
    # transverse force a central difference over both mirror branches
    # cannot have.)
    nh = [["N", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 1.036]]]
    nah = [["Na", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 1.887]]]
    gradients = [
        # label, family, build, atoms, charge, multiplicity, reference, (ne, no), methods
        ("water 6-31G", "6-31G", all_electron("6-31G"), base.WATER, 0, 1, "rhf", (4, 4), ["CASSCF", "NEVPT2"]),
        ("NH 6-31G", "6-31G", all_electron("6-31G", 0, 2), nh, 0, 3, "rohf", (4, 4), ["CASSCF"]),
        # AgH, not HI: HI's (2,2) window takes one of its two degenerate 5p
        # pi orbitals, and the canonical start stops 12 mEh above the minimum
        # rotated starts reach. AgH's window is the Ag-H sigma pair.
        ("AgH def2-SVP", "def2-SVP", def2("def2-SVP"), agh, 0, 1, "rhf", (2, 2), ["ECP-CASSCF", "ECP-NEVPT2"]),
        ("NaH LANL2DZ+6-31G", "LANL2DZ+6-31G", lanl2dz(), nah, 0, 1, "rhf", (2, 2), ["ECP-CASSCF"]),
    ]
    records = []
    for label, family, build, atoms, charge, multiplicity, reference, (ne, no), methods in gradients:
        system = System(build, [[s, list(r)] for s, r in atoms], reference)
        mf = system.scf()
        results = []
        for method in methods:
            mc = casscf(mf, no, ne)
            if method.endswith("CASSCF"):
                energy, g = float(mc.e_tot), mc.nuc_grad_method().kernel()
                how = "pyscf analytic"
            else:
                energy = nevpt2_energy(mc)
                g = numerical(system, lambda m: nevpt2_energy(casscf(m, no, ne)))
                how = f"pyscf central differences of the SC-NEVPT2 energy, step {STEP} bohr"
            results.append({"method": method, "energy": energy, "gradient_method": how,
                            "casscf_gradient_norm": mc.gradient_norm,
                            "casscf_stationary_points": mc.starts,
                            "gradient": [[float(x) for x in row] for row in g]})
        record = {"label": label, "family": family, "reference": reference, "atoms": system.atoms,
                  "charge": charge, "multiplicity": multiplicity, "electrons": ne, "orbitals": no,
                  "scf_energy": float(mf.e_tot), "results": results}
        records.append(record)
        print(label, json.dumps(results), flush=True)

    stationary = [
        # label, family, build, start atoms, multiplicity, reference, method, gradient fn, extra
        ("LiH 6-31G", "6-31G", all_electron("6-31G"), [["Li", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 1.62]]],
         1, "rhf", "CASSCF", casscf_gradient(2, 2), {"electrons": 2, "orbitals": 2}),
        ("HI def2-SVP MP2", "def2-SVP", def2("def2-SVP"), [["I", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 1.61]]],
         1, "rhf", "ECP-MP2", mp2_gradient(4), {"frozen_core": 4}),
    ]
    points = []
    for label, family, build, atoms, multiplicity, reference, method, gradient, extra in stationary:
        system = System(build, atoms, reference)
        minimum, energy, g = optimise(system, gradient)
        wavenumbers, masses = harmonic(system, minimum, gradient)
        record = {"label": label, "family": family, "reference": reference, "method": method,
                  "start": atoms, "multiplicity": multiplicity, "minimum": minimum,
                  "bond_length": minimum[1][1][2], "energy": energy,
                  "residual_gradient": float(numpy.abs(g).max()),
                  "wavenumbers": wavenumbers, "masses_u": masses,
                  "hessian_step": HESSIAN_STEP}
        record.update(extra)
        points.append(record)
        print(label, json.dumps(record), flush=True)

    document = {
        "generator": "mr_gradient.py with sa_casscf.py (tests/fixtures/mr-derivatives/README.md)",
        "date": date.today().isoformat(),
        "versions": {"pyscf": pyscf.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "python": sys.version.split()[0]},
        "units": {"coordinates": "angstrom", "energy": "hartree", "gradient": "hartree/bohr",
                  "wavenumbers": "cm-1"},
        "angstrom_to_bohr": base.ANGSTROM_TO_BOHR,
        "gradients": records,
        "stationary_points": points,
    }
    with open(out, "w") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
```
