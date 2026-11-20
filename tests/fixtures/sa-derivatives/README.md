# Gradients and stationary points of one state of a state average: PySCF references (`pyscf-reference.json`)

Reference values for `tests/tests/sa_derivatives.rs`
(`method.multireference.target` with `task.prop = "gradient"`, `"optimize"`
and `"frequencies"`), written by **PySCF 2.13.0** (NumPy 2.4.5, SciPy 1.17.1,
Python 3.13.11, macOS), generated once, offline, on **2026-11-07** from a
local PySCF installation by the script below, run beside
`sa_casscf.py` and `sa_nevpt2.py` (the scripts of `tests/fixtures/sa-casscf`
and `tests/fixtures/sa-nevpt2`, unchanged), in a few minutes on one thread:

```sh
python -I sa_gradient.py <repo root> tests/fixtures/sa-derivatives/pyscf-reference.json
```

No test runs Python. A second run on the generation date reproduced the file
byte for byte. Nothing in this directory came from any other program.

## What is computed

- **Systems**: two-state singlet averages with equal weights in a (2,2)
  window, target state 1 (the excited state): LiH at 1.62 Å on 6-31G, NaH
  at 1.887 Å on LANL2DZ+6-31G and AgH on def2-SVP at the geometry of
  `tests/fixtures/ecp-corr-gradient`, with qemicore's own basis and ECP
  numbers; no frozen core.
- **The averaged point**: from the canonical window alone, as a qemicore job
  starts (seven starts were checked by hand to reach the same lowest point
  on every system here); PySCF's state-averaged CASSCF with the spin-pure
  solver, exact-CI Newton polish below an orbital gradient of 1e-8
  (`polished_gradient_norm`), and PySCF's state-averaged CASSCF once more
  from the polished orbitals, which the gradient code reads.
- **CASSCF gradients of the target state**: PySCF's analytic
  state-averaged CASSCF gradient (`nuc_grad_method().kernel(state=1)`, the
  Lagrangian with the orbital and CI response, ECP derivative integrals
  included). **SC-NEVPT2**: PySCF's central differences (1e-3 bohr) of
  `mrpt.NEVPT(casci, root=1)` on the averaged orbitals, the average
  re-found and re-polished at every displacement.
- **Stationary point**: LiH state 1, the bond length where the analytic
  state gradient vanishes (from 1.62 Å it moves to 2.15 Å), and the
  harmonic wavenumber there from central differences (5e-3 bohr) of analytic
  state gradients with `COMMON_ISOTOPE_MASSES` (`masses_u`).
- Why diatomics: water's two-state average breaks the C2v symmetry at its
  lowest point (PySCF's analytic gradient there has transverse forces a
  central difference over both mirror branches cannot have).

## Provenance and licence scope

The basis and ECP numbers are the repository's vendored Basis Set Exchange
def2, 6-31G and LANL2DZ data (BSD-3-Clause, `data/basis/LICENSE.BSE`); the
numbers are PySCF's output (PySCF is Apache-2.0). They are test-only records
and certify no physical accuracy.

## Script

```python
"""Gradients and stationary points of one state of a state-averaged CASSCF:
reference values for qemicore's tests/tests/sa_derivatives.rs
(method.multireference.target with task.prop = gradient, optimize and
frequencies), from PySCF.

Run once, offline, beside sa_casscf.py and sa_nevpt2.py
(tests/fixtures/sa-casscf and tests/fixtures/sa-nevpt2):

    python -I sa_gradient.py <repo root> <output .json path>

Each system is a two-state singlet average with equal weights in a (2,2)
window. The averaged point is found exactly as sa_casscf.py finds one, but
from the canonical window alone (the start a qemicore job takes; seven
starts were checked by hand to reach the same lowest point on every system
here): PySCF's state-averaged CASSCF with the spin-pure solver, then
exact-CI Newton polish to an orbital gradient below 1e-8 (recorded), then
PySCF's state-averaged CASSCF once more from the polished orbitals to 1e-7,
which the gradient code reads.

- CASSCF gradient of state k: PySCF's analytic state-averaged CASSCF
  gradient (mc.nuc_grad_method().kernel(state=k): the Lagrangian with the
  orbital and CI response, ECP derivative integrals included).
- SC-NEVPT2 gradient of state k: PySCF's central differences (1e-3 bohr)
  of mrpt.NEVPT(casci, root=k) on the averaged orbitals (sa_nevpt2.py's
  state-specific NEVPT2), the average re-found and re-polished at every
  displacement. PySCF has no NEVPT2 gradient.
- Stationary point of state k of a diatomic: the bond length where the
  analytic state gradient along the bond vanishes (Newton with
  central-difference curvature, |g| < 1e-10), and the harmonic wavenumber
  there from central differences (5e-3 bohr) of analytic state gradients,
  pyscf.hessian.thermo.harmonic_analysis with
  pyscf.data.elements.COMMON_ISOTOPE_MASSES (the qemicore jobs pass them as
  engine.thermo.masses_u).
"""

import json
import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy
import scipy
import pyscf
from pyscf import mcscf, scf
from pyscf.data import elements
from pyscf.hessian import thermo

import sa_casscf as base
import sa_nevpt2 as sn

STEP = 1e-3
HESSIAN_STEP = 5e-3
WEIGHTS = [0.5, 0.5]
NELECAS = (1, 1)
NO = 2


def sa_point(mf):
    """The polished two-state average from the canonical window, and a
    PySCF state-averaged CASSCF object at it for the gradient code."""
    first = base.pyscf_sa(mf, NO, NELECAS, WEIGHTS, mf.mo_coeff, 0.05)
    assert first.converged
    e, _, _, C, norm, _ = base.sa_polish(mf, NO, NELECAS, first.mo_coeff, WEIGHTS)
    mc = mcscf.CASSCF(mf, NO, NELECAS)
    mc.fcisolver = base.spin_solver(mf.mol, len(WEIGHTS), base.target_spin(mf.mol))
    mc = mc.state_average_(WEIGHTS)
    mc.conv_tol = 1e-12
    mc.conv_tol_grad = 1e-7
    mc.verbose = 0
    mc.kernel(C)
    assert mc.converged
    assert max(abs(a - b) for a, b in zip(mc.e_states, e)) < 1e-9
    return mc, C, [float(x) for x in e], float(norm)


def nevpt2_state(mf, k):
    _, C, _, _ = sa_point(mf)
    energies, corrections = sn.nevpt2_states(mf, NO, NELECAS, C, len(WEIGHTS))
    return energies[k] + corrections[k]


class System:
    def __init__(self, build, atoms):
        self.build, self.atoms = build, atoms

    def scf(self, atoms=None):
        return base.converge(scf.RHF(self.build(atoms or self.atoms)))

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


def state_gradient(mf, k):
    mc, _, e, _ = sa_point(mf)
    return e[k], mc.nuc_grad_method().kernel(state=k)


def optimise(system, k):
    r = system.atoms[1][1][2]
    pair = lambda rr: [[system.atoms[0][0], [0.0, 0.0, 0.0]], [system.atoms[1][0], [0.0, 0.0, rr]]]
    along = lambda rr: state_gradient(system.scf(pair(rr)), k)[1][1][2]
    for _ in range(40):
        g = along(r)
        if abs(g) < 1e-10:
            break
        h = 1e-3 / base.ANGSTROM_TO_BOHR
        r -= g / ((along(r + h) - along(r - h)) / (2 * h))
    energy, g = state_gradient(system.scf(pair(r)), k)
    assert numpy.abs(g).max() < 1e-9, g
    return pair(r), energy


def harmonic(system, atoms, k):
    n = len(atoms)
    H = numpy.zeros((3 * n, 3 * n))
    for a in range(n):
        for x in range(3):
            gp = state_gradient(system.scf(system.moved(a, x, HESSIAN_STEP, atoms)), k)[1]
            gm = state_gradient(system.scf(system.moved(a, x, -HESSIAN_STEP, atoms)), k)[1]
            H[3 * a + x] = ((gp - gm) / (2 * HESSIAN_STEP)).ravel()
    H = 0.5 * (H + H.T)
    mol = system.build(atoms)
    masses = numpy.array([elements.COMMON_ISOTOPE_MASSES[elements.charge(mol.atom_symbol(i))]
                          for i in range(mol.natm)])
    result = thermo.harmonic_analysis(mol, H.reshape(n, 3, n, 3).transpose(0, 2, 1, 3), mass=masses)
    return [float(w) for w in numpy.real(result["freq_wavenumber"])], [float(m) for m in masses]


def main():
    root, out = sys.argv[1], sys.argv[2]
    pairs = {"def2-SVP": base.pair(root, "def2-SVP")}
    fixture = json.load(open(f"{root}/tests/fixtures/ecp-corr-gradient/pyscf-reference.json"))
    agh = [[s, list(r)] for s, r in next(x for x in fixture["systems"] if x["label"] == "AgH def2-SVP")["atoms"]]
    lih = [["Li", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 1.62]]]
    nah = [["Na", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 1.887]]]
    all_electron = lambda atoms: base.all_electron_molecule(root, "6-31G", atoms)
    lanl2dz = lambda atoms: base.lanl2dz_molecule(root, atoms)
    def2 = lambda atoms: base.molecule(pairs, "def2-SVP", atoms)
    gradients = [
        ("LiH 6-31G", "6-31G", all_electron, lih, ["CASSCF", "NEVPT2"]),
        ("NaH LANL2DZ+6-31G", "LANL2DZ+6-31G", lanl2dz, nah, ["ECP-CASSCF"]),
        ("AgH def2-SVP", "def2-SVP", def2, agh, ["ECP-CASSCF", "ECP-NEVPT2"]),
    ]
    target = 1
    records = []
    for label, family, build, atoms, methods in gradients:
        system = System(build, atoms)
        mf = system.scf()
        mc, C, states, norm = sa_point(mf)
        results = []
        for method in methods:
            if method.endswith("CASSCF"):
                energy, g = states[target], mc.nuc_grad_method().kernel(state=target)
                how = "pyscf analytic state-averaged CASSCF gradient of the target state"
            else:
                energy = nevpt2_state(mf, target)
                g = numerical(system, lambda m: nevpt2_state(m, target))
                how = f"pyscf central differences of the target state's SC-NEVPT2 total, step {STEP} bohr"
            results.append({"method": method, "energy": float(energy), "gradient_method": how,
                            "gradient": [[float(x) for x in row] for row in g]})
        records.append({"label": label, "family": family, "atoms": system.atoms, "charge": 0,
                        "multiplicity": 1, "electrons": 2, "orbitals": NO, "weights": WEIGHTS,
                        "target": target, "state_energies": states, "polished_gradient_norm": norm,
                        "scf_energy": float(mf.e_tot), "results": results})
        print(label, json.dumps(results), flush=True)
    system = System(all_electron, lih)
    minimum, energy = optimise(system, target)
    wavenumbers, masses = harmonic(system, minimum, target)
    point = {"label": "LiH 6-31G state 1", "family": "6-31G", "method": "CASSCF", "start": lih,
             "multiplicity": 1, "electrons": 2, "orbitals": NO, "weights": WEIGHTS, "target": target,
             "minimum": minimum, "bond_length": minimum[1][1][2], "energy": float(energy),
             "wavenumbers": wavenumbers, "masses_u": masses, "hessian_step": HESSIAN_STEP}
    print(json.dumps(point), flush=True)
    document = {
        "generator": "sa_gradient.py with sa_casscf.py and sa_nevpt2.py (tests/fixtures/sa-derivatives/README.md)",
        "date": date.today().isoformat(),
        "versions": {"pyscf": pyscf.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "python": sys.version.split()[0]},
        "units": {"coordinates": "angstrom", "energy": "hartree", "gradient": "hartree/bohr",
                  "wavenumbers": "cm-1"},
        "angstrom_to_bohr": base.ANGSTROM_TO_BOHR,
        "gradients": records,
        "stationary_points": [point],
    }
    with open(out, "w") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
```
