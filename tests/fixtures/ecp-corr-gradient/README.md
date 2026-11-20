# Correlated gradients on ECP references: PySCF references (`pyscf-reference.json`)

Reference values for `tests/tests/ecp_correlated_gradients.rs` (numerical
`ECP-MP2`, `ECP-CCSD` and `ECP-CCSD(T)` gradients), written by **PySCF
2.13.0** (NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11, macOS), generated once,
offline, on **2026-11-07** from a local PySCF installation by the
script below, run beside `sa_casscf.py` (the script of
`tests/fixtures/sa-casscf/README.md`, unchanged, whose basis/ECP readers and
SCF settings it reuses), in a few minutes on one thread:

```sh
python -I ecp_corr_gradient.py <repo root> tests/fixtures/ecp-corr-gradient/pyscf-reference.json
```

No test runs Python. A second run on the generation date reproduced the file
byte for byte. Nothing in this directory came from any other program.

## What is computed

- **Systems**: HI, AgH and the SrH doublet on def2-SVP at the geometries of
  `tests/fixtures/def2-ecp-corr`, and NaH at 1.887 Å on LANL2DZ+6-31G, with
  qemicore's own basis and ECP numbers. Closed shells on RHF, SrH on UHF.
  The frozen core is the qemicore job's: iodine 4 (the conventional core
  less the ECP core), silver, strontium and sodium 0.
- **SCF**: core guess, 1e-13 in the energy and 1e-10 in the orbital
  gradient, checked internally stable. Coupled-cluster amplitudes to 1e-12
  in the energy and 1e-10 in the amplitude norm.
- **MP2, UMP2 and CCSD gradients**: PySCF's analytic ones
  (`nuc_grad_method()`: relaxed densities with the ECP derivative
  integrals), `gradient_method = "pyscf analytic"`.
- **CCSD(T) gradient**: PySCF's central differences of its own CCSD(T) total
  energy at 1e-3 bohr, the SCF re-converged from the core guess at each
  displacement (`gradient_method` says so). PySCF's analytic CCSD(T)
  gradient (`pyscf.grad.ccsd_t`) is recorded beside it as
  `pyscf_analytic_gradient_not_used`: on HI/def2-SVP it disagrees with
  PySCF's own finite difference by 7e-5 Eh/bohr, with a frozen core and
  without one (checked separately), while qemicore's numerical gradient
  agrees with that finite difference to 8e-10.
- Gradients are in Hartree per bohr, atoms in input order; geometries in
  angstrom, handed to PySCF in bohr with qemicore's CODATA 2018 factor.

## Provenance and licence scope

The basis and ECP numbers are the repository's vendored Basis Set Exchange
def2, 6-31G and LANL2DZ data (BSD-3-Clause, `data/basis/LICENSE.BSE`); the
numbers are PySCF's output (PySCF is Apache-2.0). They are test-only records
and certify no physical accuracy.

## Script

```python
"""Analytic correlated gradients on ECP references: reference values for
qemicore's tests/tests/ecp_correlated_gradients.rs (numerical ECP-MP2,
ECP-CCSD and ECP-CCSD(T) gradients), from PySCF.

Run once, offline, beside sa_casscf.py (tests/fixtures/sa-casscf/README.md,
whose basis/ECP readers and SCF settings it reuses):

    python -I ecp_corr_gradient.py <repo root> <output .json path>

PySCF is fed qemicore's own basis and ECP numbers (sa_casscf.py's readers)
at the geometries of tests/fixtures/def2-ecp-corr (and NaH at 1.887 A on
the LANL2DZ+6-31G pair). Each SCF starts from the core guess, is converged
to 1e-13 in the energy and 1e-10 in the orbital gradient and is checked
internally stable; the correlated amplitudes and lambda equations are
converged to 1e-12. The gradients are PySCF's analytic ones (relaxed MP2,
CCSD and CCSD(T) densities with the ECP derivative integrals), in Hartree
per bohr, atoms in input order, with the frozen core the qemicore job uses.
"""

import json
import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy
import scipy
import pyscf
from pyscf import cc, mp, scf
from pyscf.grad import ccsd_t as ccsd_t_grad

import sa_casscf as base


def mp2_gradient(mf, frozen):
    m = mp.MP2(mf, frozen=frozen or None)
    m.kernel()
    return float(m.e_tot), m.nuc_grad_method().kernel()


def ccsd_gradient(mf, frozen):
    c = cc.CCSD(mf, frozen=frozen or None)
    c.conv_tol = 1e-12
    c.conv_tol_normt = 1e-10
    c.max_cycle = 500
    c.kernel()
    assert c.converged
    g = c.nuc_grad_method()
    return float(c.e_tot), g.kernel()


def ccsd_t_energy(mf, frozen):
    c = cc.CCSD(mf, frozen=frozen or None)
    c.conv_tol = 1e-12
    c.conv_tol_normt = 1e-10
    c.max_cycle = 500
    c.kernel()
    assert c.converged
    return c, float(c.e_tot + c.ccsd_t())


STEP = 1e-3  # bohr


def ccsd_t_gradient(mf, frozen, rebuild):
    """PySCF's central differences of its own CCSD(T) total energy at 1e-3
    bohr, the SCF re-converged from the core guess at every displacement.
    PySCF's analytic CCSD(T) gradient (pyscf.grad.ccsd_t) is recorded beside
    it but not used: on HI/def2-SVP it disagrees with PySCF's own finite
    difference by 7e-5 Eh/bohr, with and without a frozen core."""
    c, energy = ccsd_t_energy(mf, frozen)
    analytic = ccsd_t_grad.Gradients(c).kernel()
    atoms = rebuild.atoms
    gradient = numpy.zeros((len(atoms), 3))
    for a in range(len(atoms)):
        for x in range(3):
            values = []
            for sign in (1.0, -1.0):
                moved = [[s, list(r)] for s, r in atoms]
                moved[a][1][x] += sign * STEP / base.ANGSTROM_TO_BOHR
                displaced = base.converge(scf.RHF(rebuild.build(moved)))
                values.append(ccsd_t_energy(displaced, frozen)[1])
            gradient[a, x] = (values[0] - values[1]) / (2.0 * STEP)
    return energy, gradient, analytic


METHODS = {"ECP-MP2": mp2_gradient, "ECP-CCSD": ccsd_gradient}


class Rebuild:
    """The molecule of a system at other coordinates (angstrom)."""

    def __init__(self, build, atoms):
        self.build, self.atoms = build, atoms

# label in def2-ecp-corr (or atoms), family, reference, frozen core, methods
SYSTEMS = [
    ("HI def2-SVP", "def2-SVP", "rhf", 4, ["ECP-MP2", "ECP-CCSD", "ECP-CCSD(T)"]),
    ("AgH def2-SVP", "def2-SVP", "rhf", 0, ["ECP-MP2"]),
    ("SrH def2-SVP", "def2-SVP", "uhf", 0, ["ECP-MP2"]),
    ("NaH LANL2DZ+6-31G", "LANL2DZ+6-31G", "rhf", 0, ["ECP-MP2", "ECP-CCSD"]),
]
NAH = [["Na", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 1.887]]]


def main():
    root, out = sys.argv[1], sys.argv[2]
    pairs = {"def2-SVP": base.pair(root, "def2-SVP")}
    fixture = json.load(open(f"{root}/tests/fixtures/def2-ecp-corr/pyscf-reference.json"))
    geometry = {s["label"]: s for s in fixture["systems"]}
    records = []
    for label, family, reference, frozen, methods in SYSTEMS:
        if family.startswith("LANL2DZ"):
            atoms, charge, multiplicity = NAH, 0, 1
            mol = base.lanl2dz_molecule(root, atoms, charge, multiplicity - 1)
        else:
            system = geometry[label]
            atoms = [[s, list(r)] for s, r in system["atoms"]]
            charge, multiplicity = system["charge"], system["multiplicity"]
            mol = base.molecule(pairs, family, atoms, charge, multiplicity - 1)
        if family.startswith("LANL2DZ"):
            build = lambda moved: base.lanl2dz_molecule(root, moved, charge, multiplicity - 1)
        else:
            build = lambda moved: base.molecule(pairs, family, moved, charge, multiplicity - 1)
        mf = base.converge({"rhf": scf.RHF, "uhf": scf.UHF}[reference](mol))
        results = []
        for method in methods:
            record = {"method": method}
            if method == "ECP-CCSD(T)":
                energy, gradient, analytic = ccsd_t_gradient(mf, frozen, Rebuild(build, atoms))
                record["gradient_method"] = f"pyscf central differences of the CCSD(T) energy, step {STEP} bohr"
                record["pyscf_analytic_gradient_not_used"] = [[float(x) for x in row] for row in analytic]
            else:
                energy, gradient = METHODS[method](mf, frozen)
                record["gradient_method"] = "pyscf analytic"
            record["energy"] = energy
            record["gradient"] = [[float(x) for x in row] for row in gradient]
            results.append(record)
        record = {
            "label": label, "family": family, "reference": reference, "atoms": atoms,
            "charge": charge, "multiplicity": multiplicity, "frozen_core": frozen,
            "scf_energy": float(mf.e_tot), "results": results,
        }
        records.append(record)
        print(label, json.dumps(results))
    document = {
        "generator": "ecp_corr_gradient.py with sa_casscf.py (tests/fixtures/ecp-corr-gradient/README.md)",
        "date": date.today().isoformat(),
        "versions": {"pyscf": pyscf.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "python": sys.version.split()[0]},
        "units": {"coordinates": "angstrom", "energy": "hartree", "gradient": "hartree/bohr"},
        "angstrom_to_bohr": base.ANGSTROM_TO_BOHR,
        "systems": records,
    }
    with open(out, "w") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
```
