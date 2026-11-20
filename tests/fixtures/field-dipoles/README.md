# Finite-field dipoles of correlated and multireference energies: PySCF references (`pyscf-reference.json`)

Reference values for `tests/tests/field_dipoles.rs` (`task.prop = "dipole"`
on MP2, CCSD, CCSD(T), CASSCF, NEVPT2 and a targeted state average), written
by **PySCF 2.13.0** (NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11, macOS),
generated once, offline, on **2026-11-07** from a local PySCF
installation by the script below, run beside `sa_casscf.py`, `sa_nevpt2.py`,
`mr_gradient.py` and `sa_gradient.py` (the scripts of
`tests/fixtures/sa-casscf`, `sa-nevpt2`, `mr-derivatives` and
`sa-derivatives`, unchanged), in a few minutes on one thread:

```sh
python -I field_dipole.py <repo root> tests/fixtures/field-dipoles/pyscf-reference.json
```

No test runs Python. A second run on the generation date reproduced the file
byte for byte. Nothing in this directory came from any other program.

## What is computed

- `μ_k = μ_nuclear,k − (E(+F e_k) − E(−F e_k)) / 2F` at `F = 2e-3` au (the
  qemicore default `engine.field`), `E(F)` PySCF's total energy with
  `F·⟨μ|r_k|ν⟩` (origin at the coordinate origin) added to its core
  Hamiltonian and every SCF re-converged from the core guess in the field,
  `μ_nuclear = Σ Z R`: exactly the quantity qemicore differences (its field
  energies carry the nuclei's `−Z F·R`, whose difference is `μ_nuclear`).
- **Systems** on qemicore's 6-31G numbers: water (MP2, CCSD, CCSD(T) with
  the O 1s frozen; CASSCF and SC-NEVPT2 in the (4,4) window, no frozen
  core); the NH ³Σ⁻ triplet (UMP2, UCCSD with the N 1s frozen; ROHF-based
  CASSCF (4,4)); LiH state 1 of a two-state singlet average (CASSCF and
  state-specific SC-NEVPT2).
- Methods as in the gradient fixtures: amplitudes to 1e-12 / 1e-10; CASSCF
  the lowest of the canonical window and four rotations, polished below an
  orbital gradient of 1e-8; the averages as `sa_gradient.py` finds them.
  PySCF has no CASPT2.

## Provenance and licence scope

The basis numbers are the repository's vendored Basis Set Exchange 6-31G
data (BSD-3-Clause, `data/basis/LICENSE.BSE`); the numbers are PySCF's
output (PySCF is Apache-2.0). They are test-only records and certify no
physical accuracy.

## Script

```python
"""Finite-field dipole moments of correlated and multireference energies:
reference values for qemicore's tests/tests/field_dipoles.rs
(task.prop = "dipole" on MP2, CCSD, CCSD(T), CASSCF, NEVPT2 and a targeted
state average), from PySCF.

Run once, offline, beside sa_casscf.py, sa_nevpt2.py and mr_gradient.py
(tests/fixtures/sa-casscf, sa-nevpt2 and mr-derivatives):

    python -I field_dipole.py <repo root> <output .json path>

mu_k = mu_nuclear,k - (E(+F e_k) - E(-F e_k)) / 2F at F = 2e-3 au (the
qemicore default engine.field), where E(F) is PySCF's total energy with
F * <mu|r_k|nu> (origin at the coordinate origin) added to its core
Hamiltonian, every SCF re-converged from the core guess in the field
(1e-13 / 1e-10, checked internally stable), and mu_nuclear = sum Z R. This
is exactly the quantity qemicore differences (its field energies carry the
nuclei's -Z F.R, whose difference is mu_nuclear). The correlated methods
run on the field reference: MP2 and CCSD/CCSD(T) (amplitudes to 1e-12 in
the energy and 1e-10 in the norm) with the qemicore job's frozen core;
CASSCF as mr_gradient.py finds it (lowest of the canonical window and four
rotations, polished to an orbital gradient below 1e-8), SC-NEVPT2 on it; the
targeted state average as sa_gradient.py finds it, state k's CASSCF
energy and its state-specific SC-NEVPT2. PySCF has no CASPT2.
"""

import json
import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy
import scipy
import pyscf
from pyscf import cc, mp, mrpt, scf

import sa_casscf as base
import mr_gradient as mg

FIELD = 2e-3


def in_field(mol, reference, field):
    mf = {"rhf": scf.RHF, "uhf": scf.UHF, "rohf": scf.ROHF}[reference](mol)
    h = mf.get_hcore()
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        r = mol.intor("int1e_r")
    perturbed = h + numpy.einsum("k,kij->ij", numpy.asarray(field), r)
    mf.get_hcore = lambda *args: perturbed
    return base.converge(mf)


def mp2(mf, spec):
    m = mp.MP2(mf, frozen=spec.get("frozen_core") or None)
    m.kernel()
    return float(m.e_tot)


def coupled(mf, spec, triples):
    c = cc.CCSD(mf, frozen=spec.get("frozen_core") or None)
    c.conv_tol = 1e-12
    c.conv_tol_normt = 1e-10
    c.max_cycle = 500
    c.kernel()
    assert c.converged
    return float(c.e_tot + (c.ccsd_t() if triples else 0.0))


def casscf(mf, spec):
    return float(mg.casscf(mf, spec["orbitals"], spec["electrons"]).e_tot)


def nevpt2(mf, spec):
    return mg.nevpt2_energy(mg.casscf(mf, spec["orbitals"], spec["electrons"]))


def sa_state(mf, spec, perturbed):
    import sa_gradient as sg
    _, C, states, _ = sg.sa_point(mf)
    k = spec["target"]
    if not perturbed:
        return states[k]
    import sa_nevpt2 as sn
    energies, corrections = sn.nevpt2_states(mf, sg.NO, sg.NELECAS, C, len(sg.WEIGHTS))
    return energies[k] + corrections[k]


METHODS = {
    "MP2": mp2,
    "CCSD": lambda mf, s: coupled(mf, s, False),
    "CCSD(T)": lambda mf, s: coupled(mf, s, True),
    "CASSCF": casscf,
    "NEVPT2": nevpt2,
    "SA-CASSCF": lambda mf, s: sa_state(mf, s, False),
    "SA-NEVPT2": lambda mf, s: sa_state(mf, s, True),
}


def dipole(build, reference, method, spec):
    mol = build()
    nuclear = numpy.einsum("i,ix->x", mol.atom_charges(), mol.atom_coords())
    mu = numpy.zeros(3)
    for k in range(3):
        values = []
        for sign in (1.0, -1.0):
            field = numpy.zeros(3)
            field[k] = sign * FIELD
            values.append(METHODS[method](in_field(mol, reference, field), spec))
        mu[k] = nuclear[k] - (values[0] - values[1]) / (2.0 * FIELD)
    energy = METHODS[method](in_field(mol, reference, numpy.zeros(3)), spec)
    return energy, [float(x) for x in mu]


def main():
    root, out = sys.argv[1], sys.argv[2]
    water = base.WATER
    nh = [["N", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 1.036]]]
    lih = [["Li", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 1.62]]]
    systems = [
        # label, atoms, spin, reference, job settings, methods
        ("water 6-31G", water, 0, "rhf", {"frozen_core": 1}, ["MP2", "CCSD", "CCSD(T)"]),
        ("water 6-31G CAS(4,4)", water, 0, "rhf", {"electrons": 4, "orbitals": 4, "frozen_core": 0},
         ["CASSCF", "NEVPT2"]),
        ("NH 6-31G", nh, 2, "uhf", {"frozen_core": 1}, ["MP2", "CCSD"]),
        ("NH 6-31G CAS(4,4)", nh, 2, "rohf", {"electrons": 4, "orbitals": 4, "frozen_core": 0},
         ["CASSCF"]),
        ("LiH 6-31G state 1", lih, 0, "rhf",
         {"electrons": 2, "orbitals": 2, "frozen_core": 0, "states": 2, "weights": [0.5, 0.5], "target": 1},
         ["SA-CASSCF", "SA-NEVPT2"]),
    ]
    records = []
    for label, atoms, spin, reference, spec, methods in systems:
        build = lambda: base.all_electron_molecule(root, "6-31G", atoms, 0, spin)
        results = []
        for method in methods:
            energy, mu = dipole(build, reference, method, spec)
            results.append({"method": method, "energy": energy, "dipole_au": mu})
        records.append({"label": label, "family": "6-31G", "atoms": atoms, "multiplicity": spin + 1,
                        "reference": reference, "job": spec, "results": results})
        print(label, json.dumps(results), flush=True)
    document = {
        "generator": "field_dipole.py with sa_casscf.py, sa_nevpt2.py, mr_gradient.py and sa_gradient.py (tests/fixtures/field-dipoles/README.md)",
        "date": date.today().isoformat(),
        "versions": {"pyscf": pyscf.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "python": sys.version.split()[0]},
        "units": {"coordinates": "angstrom", "energy": "hartree", "dipole": "e bohr"},
        "field_au": FIELD,
        "angstrom_to_bohr": base.ANGSTROM_TO_BOHR,
        "systems": records,
    }
    with open(out, "w") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
```
