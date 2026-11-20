# NEVPT2 on each state of a state-averaged CASSCF: PySCF references (`pyscf-reference.json`)

Reference values for `tests/tests/sa_mrpt_jobs.rs` (`NEVPT2` and
`ECP-NEVPT2` with `method.multireference.states`), written by **PySCF
2.13.0** (NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11, macOS), generated once,
offline, on **2026-11-07** from a local PySCF installation by the
script below, run beside `sa_casscf.py` (the script of
`tests/fixtures/sa-casscf/README.md`, unchanged), in a few minutes on one thread:

```sh
python -I sa_nevpt2.py <repo root> tests/fixtures/sa-nevpt2/pyscf-reference.json
```

No test runs Python. A second run on the generation date reproduced the file
byte for byte. Nothing in this directory came from any other program.

## What is computed

- **The state-averaged CASSCF point** of each case, found exactly as for
  `tests/fixtures/sa-casscf`: the same molecules, basis and ECP numbers
  (qemicore's own), SCF, spin-pure state solver (`fix_spin_`), PySCF's
  `state_average_` CASSCF from the reference orbitals and six rotations of
  them, the lowest point kept, tightened by PySCF to 1e-9 and polished by
  exact-CI Newton steps (`gradient_norm`, at most 1.0e-9 here). The cases
  repeat that fixture's water (two and three singlets), SrH (²Σ⁺ and both ²Π
  components) and NaH, and the averaged energies (`casscf_energy`) are its
  energies.
- **NEVPT2 on each state**: a CASCI with the same solver in the polished
  orbitals gives the states (`state_energies`, equal to the CASSCF's states
  within 1e-10, which the script asserts), and PySCF's
  `mrpt.NEVPT(casci, root = k)` corrects state `k` (`nevpt2_corrections`):
  strongly contracted NEVPT2 with the core and virtual orbitals canonicalised
  by the Fock matrix of state `k`'s own density and Dyall's Hamiltonian built
  from it — state-specific NEVPT2 in the averaged orbitals, which is what
  qemicore's `mrpt::run_states` computes. `nevpt2_totals` are the sums and
  `nevpt2_average` their weighted average.
- **No frozen core**: PySCF's NEVPT2 has none, and the jobs name
  `method.frozen_core = "none"`.
- **SrH's ²Π components** are corrected to one energy (they differ by
  5e-13): any real combination of the two is a rotation of one about the
  bond.

PySCF has no CASPT2, so nothing here is a CASPT2 reference.

## Provenance and licence scope

The basis and ECP numbers are the repository's vendored Basis Set Exchange
6-31G, def2 and LANL2DZ data (BSD-3-Clause, `data/basis/LICENSE.BSE`); the
energies are PySCF's output (PySCF is Apache-2.0). They are test-only records
and certify no physical accuracy.

## Script

```python
"""Strongly contracted NEVPT2 on each state of a state-averaged CASSCF:
reference values for qemicore's tests/tests/sa_casscf_jobs.rs (NEVPT2 and
ECP-NEVPT2 with method.multireference.states), from PySCF.

Run once, offline, beside sa_casscf.py (tests/fixtures/sa-casscf/README.md):

    python -I sa_nevpt2.py <repo root> <output .json path>

The state-averaged CASSCF point of each case is found exactly as
sa_casscf.py finds it (the same molecules, SCF, spin-pure state solver,
seven starts, lowest point, PySCF tightening and exact-CI polish). In those
orbitals a CASCI with the same solver gives the states, and PySCF's
mrpt.NEVPT(casci, root=k) corrects state k: it canonicalises the core and
virtual orbitals with the Fock matrix of state k's own density and builds
Dyall's Hamiltonian from it (state-specific NEVPT2 in the averaged
orbitals). PySCF's NEVPT2 has no frozen core; neither do these jobs.
"""

import json
import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy
import scipy
import pyscf
from pyscf import mcscf, mrpt, scf

import sa_casscf as base


def sa_point(mf, case):
    """sa_casscf.sa_casscf, returning the polished orbitals as well."""
    ne, no, weights = case["electrons"], case["orbitals"], case["weights"]
    spin = mf.mol.spin
    nelecas = ((ne + spin) // 2, (ne - spin) // 2)
    total = sum(weights)
    weights = [w / total for w in weights]
    step = case.get("max_stepsize")
    runs = [("reference", base.pyscf_sa(mf, no, nelecas, weights, mf.mo_coeff, step))]
    for seed in range(base.STARTS):
        runs.append((seed, base.pyscf_sa(mf, no, nelecas, weights, base.kicked(mf.mo_coeff, seed),
                                         step if step is not None else 0.05)))
    converged = [(mc.e_tot, origin, mc) for origin, mc in runs if mc.converged]
    lowest, origin, mc = min(converged, key=lambda item: item[0])
    tight = base.pyscf_sa(mf, no, nelecas, weights, mc.mo_coeff,
                          step if step is not None else 0.05, 1e-9)
    assert abs(tight.e_tot - lowest) < 1e-8, (tight.e_tot, lowest)
    e, _, spins, C, norm, _ = base.sa_polish(mf, no, nelecas, tight.mo_coeff, weights)
    return nelecas, weights, C, [float(x) for x in e], float(norm)


def nevpt2_states(mf, no, nelecas, C, count):
    """SC-NEVPT2 of each of the `count` lowest states of the molecule's spin
    in orbitals C, by PySCF's state-specific NEVPT2."""
    ci = mcscf.CASCI(mf, no, nelecas)
    ci.fcisolver = base.spin_solver(mf.mol, count, base.target_spin(mf.mol))
    ci.verbose = 0
    energies = [float(x) for x in numpy.atleast_1d(ci.kernel(C)[0])]
    corrections = []
    for root in range(count):
        nevpt = mrpt.NEVPT(ci, root=root)
        nevpt.verbose = 0
        corrections.append(float(nevpt.kernel()))
    return energies, corrections


def case(ne, no, weights, max_stepsize=None):
    out = {"method": "sa-nevpt2", "electrons": ne, "orbitals": no, "weights": weights,
           "selection": "window", "frozen_core": 0}
    if max_stepsize is not None:
        out["max_stepsize"] = max_stepsize
    return out


SYSTEMS = [
    ("water 6-31G", "6-31G", base.WATER, 0, 1, "rhf", [case(4, 4, [1, 1]), case(4, 4, [1, 1, 1])]),
    ("SrH def2-SVP", "def2-SVP", "SrH ROHF def2-SVP", 0, 2, "rohf",
     [case(3, 4, [1, 1, 1], max_stepsize=0.01)]),
    ("NaH LANL2DZ+6-31G", "LANL2DZ+6-31G", [["Na", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 1.887]]], 0, 1,
     "rhf", [case(2, 2, [1, 1])]),
]


def main():
    root, out = sys.argv[1], sys.argv[2]
    pairs = {f: base.pair(root, f) for f in ("def2-SVP",)}
    fixture = json.load(open(f"{root}/tests/fixtures/def2-ecp/pyscf-reference.json"))
    geometry = {s["label"]: s for s in fixture["systems"]}
    records = []
    for label, family, atoms, charge, multiplicity, reference, cases in SYSTEMS:
        if isinstance(atoms, str):
            atoms = [[s, list(r)] for s, r in geometry[atoms]["atoms"]]
        if family.startswith("LANL2DZ"):
            mol = base.lanl2dz_molecule(root, atoms, charge, multiplicity - 1)
        elif family.startswith("def2"):
            mol = base.molecule(pairs, family, atoms, charge, multiplicity - 1)
        else:
            mol = base.all_electron_molecule(root, family, atoms, charge, multiplicity - 1)
        mf = base.converge({"rhf": scf.RHF, "rohf": scf.ROHF}[reference](mol))
        results = []
        for c in cases:
            nelecas, weights, C, sa_states, norm = sa_point(mf, c)
            energies, corrections = nevpt2_states(mf, c["orbitals"], nelecas, C, len(weights))
            # The CASCI in the polished orbitals is the averaged CASSCF's
            # states.
            assert max(abs(a - b) for a, b in zip(energies, sa_states)) < 1e-10
            totals = [e + x for e, x in zip(energies, corrections)]
            record = {k: v for k, v in c.items() if k != "max_stepsize"}
            record.update({
                "weights_normalised": weights,
                "gradient_norm": norm,
                "casscf_energy": float(sum(w * e for w, e in zip(weights, energies))),
                "state_energies": energies,
                "nevpt2_corrections": corrections,
                "nevpt2_totals": totals,
                "nevpt2_average": float(sum(w * t for w, t in zip(weights, totals))),
            })
            results.append(record)
        records.append({
            "label": label, "family": family, "reference": reference, "atoms": atoms,
            "charge": charge, "multiplicity": multiplicity, "nao": int(mol.nao),
            "scf_energy": float(mf.e_tot), "nuclear_repulsion": float(mol.energy_nuc()),
            "cases": results,
        })
        print(label, json.dumps(results))
    document = {
        "generator": "sa_nevpt2.py with sa_casscf.py (tests/fixtures/sa-nevpt2/README.md)",
        "date": date.today().isoformat(),
        "versions": {"pyscf": pyscf.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "python": sys.version.split()[0]},
        "units": {"coordinates": "angstrom", "energy": "hartree"},
        "angstrom_to_bohr": base.ANGSTROM_TO_BOHR,
        "systems": records,
    }
    with open(out, "w") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
```
