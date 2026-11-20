# Finite-field properties of correlated energies on ECP references: PySCF references (`pyscf-reference.json`)

Reference values for `tests/tests/ecp_field_properties.rs` (`task.prop =
"dipole"` and `"polarizability"` on `ECP-MP2`, `ECP-CCSD`, `ECP-CASSCF` and
`ECP-NEVPT2`, and the IR intensity and Raman activity of a numerical `ECP-MP2`
frequency job), written by **PySCF 2.13.0** (NumPy 2.4.5, SciPy 1.17.1,
Python 3.13.11, macOS), generated once, offline, on **2026-11-07** from a
local PySCF installation by the script below, run beside
`sa_casscf.py`, `mr_gradient.py`, `field_dipole.py` and `field_spectra.py`
(the scripts of `tests/fixtures/sa-casscf`, `mr-derivatives`,
`field-dipoles` and `field-spectra`, unchanged), in under an hour on one
thread:

```sh
python -I ecp_field.py <repo root> tests/fixtures/ecp-field/pyscf-reference.json
```

No test runs Python. A second run on the generation date reproduced the file
byte for byte. Nothing in this directory came from any other program.

## What is computed

- PySCF is fed qemicore's own def2-SVP and LANL2DZ numbers. Every energy is
  `field_dipole.py`'s field energy at `F = 5e-3` au (the jobs name
  `engine.field = 5e-3`): PySCF's ECP core Hamiltonian plus `F·⟨μ|r_k|ν⟩`
  (origin at the coordinate origin), the SCF re-converged from the core
  guess in the field and the method re-run on it.
- The nuclear dipole is `Σ Z_eff R` with PySCF's ECP-reduced charges
  (`mol.atom_charges()`): the effective ions are point charges in the field,
  as in qemicore's model, whose field enters the model attraction and the
  effective-ion repulsion.
- **Systems**: HI on def2-SVP (MP2 dipole and polarizability, CCSD dipole,
  the iodine frozen core 4), AgH on def2-SVP (CASSCF and SC-NEVPT2 dipoles,
  (2,2), no frozen core), NaH at 1.887 Å on LANL2DZ+6-31G (MP2 dipole and
  polarizability; CASSCF (2,2) dipole) and the SrH doublet on def2-SVP (UMP2
  dipole), at the geometries of `tests/fixtures/ecp-corr-gradient`.
- **Vibrational**: the IR intensity and Raman activity of the HI ECP-MP2
  stretch at the minimum of `tests/fixtures/mr-derivatives`, exactly as
  `field_spectra.py` takes them (mode step 0.01 bohr, `COMMON_ISOTOPE_MASSES`).

## Provenance and licence scope

The basis and ECP numbers are the repository's vendored Basis Set Exchange
def2, 6-31G and LANL2DZ data (BSD-3-Clause, `data/basis/LICENSE.BSE`); the
numbers are PySCF's output (PySCF is Apache-2.0). They are test-only records
and certify no physical accuracy.

## Script

```python
"""Finite-field dipoles, polarizabilities and vibrational intensities of
correlated and multireference energies on ECP references: reference values
for qemicore's tests/tests/ecp_field_properties.rs, from PySCF.

Run once, offline, beside sa_casscf.py, mr_gradient.py, field_dipole.py and
field_spectra.py (tests/fixtures/sa-casscf, mr-derivatives, field-dipoles and
field-spectra):

    python -I ecp_field.py <repo root> <output .json path>

PySCF is fed qemicore's own def2 and LANL2DZ numbers (sa_casscf.py's
readers). Every energy is field_dipole.py's field energy at F = 5e-3 au: the
ECP core Hamiltonian plus F <mu|r_k|nu> (origin at the coordinate origin),
the SCF re-converged from the core guess in the field and the method re-run
on it. The nuclear dipole is sum Z_eff R with PySCF's ECP-reduced charges
(mol.atom_charges()): the effective ions are point charges in the field, as
in qemicore's model. Dipoles: mu_nuclear - dE/dF; polarizabilities: second
differences (nineteen energies); the IR intensity and Raman activity of a
diatomic's stretch exactly as field_spectra.py takes them, at the HI
ECP-MP2 minimum of tests/fixtures/mr-derivatives.
"""

import json
import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy
import scipy
import pyscf

import sa_casscf as base
import field_dipole as fd
import field_spectra as fs

fs.FIELD = 5e-3
fd.FIELD = 5e-3


def main():
    root, out = sys.argv[1], sys.argv[2]
    pairs = {"def2-SVP": base.pair(root, "def2-SVP")}
    gradient = json.load(open(f"{root}/tests/fixtures/ecp-corr-gradient/pyscf-reference.json"))
    geometry = {s["label"]: [[a, list(r)] for a, r in s["atoms"]] for s in gradient["systems"]}
    nah = [["Na", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 1.887]]]
    def2 = lambda atoms, spin=0: (lambda: base.molecule(pairs, "def2-SVP", atoms, 0, spin))
    lanl2dz = lambda atoms: (lambda: base.lanl2dz_molecule(root, atoms))
    systems = [
        # label, family, builder, atoms, multiplicity, reference, job, [(method, properties)]
        ("HI def2-SVP", "def2-SVP", def2(geometry["HI def2-SVP"]), geometry["HI def2-SVP"], 1, "rhf",
         {"frozen_core": 4}, [("MP2", ["dipole", "polarizability"]), ("CCSD", ["dipole"])]),
        ("AgH def2-SVP", "def2-SVP", def2(geometry["AgH def2-SVP"]), geometry["AgH def2-SVP"], 1, "rhf",
         {"electrons": 2, "orbitals": 2, "frozen_core": 0}, [("CASSCF", ["dipole"]), ("NEVPT2", ["dipole"])]),
        ("NaH LANL2DZ+6-31G", "LANL2DZ+6-31G", lanl2dz(nah), nah, 1, "rhf", {"frozen_core": 0},
         [("MP2", ["dipole", "polarizability"])]),
        ("NaH LANL2DZ+6-31G CAS(2,2)", "LANL2DZ+6-31G", lanl2dz(nah), nah, 1, "rhf",
         {"electrons": 2, "orbitals": 2, "frozen_core": 0}, [("CASSCF", ["dipole"])]),
        ("SrH def2-SVP", "def2-SVP", def2(geometry["SrH def2-SVP"], 1), geometry["SrH def2-SVP"], 2, "uhf",
         {"frozen_core": 0}, [("MP2", ["dipole"])]),
    ]
    records = []
    for label, family, build, atoms, multiplicity, reference, spec, methods in systems:
        results = []
        for method, properties in methods:
            record = {"method": method}
            for prop in properties:
                if prop == "dipole":
                    energy, mu = fd.dipole(build, reference, method, spec)
                    record["energy"] = energy
                    record["dipole_au"] = mu
                else:
                    energy, alpha = fs.polarizability(build, reference, method, spec)
                    record["energy"] = float(energy)
                    record["polarizability_au"] = [[float(x) for x in row] for row in alpha]
            results.append(record)
        records.append({"label": label, "family": family, "atoms": atoms, "multiplicity": multiplicity,
                        "reference": reference, "job": spec, "results": results})
        print(label, json.dumps(results), flush=True)
    stationary = {p["label"]: p for p in json.load(open(
        f"{root}/tests/fixtures/mr-derivatives/pyscf-reference.json"))["stationary_points"]}
    hi = stationary["HI def2-SVP MP2"]["minimum"]
    builder = lambda a: base.molecule(pairs, "def2-SVP", a)
    vibrational = {"label": "HI def2-SVP MP2", "family": "def2-SVP", "method": "MP2", "atoms": hi,
                   "multiplicity": 1, "job": {"frozen_core": 4}, "step": fs.STEP}
    vibrational.update(fs.spectra(builder, hi, "rhf", "MP2", {"frozen_core": 4}))
    print(json.dumps(vibrational), flush=True)
    document = {
        "generator": "ecp_field.py with sa_casscf.py, mr_gradient.py, field_dipole.py and field_spectra.py (tests/fixtures/ecp-field/README.md)",
        "date": date.today().isoformat(),
        "versions": {"pyscf": pyscf.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "python": sys.version.split()[0]},
        "units": {"coordinates": "angstrom", "energy": "hartree", "dipole": "e bohr",
                  "polarizability": "e^2 bohr^2 / hartree", "ir": "km/mol", "raman": "angstrom^4/u"},
        "field_au": 5e-3,
        "angstrom_to_bohr": base.ANGSTROM_TO_BOHR,
        "systems": records,
        "vibrational": [vibrational],
    }
    with open(out, "w") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
```
