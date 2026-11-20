# Finite-field polarizabilities and vibrational intensities of correlated energies: PySCF references (`pyscf-reference.json`)

Reference values for `tests/tests/field_spectra.rs` (`task.prop =
"polarizability"` on MP2, CCSD, CASSCF and NEVPT2, and the IR intensities and
Raman activities of numerical MP2 and CASSCF frequencies), written by
**PySCF 2.13.0** (NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11, macOS),
generated once, offline, on **2026-11-07** from a local PySCF
installation by the script below, run beside `sa_casscf.py`,
`mr_gradient.py` and `field_dipole.py` (the scripts of
`tests/fixtures/sa-casscf`, `mr-derivatives` and `field-dipoles`,
unchanged), in under an hour on one thread:

```sh
python -I field_spectra.py <repo root> tests/fixtures/field-spectra/pyscf-reference.json
```

No test runs Python. A second run on the generation date reproduced the file
byte for byte. Nothing in this directory came from any other program.

## What is computed

- Every energy is `field_dipole.py`'s field energy at `F = 5e-3` au: PySCF's
  total with `F·⟨μ|r_k|ν⟩` (origin at the coordinate origin) in its core
  Hamiltonian, the reference re-converged from the core guess in the field
  and the method re-run on it (the qemicore jobs name `engine.field = 5e-3`).
- **Polarizabilities** (`polarizabilities`): second central differences of
  the energy, `α_kk = −(E(+F e_k) + E(−F e_k) − 2E(0)) / F²` and
  `α_kl = −(E(+,+) − E(+,−) − E(−,+) + E(−,−)) / 4F²`, on qemicore's 6-31G
  numbers: water MP2 and CCSD (O 1s frozen), water CASSCF and SC-NEVPT2 in
  the (4,4) window, the NH ³Σ⁻ triplet UMP2 (N 1s frozen).
- **IR intensity and Raman activity of a diatomic's stretch**
  (`vibrational`): HF MP2/6-31G at its minimum (found here, as
  `mr_gradient.py` finds one) and LiH CASSCF(2,2)/6-31G at the minimum of
  `tests/fixtures/mr-derivatives`. The field dipole (`μ_nuclear − dE/dF`)
  and field polarizability at `r ± h_r`, `h_r = s (m1 + m2)/√(m1² + m2²)`
  the bond change of qemicore's Cartesian-normalised mode step
  `s = 0.01` bohr, masses `COMMON_ISOTOPE_MASSES` (`masses_u`; the jobs pass
  them as `engine.thermo.masses_u`); `d/dQ = (d/dr)/√μ_red` with `μ_red` in
  electron masses; intensity `KM_MOL_PER_AU_IR |dμ/dQ|²`, activity
  `(45 a′² + 7 γ′²) ANGSTROM4_U_PER_AU_RAMAN`, the constants of
  `qemicore_common::units` restated in the script.

## Provenance and licence scope

The basis numbers are the repository's vendored Basis Set Exchange 6-31G
data (BSD-3-Clause, `data/basis/LICENSE.BSE`); the numbers are PySCF's
output (PySCF is Apache-2.0). They are test-only records and certify no
physical accuracy.

## Script

```python
"""Finite-field polarizabilities, IR intensities and Raman activities of
correlated and multireference energies: reference values for qemicore's
tests/tests/field_spectra.rs, from PySCF.

Run once, offline, beside sa_casscf.py, mr_gradient.py and field_dipole.py
(tests/fixtures/sa-casscf, mr-derivatives and field-dipoles):

    python -I field_spectra.py <repo root> <output .json path>

Every field energy is field_dipole.py's: PySCF's total energy with
F * <mu|r_k|nu> (origin at the coordinate origin) in its core Hamiltonian,
the reference re-converged from the core guess in the field and the method
re-run on it, at F = 5e-3 au (the qemicore jobs name engine.field = 5e-3).

- Polarizability: second central differences of the energy,
  alpha_kk = -(E(+F e_k) + E(-F e_k) - 2 E(0)) / F^2 and
  alpha_kl = -(E(+,+) - E(+,-) - E(-,+) + E(-,-)) / 4F^2 (nineteen energies).
- IR intensity and Raman activity of a diatomic's stretch at its minimum
  (mr_gradient.py's: the bond length where PySCF's analytic gradient
  vanishes): the field dipole (mu_nuclear - dE/dF, six energies) and the
  field polarizability at r +- h_r, where h_r = s (m1 + m2) / sqrt(m1^2 + m2^2)
  is the bond change of qemicore's Cartesian-normalised mode step s
  (engine.ir_step = engine.raman_step = 0.01 bohr) and the masses are
  pyscf.data.elements.COMMON_ISOTOPE_MASSES (the jobs pass them as
  engine.thermo.masses_u). The normal-coordinate derivative is
  d/dQ = (d/dr) / sqrt(mu_red), mu_red = m1 m2 / (m1 + m2) in electron
  masses (CODATA 2018 1822.888486209 per u); the intensity is
  KM_MOL_PER_AU_IR |dmu/dQ|^2 and the activity (45 a'^2 + 7 gamma'^2)
  ANGSTROM4_U_PER_AU_RAMAN, qemicore_common::units' constants restated
  below.
"""

import json
import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy
import scipy
import pyscf
from pyscf.data import elements

import sa_casscf as base
import mr_gradient as mg
import field_dipole as fd

FIELD = 5e-3
STEP = 1e-2
ELECTRON_MASSES_PER_U = 1822.888486209
BOHR_PER_ANGSTROM = 1.0 / 0.529177210903
ANGSTROM4_U_PER_AU_RAMAN = ELECTRON_MASSES_PER_U / BOHR_PER_ANGSTROM ** 4
KILOGRAMS_PER_ELECTRON_MASS = 9.1093837015e-31
KM_MOL_PER_AU_IR = (6.02214076e23 * 1.602176634e-19 * 1.602176634e-19
                    / (12.0 * 8.8541878128e-12 * 299792458.0 ** 2
                       * KILOGRAMS_PER_ELECTRON_MASS * 1000.0))


def energy_at(build, reference, method, spec, field):
    return fd.METHODS[method](fd.in_field(build(), reference, numpy.asarray(field)), spec)


def polarizability(build, reference, method, spec):
    def at(pairs):
        f = numpy.zeros(3)
        for k, sign in pairs:
            f[k] = sign * FIELD
        return energy_at(build, reference, method, spec, f)
    centre = at([])
    alpha = numpy.zeros((3, 3))
    for k in range(3):
        alpha[k, k] = -(at([(k, 1.0)]) + at([(k, -1.0)]) - 2.0 * centre) / FIELD ** 2
    for k in range(3):
        for l in range(k + 1, 3):
            value = -(at([(k, 1.0), (l, 1.0)]) - at([(k, 1.0), (l, -1.0)])
                      - at([(k, -1.0), (l, 1.0)]) + at([(k, -1.0), (l, -1.0)])) / (4.0 * FIELD ** 2)
            alpha[k, l] = alpha[l, k] = value
    return centre, alpha


def dipole(build, reference, method, spec):
    mol = build()
    nuclear = numpy.einsum("i,ix->x", mol.atom_charges(), mol.atom_coords())
    mu = numpy.zeros(3)
    for k in range(3):
        f = numpy.zeros(3)
        f[k] = FIELD
        mu[k] = nuclear[k] - (energy_at(build, reference, method, spec, f)
                              - energy_at(build, reference, method, spec, -f)) / (2.0 * FIELD)
    return mu


def invariants(a):
    mean = numpy.trace(a) / 3.0
    gamma2 = 0.5 * ((a[0, 0] - a[1, 1]) ** 2 + (a[0, 0] - a[2, 2]) ** 2 + (a[1, 1] - a[2, 2]) ** 2) \
        + 3.0 * (a[0, 1] ** 2 + a[0, 2] ** 2 + a[1, 2] ** 2)
    return (45.0 * mean ** 2 + 7.0 * gamma2) * ANGSTROM4_U_PER_AU_RAMAN


def spectra(builder, atoms, reference, method, spec):
    """IR intensity and Raman activity of the stretch of a diatomic with atom
    0 at the origin and atom 1 on +z (angstrom)."""
    m = [elements.COMMON_ISOTOPE_MASSES[elements.charge(s)] for s, _ in atoms]
    h_r = STEP * (m[0] + m[1]) / numpy.hypot(m[0], m[1])  # bohr
    reduced = m[0] * m[1] / (m[0] + m[1]) * ELECTRON_MASSES_PER_U
    r = atoms[1][1][2]
    def at(dr):
        moved = [[atoms[0][0], [0.0, 0.0, 0.0]], [atoms[1][0], [0.0, 0.0, r + dr / base.ANGSTROM_TO_BOHR]]]
        build = lambda: builder(moved)
        return dipole(build, reference, method, spec), polarizability(build, reference, method, spec)[1]
    (mu_p, a_p), (mu_m, a_m) = at(h_r), at(-h_r)
    dmu = (mu_p - mu_m) / (2.0 * h_r) / numpy.sqrt(reduced)
    da = (a_p - a_m) / (2.0 * h_r) / numpy.sqrt(reduced)
    return {"masses_u": [float(x) for x in m],
            "ir_intensity_km_mol": float(KM_MOL_PER_AU_IR * numpy.dot(dmu, dmu)),
            "raman_activity_angstrom4_u": float(invariants(da)),
            "dipole_derivative_au": [float(x) for x in dmu]}


def main():
    root, out = sys.argv[1], sys.argv[2]
    stationary = {p["label"]: p for p in json.load(open(
        f"{root}/tests/fixtures/mr-derivatives/pyscf-reference.json"))["stationary_points"]}
    water = base.WATER
    nh = [["N", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 1.036]]]
    polar = [
        ("water 6-31G", water, 0, "rhf", {"frozen_core": 1}, ["MP2", "CCSD"]),
        ("water 6-31G CAS(4,4)", water, 0, "rhf", {"electrons": 4, "orbitals": 4, "frozen_core": 0},
         ["CASSCF", "NEVPT2"]),
        ("NH 6-31G", nh, 2, "uhf", {"frozen_core": 1}, ["MP2"]),
    ]
    records = []
    for label, atoms, spin, reference, spec, methods in polar:
        build = lambda: base.all_electron_molecule(root, "6-31G", atoms, 0, spin)
        results = []
        for method in methods:
            energy, alpha = polarizability(build, reference, method, spec)
            results.append({"method": method, "energy": float(energy),
                            "polarizability_au": [[float(x) for x in row] for row in alpha]})
        records.append({"label": label, "family": "6-31G", "atoms": atoms, "multiplicity": spin + 1,
                        "reference": reference, "job": spec, "results": results})
        print(label, json.dumps(results), flush=True)
    # The diatomic minima: LiH CASSCF(2,2) from mr-derivatives, and HF MP2
    # found here as mr_gradient.py finds one.
    lih = stationary["LiH 6-31G"]["minimum"]
    hf_system = mg.System(lambda a: base.all_electron_molecule(root, "6-31G", a),
                          [["F", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 0.93]]], "rhf")
    hf, hf_energy, _ = mg.optimise(hf_system, mg.mp2_gradient(1))
    vibrational = []
    for label, atoms, method, spec in [
        ("HF 6-31G MP2", hf, "MP2", {"frozen_core": 1}),
        ("LiH 6-31G CASSCF", lih, "CASSCF", {"electrons": 2, "orbitals": 2, "frozen_core": 0}),
    ]:
        builder = lambda a: base.all_electron_molecule(root, "6-31G", a)
        record = {"label": label, "family": "6-31G", "method": method, "atoms": atoms,
                  "multiplicity": 1, "job": spec, "step": STEP}
        record.update(spectra(builder, atoms, "rhf", method, spec))
        vibrational.append(record)
        print(json.dumps(record), flush=True)
    document = {
        "generator": "field_spectra.py with sa_casscf.py, mr_gradient.py and field_dipole.py (tests/fixtures/field-spectra/README.md)",
        "date": date.today().isoformat(),
        "versions": {"pyscf": pyscf.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "python": sys.version.split()[0]},
        "units": {"coordinates": "angstrom", "energy": "hartree", "polarizability": "e^2 bohr^2 / hartree",
                  "ir": "km/mol", "raman": "angstrom^4/u"},
        "field_au": FIELD,
        "angstrom_to_bohr": base.ANGSTROM_TO_BOHR,
        "polarizabilities": records,
        "vibrational": vibrational,
    }
    with open(out, "w") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
```
