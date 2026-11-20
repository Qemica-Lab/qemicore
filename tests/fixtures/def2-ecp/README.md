# def2 + def2-ECP reference energies and gradients (`pyscf-reference.json`)

Reference values for `tests/tests/def2_ecp_jobs.rs`, written by **PySCF
2.13.0** (libcint and PySCF's ECP code as bundled; NumPy 2.4.5, SciPy 1.17.1,
Python 3.13.11, macOS), generated once, offline, on **2026-10-25** from a
local PySCF installation by the script below:

```sh
python -I def2_ecp.py <repo root> tests/fixtures/def2-ecp/pyscf-reference.json
```

No test runs Python. Re-running the script reproduces the file byte for byte
(checked on the generation date). Nothing in this directory came from any
other program.

## Inputs

- **Basis sets and potentials are qemicore's own.** The script parses
  `data/basis/def2-svp.qbas` / `def2-tzvp.qbas` (all-electron H–Kr),
  `data/ecp/def2-*-valence.qbas` (valence orbitals, Z ≥ 37) and
  `data/ecp/def2-*.qecp` (the def2 ECP: local part as PySCF's `ul` channel,
  the delta-from-local channels as PySCF's semilocal channels, actual radial
  power `p` at PySCF's index `p + 2`). Spherical harmonics throughout. Before
  writing anything the script checks that the parsed pair gives the same HI
  RHF energy as PySCF's built-in `def2-svp` basis and ECP (they agree to
  below 1e-10 Eh; the file records the difference).
- **Geometries** are the Å values in the JSON (rotated by one fixed generic
  rotation so no bond lies on an axis), handed to PySCF in bohr with
  qemicore's CODATA 2018 factor (`0.529177210903`). The tests send the same Å
  values through an XYZ job.
- Every SCF starts from PySCF's core guess (`init_guess = "1e"`, the guess of
  qemicore's ECP route), is converged to 1e-12 in the energy and 1e-9 in the
  orbital gradient, and passes PySCF's internal stability analysis. UHF
  records `<S^2>`. Gradients are PySCF's analytic ECP gradients
  (`mf.nuc_grad_method()`), in Eh/bohr.

## Cases

RHF def2-SVP: HI, AgH, Xe, AuH, PbH4 (Td, five atoms), Rn, CsH; RHF
def2-TZVP: HI; UHF/ROHF def2-SVP: Rb, Ag, Au atoms (s¹ doublets), PbH3
(pyramidal radical, UHF), SrH (σ radical, UHF and ROHF). Gradients: HI, CsH
(RHF) and SrH (UHF, ROHF) — the systems inside qemicore's dual-number
gradient domain (s/p/d shells, at most 32 AOs); PbH3 (41 AOs) and the Ag/Au
systems (f shells) are energies only. (Since 2026-10-26 qemicore's def2
gradients no longer have that domain; the gradients past it are validated
against `tests/fixtures/def2-ecp-opt`.)

## Provenance and licence scope

The basis and ECP numbers are the repository's vendored Basis Set Exchange
def2 data (BSD-3-Clause, `data/basis/LICENSE.BSE`); the energies and
gradients are PySCF's output (PySCF is Apache-2.0). They are test-only
records and certify no physical accuracy.

## Script

```python
"""def2-SVP / def2-TZVP with the def2 ECP: reference energies and gradients for
qemicore's tests/tests/def2_ecp_jobs.rs, from PySCF.

Run once, offline:  python -I def2_ecp.py <repo root> <output .json path>

PySCF is fed qemicore's own numbers: the all-electron H-Kr orbitals from
data/basis/def2-*.qbas, the valence orbitals of Z >= 37 from
data/ecp/def2-*-valence.qbas and their potentials from data/ecp/def2-*.qecp
(local part as PySCF's `ul` channel, the delta-from-local channels as PySCF's
semilocal channels, actual radial power p at PySCF index p + 2). The script
checks the parsed pair against PySCF's own def2 data on HI before it writes
anything. Coordinates go to PySCF in bohr, converted from the angstrom
geometries below with qemicore's CODATA 2018 factor (0.529177210903).

Every SCF starts from PySCF's core guess (qemicore's ECP route has no other),
is converged to 1e-12 in the energy and 1e-9 in the orbital gradient and is
checked internally stable; UHF records <S^2>.
"""

import json
import sys
from datetime import date

import numpy
import scipy
import pyscf
from pyscf import gto, scf

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903
L = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}

def read_qbas(path):
    basis, symbol, shell, left = {}, None, None, 0
    for raw in open(path):
        words = raw.split()
        if not words or words[0].startswith("#"):
            continue
        if left:
            shell.append([float(words[0]), float(words[1])])
            left -= 1
            continue
        if words[0] == "harmonic":
            assert words[1] == "spherical"
        elif words[0] == "element":
            symbol = words[1]
            basis[symbol] = []
        elif words[0] == "shell":
            shell = [L[words[1]]]
            basis[symbol].append(shell)
            left = int(words[2])
    return basis


def read_qecp(path):
    ecp, z, block, left = {}, None, None, 0
    for raw in open(path):
        words = raw.split()
        if not words:
            continue
        if left:
            power, exponent, coefficient = int(words[0]), float(words[1]), float(words[2])
            block[1][power + 2].append([exponent, coefficient])
            left -= 1
            continue
        if words[0] == "element":
            z = int(words[1])
            ecp[z] = [int(words[2]), []]
        elif words[0] == "local":
            block = [-1, [[] for _ in range(7)]]
            ecp[z][1].append(block)
            left = int(words[1])
        elif words[0] == "channel":
            block = [int(words[1]), [[] for _ in range(7)]]
            ecp[z][1].append(block)
            left = int(words[2])
    return ecp


def pair(root, family):
    lower = family.lower()
    light = read_qbas(f"{root}/data/basis/{lower}.qbas")
    heavy = read_qbas(f"{root}/data/ecp/{lower}-valence.qbas")
    ecp = read_qecp(f"{root}/data/ecp/{lower}.qecp")
    return light, heavy, ecp


def molecule(pairs, family, atoms, charge=0, spin=0):
    light, heavy, ecp = pairs[family]
    symbols = sorted({s for s, _ in atoms})
    basis, ecps = {}, {}
    for s in symbols:
        z = gto.charge(s)
        if z <= 36:
            basis[s] = light[s]
        else:
            basis[s] = heavy[s]
            ecps[s] = ecp[z]
    return gto.M(
        atom=[[s, [x * ANGSTROM_TO_BOHR for x in r]] for s, r in atoms],
        unit="Bohr", basis=basis, ecp=ecps, cart=False,
        charge=charge, spin=spin, verbose=0,
    )


def stable(mf):
    for _ in range(5):
        mo, _, internal, _ = mf.stability(internal=True, external=False, return_status=True)
        if internal:
            return True
        mf.kernel(dm0=mf.make_rdm1(mo, mf.mo_occ))
    return False


def converge(mf):
    mf.init_guess = "1e"
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 500
    mf.kernel()
    assert mf.converged
    assert stable(mf)
    assert mf.converged
    return mf


def rot(v):
    a, b, c = 0.37, -0.81, 1.23
    rx = numpy.array([[1, 0, 0], [0, numpy.cos(a), -numpy.sin(a)], [0, numpy.sin(a), numpy.cos(a)]])
    ry = numpy.array([[numpy.cos(b), 0, numpy.sin(b)], [0, 1, 0], [-numpy.sin(b), 0, numpy.cos(b)]])
    rz = numpy.array([[numpy.cos(c), -numpy.sin(c), 0], [numpy.sin(c), numpy.cos(c), 0], [0, 0, 1]])
    return [float(x) for x in rz @ ry @ rx @ numpy.asarray(v, dtype=float)]


def tetra(r):
    s = r / numpy.sqrt(3.0)
    return [[s, s, s], [-s, -s, s], [-s, s, -s], [s, -s, -s]]


def rotated(atoms):
    return [[s, rot(p)] for s, p in atoms]


# label, family, method, atoms (Angstrom, already rotated), charge, multiplicity, gradient?
SYSTEMS = [
    ("HI RHF def2-SVP", "def2-SVP", "rhf", rotated([("H", [0, 0, 0]), ("I", [0, 0, 1.609])]), 0, 1, True),
    ("AgH RHF def2-SVP", "def2-SVP", "rhf", rotated([("Ag", [0, 0, 0]), ("H", [0, 0, 1.618])]), 0, 1, False),
    ("Xe RHF def2-SVP", "def2-SVP", "rhf", [("Xe", [0.0, 0.0, 0.0])], 0, 1, False),
    ("AuH RHF def2-SVP", "def2-SVP", "rhf", rotated([("Au", [0, 0, 0]), ("H", [0, 0, 1.524])]), 0, 1, False),
    ("PbH4 RHF def2-SVP", "def2-SVP", "rhf", rotated([("Pb", [0, 0, 0])] + [("H", p) for p in tetra(1.75)]), 0, 1, False),
    ("Rn RHF def2-SVP", "def2-SVP", "rhf", [("Rn", [0.0, 0.0, 0.0])], 0, 1, False),
    ("HI RHF def2-TZVP", "def2-TZVP", "rhf", rotated([("H", [0, 0, 0]), ("I", [0, 0, 1.609])]), 0, 1, False),
    ("CsH RHF def2-SVP", "def2-SVP", "rhf", rotated([("Cs", [0, 0, 0]), ("H", [0, 0, 2.49])]), 0, 1, True),
    ("Rb UHF def2-SVP", "def2-SVP", "uhf", [("Rb", [0.0, 0.0, 0.0])], 0, 2, False),
    ("Rb ROHF def2-SVP", "def2-SVP", "rohf", [("Rb", [0.0, 0.0, 0.0])], 0, 2, False),
    ("Ag UHF def2-SVP", "def2-SVP", "uhf", [("Ag", [0.0, 0.0, 0.0])], 0, 2, False),
    ("Au UHF def2-SVP", "def2-SVP", "uhf", [("Au", [0.0, 0.0, 0.0])], 0, 2, False),
    ("Au ROHF def2-SVP", "def2-SVP", "rohf", [("Au", [0.0, 0.0, 0.0])], 0, 2, False),
    ("PbH3 UHF def2-SVP", "def2-SVP", "uhf", rotated([
        ("Pb", [0, 0, 0]),
        ("H", [1.70, 0.0, -0.75]),
        ("H", [-0.85, 1.4722431864, -0.75]),
        ("H", [-0.85, -1.4722431864, -0.80]),
    ]), 0, 2, False),
    ("SrH UHF def2-SVP", "def2-SVP", "uhf", rotated([("Sr", [0, 0, 0]), ("H", [0, 0, 2.20])]), 0, 2, True),
    ("SrH ROHF def2-SVP", "def2-SVP", "rohf", rotated([("Sr", [0, 0, 0]), ("H", [0, 0, 2.20])]), 0, 2, True),
]


def main():
    root, out = sys.argv[1], sys.argv[2]
    pairs = {f: pair(root, f) for f in ("def2-SVP", "def2-TZVP")}
    # The parsed pair is PySCF's own def2 data on HI (same energy).
    atoms = SYSTEMS[0][3]
    ours = converge(scf.RHF(molecule(pairs, "def2-SVP", atoms))).e_tot
    builtin = gto.M(atom=[[s, [x * ANGSTROM_TO_BOHR for x in r]] for s, r in atoms],
                    unit="Bohr", basis="def2-svp", ecp={"I": "def2-svp"}, verbose=0)
    theirs = converge(scf.RHF(builtin)).e_tot
    assert abs(ours - theirs) < 1e-10, (ours, theirs)
    records = []
    for label, family, method, atoms, charge, mult, gradient in SYSTEMS:
        mol = molecule(pairs, family, atoms, charge, mult - 1)
        mf = {"rhf": scf.RHF, "uhf": scf.UHF, "rohf": scf.ROHF}[method](mol)
        converge(mf)
        record = {
            "label": label, "family": family, "method": method,
            "atoms": [[s, list(r)] for s, r in atoms],
            "charge": charge, "multiplicity": mult,
            "nao": int(mol.nao), "ecp_core_electrons": int(sum(mol.atom_nelec_core(i) for i in range(mol.natm))),
            "energy": float(mf.e_tot), "nuclear_repulsion": float(mol.energy_nuc()),
        }
        if method == "uhf":
            record["s_squared"] = float(mf.spin_square()[0])
        if gradient:
            record["gradient"] = [[float(x) for x in row] for row in mf.nuc_grad_method().kernel()]
        records.append(record)
        print(f"{label:24} {mf.e_tot:.12f}")
    document = {
        "generator": "def2_ecp.py (tests/fixtures/def2-ecp/README.md)",
        "date": date.today().isoformat(),
        "versions": {"pyscf": pyscf.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "python": sys.version.split()[0]},
        "units": {"coordinates": "angstrom", "energy": "hartree", "gradient": "hartree/bohr"},
        "angstrom_to_bohr": ANGSTROM_TO_BOHR,
        "parsed_pair_vs_pyscf_builtin_hi": abs(ours - theirs),
        "systems": records,
    }
    with open(out, "w") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
```
