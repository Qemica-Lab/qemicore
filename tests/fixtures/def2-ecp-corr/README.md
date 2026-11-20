# def2 + def2-ECP correlated energies: PySCF references (`pyscf-reference.json`)

Reference values for `tests/tests/def2_ecp_correlation.rs`, written by
**PySCF 2.13.0** (libcint and PySCF's ECP code as bundled; NumPy 2.4.5,
SciPy 1.17.1, Python 3.13.11, macOS), generated once, offline, on
**2026-10-27** from a local PySCF installation by the script below
(about 4 s, two threads):

```sh
python -I def2_ecp_corr.py <repo root> tests/fixtures/def2-ecp-corr/pyscf-reference.json
```

No test runs Python. A second run on the generation date reproduced the file
byte for byte. Nothing in this directory came from any other program.

## Inputs

- **Basis sets and potentials are qemicore's own**, parsed exactly as in
  `tests/fixtures/def2-ecp/README.md` (`data/basis/def2-*.qbas`,
  `data/ecp/def2-*-valence.qbas`, `data/ecp/def2-*.qecp`). Spherical
  harmonics throughout.
- **Geometries** are the def2 ECP fixture's own (Å, rotated off every axis),
  read from `tests/fixtures/def2-ecp/pyscf-reference.json`; every record
  carries its atoms.
- **SCF**: PySCF's core guess, converged to 1e-13 in the energy and 1e-10 in
  the orbital gradient, checked internally stable. RHF for the closed
  shells, UHF for SrH and the Ag atom (the references qemicore's
  `ECP-MP2`/`ECP-CCSD`/`ECP-CCSD(T)` choose by multiplicity).
- **Frozen core**: the count of lowest spatial orbitals qemicore's job runs
  with (both spins alike on UHF), passed as PySCF's `frozen`. The
  conventional rule (ORCA's Table 7.15 core less the ECP core) gives HI, Xe,
  PbH₄ 4 and AgH, Ag 0; it is undefined for Au (ECP 60 > 46) and Sr (ECP 28
  > 18), where the job names 4 (5s5p, 4s4p).
- **Methods**: `mp.MP2`/`mp.UMP2` (correlation, same- and opposite-spin
  parts), `cc.CCSD`/`cc.UCCSD` converged to 1e-12 in the energy and 1e-10 in
  the amplitudes, and `ccsd_t()`.

## Cases

MP2: HI, AgH, AuH, Xe, PbH₄ (def2-SVP), HI (def2-TZVP). UMP2: SrH, Ag
(def2-SVP). CCSD and (T): HI, AgH, Xe (RHF), SrH (UHF), def2-SVP.
ROHF-based correlation is not offered by qemicore and is not recorded.

## Provenance and licence scope

The basis and ECP numbers are the repository's vendored Basis Set Exchange
def2 data (BSD-3-Clause, `data/basis/LICENSE.BSE`); the energies are PySCF's
output (PySCF is Apache-2.0). They are test-only records and certify no
physical accuracy.

## Script

```python
"""def2-SVP / def2-TZVP with the def2 ECP: MP2, UMP2, CCSD and CCSD(T)
correlation energies on the ECP Hartree-Fock reference, for qemicore's
tests/tests/def2_ecp_correlation.rs, from PySCF.

Run once, offline:  python -I def2_ecp_corr.py <repo root> <output .json path>

PySCF is fed qemicore's own numbers, parsed exactly as in
tests/fixtures/def2-ecp/README.md: the all-electron H-Kr orbitals from
data/basis/def2-*.qbas, the valence orbitals of Z >= 37 from
data/ecp/def2-*-valence.qbas and their potentials from data/ecp/def2-*.qecp.
The geometries are the def2 ECP fixture's own (tests/fixtures/def2-ecp,
angstrom, read from its JSON), handed to PySCF in bohr with qemicore's
CODATA 2018 factor (0.529177210903).

Every SCF starts from PySCF's core guess, is converged to 1e-13 in the energy
and 1e-10 in the orbital gradient and is checked internally stable. The
frozen core is a count of the lowest spatial orbitals (both spins alike for
an open shell), the count qemicore's job runs with: the conventional core of
ORCA's Table 7.15 less the electrons each def2 ECP replaces, or the explicit
count the job names where that rule is undefined (Au, Sr). Coupled cluster
is converged to 1e-12 in the energy and 1e-10 in the amplitudes.
"""

import json
import sys
from datetime import date

import numpy
import scipy
import pyscf
from pyscf import cc, gto, mp, scf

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
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 500
    mf.kernel()
    assert mf.converged
    assert stable(mf)
    assert mf.converged
    return mf


def coupled(mycc):
    mycc.conv_tol = 1e-12
    mycc.conv_tol_normt = 1e-10
    mycc.max_cycle = 200
    mycc.kernel()
    assert mycc.converged
    return mycc


# label, fixture label (geometry), family, reference, frozen count, methods
CASES = [
    ("HI def2-SVP", "HI RHF def2-SVP", "def2-SVP", "rhf", 4, ["mp2", "ccsd", "ccsd(t)"]),
    ("AgH def2-SVP", "AgH RHF def2-SVP", "def2-SVP", "rhf", 0, ["mp2", "ccsd", "ccsd(t)"]),
    ("AuH def2-SVP", "AuH RHF def2-SVP", "def2-SVP", "rhf", 4, ["mp2"]),
    ("Xe def2-SVP", "Xe RHF def2-SVP", "def2-SVP", "rhf", 4, ["mp2", "ccsd", "ccsd(t)"]),
    ("PbH4 def2-SVP", "PbH4 RHF def2-SVP", "def2-SVP", "rhf", 4, ["mp2"]),
    ("HI def2-TZVP", "HI RHF def2-TZVP", "def2-TZVP", "rhf", 4, ["mp2"]),
    ("SrH def2-SVP", "SrH UHF def2-SVP", "def2-SVP", "uhf", 4, ["mp2", "ccsd", "ccsd(t)"]),
    ("Ag def2-SVP", "Ag UHF def2-SVP", "def2-SVP", "uhf", 0, ["mp2"]),
]


def main():
    root, out = sys.argv[1], sys.argv[2]
    pairs = {f: pair(root, f) for f in ("def2-SVP", "def2-TZVP")}
    fixture = json.load(open(f"{root}/tests/fixtures/def2-ecp/pyscf-reference.json"))
    geometry = {s["label"]: s for s in fixture["systems"]}
    records = []
    for label, source, family, reference, frozen, methods in CASES:
        system = geometry[source]
        atoms = [[s, list(r)] for s, r in system["atoms"]]
        mol = molecule(pairs, family, atoms, system["charge"], system["multiplicity"] - 1)
        mf = converge({"rhf": scf.RHF, "uhf": scf.UHF}[reference](mol))
        record = {
            "label": label, "geometry": source, "family": family, "reference": reference,
            "atoms": atoms, "charge": system["charge"], "multiplicity": system["multiplicity"],
            "nao": int(mol.nao), "ecp_core_electrons": int(sum(mol.atom_nelec_core(i) for i in range(mol.natm))),
            "electrons": [int(n) for n in mol.nelec], "frozen_core": frozen,
            "scf_energy": float(mf.e_tot), "nuclear_repulsion": float(mol.energy_nuc()),
        }
        if "mp2" in methods:
            pt = (mp.MP2 if reference == "rhf" else mp.UMP2)(mf, frozen=frozen or None)
            pt.kernel()
            record["mp2"] = {
                "correlation": float(pt.e_corr),
                "same_spin": float(pt.e_corr_ss),
                "opposite_spin": float(pt.e_corr_os),
            }
        if "ccsd" in methods:
            mycc = coupled((cc.CCSD if reference == "rhf" else cc.UCCSD)(mf, frozen=frozen or None))
            record["ccsd"] = {"correlation": float(mycc.e_corr)}
            if "ccsd(t)" in methods:
                record["ccsd"]["triples"] = float(mycc.ccsd_t())
        records.append(record)
        print(label, json.dumps({k: record[k] for k in ("scf_energy", "mp2", "ccsd") if k in record}))
    document = {
        "generator": "def2_ecp_corr.py (tests/fixtures/def2-ecp-corr/README.md)",
        "date": date.today().isoformat(),
        "versions": {"pyscf": pyscf.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "python": sys.version.split()[0]},
        "units": {"coordinates": "angstrom", "energy": "hartree"},
        "angstrom_to_bohr": ANGSTROM_TO_BOHR,
        "systems": records,
    }
    with open(out, "w") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
```
