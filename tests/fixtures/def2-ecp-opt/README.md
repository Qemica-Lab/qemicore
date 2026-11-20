# def2 ECP gradients and optimized geometries: PySCF references (`pyscf-reference.json`)

Reference values for `tests/tests/def2_ecp_optimization.rs`, written by
**PySCF 2.13.0** (libxc 7.0.0, NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11,
macOS), generated once, offline, on **2026-10-26** from a local
PySCF installation. No test runs Python. Nothing in this directory came from
any other program.

## How it was made

1. qemicore runs the seven geometry searches of the test (displaced starts,
   tightened thresholds: max force 1e-5, RMS force 7e-6 Ha/Bohr, max step
   6e-5, RMS step 4e-5 Bohr) and writes each start and final geometry:

   ```sh
   QEMICORE_DEF2_OPT_DIR=<dir> cargo test -p qemicore-tests \
       --test def2_ecp_optimization -- --ignored dump_optimized_geometries_for_the_fixture_script
   ```

2. The script below reads `<dir>/optimized.json`:

   ```sh
   python -I def2_ecp_opt.py <repo root> <dir>/optimized.json tests/fixtures/def2-ecp-opt/pyscf-reference.json
   ```

   It takes about two minutes (4 threads). A second run on the generation date (2 threads)
   reproduced the file byte for byte.

## Inputs

- **Basis sets and potentials are qemicore's own**, parsed exactly as in
  `tests/fixtures/def2-ecp/README.md` (`data/basis/def2-*.qbas`,
  `data/ecp/def2-*-valence.qbas`, `data/ecp/def2-*.qecp`). Spherical
  harmonics throughout.
- **Fixed geometries** (`gradients`): the def2 ECP fixture's (Å, rotated off
  every axis) and BaO (1.94 Å, the same rotation). AgH⁺ is AgH's geometry with
  charge +1.
- **Optimized geometries** (`optimizations`): qemicore's final geometries in
  bohr, handed to PySCF unchanged; `start_angstrom` records where each search
  began.
- **SCF**: PySCF's core guess (`init_guess = "1e"`), converged to 1e-12 in the
  energy and 1e-9 in the orbital gradient and checked internally stable.
  Kohn–Sham uses grid level 9 unpruned; qemicore's B3LYP is PySCF's `B3LYP5`.
  Gradients are PySCF's analytic ECP gradients (`nuc_grad_method()`), with
  `grid_response = True` for Kohn–Sham.

## What each record holds

- `gradients`: eleven systems beyond qemicore's former dual-number gradient
  domain (s/p/d shells, at most 32 AOs) — f shells on Ag, Au and Ba
  (def2-SVP) and on I (def2-TZVP, 56 AOs), PbH4 (46 AOs), PbH3 (41 AOs) —
  in RHF, UHF, ROHF, RKS (PBE, B3LYP) and UKS (B3LYP): energy and analytic
  gradient. qemicore measured on 2026-10-26: HF within 2.0e-10 Ha/Bohr
  (energies within 2.0e-12 Eh); Kohn–Sham on qemicore's fine grid within
  8.9e-7 Ha/Bohr of the level-9 gradient (energies within 1.4e-6 Eh,
  AuH B3LYP), the fine grid's own error.
- `optimizations`: for HI, AgH, AuH (RHF), SrH (UHF), AgH (RKS PBE), AuH
  (RKS B3LYP) and PbH4 (RHF, from a start with every Pb–H bond and one H
  position perturbed), PySCF's energy and analytic gradient at qemicore's
  optimized geometry and, for the diatomics, five energies 0.01 bohr apart
  along the bond through it (`pyscf_scan_*`) and the minimum of their exact
  quartic (`pyscf_scan_minimum_bohr`). PySCF's largest gradient component at
  qemicore's geometries is 1.1e-7 to 2.0e-6 Ha/Bohr, below the 1e-5 search
  threshold; its scan minima lie within 2.8e-5 bohr of qemicore's bond
  lengths (the stationarity left by the search threshold, not a
  disagreement: the HF gradients agree to 2e-10).

## Provenance and licence scope

The basis and ECP numbers are the repository's vendored Basis Set Exchange
def2 data (BSD-3-Clause, `data/basis/LICENSE.BSE`); the energies, gradients
and scans are PySCF's output (PySCF is Apache-2.0); the optimized geometries
are qemicore's. They are test-only records and certify no physical accuracy.

## Script

```python
"""def2-SVP / def2-TZVP with the def2 ECP: analytic gradients beyond the
dual-number domain and residual gradients at qemicore's optimized geometries,
for qemicore's tests/tests/def2_ecp_optimization.rs, from PySCF.

Run once, offline, after qemicore has written its optimized geometries:

    python -I def2_ecp_opt.py <repo root> <optimized.json> <output .json path>

PySCF is fed qemicore's own numbers, parsed exactly as in
tests/fixtures/def2-ecp/README.md (the all-electron H-Kr orbitals from
data/basis/def2-*.qbas, the valence orbitals of Z >= 37 from
data/ecp/def2-*-valence.qbas and their potentials from data/ecp/def2-*.qecp).
Fixed geometries are the def2 ECP fixture's (angstrom, rotated off every axis)
plus BaO; optimized geometries are qemicore's, in bohr.

Every SCF starts from PySCF's core guess, is converged to 1e-12 in the energy
and 1e-9 in the orbital gradient and is checked internally stable. Kohn-Sham
uses PySCF's grid level 9, unpruned, and its analytic gradient includes the
grid response; qemicore's B3LYP is PySCF's B3LYP5.
"""

import json
import sys
from datetime import date

import numpy
import scipy
import pyscf
from pyscf import dft, gto, scf

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903
L = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
XC = {"PBE": "PBE", "B3LYP": "B3LYP5"}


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


def molecule(pairs, family, atoms, charge, multiplicity, unit):
    """atoms: [[symbol, [x, y, z]]] in `unit` ("angstrom" or "bohr")."""
    light, heavy, ecp = pairs[family]
    basis, ecps = {}, {}
    for s in sorted({s for s, _ in atoms}):
        z = gto.charge(s)
        if z <= 36:
            basis[s] = light[s]
        else:
            basis[s] = heavy[s]
            ecps[s] = ecp[z]
    factor = ANGSTROM_TO_BOHR if unit == "angstrom" else 1.0
    return gto.M(
        atom=[[s, [x * factor for x in r]] for s, r in atoms],
        unit="Bohr", basis=basis, ecp=ecps, cart=False,
        charge=charge, spin=multiplicity - 1, verbose=0,
    )


def stable(mf):
    for _ in range(5):
        mo, _, internal, _ = mf.stability(internal=True, external=False, return_status=True)
        if internal:
            return True
        mf.kernel(dm0=mf.make_rdm1(mo, mf.mo_occ))
    return False


def solve(mol, method, functional, dm=None, check=True):
    if method in ("rks", "uks"):
        mf = (dft.RKS if method == "rks" else dft.UKS)(mol)
        mf.xc = XC[functional]
        mf.grids.level = 9
        mf.grids.prune = None
    else:
        mf = {"rhf": scf.RHF, "uhf": scf.UHF, "rohf": scf.ROHF}[method](mol)
    mf.init_guess = "1e"
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 500
    mf.kernel(dm0=dm)
    assert mf.converged
    if check:
        assert stable(mf)
        assert mf.converged
    return mf


def gradient(mf, method):
    g = mf.nuc_grad_method()
    if method in ("rks", "uks"):
        g.grid_response = True
    return [[float(x) for x in row] for row in g.kernel()]


def rot(v):
    a, b, c = 0.37, -0.81, 1.23
    rx = numpy.array([[1, 0, 0], [0, numpy.cos(a), -numpy.sin(a)], [0, numpy.sin(a), numpy.cos(a)]])
    ry = numpy.array([[numpy.cos(b), 0, numpy.sin(b)], [0, 1, 0], [-numpy.sin(b), 0, numpy.cos(b)]])
    rz = numpy.array([[numpy.cos(c), -numpy.sin(c), 0], [numpy.sin(c), numpy.cos(c), 0], [0, 0, 1]])
    return [float(x) for x in rz @ ry @ rx @ numpy.asarray(v, dtype=float)]


def method_key(name):
    return {"ECP-RHF": "rhf", "ECP-UHF": "uhf", "ECP-ROHF": "rohf",
            "ECP-RKS": "rks", "ECP-UKS": "uks"}[name]


def main():
    root, optimized, out = sys.argv[1], sys.argv[2], sys.argv[3]
    pairs = {f: pair(root, f) for f in ("def2-SVP", "def2-TZVP")}
    fixture = json.load(open(f"{root}/tests/fixtures/def2-ecp/pyscf-reference.json"))
    atoms = {s["label"]: s["atoms"] for s in fixture["systems"]}
    bao = [["Ba", rot([0, 0, 0])], ["O", rot([0, 0, 1.94])]]
    # label, family, method, functional, atoms (angstrom), charge, multiplicity
    fixed = [
        ("AgH RHF def2-SVP", "def2-SVP", "rhf", None, atoms["AgH RHF def2-SVP"], 0, 1),
        ("AuH RHF def2-SVP", "def2-SVP", "rhf", None, atoms["AuH RHF def2-SVP"], 0, 1),
        ("PbH4 RHF def2-SVP", "def2-SVP", "rhf", None, atoms["PbH4 RHF def2-SVP"], 0, 1),
        ("HI RHF def2-TZVP", "def2-TZVP", "rhf", None, atoms["HI RHF def2-TZVP"], 0, 1),
        ("BaO RHF def2-SVP", "def2-SVP", "rhf", None, bao, 0, 1),
        ("PbH3 UHF def2-SVP", "def2-SVP", "uhf", None, atoms["PbH3 UHF def2-SVP"], 0, 2),
        ("AgH+ UHF def2-SVP", "def2-SVP", "uhf", None, atoms["AgH RHF def2-SVP"], 1, 2),
        ("AgH+ ROHF def2-SVP", "def2-SVP", "rohf", None, atoms["AgH RHF def2-SVP"], 1, 2),
        ("AgH RKS PBE def2-SVP", "def2-SVP", "rks", "PBE", atoms["AgH RHF def2-SVP"], 0, 1),
        ("AuH RKS B3LYP def2-SVP", "def2-SVP", "rks", "B3LYP", atoms["AuH RHF def2-SVP"], 0, 1),
        ("AgH+ UKS B3LYP def2-SVP", "def2-SVP", "uks", "B3LYP", atoms["AgH RHF def2-SVP"], 1, 2),
    ]
    gradients = []
    for label, family, method, functional, geometry, charge, mult in fixed:
        mol = molecule(pairs, family, geometry, charge, mult, "angstrom")
        mf = solve(mol, method, functional)
        record = {
            "label": label, "family": family, "method": method,
            "atoms": [[s, list(r)] for s, r in geometry],
            "charge": charge, "multiplicity": mult, "nao": int(mol.nao),
            "energy": float(mf.e_tot), "gradient": gradient(mf, method),
        }
        if functional:
            record["functional"] = functional
            record["pyscf_xc"] = XC[functional]
        gradients.append(record)
        print(f"{label:28} nao {mol.nao:3}  {mf.e_tot:.12f}", flush=True)
    optimizations = []
    for search in json.load(open(optimized)):
        method = method_key(search["method"])
        functional = search["functional"] or None
        geometry = [[s, r] for s, r in zip(search["symbols"], search["geometry_bohr"])]
        mol = molecule(pairs, search["family"], geometry, search["charge"], search["multiplicity"], "bohr")
        mf = solve(mol, method, functional)
        record = {
            "label": search["label"], "family": search["family"], "method": method,
            "symbols": search["symbols"], "charge": search["charge"],
            "multiplicity": search["multiplicity"],
            "start_angstrom": search["start_angstrom"],
            "geometry_bohr": search["geometry_bohr"],
            "qemicore_energy": search["energy"], "qemicore_cycles": search["cycles"],
            "pyscf_energy": float(mf.e_tot), "pyscf_gradient": gradient(mf, method),
        }
        if functional:
            record["functional"] = functional
            record["pyscf_xc"] = XC[functional]
        if len(geometry) == 2:
            # Bond scan through qemicore's geometry: atom 1 along the bond,
            # five points 0.01 bohr apart, an exact quartic, its minimum.
            r0 = numpy.asarray(search["geometry_bohr"][0])
            r1 = numpy.asarray(search["geometry_bohr"][1])
            bond = float(numpy.linalg.norm(r1 - r0))
            unit = (r1 - r0) / bond
            steps = [-0.02, -0.01, 0.0, 0.01, 0.02]
            energies = []
            dm = mf.make_rdm1()
            for h in steps:
                scanned = [[search["symbols"][0], list(r0)], [search["symbols"][1], list(r1 + h * unit)]]
                m = molecule(pairs, search["family"], scanned, search["charge"], search["multiplicity"], "bohr")
                energies.append(float(solve(m, method, functional, dm, check=False).e_tot))
            quartic = numpy.polynomial.Polynomial.fit(steps, energies, 4).convert()
            roots = [r.real for r in quartic.deriv().roots() if abs(r.imag) < 1e-12 and abs(r.real) < 0.02]
            assert len(roots) == 1, roots
            record["pyscf_scan_bohr"] = [bond + h for h in steps]
            record["pyscf_scan_energies"] = energies
            record["pyscf_scan_minimum_bohr"] = bond + float(roots[0])
        optimizations.append(record)
        largest = max(abs(x) for row in record["pyscf_gradient"] for x in row)
        print(f"{search['label']:16} PySCF |g|max {largest:.2e}  dE {mf.e_tot - search['energy']:+.1e}"
              + (f"  r_e shift {record['pyscf_scan_minimum_bohr'] - bond:+.2e}" if len(geometry) == 2 else ""),
              flush=True)
    document = {
        "generator": "def2_ecp_opt.py (tests/fixtures/def2-ecp-opt/README.md)",
        "date": date.today().isoformat(),
        "versions": {"pyscf": pyscf.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "python": sys.version.split()[0]},
        "units": {"atoms": "angstrom", "geometry_bohr": "bohr", "energy": "hartree",
                  "gradient": "hartree/bohr"},
        "angstrom_to_bohr": ANGSTROM_TO_BOHR,
        "gradients": gradients,
        "optimizations": optimizations,
    }
    with open(out, "w") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
```
