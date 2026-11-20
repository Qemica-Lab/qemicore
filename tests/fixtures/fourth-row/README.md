# Fourth-row reference energies (`pyscf-reference.json`)

Reference values for `tests/tests/fourth_row_jobs.rs`, written by **PySCF
2.13.0** (libcint as bundled; NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11,
macOS), generated once, offline, on **2026-10-21** from a local
PySCF installation by the script below:

```sh
python -I fourth_row.py <repo root> tests/fixtures/fourth-row/pyscf-reference.json
```

No test runs Python. Nothing in this directory came from any other program.

## Inputs

- **Basis sets are qemicore's own.** The script parses `data/basis/*.qbas`
  (the H–Ar file and its `*-row4` file) into PySCF basis dictionaries. PySCF's
  built-in copies of several fourth-row sets differ from the Basis Set
  Exchange's (see `data/basis/manifest.toml`), so they are never used. The
  harmonic convention follows the file: 6-31G Cartesian (`cart=True`), STO-3G
  spherical.
- **Geometries** are the Å values in the JSON, handed to PySCF in bohr with
  qemicore's CODATA 2018 factor (`0.529177210903`), so both programs see the
  same nuclei. The tests send the same Å values through an XYZ job.
- **X2C**: PySCF's spin-free X2C-1e (`scf.RHF(mol).sfx2c1e()`, decontracted
  basis by default), with `lib.param.LIGHT_SPEED` set to qemicore's
  137.035999084.
- **PBE**: PySCF `dft.RKS`, `xc = "PBE"`, grid level 9 unpruned (581 600
  points for HBr); the same functional on a (300, 974) unpruned grid moves the
  energy by 8e-13, so the reference is converged in its grid.
- **MP2**: `mp.MP2(mf, frozen=9)` on the HBr RHF: bromine's `[Ar]` core, the
  conventional frozen core qemicore now uses for Ga–Kr.

Every SCF starts from PySCF's atomic (SAD-like) guess, is converged to 1e-12
in the energy and 1e-8 in the orbital gradient, and passes PySCF's internal
stability analysis. Each record carries `<S^2>` for UHF and the Mulliken
s/p/d populations of atom 0 by spin, so the compared state is named: Mn is
3d⁵ 4s² high spin (`<S^2>` 8.7533), Cu 3d¹⁰ 4s¹ (0.75007), Zn 3d¹⁰ 4s².

## What is not a reference here, and why

- **Zn and Cu atoms in STO-3G.** Their RHF/UHF landscapes have
  broken-symmetry solutions far below the spherical states (Zn: −1757.16105
  unconstrained against −1756.27690 for the SO3-adapted 3d¹⁰ 4s²; Cu:
  −1620.39081 against −1618.31496), and plain DIIS from the atomic guess
  oscillates near 1e-7 on Zn. Which solution an SCF reports depends on its
  path, so these are compared in 6-31G, where the unconstrained and
  symmetry-adapted solutions agree (Zn −1777.48275335, Cu −1638.56696994
  both ways).
- **Sc and Fe atoms.** One d electron (Sc) or one β d electron (Fe) makes the
  UHF state depend on which real d orbital holds it; Sc's 6-31G UHF from the
  atomic guess is internally unstable. Mn's sextet (every d orbital singly
  occupied) is the same state with or without symmetry in STO-3G.

## Script

```python
"""Fourth-row (K-Kr) reference energies for qemicore's tests/tests/fourth_row_jobs.rs, from PySCF.

Run once, offline:  python -I fourth_row.py <repo root> <output .json path>

PySCF is fed qemicore's own basis numbers: every basis below is parsed from the
repository's data/basis/*.qbas files (the H-Ar file and its *-row4 file), never
taken from PySCF's built-in library, whose copies of some fourth-row sets differ
from the Basis Set Exchange's (data/basis/manifest.toml). Coordinates are given
to PySCF in bohr, converted from the angstrom geometries below with qemicore's
CODATA 2018 factor (0.529177210903), so both programs see the same nuclei.
X2C uses PySCF's spin-free X2C-1e with its default decontracted basis and the
speed of light set to qemicore's CODATA 2018 value.

Every SCF starts from PySCF's atomic (SAD-like) guess, is converged to 1e-12
in the energy and is checked internally stable
(PySCF's stability analysis, internal only); a UHF state also records <S^2>
and the Mulliken d and s populations of its metal, so the state a test
compares against is named, not assumed.
"""

import json
import sys
from datetime import date

import numpy
import scipy
import pyscf
from pyscf import gto, scf, dft, mp, lib
from pyscf.data import nist

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903
SPEED_OF_LIGHT = 137.035999084  # CODATA 2018, qemicore_common::units

L = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4, "h": 5, "i": 6}

FILES = {
    "STO-3G": ("sto-3g.qbas", "sto-3g-row4.qbas"),
    "6-31G": ("6-31g.qbas", "6-31g-row4.qbas"),
}


def read_qbas(path):
    """{symbol: [[l, [exp, coef], ...], ...]} and the file's harmonic convention."""
    basis, harmonic, symbol, shell, left = {}, None, None, None, 0
    with open(path) as handle:
        for raw in handle:
            words = raw.split()
            if not words:
                continue
            if left:
                shell.append([float(words[0]), float(words[1])])
                left -= 1
                continue
            if words[0] == "harmonic":
                harmonic = words[1]
            elif words[0] == "element":
                symbol = words[1]
                basis[symbol] = []
            elif words[0] == "shell":
                shell = [L[words[1]]]
                basis[symbol].append(shell)
                left = int(words[2])
    return basis, harmonic


def basis_for(root, name, symbols):
    light, light_harmonic = read_qbas(f"{root}/data/basis/{FILES[name][0]}")
    heavy, heavy_harmonic = read_qbas(f"{root}/data/basis/{FILES[name][1]}")
    out, harmonics = {}, set()
    for symbol in symbols:
        if symbol in light:
            out[symbol] = light[symbol]
            if any(shell[0] >= 2 for shell in light[symbol]):
                harmonics.add(light_harmonic)
        else:
            out[symbol] = heavy[symbol]
            if any(shell[0] >= 2 for shell in heavy[symbol]):
                harmonics.add(heavy_harmonic)
    assert len(harmonics) <= 1, harmonics
    cart = harmonics == {"cartesian"}
    return out, cart


def molecule(root, atoms, basis_name, charge=0, spin=0):
    symbols = sorted({symbol for symbol, _ in atoms})
    basis, cart = basis_for(root, basis_name, symbols)
    mol = gto.M(
        atom=[[s, [x * ANGSTROM_TO_BOHR for x in r]] for s, r in atoms],
        unit="Bohr",
        basis=basis,
        cart=cart,
        charge=charge,
        spin=spin,
        verbose=0,
    )
    return mol, cart


def stable(mf):
    """Internal stability, following an instability down until none is left."""
    for _ in range(5):
        mo, _, internal, _ = mf.stability(internal=True, external=False, return_status=True)
        if internal:
            return True
        mf.kernel(dm0=mf.make_rdm1(mo, mf.mo_occ))
    return False


def populations(mf, mol):
    """Mulliken s, p, d populations (alpha, beta) on atom 0."""
    if isinstance(mf, scf.uhf.UHF):
        dms = mf.make_rdm1()
    else:
        dm = mf.make_rdm1()
        dms = (dm / 2, dm / 2)
    s = mol.intor("int1e_ovlp")
    out = {}
    labels = mol.ao_labels(fmt=False)
    for spin_name, dm in zip(("alpha", "beta"), dms):
        pop = numpy.einsum("ij,ji->i", dm, s)
        by_l = {"s": 0.0, "p": 0.0, "d": 0.0}
        for value, (atom, _, shell, _) in zip(pop, labels):
            if atom == 0:
                letter = "".join(c for c in shell if c.isalpha())[-1]
                if letter in by_l:
                    by_l[letter] += value
        out[spin_name] = {k: round(v, 6) for k, v in by_l.items()}
    return out


def run_scf(mf, mol):
    # PySCF's spherically averaged atomic-HF guess, the counterpart of
    # qemicore's default SAD. Where DIIS from it does not reach the tight
    # tolerance (Zn in STO-3G oscillates near 1e-7), the second-order solver
    # converges the state DIIS found; from PySCF's default guess that solver
    # alone lands 0.63 Eh higher on Zn.
    mf.init_guess = "atom"
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 500
    mf.kernel()
    solver = "diis"
    if not mf.converged:
        diis_energy = mf.e_tot
        polished = mf.newton()
        polished.conv_tol = 1e-12
        polished.conv_tol_grad = 1e-7
        polished.max_cycle = 200
        polished.kernel(dm0=mf.make_rdm1())
        assert polished.converged, ("not converged", polished.e_tot)
        assert abs(polished.e_tot - diis_energy) < 1e-5, (polished.e_tot, diis_energy)
        mf = polished
        solver = "diis, then second order"
    is_stable = stable(mf)
    assert mf.converged
    record = {
        "energy": mf.e_tot,
        "solver": solver,
        "stable_internal": bool(is_stable),
        "functions": mol.nao_nr(),
    }
    if isinstance(mf, scf.uhf.UHF):
        record["s2"] = mf.spin_square()[0]
    record["populations_atom0"] = populations(mf, mol)
    return mf, record


def main():
    root, output = sys.argv[1], sys.argv[2]
    lib.param.LIGHT_SPEED = SPEED_OF_LIGHT
    systems = []

    def add(label, atoms, basis_name, kind, charge=0, mult=1, extra=None):
        mol, cart = molecule(root, atoms, basis_name, charge, mult - 1)
        if kind == "rhf":
            mf = scf.RHF(mol)
        elif kind == "uhf":
            mf = scf.UHF(mol)
        elif kind == "rks-pbe":
            mf = dft.RKS(mol)
            mf.xc = "PBE"
            mf.grids.level = 9
            mf.grids.prune = None
        elif kind == "x2c-rhf":
            mf = scf.RHF(mol).sfx2c1e()
        else:
            raise ValueError(kind)
        mf, record = run_scf(mf, mol)
        record.update(
            {
                "label": label,
                "atoms": [[s, r] for s, r in atoms],
                "basis": basis_name,
                "cartesian": cart,
                "method": kind,
                "charge": charge,
                "multiplicity": mult,
            }
        )
        if kind == "rks-pbe":
            record["grid"] = {
                "pyscf_level": 9,
                "radial_scheme": mf.grids.radi_method.__name__,
                "becke_scheme": mf.grids.becke_scheme.__name__,
                "atomic_radii": "pyscf default",
                "prune": None,
                "points": int(mf.grids.weights.size),
            }
            # The same functional on a much finer grid: the grid's own error.
            fine = dft.RKS(mol)
            fine.xc = "PBE"
            fine.grids.atom_grid = (300, 974)
            fine.grids.prune = None
            fine.conv_tol = 1e-12
            fine.kernel(dm0=mf.make_rdm1())
            record["energy_finer_grid"] = fine.e_tot
            record["finer_grid"] = "(300, 974) unpruned"
        if extra:
            extra(mf, mol, record)
        systems.append(record)
        print(f"{label:28s} {record['energy']: .12f}", flush=True)

    def mp2(frozen):
        def run(mf, mol, record):
            pt = mp.MP2(mf, frozen=frozen)
            e_corr, _ = pt.kernel()
            record["mp2"] = {"frozen_orbitals": frozen, "correlation": e_corr, "total": mf.e_tot + e_corr}

        return run

    # K, Ca: the 4s elements, minimal and split valence.
    for basis_name in ("STO-3G", "6-31G"):
        add(f"K atom UHF {basis_name}", [("K", (0.0, 0.0, 0.0))], basis_name, "uhf", mult=2)
        add(f"Ca atom RHF {basis_name}", [("Ca", (0.0, 0.0, 0.0))], basis_name, "rhf")
    # Sc-Zn. In STO-3G, Zn (RHF) and Cu (UHF) have broken-symmetry solutions
    # 0.88 and 2.08 Eh below the spherical 3d10 4s2 and 3d10 4s1 states that
    # PySCF's SO3-adapted SCF finds, so which one an SCF reports depends on
    # its path; those two are compared in 6-31G, where the unconstrained and
    # symmetry-adapted solutions agree. Mn's sextet (3d5 4s2, every d orbital
    # singly occupied) is the same state either way in STO-3G. Fe's quintet
    # (one beta d electron in a chosen orbital) and Sc's doublet (one d
    # electron; its 6-31G UHF is internally unstable from the atomic guess)
    # are not references here.
    add("Mn atom UHF STO-3G", [("Mn", (0.0, 0.0, 0.0))], "STO-3G", "uhf", mult=6)
    add("Cu atom UHF 6-31G", [("Cu", (0.0, 0.0, 0.0))], "6-31G", "uhf", mult=2)
    add("Zn atom RHF 6-31G", [("Zn", (0.0, 0.0, 0.0))], "6-31G", "rhf")
    add("CuH RHF 6-31G", [("Cu", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.463))], "6-31G", "rhf")
    # Ga-Kr in 6-31G.
    hbr = [("Br", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 1.414))]
    add("HBr RHF 6-31G", hbr, "6-31G", "rhf", extra=mp2(9))
    add("Kr atom RHF 6-31G", [("Kr", (0.0, 0.0, 0.0))], "6-31G", "rhf")
    d = 1.525 / 3.0**0.5
    add(
        "GeH4 RHF 6-31G",
        [("Ge", (0.0, 0.0, 0.0)), ("H", (d, d, d)), ("H", (-d, -d, d)), ("H", (-d, d, -d)), ("H", (d, -d, -d))],
        "6-31G",
        "rhf",
    )
    # AsH3, As-H 1.511 Å, H-As-H 92.1°, C3 axis along z.
    r, angle = 1.511, numpy.radians(92.1)
    rho = r * numpy.sqrt(2.0 * (1.0 - numpy.cos(angle)) / 3.0)
    h = -numpy.sqrt(r * r - rho * rho)
    ash3 = [("As", (0.0, 0.0, 0.0))] + [
        ("H", (float(rho * numpy.cos(t)), float(rho * numpy.sin(t)), float(h)))
        for t in (0.0, 2.0 * numpy.pi / 3.0, 4.0 * numpy.pi / 3.0)
    ]
    add("AsH3 RHF 6-31G", ash3, "6-31G", "rhf")
    # One functional, on a grid finer than either program's default.
    add("HBr RKS PBE 6-31G", hbr, "6-31G", "rks-pbe")
    # Spin-free X2C-1e on a closed-shell 3d and 4p atom.
    add("Kr atom X2C-RHF 6-31G", [("Kr", (0.0, 0.0, 0.0))], "6-31G", "x2c-rhf")
    add("Zn atom X2C-RHF 6-31G", [("Zn", (0.0, 0.0, 0.0))], "6-31G", "x2c-rhf")

    document = {
        "generator": "fourth_row.py (tests/fixtures/fourth-row/README.md)",
        "pyscf": pyscf.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "python": sys.version.split()[0],
        "date": date.today().isoformat(),
        "angstrom_to_bohr": ANGSTROM_TO_BOHR,
        "speed_of_light": SPEED_OF_LIGHT,
        "systems": systems,
    }
    with open(output, "w") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
```
