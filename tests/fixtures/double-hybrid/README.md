# Double-hybrid energies, term by term: PySCF references (`pyscf-reference.json`)

Reference values for `tests/tests/double_hybrid_jobs.rs`
(`method.functional` naming a double hybrid), written by **PySCF 2.13.0**
(libxc 7.0.0, NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11, macOS), generated
once, offline, on **2026-11-15** from a local PySCF installation by
the script below, in about a minute:

```sh
python -I double_hybrid.py tests/fixtures/double-hybrid/pyscf-reference.json
```

No test runs Python. Nothing in this directory came from any other program.

## What is computed

For water (RKS) and the hydroxyl radical (UKS, doublet) in 6-31G, and for
B2PLYP, DSD-PBEP86-D3BJ, revDSD-PBEP86-D4 (O 1s frozen) and, on water,
revDSD-BLYP-D3BJ (O 1s frozen):

- `scf`: the Kohn–Sham energy of the functional's self-consistent step, the
  global hybrid written as an explicit xc string (`0.53*HF + 0.47*B88,
  0.73*LYP` for B2PLYP; `0.69*HF + 0.31*PBE, c_C*P86` for the PBEP86
  functionals, libxc's `GGA_C_P86`, which is the gradient correction on
  Perdew–Zunger 1981 local correlation; `0.71*HF + 0.29*B88, c_C*LYP` for
  revDSD-BLYP). **This PySCF build's libxc interface resolves no B2PLYP
  name** (`b2plyp` and `HYB_GGA_XC_B2PLYP` both raise `KeyError`), so B2PLYP
  is composed by hand like the others.
- `opposite_spin`, `same_spin`: the two components of the second-order
  doubles energy on the converged Kohn–Sham orbitals and orbital energies,
  from explicit sums over `(ia|jb)` written in the script; PySCF's own
  `mp.MP2` on the same reference is run beside them and must give their sum
  to 1e-9 Eh. No singles term.
- `total_without_dispersion`: `scf + c_O·E_OS + c_S·E_SS` with the
  coefficients of the definition (`opposite_spin_coefficient`,
  `same_spin_coefficient`).
- `hartree_fock`: an RHF/UHF energy per system, a control with no
  quadrature in it, so that the test can confirm both programs hold the
  same basis and geometry.

**No dispersion term**: this PySCF installation has neither `dftd3` nor
`dftd4`. The definitions' damping parameters are held to the vendored
simple-dftd3 and dftd4 rows by `qemicore-dft`'s own tests, and the dispersion
models to the upstream libraries' tabulated energies there.

## Inputs and conventions

- Geometries are given to PySCF in Bohr, converted from the Angstrom values
  of the qemicore jobs with qemicore's constant (CODATA 2018,
  `0.529177210903` Å per Bohr), so both programs hold the same positions.
- Basis: PySCF's built-in 6-31G (the Basis Set Exchange numbers qemicore
  vendors); spherical functions, which s and p shells do not distinguish.
- Grid: PySCF level 9, unpruned (581 600 points for OH, 872 400 for water).
  The test runs qemicore on 120 radial shells at angular degree 41,
  unpruned; the two grids are different and both converged.
- Convergence: `conv_tol = 1e-12`, `conv_tol_grad = 1e-8`.

## Agreement measured on the generation date

qemicore minus PySCF, Hartree:

| system, functional | Kohn–Sham energy | E_OS | E_SS |
| --- | --- | --- | --- |
| water B2PLYP | −5.3e-9 | +4.7e-9 | +2.2e-9 |
| water DSD-PBEP86-D3BJ | +2.5e-7 | +3.0e-9 | +1.9e-9 |
| water revDSD-PBEP86-D4 (frozen core) | +2.1e-7 | +3.2e-9 | +1.9e-9 |
| water revDSD-BLYP-D3BJ (frozen core) | −3.5e-10 | +4.1e-9 | +1.9e-9 |
| hydroxyl B2PLYP | +1.2e-9 | +4.7e-9 | +1.7e-9 |
| hydroxyl DSD-PBEP86-D3BJ | +2.0e-7 | +1.7e-9 | +1.2e-9 |
| hydroxyl revDSD-PBEP86-D4 (frozen core) | +1.6e-7 | +1.9e-9 | +1.2e-9 |

The Hartree–Fock controls differ by +7.0e-9 (water) and +3.5e-9 (hydroxyl),
the convergence of the two cycles. The PBEP86-based Kohn–Sham energies
differ by about 2e-7 where the BLYP-based ones agree to 1e-9 or better; the
cause was not isolated (the P86 gradient correction is the only component
the two groups do not share). The test asks 1e-6 of the Kohn–Sham energy and
1e-7 of each component.

## Provenance and licence scope

The numbers are PySCF's output (PySCF is Apache-2.0; libxc is MPL-2.0).
They are test-only records and certify no physical accuracy.

## Script

```python
"""Double-hybrid energies, term by term: reference values for qemicore's
tests/tests/double_hybrid_jobs.rs, from PySCF.

Run once, offline:

    python -I double_hybrid.py <output .json path>

For each system and functional: a Kohn-Sham calculation with the hybrid of
the double hybrid's self-consistent step, written out as an explicit xc
string for every functional (this PySCF build's libxc interface resolves no
B2PLYP name: 'b2plyp' and 'HYB_GGA_XC_B2PLYP' both raise KeyError), then the
second-order energy on the converged Kohn-Sham orbitals and orbital
energies, split into opposite-spin and same-spin parts by explicit sums
over (ia|jb) written here (not PySCF's MP2 class, which is run beside them
as a cross-check). No singles term. No dispersion: this PySCF installation
has neither dftd3 nor dftd4, so the records stop at
E_KS + c_O E_OS + c_S E_SS.

Geometries are given in Bohr, converted from the Angstrom values of the
qemicore jobs with qemicore's constant (CODATA 2018), so that both programs
hold the same nuclear positions. Basis: PySCF's built-in 6-31G (the Basis
Set Exchange numbers qemicore vendors); a Hartree-Fock energy is recorded
for each system so that the test can confirm the two programs hold the same
basis and geometry. Grid: PySCF level 9, unpruned.
"""
import json
import sys

import numpy
import pyscf
import scipy
from pyscf import ao2mo, dft, gto, mp, scf

BOHR_PER_ANGSTROM = 1.0 / 0.529177210903

SYSTEMS = {
    "water": {
        "atoms": [("O", (0.0, 0.0, 0.1173)), ("H", (0.0, 0.7572, -0.4692)), ("H", (0.0, -0.7572, -0.4692))],
        "charge": 0,
        "spin": 0,
    },
    "hydroxyl": {
        "atoms": [("O", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 0.97))],
        "charge": 0,
        "spin": 1,
    },
}

# name: (xc string of the self-consistent step, c_O, c_S)
FUNCTIONALS = {
    "B2PLYP": ("0.53*HF + 0.47*B88, 0.73*LYP", 0.27, 0.27),
    "DSD-PBEP86-D3BJ": ("0.69*HF + 0.31*PBE, 0.44*P86", 0.52, 0.22),
    "revDSD-PBEP86-D4": ("0.69*HF + 0.31*PBE, 0.4210*P86", 0.5922, 0.0636),
    "revDSD-BLYP-D3BJ": ("0.71*HF + 0.29*B88, 0.5313*LYP", 0.5477, 0.1979),
}


def molecule(system):
    mol = gto.Mole()
    mol.atom = [(s, tuple(c * BOHR_PER_ANGSTROM for c in xyz)) for s, xyz in system["atoms"]]
    mol.unit = "Bohr"
    mol.basis = "6-31g"
    mol.charge = system["charge"]
    mol.spin = system["spin"]
    mol.cart = False
    mol.verbose = 0
    mol.build()
    return mol


def kohn_sham(mol, xc):
    mf = dft.RKS(mol) if mol.spin == 0 else dft.UKS(mol)
    mf.xc = xc
    mf.grids.level = 9
    mf.grids.prune = None
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.max_cycle = 200
    mf.kernel()
    assert mf.converged
    return mf


def spin_components(mol, mf, frozen):
    """(E_OS, E_SS) of the doubles sum on the orbitals of mf, the lowest
    `frozen` orbitals of each spin excluded."""
    if mol.spin == 0:
        c, e = mf.mo_coeff, mf.mo_energy
        nocc = mol.nelectron // 2
        co, cv = c[:, frozen:nocc], c[:, nocc:]
        eo, ev = e[frozen:nocc], e[nocc:]
        no, nv = co.shape[1], cv.shape[1]
        g = ao2mo.general(mol, (co, cv, co, cv), compact=False).reshape(no, nv, no, nv)
        d = eo[:, None, None, None] - ev[None, :, None, None] + eo[None, None, :, None] - ev[None, None, None, :]
        opposite = numpy.einsum("iajb,iajb->", g, g / d)
        same = numpy.einsum("iajb,iajb->", g - g.transpose(0, 3, 2, 1), g / d)
        return float(opposite), float(same)
    (ca, cb), (ea, eb) = mf.mo_coeff, mf.mo_energy
    na, nb = mol.nelec

    def block(c1, e1, n1, c2, e2, n2):
        o1, v1, o2, v2 = c1[:, frozen:n1], c1[:, n1:], c2[:, frozen:n2], c2[:, n2:]
        g = ao2mo.general(mol, (o1, v1, o2, v2), compact=False).reshape(
            o1.shape[1], v1.shape[1], o2.shape[1], v2.shape[1]
        )
        d = (
            e1[frozen:n1][:, None, None, None]
            - e1[n1:][None, :, None, None]
            + e2[frozen:n2][None, None, :, None]
            - e2[n2:][None, None, None, :]
        )
        return g, d

    gaa, daa = block(ca, ea, na, ca, ea, na)
    gbb, dbb = block(cb, eb, nb, cb, eb, nb)
    gab, dab = block(ca, ea, na, cb, eb, nb)
    same = 0.5 * numpy.einsum("iajb,iajb->", gaa - gaa.transpose(0, 3, 2, 1), gaa / daa)
    same += 0.5 * numpy.einsum("iajb,iajb->", gbb - gbb.transpose(0, 3, 2, 1), gbb / dbb)
    opposite = numpy.einsum("iajb,iajb->", gab, gab / dab)
    return float(opposite), float(same)


def record(mol, name, frozen):
    xc, c_os, c_ss = FUNCTIONALS[name]
    mf = kohn_sham(mol, xc)
    opposite, same = spin_components(mol, mf, frozen)
    # PySCF's own MP2 on the same Kohn-Sham reference, as a cross-check of
    # the plain sum.
    pt = mp.MP2(mf, frozen=frozen) if frozen else mp.MP2(mf)
    pt.kernel()
    assert abs(pt.e_corr - (opposite + same)) < 1e-9, (name, pt.e_corr, opposite + same)
    out = {
        "functional": name,
        "xc": xc,
        "frozen_core": frozen,
        "scf": float(mf.e_tot),
        "opposite_spin": opposite,
        "same_spin": same,
        "opposite_spin_coefficient": c_os,
        "same_spin_coefficient": c_ss,
        "total_without_dispersion": float(mf.e_tot + c_os * opposite + c_ss * same),
        "grid_points": int(mf.grids.weights.size),
    }
    if mol.spin != 0:
        out["s_squared"] = float(mf.spin_square()[0])
    return out


def main(path):
    systems = {}
    for label, system in SYSTEMS.items():
        mol = molecule(system)
        hf = scf.RHF(mol) if mol.spin == 0 else scf.UHF(mol)
        hf.conv_tol = 1e-12
        hf.kernel()
        assert hf.converged
        cases = [("B2PLYP", 0), ("DSD-PBEP86-D3BJ", 0), ("revDSD-PBEP86-D4", 1)]
        if label == "water":
            cases.append(("revDSD-BLYP-D3BJ", 1))
        systems[label] = {
            "geometry_angstrom": [[s, list(xyz)] for s, xyz in system["atoms"]],
            "charge": system["charge"],
            "multiplicity": system["spin"] + 1,
            "basis": "6-31G",
            "functions": int(mol.nao),
            "hartree_fock": float(hf.e_tot),
            "records": [record(mol, name, frozen) for name, frozen in cases],
        }
    document = {
        "generator": "double_hybrid.py",
        "pyscf": pyscf.__version__,
        "libxc": dft.libxc.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "python": sys.version.split()[0],
        "grid": "PySCF level 9, unpruned",
        "bohr_per_angstrom": BOHR_PER_ANGSTROM,
        "systems": systems,
    }
    with open(path, "w") as handle:
        json.dump(document, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
```
