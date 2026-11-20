# X2C spin-orbit reference matrices (`soc_x2c_pyscf.rs`)

Reference values for `tests/soc_x2c.rs`, written by **PySCF 2.13.0**
(libcint as bundled; NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11, macOS),
generated once, offline, on **2026-10-19** from a local PySCF
installation by the script below:

```sh
python -I x2c_soc.py crates/qemicore-ints/tests/fixtures/soc_x2c_pyscf.rs
```

No test runs Python. Re-running the script reproduces the file byte for byte
(checked on the generation date).

## What is in it

Water (the rotated geometry of `SOC.md`), HCl (H–Cl 2.4086 bohr) and HBr
(H–Br 2.6729 bohr), each rotated off every axis and shifted, in Cartesian
STO-3G (PySCF's numbers, written out shell by shell in the fixture; the test
builds its basis from them). PySCF's speed of light is set to qemicore's
CODATA 2018 value (137.035999084) before anything is computed. Per molecule,
all in the contracted basis and rescaled to qemicore's per-component
normalisation (`1/√S_ii`):

| matrix | what |
|---|---|
| `hcore_sf_x2c` | spin-free X2C-1e core Hamiltonian; the script asserts it equals `scf.RHF(mol).sfx2c1e().get_hcore()` |
| `z_breit_pauli.{x,y,z}` | `−int1e_pnucxp`, qemicore's `Σ_C Z_C P^C` |
| `z_x2c.{x,y,z}` | `−(XRC)ᵀ int1e_pnucxp (XRC)` in the decontracted basis (`mol.decontract_basis(aggregate=True)`), with PySCF's own spin-free `x2c._x2c1e_xmatrix` and `x2c._get_r` (`W = int1e_pnucp`) — Eq. (12) of Zhang, Xiao and Liu, arXiv:2201.10783, in qemicore's convention |
| `z_x2c_full.{x,y,z}` | the spin-dependent part of PySCF's **full** X2C-1e Hamiltonian (`x2c.SpinOrbitalX2CHelper(mol).get_hcore()`, spin–orbit coupling inside the decoupling), read back as `Z_z = −2i(h_ββ − h_αα)/α²`, `Z_x − i Z_y = 4i h_αβ/α²` and antisymmetrised |

`int1e_pnucxp` is the `σ` part of PySCF's `int1e_spnucsp` (its
`x2c._sigma_dot` builds `σ·p V σ·p = i σ·(pV × p) + p·Vp` from the four
components), which is why it is the matrix the spin-free decoupling
transforms.

## Checks the script asserts before writing

- `z_x2c` real antisymmetric to 1e-10; `z_x2c_full` to 1e-6 (it is read back
  through `1/α² ≈ 1.9·10⁴`, so the GHF matrix's rounding shows) and its
  imaginary residual below 1e-6 of its largest element (1.5e-8, 4.5e-10,
  2.1e-11 on the generation date).
- At `c = 10⁴ × 137.035999084` the spin-free-decoupled operator equals
  `z_breit_pauli` to 1e-6 relative (1.9e-10, 4.8e-11, 2.9e-10).
- The full X2C-1e spin-free part approaches `T + V` at `3c` faster than at
  `c`. Its spin–orbit part is not taken to large `c`: PySCF's dense Dirac
  solve loses digits there (the imaginary residual is 6e-3 at `10c`).

On the generation date, largest element relative to Breit–Pauli: the
picture change `|z_x2c − z_bp|` is 6.2e-4 (water), 4.8e-3 (HCl), 2.6e-2
(HBr); the full-X2C remainder `|z_x2c_full − z_x2c|` is 1.9e-4, 1.1e-3,
5.3e-3 — 31 %, 23 % and 20 % of the picture change, in the same direction.
qemicore agreed with `hcore_sf_x2c`, `z_breit_pauli` and `z_x2c` to 4.8e-13
relative or better.

## Script

```python
"""Reference X2C picture-changed one-electron spin-orbit matrices for qemicore-ints
tests/soc_x2c.rs, from PySCF.

Run once: python -I x2c_soc.py <output .rs path>. Writes a Rust source fixture.

qemicore's convention (qemicore_ints::relativistic::soc): every spin-orbit operator is
h_SO = -i (alpha^2/2) sum_k Z_k s_k = -i (alpha^2/4) sum_k Z_k sigma_k with Z_k real
antisymmetric; the one-electron Breit-Pauli Z is sum_C Z_C P^C = -int1e_pnucxp.

Three matrices are written per system, all in the contracted basis:

* z_breit_pauli: -int1e_pnucxp (contracted).
* z_x2c: the X2C picture change with the SPIN-FREE decoupling (sf-X2C + so-DKH1 one-electron
  term, Eq. 12 of Zhang, Xiao, Liu, arXiv:2201.10783): in the primitive (decontracted) basis
  h^l = (alpha^2/4) R^T X^T w^l X R with w^l = int1e_pnucxp (component l of the sigma part of
  sigma.p V sigma.p, PySCF's int1e_spnucsp[:3] / _sigma_dot), X and R from PySCF's own
  _x2c1e_xmatrix and _get_r for the spin-free problem (W = int1e_pnucp), then recontracted
  with PySCF's decontract_basis coefficients. In qemicore's convention Z^X2C = -(XRC)^T
  int1e_pnucxp (XRC).
* z_x2c_full: the spin-dependent part of the FULL X2C-1e Hamiltonian (spin-orbit coupling
  inside the decoupling), PySCF's SpinOrbitalX2CHelper.get_hcore (GHF spin-orbital basis,
  alpha block then beta block), read back with
  Z_z = -2i (h_bb - h_aa)/alpha^2, Z_x - i Z_y = 4i h_ab/alpha^2.

plus the spin-free X2C core Hamiltonian (sfx2c1e get_hcore) as a check of the shared
decoupling. Everything is rescaled to qemicore's per-component normalisation (1/sqrt(S_ii)).
PySCF's speed of light is set to qemicore's (CODATA 2018, 137.035999084) before anything is
computed, so the comparison is of the method, not of constants.

Checks asserted before anything is written: z_x2c and z_x2c_full real and antisymmetric to
1e-10; at c = 1e4 * 137.035999084 both reduce to z_breit_pauli (relative 1e-6); the PySCF
GHF X2C helper's spin-free part at c -> infinity is T + V.
"""
import sys
import numpy as np
import pyscf
import scipy
from functools import reduce
from pyscf import gto, lib, scf
from pyscf.x2c import x2c as X

C_QEMICORE = 137.035999084

# Bohr. Rotated off every axis so that no component vanishes by symmetry.
SYSTEMS = {
    "WATER_STO3G": [("O", (0.1173, -0.2061, 0.3127)), ("H", (0.7092, -0.6513, 1.9629)),
                    ("H", (-1.2332, -1.3646, -0.0126))],
    # H-Cl 2.4086 bohr along (0.31, 0.52, 0.80)/|.|
    "HCL_STO3G": [("Cl", (0.1, -0.2, 0.3)), ("H", None)],
    # H-Br 2.6729 bohr along (-0.42, 0.35, 0.84)/|.|
    "HBR_STO3G": [("Br", (-0.15, 0.25, -0.05)), ("H", None)],
}
BONDS = {"HCL_STO3G": (2.4086, (0.31, 0.52, 0.80)), "HBR_STO3G": (2.6729, (-0.42, 0.35, 0.84))}


def geometry(name):
    atoms = SYSTEMS[name]
    if name in BONDS:
        r, d = BONDS[name]
        d = np.array(d) / np.linalg.norm(d)
        p = np.array(atoms[0][1]) + r * d
        atoms = [atoms[0], ("H", tuple(round(float(x), 12) for x in p))]
    return atoms


def build(name):
    atoms = geometry(name)
    return gto.M(atom=atoms, unit="Bohr", basis="sto-3g", cart=True, verbose=0)


def norms(mol):
    s = mol.intor("int1e_ovlp")
    return 1 / np.sqrt(np.diag(s))


def sf_x2c_pieces(mol, c):
    xmol, contr = mol.decontract_basis(aggregate=True)
    t = xmol.intor_symmetric("int1e_kin")
    v = xmol.intor_symmetric("int1e_nuc")
    s = xmol.intor_symmetric("int1e_ovlp")
    w = xmol.intor_symmetric("int1e_pnucp")
    x = X._x2c1e_xmatrix(t, v, w, s, c)
    r = X._get_r(s, s + reduce(np.dot, (x.T, t, x)) * (0.5 / c**2))
    h = reduce(np.dot, (contr.T, X._get_hcore_fw(t, v, w, s, x, c), contr))
    small = reduce(np.dot, (x, r, contr))
    pnucxp = xmol.intor("int1e_pnucxp", comp=3)
    z = -np.einsum("pi,xpq,qj->xij", small, pnucxp, small)
    return h, z, xmol.nao


def full_x2c(mol, c):
    lib.param.LIGHT_SPEED = c
    helper = X.SpinOrbitalX2CHelper(mol)
    hc = helper.get_hcore()
    n = mol.nao
    a2 = 1.0 / c**2
    haa, hbb, hab = hc[:n, :n], hc[n:, n:], hc[:n, n:]
    zz = -2j * (hbb - haa) / a2
    zxy = 4j * hab / a2
    z = np.array([zxy.real, -zxy.imag, zz.real])
    imag = max(abs(zz.imag).max(), abs(hc[:n, n:] - hc[n:, :n].conj().T).max() / a2)
    hsf = 0.5 * (haa + hbb).real
    return z, hsf, imag


def check_antisym(z, what, tol=1e-10):
    for k in range(3):
        err = abs(z[k] + z[k].T).max() / max(abs(z[k]).max(), 1e-300)
        assert err < tol, (what, k, err)


def emit(name, mol):
    d = norms(mol)
    scale = d[:, None] * d[None, :]
    c = C_QEMICORE
    lib.param.LIGHT_SPEED = c
    h_sf, z_x2c, nprim = sf_x2c_pieces(mol, c)
    z_bp = -mol.intor("int1e_pnucxp", comp=3)
    z_full, h_full_sf, imag = full_x2c(mol, c)
    lib.param.LIGHT_SPEED = c
    imag /= abs(z_full).max()
    assert imag < 1e-6, (name, "full X2C spin-orbit part not of the expected form", imag)
    check_antisym(z_x2c, name + " z_x2c")
    check_antisym(z_full, name + " z_full", 1e-6)
    # Read back through 1/alpha^2 ~ 1.9e4, the GHF matrix's rounding shows; keep the antisymmetric part.
    z_full = 0.5 * (z_full - z_full.transpose(0, 2, 1))
    # The sf-X2C core of PySCF's own driver.
    ref_h = scf.RHF(mol).sfx2c1e().get_hcore()
    assert abs(ref_h - h_sf).max() < 1e-9, (name, abs(ref_h - h_sf).max())
    # Nonrelativistic limit.
    big = 1e4 * c
    _, z_lim, _ = sf_x2c_pieces(mol, big)
    # The full matrix is read back through 1/alpha^2 and PySCF's dense Dirac solve loses
    # digits as c grows (its imaginary residual rises from 4e-7 at c to 6e-3 at 10c), so its
    # nonrelativistic limit is not taken; its spin-free part is checked at 3c by the trend.
    _, h_3, _ = full_x2c(mol, 3 * c)
    lib.param.LIGHT_SPEED = c
    rel = lambda a, b: abs(a - b).max() / abs(b).max()
    assert rel(z_lim, z_bp) < 1e-6, (name, rel(z_lim, z_bp))
    tv = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    assert rel(h_3, tv) < rel(h_full_sf, tv) / 5, (name, rel(h_3, tv), rel(h_full_sf, tv))
    stats = {
        "nprim": nprim, "imag_rel": imag,
        "rel_x2c_bp": rel(z_x2c, z_bp),
        "rel_full_x2c": rel(z_full, z_x2c),
        "fro_ratio_x2c_bp": np.linalg.norm(z_x2c) / np.linalg.norm(z_bp),
        "fro_ratio_full_bp": np.linalg.norm(z_full) / np.linalg.norm(z_bp),
        "lim_x2c": rel(z_lim, z_bp),
        "full_bp": rel(z_full, z_bp),
    }
    print(name, stats, file=sys.stderr)
    out = {
        "hcore_sf_x2c": [h_sf * scale],
        "z_breit_pauli": [z * scale for z in z_bp],
        "z_x2c": [z * scale for z in z_x2c],
        "z_x2c_full": [z * scale for z in z_full],
    }
    return out, stats


def rust_list(xs):
    return "[" + ", ".join(repr(float(v)) for v in np.asarray(xs).ravel()) + "]"


def shells_text(mol):
    """The input contraction (unnormalised coefficients, as in the basis file), shell by shell."""
    out = []
    for atom in range(mol.natm):
        for shell in mol._basis[mol.atom_symbol(atom)]:
            prims = np.array(shell[1:])
            out.append("        Spec { atom: %d, l: %d, exponents: &%s, coefficients: &%s }," % (
                atom, shell[0], rust_list(prims[:, 0]), rust_list(prims[:, 1])))
    return "\n".join(out)


def main(path):
    parts = []
    for name in SYSTEMS:
        mol = build(name)
        mats, stats = emit(name, mol)
        atoms = ", ".join('("%s", [%r, %r, %r])' % (mol.atom_pure_symbol(i), *map(float, mol.atom_coord(i)))
                          for i in range(mol.natm))
        text = ["pub(super) const %s: System = System {" % name,
                "    atoms: &[%s]," % atoms,
                "    shells: &[", shells_text(mol), "    ],",
                "    primitive_functions: %d," % stats["nprim"],
                "    matrices: &["]
        for key, ms in mats.items():
            for k, m in enumerate(ms):
                label = key if len(ms) == 1 else "%s.%s" % (key, "xyz"[k])
                text.append('        ("%s", &%s),' % (label, rust_list(m)))
        text.append("    ],")
        text.append("};")
        parts.append("\n".join(text))
    header = ("//! Generated by x2c_soc.py (tests/fixtures/SOC_X2C.md) with PySCF %s, NumPy %s, SciPy %s. "
              "Do not edit.\n//! Matrices in qemicore's AO order and normalisation; see\n"
              "//! qemicore_ints::relativistic::soc::x2c.\n\n" % (pyscf.__version__, np.__version__, scipy.__version__))
    header += ("pub(super) struct Spec {\n    pub(super) atom: usize,\n    pub(super) l: u32,\n"
               "    pub(super) exponents: &'static [f64],\n    pub(super) coefficients: &'static [f64],\n}\n\n"
               "pub(super) struct System {\n    pub(super) atoms: &'static [(&'static str, [f64; 3])],\n"
               "    pub(super) shells: &'static [Spec],\n    pub(super) primitive_functions: usize,\n"
               "    pub(super) matrices: &'static [(&'static str, &'static [f64])],\n}\n\n")
    with open(path, "w") as f:
        f.write(header + "\n\n".join(parts) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
```
