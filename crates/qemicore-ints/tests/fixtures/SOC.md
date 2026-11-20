# Two-electron spin-orbit reference integrals (`soc_pyscf.rs`)

Reference values for `tests/soc_mean_field.rs`, written by **PySCF 2.13.0**
(libcint as bundled; NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11, macOS),
generated once, offline, on **2026-10-18** from a local PySCF
installation by the script below:

```sh
python -I generate_ints.py crates/qemicore-ints/tests/fixtures/soc_pyscf.rs
```

No test runs Python. Re-running the script reproduces the file byte for byte
(checked on the generation date).

## What is in it

The three water systems of `MAGNETIC.md` (same rotated geometry in bohr, same
STO-3G and `spd` basis numbers, written out in the fixture):

| constant | stored |
|---|---|
| `WATER_STO3G` | every `int2e_p1vxp1` element (3 × 7⁴); two four-index weightings per component; the mean-field matrices |
| `WATER_SPD_CARTESIAN`, `WATER_SPD_PURE` | two four-index weightings per component; the mean-field matrices |

The weightings are `sin(1 + 0.7i + 1.9j − 0.4k + 1.3l)` and
`cos(0.3 + 1.1i − 0.6j + 0.8k + 0.5l)`: non-symmetric, so a transposed or
sign-flipped index pair cannot pass. The mean-field matrices — one-electron
(`−int1e_pnucxp`), Coulomb `vj`, exchange `vk` and the total
`Z = −(int1e_pnucxp + vj − 1.5 vk)`, for the full and the one-centre variant —
are built for the fixed symmetric density
`D_ij = 0.3 cos(0.2 + 0.4(i + j)) + 0.5 cos(0.9i) cos(0.9j) + 0.2 δ_ij`
with PySCF's own `get_jk` contraction strings (`prop/gtensor/uhf.py` in the
pyscf/properties package: `'lk->s2ij'`, `'jk->s1il'`, `'li->s1kj'`), written
out as `einsum`s. Everything is rescaled to qemicore's per-component
normalisation (`1/√S_ii`).

## The independent check

`int2e_p1vxp1` is `(p* μ, × p ν | λ σ)`; qemicore's definition is
`⟨μλ|(r₁₂ × ∇₁)_k/r₁₂³|νσ⟩`. Integration by parts makes them equal, sign
included. Before anything is written the script confirms it without either
code's two-electron kernel: with a unit-normalised `s` function of exponent
`4·10⁷` at `C = (0.4, 0.1, −0.3)` in the ket pair, `(μν|ss)_k` must be the
one-electron PSO integral `int1e_prinvxp` at `C`. On the generation date the
relative deviation was 3.3e-8 (Cartesian `spd`) and 2.6e-8 (pure `spd`); the
script also asserts the bra antisymmetry and ket symmetry of the stored tensor.

## Script

```python
"""Reference two-electron spin-orbit integrals and SOMF matrices for
qemicore-ints tests/soc_mean_field.rs, from PySCF (libcint).

Run once: python -I generate_ints.py <output .rs path>. Writes a Rust source fixture.

qemicore's integral is (mu nu|la si)_k = <mu la| (r12 x nabla_1)_k / r12^3 |nu si>,
which is libcint's int2e_p1vxp1 (p* mu, cross p nu | la si) after integration by
parts. Before anything is written the script checks that identification
independently: with a very tight normalised s function at a point C in the ket
pair, (mu nu|ss)_k must approach the one-electron PSO integral int1e_prinvxp
at C (= <mu|(r_C x nabla)_k / r_C^3|nu>, the definition in crate::magnetic).

The mean field follows PySCF prop/gtensor/uhf.py (pyscf/properties):
get_jk contracts int2e_p1vxp1 with 'lk->s2ij' (J), 'jk->s1il' and 'li->s1kj'
(the two exchange terms, summed); the SOMF branch is ej - 1.5 ek over the total
density, added to int1e_pnucxp. qemicore's real matrix is
Z = sum_C Z_C P^C - J + 1.5 K = -(int1e_pnucxp + vj - 1.5 vk).
The one-centre (AMFI-style) variant is get_jk_amfi: only quartets with all four
functions on one atom, with that atom's block of the density.
"""
import sys
import numpy as np
import pyscf
from pyscf import gto

GEOM = [("O", (0.1173, -0.2061, 0.3127)), ("H", (0.7092, -0.6513, 1.9629)),
        ("H", (-1.2332, -1.3646, -0.0126))]

def sto3g():
    return {"O": gto.basis.load("sto-3g", "O"), "H": gto.basis.load("sto-3g", "H")}

SPD = {
    "O": [[0, [5.0, 0.4], [1.2, 0.7]], [1, [0.8, 1.0]], [2, [1.1, 1.0]]],
    "H1": [[0, [0.9, 1.0]], [1, [0.7, 1.0]]],
    "H2": [[0, [1.3, 1.0]]],
}

def build(basis, labels, cart):
    atoms = [(lab, pos) for lab, (_, pos) in zip(labels, GEOM)]
    return gto.M(atom=atoms, unit="Bohr", basis=basis, cart=cart)

def norms(mol):
    s = mol.intor("int1e_ovlp")
    return 1 / np.sqrt(np.diag(s))  # qemicore normalises every Cartesian component

def density(n):
    i = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    return 0.3 * np.cos(0.2 + 0.4 * (i + j)) + 0.5 * np.cos(0.9 * i) * np.cos(0.9 * j) + 0.2 * (i == j)

def so_eri(mol):
    d = norms(mol)
    nao = mol.nao
    g = mol.intor("int2e_p1vxp1", comp=3).reshape(3, nao, nao, nao, nao)
    return g * d[None, :, None, None, None] * d[None, None, :, None, None] \
             * d[None, None, None, :, None] * d[None, None, None, None, :]

def jk(g, dm):
    vj = np.einsum("xijkl,lk->xij", g, dm)
    vk = np.einsum("xijkl,jk->xil", g, dm) + np.einsum("xijkl,li->xkj", g, dm)
    return vj, vk

def one_centre(mol, g):
    atom_of = np.zeros(mol.nao, dtype=int)
    for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        atom_of[p0:p1] = atom
    same = (atom_of[:, None, None, None] == atom_of[None, :, None, None]) \
         & (atom_of[:, None, None, None] == atom_of[None, None, :, None]) \
         & (atom_of[:, None, None, None] == atom_of[None, None, None, :])
    return g * same[None]

def somf(mol, g, dm):
    d = norms(mol)
    pnucxp = mol.intor("int1e_pnucxp", comp=3) * d[None, :, None] * d[None, None, :]
    vj, vk = jk(g, dm)
    return -(pnucxp + vj - 1.5 * vk), vj, vk, -pnucxp

def identity_check(mol, basis, labels):
    """(mu nu|ss)_k with a tight unit s charge at C -> int1e_prinvxp at C."""
    C = np.array([0.4, 0.1, -0.3])
    atoms = [(lab, pos) for lab, (_, pos) in zip(labels, GEOM)] + [("X", tuple(C))]
    b = dict(basis)
    b["X"] = [[0, [4.0e7, 1.0]]]
    big = gto.M(atom=atoms, unit="Bohr", basis=b, cart=mol.cart)
    nao = mol.nao
    g = big.intor("int2e_p1vxp1", comp=3).reshape(3, nao + 1, nao + 1, nao + 1, nao + 1)
    s = big.intor("int1e_ovlp")
    lim = g[:, :nao, :nao, nao, nao] / s[nao, nao]
    mol.set_rinv_orig(C)
    pso = mol.intor("int1e_prinvxp", comp=3)
    return abs(lim - pso).max() / abs(pso).max()

def probes4(t):
    n = t.shape[0]
    i, j, k, l = np.meshgrid(*(np.arange(n),) * 4, indexing="ij")
    w1 = np.sin(1.0 + 0.7 * i + 1.9 * j - 0.4 * k + 1.3 * l)
    w2 = np.cos(0.3 + 1.1 * i - 0.6 * j + 0.8 * k + 0.5 * l)
    return [(w1 * t).sum(), (w2 * t).sum()]

def rust_list(xs):
    return "&[" + ", ".join(repr(float(x)) for x in xs) + "]"

def emit(name, mol, basis, labels, pure, full_eri):
    g = so_eri(mol)
    n = mol.nao
    dm = density(n)
    total, vj, vk, one = somf(mol, g, dm)
    g1 = one_centre(mol, g)
    total1, vj1, vk1, _ = somf(mol, g1, dm)
    lines = [f"pub(super) const {name}: System = System {{"]
    lines.append(f"    pure: {'true' if pure else 'false'},")
    lines.append("    atoms: &[" + ", ".join(
        f"(\"{sym}\", [{p[0]!r}, {p[1]!r}, {p[2]!r}])" for sym, p in GEOM) + "],")
    lines.append("    shells: &[")
    for atom, lab in enumerate(labels):
        for shell in basis[lab]:
            l = shell[0]
            prims = shell[1:]
            assert all(len(p) == 2 for p in prims), "single contraction column only"
            lines.append(f"        Spec {{ atom: {atom}, l: {l}, exponents: {rust_list(p[0] for p in prims)}, "
                         f"coefficients: {rust_list(p[1] for p in prims)} }},")
    lines.append("    ],")
    if full_eri:
        lines.append("    eri: &[")
        for k in range(3):
            lines.append(f"        {rust_list(g[k].ravel())},")
        lines.append("    ],")
    else:
        lines.append("    eri: &[],")
    lines.append("    eri_probes: [" + ", ".join(
        "[" + ", ".join(repr(float(v)) for v in probes4(g[k])) + "]" for k in range(3)) + "],")
    lines.append("    matrices: &[")
    for key, m in [("one_electron", one), ("coulomb", vj), ("exchange", vk), ("total", total),
                   ("one_centre.coulomb", vj1), ("one_centre.exchange", vk1),
                   ("one_centre.total", total1)]:
        for k, a in enumerate("xyz"):
            lines.append(f"        (\"{key}.{a}\", {rust_list(m[k].ravel())}),")
    lines.append("    ],")
    lines.append("};")
    return "\n".join(lines), g

def main(path):
    blocks = []
    a = sto3g()
    labels_a = ["O", "H", "H"]
    mol = build(a, labels_a, cart=True)
    text, g = emit("WATER_STO3G", mol, a, labels_a, False, True)
    blocks.append(text)
    labels_b = ["O", "H1", "H2"]
    for cart, name in [(True, "WATER_SPD_CARTESIAN"), (False, "WATER_SPD_PURE")]:
        mol = build(SPD, labels_b, cart=cart)
        err = identity_check(mol, SPD, labels_b)
        print(f"{name}: tight-charge limit vs int1e_prinvxp, relative {err:.1e}", file=sys.stderr)
        assert err < 1e-4, err
        text, g = emit(name, mol, SPD, labels_b, not cart, False)
        # Symmetry of the stored definition: antisymmetric bra, symmetric ket.
        assert abs(g + g.transpose(0, 2, 1, 3, 4)).max() < 1e-12
        assert abs(g - g.transpose(0, 1, 2, 4, 3)).max() < 1e-12
        blocks.append(text)
    header = (f"//! Generated by generate_ints.py (tests/fixtures/SOC.md) with PySCF {pyscf.__version__}, "
              f"NumPy {np.__version__}. Do not edit.\n"
              "//! Integrals and matrices in qemicore's AO order and normalisation; see\n"
              "//! qemicore_ints::relativistic::soc::mean_field.\n\n"
              "pub(super) struct Spec {\n    pub(super) atom: usize,\n    pub(super) l: u32,\n"
              "    pub(super) exponents: &'static [f64],\n    pub(super) coefficients: &'static [f64],\n}\n\n"
              "pub(super) struct System {\n    pub(super) pure: bool,\n"
              "    pub(super) atoms: &'static [(&'static str, [f64; 3])],\n"
              "    pub(super) shells: &'static [Spec],\n    pub(super) eri: &'static [&'static [f64]],\n"
              "    pub(super) eri_probes: [[f64; 2]; 3],\n"
              "    pub(super) matrices: &'static [(&'static str, &'static [f64])],\n}\n\n")
    open(path, "w").write(header + "\n\n".join(blocks) + "\n")

if __name__ == "__main__":
    main(sys.argv[1])
```
