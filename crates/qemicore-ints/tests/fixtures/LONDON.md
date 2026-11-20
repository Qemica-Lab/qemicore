# Two-electron London-integral references (`london_pyscf.rs`)

Reference values for `tests/london.rs`, written by **PySCF 2.13.0**
(libcint as bundled; NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11, macOS),
generated once, offline, on **2026-10-18** from a local PySCF
installation by the script below:

```sh
python -I london.py crates/qemicore-ints/tests/fixtures/london_pyscf.rs
```

No test runs Python. Re-running the script reproduces the file byte for byte
(checked on the generation date).

## What is in it

The three systems of `MAGNETIC.md` — water in STO-3G, and in a small `spd`
basis with Cartesian and with pure `d` — on the same rotated geometry, with
the basis numbers stored beside the reference.

| field | content |
|---|---|
| `probes` | per component `k`, two sums of `Q_k(μν|λσ)` against the non-symmetric weights `sin(1 + 0.7i + 1.9j − 0.4k + 0.3l)` and `cos(0.3 + 1.1i − 0.6j + 0.8k − 1.3l)` |
| `coulomb`, `exchange` | `J^B_k` and `K^B_k` (`crate::magnetic` module docs) of the fixed symmetric density `D_ij = 0.2 cos(0.5 + 0.37(i + j)) + 0.05 sin(0.11 i j)`, element by element |

## Mapping

`Q_k(μν|λσ) = ½ [(A − B) × (μ r ν|λσ)]_k = −int2e_ig1`, the two-electron image
of `S^B = −int1e_igovlp` (`MAGNETIC.md`). Every index is rescaled by `1/√S_ii`
to qemicore's per-component normalisation. Before anything is written the
script checks, on every system, that its dense contraction of the mapped
tensor equals PySCF's own GIAO-NMR builder (the two `_vhf.direct_mapdm`
lines of `pyscf/prop/nmr/rhf.py` `get_jk`, reproduced as written there, with
its `−vj`, `−(vk − vkᵀ)`) — largest difference 6.2e-17 — and that the mapped
tensor is antisymmetric in its first pair and symmetric in its second. That
the mapping gives the right GIAO shieldings end to end is checked in
`qemicore-props` (`tests/fixtures/SPECTRO.md`).

On the generation date the largest deviation of qemicore from the fixture was
1.0e-13 (tolerance 1e-11).

## Script

```python
"""Reference two-electron London (GIAO) integrals for qemicore-ints tests/london.rs, from PySCF (libcint).

Run once: python -I london.py <output .rs path>. Writes a Rust source fixture.
Q_k(mu nu|lam sig) = 1/2 [(A - B) x (mu r nu|lam sig)]_k is mapped onto -int2e_ig1; the
mapping is checked here against PySCF's own GIAO-NMR exchange/Coulomb builder
(pyscf.prop.nmr.rhf.get_jk is not importable without the extension, so its two lines are
reproduced with _vhf.direct_mapdm exactly as written there) before anything is written.
"""
import sys
import numpy as np
import pyscf
from pyscf import gto
from pyscf.scf import _vhf

GEOM = [("O", (0.1173, -0.2061, 0.3127)), ("H", (0.7092, -0.6513, 1.9629)),
        ("H", (-1.2332, -1.3646, -0.0126))]

SPD = {
    "O": [[0, [5.0, 0.4], [1.2, 0.7]], [1, [0.8, 1.0]], [2, [1.1, 1.0]]],
    "H1": [[0, [0.9, 1.0]], [1, [0.7, 1.0]]],
    "H2": [[0, [1.3, 1.0]]],
}


def sto3g():
    return {"O": gto.basis.load("sto-3g", "O"), "H": gto.basis.load("sto-3g", "H")}


def build(basis, labels, cart):
    atoms = [(lab, pos) for lab, (_, pos) in zip(labels, GEOM)]
    return gto.M(atom=atoms, unit="Bohr", basis=basis, cart=cart)


def density(n):
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return 0.2 * np.cos(0.5 + 0.37 * (i + j)) + 0.05 * np.sin(0.11 * i * j)


def weights4(n):
    i, j, k, l = np.meshgrid(*(np.arange(n),) * 4, indexing="ij")
    w1 = np.sin(1.0 + 0.7 * i + 1.9 * j - 0.4 * k + 0.3 * l)
    w2 = np.cos(0.3 + 1.1 * i - 0.6 * j + 0.8 * k - 1.3 * l)
    return w1, w2


def london(mol):
    nao = mol.nao
    s = mol.intor("int1e_ovlp")
    d = 1 / np.sqrt(np.diag(s))
    q = -mol.intor("int2e_ig1").reshape(3, nao, nao, nao, nao)
    q = q * d[:, None, None, None] * d[None, :, None, None] * d[None, None, :, None] * d[None, None, None, :]
    dm = density(nao)
    vj = np.einsum("xijkl,lk->xij", q, dm)
    x = np.einsum("xijkl,jk->xil", q, dm)
    vk = x - x.transpose(0, 2, 1)
    # PySCF's own GIAO-NMR builder (pyscf/prop/nmr/rhf.py get_jk), on PySCF's normalisation.
    dm_pyscf = dm * np.outer(d, d)
    pj, pk = _vhf.direct_mapdm(mol._add_suffix("int2e_ig1"), "a4ij", ("lk->s1ij", "jk->s1il"),
                               dm_pyscf, 3, mol._atm, mol._bas, mol._env)
    pk = pk - np.swapaxes(pk, -1, -2)
    pj, pk = -pj * np.outer(d, d), -pk * np.outer(d, d)
    dev = max(abs(pj - vj).max(), abs(pk - vk).max())
    assert dev < 1e-11, dev
    # antisymmetry in the first pair, symmetry in the second
    assert abs(q + q.transpose(0, 2, 1, 3, 4)).max() < 1e-12
    assert abs(q - q.transpose(0, 1, 2, 4, 3)).max() < 1e-12
    w1, w2 = weights4(nao)
    probes = [[float((w1 * q[k]).sum()), float((w2 * q[k]).sum())] for k in range(3)]
    return q, vj, vk, probes, dev


def rust_list(xs):
    return "&[" + ", ".join(repr(float(x)) for x in xs) + "]"


def emit(name, basis, labels, pure, mol):
    q, vj, vk, probes, dev = london(mol)
    print(f"{name}: PySCF direct_mapdm vs dense contraction {dev:.1e}", file=sys.stderr)
    lines = [f"pub(super) const {name}: System = System {{", f"    pure: {'true' if pure else 'false'},"]
    lines.append("    atoms: &[" + ", ".join(f"(\"{sym}\", [{p[0]!r}, {p[1]!r}, {p[2]!r}])" for sym, p in GEOM) + "],")
    lines.append("    shells: &[")
    for atom, lab in enumerate(labels):
        for shell in basis[lab]:
            prims = shell[1:]
            assert all(len(p) == 2 for p in prims)
            lines.append(f"        Spec {{ atom: {atom}, l: {shell[0]}, exponents: {rust_list(p[0] for p in prims)}, "
                         f"coefficients: {rust_list(p[1] for p in prims)} }},")
    lines.append("    ],")
    lines.append("    probes: [" + ", ".join(f"[{a!r}, {b!r}]" for a, b in probes) + "],")
    lines.append("    coulomb: [" + ", ".join(rust_list(vj[k].ravel()) for k in range(3)) + "],")
    lines.append("    exchange: [" + ", ".join(rust_list(vk[k].ravel()) for k in range(3)) + "],")
    lines.append("};")
    return "\n".join(lines)


def main(path):
    blocks = []
    a = sto3g()
    blocks.append(emit("WATER_STO3G", a, ["O", "H", "H"], False, build(a, ["O", "H", "H"], True)))
    lab = ["O", "H1", "H2"]
    blocks.append(emit("WATER_SPD_CARTESIAN", SPD, lab, False, build(SPD, lab, True)))
    blocks.append(emit("WATER_SPD_PURE", SPD, lab, True, build(SPD, lab, False)))
    header = (f"//! Generated by london.py (tests/fixtures/LONDON.md) with PySCF {pyscf.__version__}, "
              f"NumPy {np.__version__}. Do not edit.\n"
              "//! Row-major, qemicore's AO order and normalisation; see crate::magnetic.\n\n"
              "pub(super) struct Spec {\n    pub(super) atom: usize,\n    pub(super) l: u32,\n"
              "    pub(super) exponents: &'static [f64],\n    pub(super) coefficients: &'static [f64],\n}\n\n"
              "pub(super) struct System {\n    pub(super) pure: bool,\n"
              "    pub(super) atoms: &'static [(&'static str, [f64; 3])],\n    pub(super) shells: &'static [Spec],\n"
              "    pub(super) probes: [[f64; 2]; 3],\n    pub(super) coulomb: [&'static [f64]; 3],\n"
              "    pub(super) exchange: [&'static [f64]; 3],\n}\n\n")
    open(path, "w").write(header + "\n\n".join(blocks) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
```
