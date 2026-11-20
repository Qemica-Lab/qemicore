# Magnetic-operator reference integrals (`magnetic_pyscf.rs`)

Reference values for `tests/magnetic.rs`, written by **PySCF 2.13.0**
(libcint as bundled; NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11, macOS),
generated once, offline, on **2026-10-18** from a local PySCF
installation by the script below:

```sh
python -I generate.py crates/qemicore-ints/tests/fixtures/magnetic_pyscf.rs
```

No test runs Python. Re-running the script reproduces the file byte for byte
(checked on the generation date).

## What is in it

Three systems on one water geometry, rotated off every axis, in bohr:
O (0.1173, −0.2061, 0.3127), H (0.7092, −0.6513, 1.9629),
H (−1.2332, −1.3646, −0.0126); gauge origin (0.3, −0.4, 0.5).

| constant | basis | stored |
|---|---|---|
| `WATER_STO3G` | PySCF's STO-3G numbers, written out in the fixture | every per-system operator and every operator at nucleus 0, element by element; two weighted sums of every matrix |
| `WATER_SPD_CARTESIAN` | O s(2 primitives) p d, H₁ s p, H₂ s; Cartesian d | overlap, ∇, spin-dipolar at O and `h^B` element by element; two weighted sums of every matrix |
| `WATER_SPD_PURE` | the same, pure d | overlap element by element; two weighted sums of every matrix |

The weights are `sin(1 + 0.7 i + 1.9 j)` and `cos(0.3 + 1.1 i − 0.6 j)` over
row `i` and column `j`: non-symmetric, so a transposed or sign-flipped
antisymmetric matrix cannot pass. The basis numbers are stored with the
reference so that no difference between PySCF's and qemicore's basis
libraries can enter.

## How PySCF's integrals were mapped onto qemicore's definitions

Definitions are those of `crate::magnetic` (module docs). PySCF returns the
real part of libcint integrals with their own factors of `i`, signs and
operator orders; the mapping is

| qemicore | from PySCF |
|---|---|
| `D_k` (nabla) | `−int1e_ipovlp` |
| `L_k` (common origin) | `int1e_cg_irxp` |
| Fermi contact at `C` | `eval_gto` at `C`, outer product |
| spin-dipolar `T_kl` at `C` | `G + (4π/3) δ_kl F`, `G = ipiprinv + ipiprinvᵀ + iprinvip + iprinvipᵀ` (transposes over the AO indices; `tr G = −4πF` asserted to 1e-10) |
| PSO `P_k` at `C` | `int1e_prinvxp` |
| `Σ_C Z_C P^C` | `−int1e_pnucxp` (asserted) |
| `S^B_k` | `−int1e_igovlp` |
| `h^B_k` | `−int1e_igkin − int1e_ignuc − ½ int1e_giao_irjxp` |
| `Δ_kl`, common origin | `2 (cg_a11part[k,l] − δ_kl tr)` |
| `Δ_kl`, London | `2 (giao_a11part[k,l] − δ_kl tr) + 2 a01gp[k,l]` |

PySCF's Cartesian `d` components share the `d_xx` normalisation; every
matrix is rescaled by `1/√S_ii` to qemicore's per-component normalisation.

Before anything is written, the script evaluates qemicore's definitions
directly by quadrature on a level-8 PySCF DFT grid for the Cartesian `spd`
system — values, gradients and Laplacians of the basis functions, nothing
from libcint — and requires the mapped PySCF matrices to agree. On the
generation date the largest deviations were: nabla 1.6e-10, angular
momentum 2.3e-10, PSO 6.3e-9, `S^B` 4.7e-11, `h^B` 4.2e-10, common-origin
diamagnetic 2.0e-8, London diamagnetic 1.0e-8, spin-dipolar 1.5e-6 (the
principal-value `1/r³` kernel converges slowest on the grid). That is what
fixes the signs, factors and index orders above independently of both codes.

## Script

```python
"""Reference integrals for qemicore-ints tests/magnetic.rs, from PySCF (libcint).

Run once: python -I generate.py <output .rs path>. Writes a Rust source fixture.
Each PySCF intor is mapped onto qemicore's definition (crate::magnetic docs) and
the mapping is checked here against direct quadrature of that definition on a
level-8 DFT grid for the Cartesian spd system before anything is written.
"""
import sys
import numpy as np
import pyscf
from pyscf import gto, dft

GEOM = [("O", (0.1173, -0.2061, 0.3127)), ("H", (0.7092, -0.6513, 1.9629)),
        ("H", (-1.2332, -1.3646, -0.0126))]
ORIGIN = np.array([0.3, -0.4, 0.5])
PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
EPS = np.zeros((3, 3, 3))
EPS[0, 1, 2] = EPS[1, 2, 0] = EPS[2, 0, 1] = 1
EPS[0, 2, 1] = EPS[2, 1, 0] = EPS[1, 0, 2] = -1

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

def probes(m):
    n = m.shape[0]
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    w1 = np.sin(1.0 + 0.7 * i + 1.9 * j)
    w2 = np.cos(0.3 + 1.1 * i - 0.6 * j)
    return [(w1 * m).sum(), (w2 * m).sum()]

def operators(mol):
    nao = mol.nao
    s = mol.intor("int1e_ovlp")
    d = 1 / np.sqrt(np.diag(s))  # qemicore normalises every Cartesian component
    N = lambda m: d[..., :, None] * m * d[..., None, :]
    out = {"overlap": N(s)}
    for k, a in enumerate("xyz"):
        out[f"nabla.{a}"] = -N(mol.intor("int1e_ipovlp"))[k]
    mol.set_common_orig(ORIGIN)
    for k, a in enumerate("xyz"):
        out[f"angular.{a}"] = N(mol.intor("int1e_cg_irxp"))[k]
    soc = np.zeros((3, nao, nao))
    for c in range(mol.natm):
        C = mol.atom_coord(c)
        mol.set_rinv_orig(C)
        vals = mol.eval_gto("GTOval", [C])[0] * d
        fc = np.outer(vals, vals)
        out[f"fc.{c}"] = fc
        ipip = N(mol.intor("int1e_ipiprinv")).reshape(3, 3, nao, nao)
        iprip = N(mol.intor("int1e_iprinvip")).reshape(3, 3, nao, nao)
        hess = ipip + ipip.transpose(0, 1, 3, 2) + iprip + iprip.transpose(0, 1, 3, 2)
        assert abs(np.trace(hess) + 4 * np.pi * fc).max() < 1e-10
        for p, (k, l) in enumerate(PAIRS):
            out[f"sd.{c}.{p}"] = hess[k, l] + (4 * np.pi / 3) * (k == l) * fc
        pso = N(mol.intor("int1e_prinvxp"))
        for k, a in enumerate("xyz"):
            out[f"pso.{c}.{a}"] = pso[k]
        soc += mol.atom_charge(c) * pso
        a11 = N(mol.intor("int1e_cg_a11part")).reshape(3, 3, nao, nao)
        g11 = N(mol.intor("int1e_giao_a11part")).reshape(3, 3, nao, nao)
        a01 = N(mol.intor("int1e_a01gp")).reshape(3, 3, nao, nao)
        for k in range(3):
            for l in range(3):
                out[f"dia_common.{c}.{3*k+l}"] = 2 * (a11[k, l] - (k == l) * np.trace(a11))
                out[f"dia_london.{c}.{3*k+l}"] = (2 * (g11[k, l] - (k == l) * np.trace(g11))
                                                  + 2 * a01[k, l])
    # int1e_pnucxp is the same sum with the nuclear charges' sign: -sum Z prinvxp.
    assert abs(N(mol.intor("int1e_pnucxp")) + soc).max() < 1e-10
    sb = -N(mol.intor("int1e_igovlp"))
    hb = -N(mol.intor("int1e_igkin")) - N(mol.intor("int1e_ignuc")) - 0.5 * N(mol.intor("int1e_giao_irjxp"))
    for k, a in enumerate("xyz"):
        out[f"soc.{a}"] = soc[k]
        out[f"london_overlap.{a}"] = sb[k]
        out[f"london_h.{a}"] = hb[k]
    return out

def quadrature_check(mol, ops):
    """Direct quadrature of qemicore's definitions; returns the largest deviation per family."""
    nao = mol.nao
    s = mol.intor("int1e_ovlp")
    d = 1 / np.sqrt(np.diag(s))
    g = dft.Grids(mol); g.level = 8; g.build()
    c, w = g.coords, g.weights
    ao = mol.eval_gto("GTOval_cart_deriv2", c) * d
    phi, grad, lap = ao[0], ao[1:4], ao[4] + ao[7] + ao[9]
    q = lambda f, ket: np.einsum("g,gi,gj->ij", w * f, phi, ket)
    one = np.ones(len(w))
    cen = np.array([mol.atom_coord(mol.bas_atom(b)) for b in range(mol.nbas)
                    for _ in range((mol.bas_angular(b) + 1) * (mol.bas_angular(b) + 2) // 2)])
    AB = cen[:, None, :] - cen[None, :, :]
    rO = c - ORIGIN
    dev = {}
    def note(key, ref):
        fam = key.split(".")[0]
        dev[fam] = max(dev.get(fam, 0.0), abs(ops[key] - ref).max())
    for k, a in enumerate("xyz"):
        note(f"nabla.{a}", q(one, grad[k]))
        note(f"angular.{a}", sum(EPS[k, l, m] * q(rO[:, l], grad[m]) for l in range(3) for m in range(3)))
    V = sum(-mol.atom_charge(A) / np.linalg.norm(c - mol.atom_coord(A), axis=1) for A in range(mol.natm))
    rmat = np.array([q(c[:, b], phi) for b in range(3)])
    rh = np.array([q(c[:, b], -0.5 * lap) + q(c[:, b] * V, phi) for b in range(3)])
    for k, a in enumerate("xyz"):
        note(f"london_overlap.{a}", 0.5 * sum(EPS[k, x, y] * AB[:, :, x] * rmat[y] for x in range(3) for y in range(3)))
        LB = sum(EPS[k, l, m] * (q(c[:, l], grad[m]) - cen[None, :, l] * q(one, grad[m]))
                 for l in range(3) for m in range(3))
        note(f"london_h.{a}", 0.5 * sum(EPS[k, x, y] * AB[:, :, x] * rh[y] for x in range(3) for y in range(3)) - 0.5 * LB)
    for C_ in range(mol.natm):
        C = mol.atom_coord(C_)
        rC = c - C; rc = np.linalg.norm(rC, axis=1)
        for p, (k, l) in enumerate(PAIRS):
            note(f"sd.{C_}.{p}", q((3 * rC[:, k] * rC[:, l] - (k == l) * rc**2) / rc**5, phi))
        for k, a in enumerate("xyz"):
            note(f"pso.{C_}.{a}", sum(EPS[k, l, m] * q(rC[:, l] / rc**3, grad[m]) for l in range(3) for m in range(3)))
        for k in range(3):
            for l in range(3):
                tr = sum(q(rC[:, m] * rO[:, m] / rc**3, phi) for m in range(3))
                note(f"dia_common.{C_}.{3*k+l}", (k == l) * tr - q(rC[:, k] * rO[:, l] / rc**3, phi))
                trB = sum(q(rC[:, m] * c[:, m] / rc**3, phi) - cen[None, :, m] * q(rC[:, m] / rc**3, phi) for m in range(3))
                outer = q(rC[:, k] * c[:, l] / rc**3, phi) - cen[None, :, l] * q(rC[:, k] / rc**3, phi)
                phase = sum(EPS[k, x, y] * AB[:, :, x] *
                            sum(EPS[l, u, v] * q(c[:, y] * rC[:, u] / rc**3, grad[v]) for u in range(3) for v in range(3))
                            for x in range(3) for y in range(3))
                note(f"dia_london.{C_}.{3*k+l}", (k == l) * trB - outer + phase)
    return dev

def rust_list(xs):
    return "&[" + ", ".join(repr(float(x)) for x in xs) + "]"

def emit(name, mol, basis, labels, pure, ops, full):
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
    lines.append("    full: &[")
    for key in full:
        lines.append(f"        (\"{key}\", {rust_list(ops[key].ravel())}),")
    lines.append("    ],")
    lines.append("    probes: &[")
    for key, m in ops.items():
        a, b = (float(v) for v in probes(m))
        lines.append(f"        (\"{key}\", [{a!r}, {b!r}]),")
    lines.append("    ],")
    lines.append("};")
    return "\n".join(lines)

def main(path):
    blocks = []
    a = sto3g()
    labels_a = ["O", "H", "H"]
    mol = build(a, labels_a, cart=True)
    ops = operators(mol)
    full_a = [k for k in ops if k == "overlap" or k.startswith("fc.") or k.split(".")[1] in ("0", "x", "y", "z")]
    blocks.append(emit("WATER_STO3G", mol, a, labels_a, False, ops, full_a))
    labels_b = ["O", "H1", "H2"]
    mol = build(SPD, labels_b, cart=True)
    ops = operators(mol)
    dev = quadrature_check(mol, ops)
    for fam, e in sorted(dev.items()):
        print(f"quadrature vs mapped PySCF, {fam}: {e:.1e}", file=sys.stderr)
        # The principal-value 1/r^3 kernel converges slowest on the grid.
        assert e < (5e-6 if fam == "sd" else 1e-7), fam
    full_b = ["overlap", "nabla.x", "nabla.y", "nabla.z"] + [f"sd.0.{p}" for p in range(6)] + \
             [f"london_h.{a}" for a in "xyz"]
    blocks.append(emit("WATER_SPD_CARTESIAN", mol, SPD, labels_b, False, ops, full_b))
    mol = build(SPD, labels_b, cart=False)
    ops = operators(mol)
    blocks.append(emit("WATER_SPD_PURE", mol, SPD, labels_b, True, ops, ["overlap"]))
    header = (f"//! Generated by generate.py (tests/fixtures/MAGNETIC.md) with PySCF {pyscf.__version__}, "
              f"NumPy {np.__version__}. Do not edit.\n"
              "//! Matrices row-major in qemicore's AO order and normalisation; see crate::magnetic.\n\n"
                            "pub(super) struct Spec {\n    pub(super) atom: usize,\n    pub(super) l: u32,\n    pub(super) exponents: &'static [f64],\n"
              "    pub(super) coefficients: &'static [f64],\n}\n\n"
              "pub(super) struct System {\n    pub(super) pure: bool,\n    pub(super) atoms: &'static [(&'static str, [f64; 3])],\n"
              "    pub(super) shells: &'static [Spec],\n    pub(super) full: &'static [(&'static str, &'static [f64])],\n"
              "    pub(super) probes: &'static [(&'static str, [f64; 2])],\n}\n\n"
              "pub(super) const ORIGIN: [f64; 3] = " + rust_list(ORIGIN)[1:] + ";\n\n")
    open(path, "w").write(header + "\n\n".join(blocks) + "\n")

if __name__ == "__main__":
    main(sys.argv[1])
```
