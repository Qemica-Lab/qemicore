# GIAO Kohn–Sham shielding references (`giaoks_pyscf.rs`)

Reference values for `tests/nmr_kohn_sham.rs`, written by **PySCF 2.13.0**
with the **PySCF properties extension** (`pyscf.prop.nmr.rks`,
github.com/pyscf/properties at commit
`4eee5a430fb47eca5962f36fdcaf75c2b87e7ede`, Apache-2.0, fetched as GitHub's
archive of that commit (`properties-4eee5a4….tar.gz`, SHA-256
`0106780ae1acdc34aeb5c6cc65c98224c55b3b3f4880cc95c40ae5e3dfb4f76b`) into a
scratch directory and loaded through `PYSCF_EXT_PATH`, not installed; NumPy
2.4.5, SciPy 1.17.1, Python 3.13.11, macOS), first generated on 2026-10-18
and regenerated, offline, on **2026-10-26** with libxc's own PBE and PBE0
(below):

```sh
QEMICORE_GIAOKS_GRIDS=grids.json cargo test -p qemicore-props --test nmr_kohn_sham \
    -- --ignored write_the_fixture_grids
PYSCF_EXT_PATH=<properties checkout> python -I giaoks.py grids.json crates/qemicore-props/tests/fixtures/giaoks_pyscf.rs
```

No test runs Python. Re-running the script reproduces the file byte for byte
(checked on 2026-10-26), and the SVWN cases of the 2026-10-26 file are
byte-identical to those of the 2026-10-18 one.

Regenerated again the same day (2026-10-26) by the same commands, when
`MolecularGrid::build` stopped dropping points by their product weight and
began dropping them by their Becke share alone (`PARTITION_CUTOFF`): the
coarse grid gained the innermost points of each atom (water 6718 → 6875,
HF 4518 → 4626, methane 10830 → 11058), and the references moved by at most
2.7e-10 E_h and 3.3e-10 a.u. of `σ/α²`.

## What is in it

The molecules, geometries (Bohr, rotated off every axis and shifted) and
basis numbers are those of `spectro_pyscf.rs` (`SPECTRO.md`): water in STO-3G
and 6-31G, HF in 6-31G, methane in STO-3G. For each, with SVWN (Slater + VWN5),
PBE and PBE0, closed-shell RKS (`conv_tol 1e-12`, `conv_tol_grad 1e-9`) and
the `pyscf.prop.nmr.rks.NMR` shielding tensors of every atom: GIAO coupled
(`london`), GIAO uncoupled (`london_uncoupled`, `cphf = False`) and common
origin (0.3, −0.4, 0.5) coupled (`common`), as `σ / α²` (PySCF's `α² 10⁶`
divided out, as in `SPECTRO.md`). The SCF energies are stored and compared
first (to 1e-8 E_h). For a pure functional PySCF's `solve_mo1` runs no
coupled solve at all (`with_cphf and is_hybrid_xc`), so `london` and
`london_uncoupled` coincide there — qemicore's statement too.

## The grid is qemicore's

The comparison is of the London exchange-correlation matrix and the
response, not of two grid designs (Mura–Knowles/Becke here, Treutler/NWChem
pruning in PySCF), which on the same molecule differ by far more than the
1e-7 a.u. compared. So PySCF integrates on qemicore's own grid:
`write_the_fixture_grids` writes the points and weights of
`MolecularGrid::build(GridSettings::coarse())` (35 radial shells, degree 17,
pruned: 6875 points for water, 4626 for HF, 11058 for methane) and the script
sets them as `grids.coords` / `grids.weights`, with no AO screening table
(`non0tab = None`) and no small-density pruning (`small_rho_cutoff = 0`).
Water STO-3G and 6-31G share one grid (it depends on the nuclei only). Each
fixture case stores its point count and the test checks it.

The coarse grid is a choice for test speed; it is not converged. Measured in
qemicore on water/6-31G PBE, the largest tensor element moves by 0.06 ppm
from the coarse to the medium grid, 1e-3 ppm from medium to fine, and
4e-6 ppm from fine to an unpruned 120-shell, degree-59 grid.

## PBE and PBE0 are libxc's

SVWN is libxc's `slater,vwn5`, PBE libxc's `pbe,pbe` and PBE0 libxc's
`pbe0`, evaluated by PySCF's own `numint` with nothing replaced. libxc builds
PBE correlation on the `LDA_C_PW_MOD` PW92 constants, and so, since
2026-10-26, does `qemicore_dft::functional::lda` (pointwise to 1.2e-15,
`crates/qemicore-dft/tests/libxc_points.rs`), so the functionals compared
are the same functional.

The 2026-10-18 file was made before that switch, when qemicore's PW92 took
the 1992 paper's constants: its PBE and PBE0 were a hand-written PBE in the
script with those constants (checked against libxc's with the
`LDA_C_PW_MOD` set). Regenerating with libxc's functionals moved those cases
by 1.6e-6 to 2.3e-6 E_h and at most 1.3e-6 a.u. (HF/6-31G, common origin),
the size of the PW92 gap; the SVWN cases did not move at all. Between the
switch and the regeneration `nmr_kohn_sham.rs` held PBE and PBE0 to 3e-6 E_h
and 2e-6 a.u.; it is back to 1e-8 E_h and 1e-7 a.u. for every case.

## The hybrid coupled shieldings are PySCF's equations, solved exactly

As in `SPECTRO.md`, PySCF's `lib.krylov` stops short of convergence on some
coupled solves — here by up to 1.1e-4 a.u. on HF/6-31G PBE0 (GIAO) and
3.9e-7 on water/6-31G PBE0 (common origin). The PBE0 coupled references are
PySCF's own first-order equations — `rks.get_fock` (with `get_vxc_giao`),
`get_ovlp` and `rhf.gen_vind`, whose `hermi = 2` response is the
exact-exchange part only — solved with `numpy.linalg.solve` on the dense
virtual–occupied matrix, then PySCF's `dia` and `para`. Pure-functional and
uncoupled values are PySCF's kernel unchanged.

On 2026-10-26 qemicore's largest deviations from the fixture were 1.8e-9
(water STO-3G), 3.3e-9 (water 6-31G), 5.7e-9 (HF 6-31G) and 3.9e-10
(methane STO-3G) a.u. of `σ/α²` — at most 3e-7 ppm; tolerance 1e-7 a.u. —
and at most 2.7e-12 E_h in the SCF energy (HF/6-31G PBE0); tolerance 1e-8
E_h. PBE and PBE0 alone: at most 4.3e-9 a.u. and 2.7e-12 E_h.

## Script (`giaoks.py`)

```python
"""Reference GIAO and common-origin Kohn-Sham NMR shieldings for qemicore-props, from PySCF 2.13
and the PySCF properties extension (pyscf.prop.nmr.rks), on qemicore's own integration grid.

Run once: PYSCF_EXT_PATH=<properties checkout> python -I giaoks.py <grids.json> <output .rs path>.
<grids.json> is written by the ignored test write_the_fixture_grids in
crates/qemicore-props/tests/nmr_kohn_sham.rs (QEMICORE_GIAOKS_GRIDS=<path>): the points and
weights of qemicore_dft::grid::MolecularGrid at GridSettings::coarse() for each molecule, which
PySCF integrates on unchanged (grids.coords / grids.weights, no AO screening table, no small-rho
pruning). Geometries and basis sets are those of spectro.py (fixtures/SPECTRO.md). Shieldings are
stored as sigma / alpha^2 (PySCF's unit factor divided out).

SVWN is libxc's slater + vwn5, PBE libxc's pbe,pbe and PBE0 libxc's pbe0, all through PySCF's own
numint: libxc builds PBE correlation on LDA_C_PW_MOD, as qemicore does since 2026-10-26.
"""
import json
import sys
import warnings
import numpy as np
import pyscf
from pyscf import dft, gto, lib
from pyscf.data import nist

warnings.simplefilter("ignore")
from pyscf.prop.nmr import rhf as rnmr  # noqa: E402
from pyscf.prop.nmr import rks as knmr  # noqa: E402

ORIGIN = np.array([0.3, -0.4, 0.5])
# label, libxc code (also what is_hybrid_xc reads)
FUNCTIONALS = [("SVWN", "slater,vwn5"), ("PBE", "pbe,pbe"), ("PBE0", "pbe0")]


def rotate(coords):
    # The rotation and shift of spectro.py, so the geometries are bitwise those of its fixture.
    a, b, c = 0.3, -0.7, 1.1
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return np.asarray(coords) @ (rz @ ry @ rx).T + np.array([0.1, -0.2, 0.15])


def water():
    return ["O", "H", "H"], [[0, 0, 0], [0, 1.43, 1.11], [0, -1.43, 1.11]]


def hf():
    return ["F", "H"], [[0, 0, 0], [0, 0, 1.7329]]


def methane():
    t = 2.05 / np.sqrt(3)
    return ["C", "H", "H", "H", "H"], [[0, 0, 0], [t, t, t], [t, -t, -t], [-t, t, -t], [-t, -t, t]]


def mole(geom, basis):
    syms, xyz = geom
    xyz = rotate(xyz)
    return gto.M(atom=list(zip(syms, map(tuple, xyz))), unit="Bohr", basis=basis, verbose=0)


def rust_list(xs):
    return "&[" + ", ".join(repr(float(x)) for x in np.ravel(xs)) + "]"


def exact_mo1(obj, mf):
    """PySCF's own first-order equations (rks get_fock with get_vxc_giao, get_ovlp and the rhf
    gen_vind, whose hermi=2 response is the exact-exchange part only), solved by a dense linear
    solve instead of lib.krylov, as in spectro.py."""
    C, e, occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
    o, v = occ > 0, occ == 0
    no, nmo = int(o.sum()), C.shape[1]
    dm0 = mf.make_rdm1()
    h1 = lib.einsum("xpq,pi,qj->xij", obj.get_fock(dm0), C.conj(), C[:, o])
    s1 = lib.einsum("xpq,pi,qj->xij", obj.get_ovlp(mol=mf.mol), C.conj(), C[:, o])
    vind = rnmr.gen_vind(mf, C, occ)
    ev, eo = e[v], e[o]
    nv = int(v.sum())

    def apply(x):
        return vind(x.reshape(1, nmo, no)).reshape(nmo, no)
    m = np.zeros((nv * no, nv * no))
    for c in range(nv * no):
        x = np.zeros((nmo, no))
        x[v] = np.eye(nv * no)[c].reshape(nv, no)
        m[:, c] = ((ev[:, None] - eo) * x[v] + apply(x)[v]).ravel()
    mo1 = np.zeros((3, nmo, no))
    for k in range(3):
        hs = h1[k] - s1[k] * eo
        fixed = np.zeros((nmo, no))
        fixed[o] = -0.5 * s1[k][o]
        rhs = -(hs[v] + apply(fixed)[v]).ravel()
        mo1[k][o] = fixed[o]
        mo1[k][v] = np.linalg.solve(m, rhs).reshape(nv, no)
    return mo1


def rks(mol, grid, xc):
    mf = dft.RKS(mol)
    mf.xc = xc
    mf.grids.coords = np.asarray(grid["points"], dtype=float)
    mf.grids.weights = np.asarray(grid["weights"], dtype=float)
    mf.grids.non0tab = None
    mf.small_rho_cutoff = 0.0
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 300
    mf.kernel()
    assert mf.converged
    assert len(mf.grids.weights) == len(grid["weights"])
    return mf


def shieldings(mf, molecule, label):
    hybrid = mf._numint.libxc.is_hybrid_xc(mf.xc)
    unit = nist.ALPHA ** 2 * 1e6
    out = {}
    for name, gauge, cphf in [("london", None, True), ("london_uncoupled", None, False),
                              ("common", ORIGIN, True)]:
        obj = knmr.NMR(mf)
        obj.gauge_orig = gauge
        obj.cphf = cphf
        obj.conv_tol = 1e-11
        obj.max_cycle_cphf = 100
        obj.verbose = 0
        kernel = np.asarray(obj.kernel()) / unit
        if cphf and hybrid:
            mo1 = exact_mo1(obj, mf)
            exact = np.asarray(obj.dia(gauge)) + np.asarray(obj.para(mo10=mo1)[0])
            print(f"{molecule} {label} {name}: PySCF kernel vs dense solve "
                  f"{abs(kernel - exact).max():.1e}", file=sys.stderr)
            out[name] = exact
        else:
            out[name] = kernel
    return out


def ks_case(molecule, geom, basis, grid, label, xc):
    mol = mole(geom, basis)
    mf = rks(mol, grid, xc)
    out = shieldings(mf, molecule, label)
    lines = [f"    KsCase {{", f"        molecule: \"{molecule}\",", f"        xc: \"{label}\",",
             f"        points: {len(grid['weights'])},",
             f"        energy: {float(mf.e_tot)!r},"]
    for name, v in out.items():
        lines.append(f"        {name}: {rust_list(v)},")
    lines.append("    },")
    return "\n".join(lines)


def main(grids_path, path):
    grids = json.load(open(grids_path))
    molecules = [("WATER_STO3G", water(), "sto-3g", "WATER_STO3G"),
                 ("WATER_631G", water(), "6-31g", "WATER_STO3G"),
                 ("HF_631G", hf(), "6-31g", "HF_631G"),
                 ("METHANE_STO3G", methane(), "sto-3g", "METHANE_STO3G")]
    blocks = []
    for molecule, geom, basis, grid_key in molecules:
        for label, xc in FUNCTIONALS:
            blocks.append(ks_case(molecule, geom, basis, grids[grid_key], label, xc))
    header = (f"//! Generated by giaoks.py (tests/fixtures/GIAOKS.md) with PySCF {pyscf.__version__} and the\n"
              "//! PySCF properties extension; NumPy " + np.__version__ + ". Do not edit.\n"
              "//! Shielding tensors row-major [atom][k][l] as sigma / alpha^2, on qemicore's coarse grid;\n"
              "//! geometries and basis sets are those of spectro_pyscf.rs.\n\n"
              f"pub(super) const ORIGIN: [f64; 3] = [{float(ORIGIN[0])!r}, {float(ORIGIN[1])!r}, {float(ORIGIN[2])!r}];\n\n"
              "pub(super) struct KsCase {\n    pub(super) molecule: &'static str,\n"
              "    pub(super) xc: &'static str,\n    pub(super) points: usize,\n    pub(super) energy: f64,\n"
              "    pub(super) london: &'static [f64],\n    pub(super) london_uncoupled: &'static [f64],\n"
              "    pub(super) common: &'static [f64],\n}\n\n"
              "pub(super) const CASES: &[KsCase] = &[\n")
    open(path, "w").write(header + "\n".join(blocks) + "\n];\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
```
