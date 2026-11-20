# Magnetic-resonance property references (`spectro_pyscf.rs`)

Reference values for `tests/spectroscopy.rs`, written by **PySCF 2.13.0** with
the **PySCF properties extension** (`pyscf.prop`, github.com/pyscf/properties
at commit `4eee5a430fb47eca5962f36fdcaf75c2b87e7ede`, 2024-11-07, cloned into
a scratch directory and loaded through `PYSCF_EXT_PATH`, not installed;
NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11, macOS), generated once, offline, on
**2026-10-18** by the script below:

```sh
PYSCF_EXT_PATH=<properties checkout> python -I spectro.py crates/qemicore-props/tests/fixtures/spectro_pyscf.rs
```

No test runs Python. Re-running the script reproduces the file byte for byte
(checked on the generation date).

## What is in it

Every geometry is rotated off every axis and shifted (Bohr), so no tensor is
diagonal. PySCF's basis numbers are stored with each case and the tests build
their basis from them, so no difference between the two basis libraries can
enter; the SCF energies are stored and compared first (to 1e-9 E_h).

| case | reference | stored |
|---|---|---|
| `WATER_STO3G`, `WATER_631G`, `HF_631G`, `METHANE_STO3G` | RHF (`conv_tol 1e-12`, `conv_tol_grad 1e-9`) | `pyscf.prop.nmr.RHF` shielding tensors of every atom: GIAO coupled (`london`), GIAO uncoupled (`london_uncoupled`, `cphf = False`), common origin (0.3, −0.4, 0.5) coupled (`common`) |
| `METHYL_STO3G` (planar CH₃), `AMIDOGEN_631G` (NH₂), `HYDROGEN_631G` (H atom) | UHF, doublet | `pyscf.prop.hfc.uhf.HFC.make_fcdip` (Fermi contact + spin-dipolar, no spin–orbit term) of every atom, raw and in MHz; `pyscf.prop.gtensor.uhf.GTensor.dia` (RMC + one-electron gauge correction) in GIAO and common gauge |

OH was asked for and is not here: its ²Π ground state has a degenerate π pair,
so which π orbital a UHF run singly occupies — and therefore every tensor — is
arbitrary and need not agree between two programs.

## Units

Every tensor is stored in atomic units with PySCF's own unit factor divided
out — `σ / α²` (PySCF multiplies by `α² 10⁶`), the hyperfine contraction
`Tr[(T + (8π/3) F) P^s]` (PySCF multiplies by `α² g_e g_N μ_N / (4S) · E_h/h`,
written as in `make_fcdip`), and `Δg / α²` — so the tests compare definitions,
not CODATA editions (PySCF's `nist.py` is CODATA 2014, qemicore's 2018). PySCF's
`α` and its MHz output are stored too and checked against qemicore's own
constants to 1e-9 and 1e-6 relative.

The `g`-shift is taken with `qed_fac = 1`, `mb = False`, `dia_soc2e = False`
and PySCF's Koseki effective-charge screening replaced by the bare charge
(`koseki_charge = lambda z: z`), which is qemicore's default
(`gtensor::Charges::Bare`).

## The coupled shieldings are PySCF's equations, solved exactly

PySCF's NMR solve (`lib.krylov` inside `scf.cphf.solve`) stops a few parts in
10⁷ short of convergence on the 6-31G cases whatever `conv_tol` is set to:
the GIAO kernel and a dense solve of the same equations differ by up to
1.2e-5 a.u. (`σ/α²`) on HF/6-31G and by 4.7e-6 on the common-origin water
6-31G oxygen. The coupled references are therefore PySCF's own first-order
equations — its `get_fock` (`F^B`), `get_ovlp` (`S^B`) and `gen_vind` response
kernel from `pyscf/prop/nmr/rhf.py`, the occupied block `−½ S^B` as in its
`solve_withs1` — solved with `numpy.linalg.solve` on the dense virtual–occupied
matrix built by applying `gen_vind` to unit vectors, then PySCF's own `dia` and
`para`. The script prints the kernel-versus-dense difference per case; an
independent dense solve of the common-origin water 6-31G case, built from
PySCF's two-electron integrals and the textbook equations, agreed with
qemicore to 3.6e-9 before this was adopted. The uncoupled values are
PySCF's kernel unchanged.

On the generation date qemicore's largest deviations from the fixture were
4.5e-9 a.u. (`σ/α²`, i.e. 2.4e-7 ppm; tolerance 1e-7 a.u.) for the shieldings,
1.5e-8 a.u. for the hyperfine contraction (NH₂; tolerance 1e-7) and below
1e-8 for the `g`-shift terms.

## Script

```python
"""Reference NMR shieldings, hyperfine tensors and g-shift terms for qemicore-props, from
PySCF 2.13 and the PySCF properties extension (pyscf.prop).

Run once: PYSCF_EXT_PATH=<properties checkout> python -I spectro.py <output .rs path>.
Every property is stored in atomic units with PySCF's own unit factor divided out, so the
Rust tests compare definitions, not the two programs' CODATA editions; PySCF's factors are
stored beside them for a units check.
"""
import sys
import warnings
import numpy as np
import pyscf
from pyscf import gto, lib, scf
from pyscf.data import nist

warnings.simplefilter("ignore")
from pyscf.prop import nmr as pnmr  # noqa: E402
from pyscf.prop import hfc as phfc  # noqa: E402
from pyscf.prop.gtensor import uhf as pg  # noqa: E402

ORIGIN = np.array([0.3, -0.4, 0.5])


def rotate(coords):
    # A fixed rotation off every axis, then a shift, so no tensor is diagonal.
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


def methyl():
    r = 2.04
    return ["C", "H", "H", "H"], [[0, 0, 0], [r, 0, 0], [-r / 2, r * np.sqrt(3) / 2, 0],
                                  [-r / 2, -r * np.sqrt(3) / 2, 0]]


def amidogen():
    r, th = 1.93, np.radians(103.0) / 2
    return ["N", "H", "H"], [[0, 0, 0], [0, r * np.sin(th), r * np.cos(th)], [0, -r * np.sin(th), r * np.cos(th)]]


def mole(geom, basis, spin=0):
    syms, xyz = geom
    xyz = rotate(xyz)
    m = gto.M(atom=list(zip(syms, map(tuple, xyz))), unit="Bohr", basis=basis, spin=spin, verbose=0)
    return m, list(zip(syms, xyz))


def rust_list(xs):
    return "&[" + ", ".join(repr(float(x)) for x in np.ravel(xs)) + "]"


def basis_rs(mol):
    # The un-normalised input coefficients, exactly as the basis library lists them.
    lines = []
    for atom in range(mol.natm):
        for shell in mol._basis[mol.atom_symbol(atom)]:
            prims = shell[1:]
            assert all(len(p) == 2 for p in prims), "single contraction column only"
            lines.append(f"        Spec {{ atom: {atom}, l: {shell[0]}, exponents: {rust_list([p[0] for p in prims])}, "
                         f"coefficients: {rust_list([p[1] for p in prims])} }},")
    return "&[\n" + "\n".join(lines) + "\n    ]"


def atoms_rs(atoms):
    return "&[" + ", ".join(f"(\"{s}\", [{float(p[0])!r}, {float(p[1])!r}, {float(p[2])!r}])" for s, p in atoms) + "]"


def exact_mo1(obj, mf):
    """PySCF's own first-order equations (pyscf.prop.nmr.rhf.solve_mo1 with its h1, s1 and
    gen_vind), solved by a dense linear solve instead of lib.krylov, whose stopping rule
    leaves the coupled result a few parts in 10^7 short on 6-31G (see SPECTRO.md)."""
    from pyscf.prop.nmr import rhf as rnmr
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


def nmr_case(name, geom, basis):
    mol, atoms = mole(geom, basis)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 300
    mf.kernel()
    assert mf.converged
    unit = nist.ALPHA ** 2 * 1e6
    out = {}
    for label, gauge, cphf in [("london", None, True), ("london_uncoupled", None, False),
                               ("common", ORIGIN, True)]:
        obj = pnmr.RHF(mf)
        obj.gauge_orig = gauge
        obj.cphf = cphf
        obj.conv_tol = 1e-11
        obj.max_cycle_cphf = 100
        obj.verbose = 0
        kernel = np.asarray(obj.kernel()) / unit
        if cphf:
            mo1 = exact_mo1(obj, mf)
            dia = np.asarray(obj.dia(gauge))
            para = np.asarray(obj.para(mo10=mo1)[0])
            exact = dia + para
            print(f"{name} {label}: PySCF kernel vs dense solve {abs(kernel - exact).max():.1e}", file=sys.stderr)
            out[label] = exact
        else:
            out[label] = kernel
    lines = [f"pub(super) const {name}: NmrCase = NmrCase {{",
             f"    atoms: {atoms_rs(atoms)},", f"    basis: {basis_rs(mol)},",
             f"    energy: {float(mf.e_tot)!r},"]
    for label, v in out.items():
        lines.append(f"    {label}: {rust_list(v)},")
    lines.append("};")
    return "\n".join(lines)


def open_case(name, geom, basis, spin):
    mol, atoms = mole(geom, basis, spin)
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 300
    mf.kernel()
    assert mf.converged
    dm = mf.make_rdm1()
    obj = phfc.uhf.HFC(mf)
    obj.verbose = 0
    hfc = np.asarray(obj.make_fcdip(dm))
    # Divide out PySCF's prefactor per nucleus: fac * g_N * nuc_mag.
    effspin = mol.spin * .5
    fac = nist.ALPHA ** 2 / 2 / effspin * (.5 * nist.G_ELECTRON) * nist.HARTREE2J / nist.PLANCK * 1e-6
    nuc_mag = .5 * (nist.E_MASS / nist.PROTON_MASS)
    gn = np.array([phfc.uhf.get_nuc_g_factor(mol.atom_symbol(i)) for i in range(mol.natm)])
    raw = hfc / (fac * nuc_mag * gn)[:, None, None]
    # The spin-orbit-free g-shift terms with bare charges (Koseki screening off).
    pg.koseki_charge = lambda z: z
    gobj = pg.GTensor(mf)
    gobj.verbose = 0
    gobj.dia_soc2e = False
    gobj.mb = False
    g_london = np.asarray(gobj.dia(dm, None)) / nist.ALPHA ** 2
    g_common = np.asarray(gobj.dia(dm, ORIGIN)) / nist.ALPHA ** 2
    s2 = mf.spin_square()[0]
    lines = [f"pub(super) const {name}: OpenCase = OpenCase {{",
             f"    atoms: {atoms_rs(atoms)},", f"    basis: {basis_rs(mol)},",
             f"    multiplicity: {mol.spin + 1},", f"    energy: {float(mf.e_tot)!r},",
             f"    s_squared: {float(s2)!r},",
             f"    hyperfine_au: {rust_list(raw)},",
             f"    hyperfine_mhz: {rust_list(hfc)},",
             f"    g_london_au: {rust_list(g_london)},",
             f"    g_common_au: {rust_list(g_common)},",
             "};"]
    return "\n".join(lines)


def main(path):
    blocks = [
        nmr_case("WATER_STO3G", water(), "sto-3g"),
        nmr_case("WATER_631G", water(), "6-31g"),
        nmr_case("HF_631G", hf(), "6-31g"),
        nmr_case("METHANE_STO3G", methane(), "sto-3g"),
        open_case("METHYL_STO3G", methyl(), "sto-3g", 1),
        open_case("AMIDOGEN_631G", amidogen(), "6-31g", 1),
        open_case("HYDROGEN_631G", (["H"], [[0, 0, 0]]), "6-31g", 1),
    ]
    header = (f"//! Generated by spectro.py (tests/fixtures/SPECTRO.md) with PySCF {pyscf.__version__} and the\n"
              "//! PySCF properties extension; NumPy " + np.__version__ + ". Do not edit.\n"
              "//! Geometries in Bohr. Tensors row-major [atom][k][l], in atomic units with PySCF's unit\n"
              "//! factor divided out (see SPECTRO.md); hyperfine_mhz is PySCF's own MHz output.\n\n"
              f"pub(super) const PYSCF_ALPHA: f64 = {nist.ALPHA!r};\n"
              f"pub(super) const ORIGIN: [f64; 3] = [{float(ORIGIN[0])!r}, {float(ORIGIN[1])!r}, {float(ORIGIN[2])!r}];\n\n"
              "pub(super) struct Spec {\n    pub(super) atom: usize,\n    pub(super) l: u32,\n"
              "    pub(super) exponents: &'static [f64],\n    pub(super) coefficients: &'static [f64],\n}\n\n"
              "pub(super) struct NmrCase {\n    pub(super) atoms: &'static [(&'static str, [f64; 3])],\n"
              "    pub(super) basis: &'static [Spec],\n    pub(super) energy: f64,\n"
              "    pub(super) london: &'static [f64],\n    pub(super) london_uncoupled: &'static [f64],\n"
              "    pub(super) common: &'static [f64],\n}\n\n"
              "pub(super) struct OpenCase {\n    pub(super) atoms: &'static [(&'static str, [f64; 3])],\n"
              "    pub(super) basis: &'static [Spec],\n    pub(super) multiplicity: u32,\n"
              "    pub(super) energy: f64,\n    pub(super) s_squared: f64,\n"
              "    pub(super) hyperfine_au: &'static [f64],\n    pub(super) hyperfine_mhz: &'static [f64],\n"
              "    pub(super) g_london_au: &'static [f64],\n    pub(super) g_common_au: &'static [f64],\n}\n\n")
    open(path, "w").write(header + "\n\n".join(blocks) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
```
