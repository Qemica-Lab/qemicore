# EPR g-tensor references (`gtensor_pyscf.rs`)

Reference values for `tests/gtensor.rs`, written by **PySCF 2.13.0** with the
**PySCF properties extension** (`pyscf.prop`, github.com/pyscf/properties at
commit `4eee5a430fb47eca5962f36fdcaf75c2b87e7ede`, 2024-11-07, cloned into a
scratch directory and loaded through `PYSCF_EXT_PATH`, not installed; NumPy
2.4.5, SciPy 1.17.1, Python 3.13.11, macOS), generated once, offline, on
**2026-10-18** by the script below:

```sh
PYSCF_EXT_PATH=<properties checkout> python -I gtensor.py crates/qemicore-props/tests/fixtures/gtensor_pyscf.rs
```

No test runs Python. Re-running the script reproduces the file byte for byte
(checked on the generation date).

## What is in it

Three UHF doublets, each rotated off every axis and shifted exactly as in
`SPECTRO.md`, with PySCF's own basis numbers (the tests build their basis from
them) and the SCF energy and `<S²>` (compared first):

| case | basis | geometry (Bohr, before rotation) |
|---|---|---|
| `METHYL_STO3G` | STO-3G | planar CH₃, r = 2.04 |
| `AMIDOGEN_631G` | 6-31G | NH₂, r = 1.93, 103° |
| `WATER_CATION_STO3G` | STO-3G | H₂O⁺, r = 1.89, 110° |

For London orbitals (`gauge_orig = None`) and for a common origin at the centre
of electronic charge `tr(D r)/N` (stored as `centre`):

- `*_dia_bare`: `GTensor.dia` (RMC + one-electron gauge correction) with
  `qed_fac = 1`, `mb = False`, `dia_soc2e = False` and the Koseki screening
  replaced by the bare charge;
- `*_dia_koseki`: the same with `so_eff_charge = True` (PySCF's Koseki
  charges, stored per atom as `koseki`);
- `*_one_electron`, `*_koseki`, `*_somf`, `*_amfi`, `*_breit_pauli`:
  `GTensor.para` with `para_soc2e = False` (bare and Koseki charges), `'SOMF'`,
  `'AMFI+SOMF'` and `'SSO+SOO'`, coupled;
- `*_one_electron_uncoupled`, `*_somf_uncoupled`: PySCF's uncoupled solution
  (`cphf = False`).

Every tensor is stored as `Δg / α²` (PySCF's `α²` divided out), row-major,
field index first; PySCF's `α` is stored for a units check.

## PySCF's coupled UHF g-tensor does not run, so its equations are solved here

At this commit `pyscf.prop.nmr.uhf.gen_vind` stacks the alpha and beta blocks
of the induced potential as arrays of shapes `(n, nmo, nα)` and
`(n, nmo, nβ)`, which raises whenever `nα ≠ nβ`: `GTensor.kernel()` with
`cphf = True` fails for every doublet. The script uses the same function with
the two blocks flattened before stacking (`gen_vind` below), and — as
`SPECTRO.md` does for the shieldings, because PySCF's Krylov stop leaves the
first-order orbitals up to 2e-6 short — solves PySCF's first-order equations
(`solve_withs1`: occupied block `−½ S¹`, virtual block with `h1`, `s1` from
the g-tensor's own `get_fock`/`get_ovlp`) by a dense linear solve, then passes
the orbitals to PySCF's own `para`. The script prints the Krylov-versus-dense
difference per case. The UHF runs use `conv_tol = 1e-14` and
`conv_tol_grad = 1e-11`; with `1e-9` the agreement was limited to about 1e-8
relative by the reference orbitals.

On the generation date qemicore's largest deviation was 6.3e-11 relative
(of `max(1, |Δg/α²|)`; tolerance 1e-9) for every operator, gauge and coupling.

## Script

```python
"""Reference EPR g-shifts for qemicore-props (gtensor), from PySCF 2.13 and the PySCF properties
extension (pyscf.prop.gtensor.uhf), including the spin-orbit/orbital-Zeeman cross term.

Run once: PYSCF_EXT_PATH=<properties checkout> python -I gtensor.py <output .rs path>.
Every tensor is stored as Delta g / alpha^2 (PySCF's alpha^2 divided out), so the Rust tests compare
definitions, not CODATA editions.
"""
import sys
import warnings
import numpy as np
import pyscf
from pyscf import gto, lib, scf
from pyscf.data import nist

warnings.simplefilter("ignore")
from pyscf.prop.gtensor import uhf as pg  # noqa: E402
from pyscf.prop.nmr import uhf as unmr  # noqa: E402
from pyscf.prop.zfs.uhf import koseki_charge as koseki  # noqa: E402

ALPHA2 = nist.ALPHA ** 2


def rotate(coords):
    # The same fixed rotation and shift as spectro.py, so no tensor is diagonal.
    a, b, c = 0.3, -0.7, 1.1
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return np.asarray(coords) @ (rz @ ry @ rx).T + np.array([0.1, -0.2, 0.15])


def methyl():
    r = 2.04
    return ["C", "H", "H", "H"], [[0, 0, 0], [r, 0, 0], [-r / 2, r * np.sqrt(3) / 2, 0],
                                  [-r / 2, -r * np.sqrt(3) / 2, 0]]


def amidogen():
    r, th = 1.93, np.radians(103.0) / 2
    return ["N", "H", "H"], [[0, 0, 0], [0, r * np.sin(th), r * np.cos(th)], [0, -r * np.sin(th), r * np.cos(th)]]


def water():
    # H2O+ at a fixed, slightly opened geometry (Bohr).
    r, th = 1.89, np.radians(110.0) / 2
    return ["O", "H", "H"], [[0, 0, 0], [0, r * np.sin(th), r * np.cos(th)], [0, -r * np.sin(th), r * np.cos(th)]]


def mole(geom, basis, charge, spin):
    syms, xyz = geom
    xyz = rotate(xyz)
    m = gto.M(atom=list(zip(syms, map(tuple, xyz))), unit="Bohr", basis=basis, charge=charge, spin=spin,
              verbose=0)
    return m, list(zip(syms, xyz))


def rust_list(xs):
    return "&[" + ", ".join(repr(float(x)) for x in np.ravel(xs)) + "]"


def basis_rs(mol):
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


def gen_vind(mf, mo_coeff, mo_occ):
    """pyscf.prop.nmr.uhf.gen_vind with one change: the alpha and beta blocks are flattened before
    they are stacked. At commit 4eee5a43 that function stacks arrays of shapes (nd, nmo, nocc_a) and
    (nd, nmo, nocc_b), which fails whenever nocc_a != nocc_b, so the coupled UHF g-tensor
    (GTensor.kernel with cphf=True) raises for every doublet."""
    vresp = mf.gen_response(hermi=2)
    oa, ob = mo_occ[0] > 0, mo_occ[1] > 0
    orboa, orbob = mo_coeff[0][:, oa], mo_coeff[1][:, ob]
    nocca, noccb = orboa.shape[1], orbob.shape[1]
    nmo = mo_coeff[0].shape[1]

    def vind(mo1):
        mo1a = mo1[:, :nocca * nmo].reshape(-1, nmo, nocca)
        mo1b = mo1[:, nocca * nmo:].reshape(-1, nmo, noccb)
        dm1a = [mo_coeff[0] @ x @ orboa.T for x in mo1a]
        dm1b = [mo_coeff[1] @ x @ orbob.T for x in mo1b]
        dm1 = np.asarray(([d - d.T for d in dm1a], [d - d.T for d in dm1b]))
        v1ao = vresp(dm1)
        v1a = np.asarray([mo_coeff[0].T @ x @ orboa for x in v1ao[0]])
        v1b = np.asarray([mo_coeff[1].T @ x @ orbob for x in v1ao[1]])
        return np.hstack((v1a.reshape(len(v1a), -1), v1b.reshape(len(v1b), -1))).ravel()
    return vind


def exact_mo1(gobj, mf, cphf):
    """PySCF's own first-order equations (pyscf.prop.nmr.uhf.solve_mo1 with the g-tensor's h1, s1
    and gen_vind) solved by a dense linear solve instead of lib.krylov; cphf=False is PySCF's
    own uncoupled solution."""
    C, e, occ = mf.mo_coeff, mf.mo_energy, mf.mo_occ
    o = [occ[0] > 0, occ[1] > 0]
    v = [~o[0], ~o[1]]
    no = [int(o[0].sum()), int(o[1].sum())]
    nmo = C[0].shape[1]
    dm0 = mf.make_rdm1()
    h1ao = gobj.get_fock(dm0)
    s1ao = gobj.get_ovlp(mf.mol)
    h1 = [lib.einsum("xpq,pi,qj->xij", h1ao[s], C[s], C[s][:, o[s]]) for s in range(2)]
    s1 = [lib.einsum("xpq,pi,qj->xij", s1ao, C[s], C[s][:, o[s]]) for s in range(2)]
    if not cphf:
        return unmr._solve_mo1_uncoupled(e, occ, h1, s1)[0]
    vind = gen_vind(mf, C, occ)
    nv = [nmo - no[0], nmo - no[1]]
    size = [nv[0] * no[0], nv[1] * no[1]]

    def apply(xa, xb):
        flat = np.hstack((xa.ravel(), xb.ravel()))[None, :]
        out = vind(flat).ravel()
        return out[: nmo * no[0]].reshape(nmo, no[0]), out[nmo * no[0]:].reshape(nmo, no[1])

    gap = [e[s][v[s]][:, None] - e[s][o[s]] for s in range(2)]
    n = size[0] + size[1]
    m = np.zeros((n, n))
    for c in range(n):
        xa, xb = np.zeros((nmo, no[0])), np.zeros((nmo, no[1]))
        unit = np.eye(n)[c]
        xa[v[0]] = unit[: size[0]].reshape(nv[0], no[0])
        xb[v[1]] = unit[size[0]:].reshape(nv[1], no[1])
        ya, yb = apply(xa, xb)
        m[:, c] = np.hstack(((gap[0] * xa[v[0]] + ya[v[0]]).ravel(), (gap[1] * xb[v[1]] + yb[v[1]]).ravel()))
    mo1 = [np.zeros((3, nmo, no[0])), np.zeros((3, nmo, no[1]))]
    for k in range(3):
        fixed = [np.zeros((nmo, no[0])), np.zeros((nmo, no[1]))]
        for s in range(2):
            fixed[s][o[s]] = -0.5 * s1[s][k][o[s]]
        fa, fb = apply(fixed[0], fixed[1])
        rhs = -np.hstack(((h1[0][k] - s1[0][k] * e[0][o[0]] + fa)[v[0]].ravel(),
                          (h1[1][k] - s1[1][k] * e[1][o[1]] + fb)[v[1]].ravel()))
        x = np.linalg.solve(m, rhs)
        for s, part in ((0, x[: size[0]]), (1, x[size[0]:])):
            mo1[s][k][o[s]] = fixed[s][o[s]]
            mo1[s][k][v[s]] = part.reshape(nv[s], no[s])
    return mo1


def gobject(mf, gauge, para_soc2e, eff_charge):
    gobj = pg.GTensor(mf)
    gobj.verbose = 0
    gobj.dia_soc2e = False
    gobj.mb = False
    gobj.gauge_orig = gauge
    gobj.para_soc2e = para_soc2e
    gobj.so_eff_charge = eff_charge
    gobj.conv_tol = 1e-12
    gobj.max_cycle_cphf = 100
    return gobj


def case(name, geom, basis, charge, spin):
    mol, atoms = mole(geom, basis, charge, spin)
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-14
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 300
    mf.kernel()
    assert mf.converged
    dm = mf.make_rdm1()
    # Centre of electronic charge, Bohr.
    r = mol.intor("int1e_r")
    centre = np.einsum("xij,ji->x", r, dm[0] + dm[1]) / mol.nelectron
    effective = [koseki(mol.atom_charge(i)) for i in range(mol.natm)]
    out = {}
    real_koseki = pg.koseki_charge
    for label, gauge in (("london", None), ("common", centre)):
        # dia with bare charges, and with PySCF's Koseki screening (so_eff_charge path).
        pg.koseki_charge = lambda z: z
        g = gobject(mf, gauge, False, False)
        out[f"{label}_dia_bare"] = np.asarray(g.dia(dm, gauge))
        pg.koseki_charge = real_koseki
        g = gobject(mf, gauge, False, True)
        out[f"{label}_dia_koseki"] = np.asarray(g.dia(dm, gauge))
        for cphf in (True, False):
            mo1 = exact_mo1(g, mf, cphf)
            if cphf:
                # PySCF's own Krylov solve, with the repaired gen_vind passed in.
                kernel_mo1 = g.solve_mo1(with_cphf=gen_vind(mf, mf.mo_coeff, mf.mo_occ))[0]
                diff = max(abs(np.asarray(a) - b).max() for a, b in zip(kernel_mo1, mo1))
                print(f"{name} {label}: PySCF krylov vs dense mo1 {diff:.1e}", file=sys.stderr)
            tag = "" if cphf else "_uncoupled"
            for para_label, soc2e, eff in (("one_electron", False, False), ("koseki", False, True),
                                           ("somf", "SOMF", False), ("amfi", "AMFI+SOMF", False),
                                           ("breit_pauli", "SSO+SOO", False)):
                if not cphf and para_label not in ("one_electron", "somf"):
                    continue
                gp = gobject(mf, gauge, soc2e, eff)
                out[f"{label}_{para_label}{tag}"] = np.asarray(gp.para(mo1, mf.mo_coeff, mf.mo_occ))
    s2 = mf.spin_square()[0]
    lines = [f"pub(super) const {name}: Case = Case {{",
             f"    atoms: {atoms_rs(atoms)},", f"    basis: {basis_rs(mol)},",
             f"    charge: {charge},", f"    multiplicity: {mol.spin + 1},",
             f"    energy: {float(mf.e_tot)!r},", f"    s_squared: {float(s2)!r},",
             f"    centre: {rust_list(centre)},", f"    koseki: {rust_list(effective)},"]
    for label, value in out.items():
        lines.append(f"    {label}: {rust_list(value / ALPHA2)},")
    lines.append("};")
    for label in ("london", "common"):
        total = out[f"{label}_dia_bare"] + out[f"{label}_somf"]
        print(f"{name} {label} SOMF Delta g (ppt): diag {np.diag(total) * 1e3}, iso {np.trace(total) / 3 * 1e3:.4f}",
              file=sys.stderr)
    return "\n".join(lines)


FIELDS = ["london_dia_bare", "london_dia_koseki", "london_one_electron", "london_koseki", "london_somf",
          "london_amfi", "london_breit_pauli", "london_one_electron_uncoupled", "london_somf_uncoupled",
          "common_dia_bare", "common_dia_koseki", "common_one_electron", "common_koseki", "common_somf",
          "common_amfi", "common_breit_pauli", "common_one_electron_uncoupled", "common_somf_uncoupled"]


def main(path):
    blocks = [
        case("METHYL_STO3G", methyl(), "sto-3g", 0, 1),
        case("AMIDOGEN_631G", amidogen(), "6-31g", 0, 1),
        case("WATER_CATION_STO3G", water(), "sto-3g", 1, 1),
    ]
    fields = "".join(f"    pub(super) {f}: &'static [f64],\n" for f in FIELDS)
    header = (f"//! Generated by gtensor.py (tests/fixtures/GTENSOR.md) with PySCF {pyscf.__version__} and the\n"
              "//! PySCF properties extension; NumPy " + np.__version__ + ". Do not edit.\n"
              "//! Geometries in Bohr. Every tensor is Delta g / alpha^2, row-major [k][l] (field index k).\n\n"
              f"pub(super) const PYSCF_ALPHA: f64 = {nist.ALPHA!r};\n\n"
              "pub(super) struct Spec {\n    pub(super) atom: usize,\n    pub(super) l: u32,\n"
              "    pub(super) exponents: &'static [f64],\n    pub(super) coefficients: &'static [f64],\n}\n\n"
              "pub(super) struct Case {\n    pub(super) atoms: &'static [(&'static str, [f64; 3])],\n"
              "    pub(super) basis: &'static [Spec],\n    pub(super) charge: i32,\n    pub(super) multiplicity: u32,\n"
              "    pub(super) energy: f64,\n    pub(super) s_squared: f64,\n"
              "    pub(super) centre: &'static [f64],\n    pub(super) koseki: &'static [f64],\n" + fields + "}\n\n")
    open(path, "w").write(header + "\n\n".join(blocks) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
```
