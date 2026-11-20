# def2 + def2-ECP single-point properties: PySCF references (`pyscf-reference.json`)

Reference values for `tests/tests/def2_ecp_properties.rs`, written by
**PySCF 2.13.0** (libxc 7.0.0, NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11,
macOS), generated once, offline, on **2026-10-27** from a local
PySCF installation. No test runs Python. Nothing in this directory came from
any other program.

## How it was made

1. qemicore writes the Molden and cube files of five single-point jobs, their
   energies, and its fine molecular grids (Bohr points and weights) for four
   def2 ECP fixture geometries:

   ```sh
   QEMICORE_DEF2_PROPS_DIR=<dir> cargo test -p qemicore-tests \
       --test def2_ecp_properties -- --ignored dump_files_for_the_fixture_script
   ```

   None of these files is committed.

2. The script below reads them:

   ```sh
   python -I def2_ecp_props.py <repo root> <dir> tests/fixtures/def2-ecp-props/pyscf-reference.json
   ```

   It takes about two minutes (4 threads). Two further runs on the
   generation date reproduced the file byte for byte.

   On 2026-11-05 the d-block grid rule (transition-metal atoms keep their
   full angular degree inside half their pruning radius;
   `qemicore_dft::grid::D_BLOCK`) changed qemicore's fine grids for AgH and
   AuH (AuH 63 585 to 102 771 points). The same two steps were rerun and
   only the records integrated on those grids were taken from the new
   output: the AuH PBE0 moment and polarizability records and the AgH PBE
   export. Everything else stays as generated on 2026-10-27 (a rerun moved
   the HF read-back energies by about 1e-11 Eh, run-to-run noise, and was
   not taken), and so does the `date` field.

## Inputs

- **Basis sets and potentials are qemicore's own**, parsed exactly as in
  `tests/fixtures/def2-ecp/README.md` (`data/basis/def2-*.qbas`,
  `data/ecp/def2-*-valence.qbas`, `data/ecp/def2-*.qecp`). Spherical
  harmonics throughout.
- **Geometries**: the def2 ECP fixture's (Å, rotated off every axis), plus
  H₂Te (1.658 Å, 90.3°) and HI stretched to 3.0 Å, rotated the same way.
  Every record carries its atoms.
- **SCF**: PySCF's core guess, converged to 1e-13 in the energy and 1e-11 in
  the orbital gradient (a response and an orbital are first order in it),
  checked internally stable. Kohn–Sham runs on qemicore's own fine grid
  (`grid_points` records its size) and, for the moment records, also on
  PySCF's level-9 unpruned grid (`level9_energy`, `level9_dipole`: the
  fine grid's own error, dipoles 5e-7 to 6e-7 au).

## What each record holds

- `moments`: energy, physical nuclear charge centre (`origin_bohr`), Tr(PS)
  and the effective-ion-minus-valence-electron dipole and Buckingham
  quadrupole, octupole and hexadecapole about it (PySCF's `atom_charges()`
  are the effective ion charges). HI, AgH, AuH, PbH₄, H₂Te, HI def2-TZVP
  (RHF), SrH (UHF, ROHF), HI (RKS PBE), AuH (RKS PBE0), SrH (UKS PBE).
  qemicore measured on 2026-10-27: within 6.6e-10 relative to max(1, |x|)
  (HF) and 2.7e-9 (KS, same grid).
- `polarizability`: static field-row tensor `−∂²E/∂F_i∂F_j` about the same
  centre, from an *exact* solve of the coupled-perturbed equations
  pyscf-properties uses (the orbital Hessian built column by column from
  `mf.gen_response`, which carries the XC kernel for KS): HI, AgH, Xe, HI
  def2-TZVP (RHF), SrH (UHF), HI (RKS PBE), AuH (RKS PBE0), SrH (UKS PBE).
  PySCF's own iterative `cphf.solve` stops about 2e-8 (relative) short of
  this solve here. Each record keeps a Richardson finite-field check of its
  z column (steps 1e-3 and 2e-3): within 1.2e-6 au for the closed shells,
  3.1e-3 and 7.4e-4 for the soft SrH radical (α ≈ 220 and 185 au).
  qemicore measured: within 4.4e-10 relative (HF) and 9.0e-9 (KS).
- `stability`: the three lowest eigenvalues of dense orbital Hessians
  assembled from PySCF's own operators, in PySCF's normalization: RHF
  internal (`2 × gen_g_hop_rhf`), real-to-complex and RHF-to-UHF triplet
  (`stability._gen_hop_rhf_external`) and the imaginary triplet (the
  real-to-complex operator with the triplet response); UHF internal,
  real-to-complex and UHF-to-GHF. For UHF and ROHF the exact Hessian is also
  taken as central differences (step 1e-4) of the exact orbital gradient at
  rotated orbitals (`*_exact_finite_difference`): it reproduces UHF internal
  within 8e-10, while PySCF's ROHF Newton operator
  (`rohf_internal_projected`, the projected UHF Hessian) lacks the
  shared-rotation term and sits 3.1e-4 above it. In qemicore's
  normalization: real = internal, spin = 2 × triplet, complex = 4 ×
  real-to-complex (RHF) or 2 × (UHF), spin-flip = 2 × imaginary triplet
  (RHF) or UHF-to-GHF. Stretched HI (3.0 Å) has the RHF-to-UHF instability
  (triplet −0.2227); AgH and SrH are stable. qemicore measured: within
  1.5e-11 Ha (dense) and 7.2e-10 (ROHF, finite differences).
- `exports`: for HI, AuH (RHF), SrH (UHF, ROHF) and AgH (RKS PBE),
  `molden_read_back`: qemicore's Molden file read by PySCF's
  `tools.molden.load`, the def2 ECP attached from the same data (Molden has
  no potential), and the energy of the density it holds (`energy_tot`, KS on
  qemicore's grid), its electron count, the loaded basis's overlap against
  the reference basis and the orbitals' orthonormality. qemicore's energy is
  within 1.7e-10 Eh of it (the file prints ten digits). `cubes`: qemicore's
  cube grid with PySCF's own density, spin density or HOMO (AuH, a
  nondegenerate σ orbital) at every 499th point and at the field's maximum;
  the Riemann sum over the box on PySCF's field, and PySCF's level-8
  molecular-grid integral of the field over the cube's cells and over the
  tail outside them. qemicore's printed values match to six digits plus the
  header's 1e-6-bohr origin rounding; its voxel sum plus PySCF's tail gives
  the valence count within 2.8e-3 (the 0.2-bohr Riemann sum's error at the
  hydrogen cusp), with 0.19 to 0.72 electrons outside the three-bohr padding.

## Provenance and licence scope

The basis and ECP numbers are the repository's vendored Basis Set Exchange
def2 data (BSD-3-Clause, `data/basis/LICENSE.BSE`); the moments, tensors,
eigenvalues, read-back energies and field samples are PySCF's output (PySCF
is Apache-2.0); the Molden and cube files and grids read are qemicore's.
They are test-only records and certify no physical accuracy.

## Script

```python
"""def2-SVP / def2-TZVP with the def2 ECP: electric moments, static
polarizabilities, orbital-Hessian stability eigenvalues and read-back
Molden/cube files for qemicore's tests/tests/def2_ecp_properties.rs, from
PySCF.

Run once, offline, after qemicore has written its files and grids:

    python -I def2_ecp_props.py <repo root> <dump dir> <output .json path>

PySCF is fed qemicore's own numbers, parsed exactly as in
tests/fixtures/def2-ecp/README.md (the all-electron H-Kr orbitals from
data/basis/def2-*.qbas, the valence orbitals of Z >= 37 from
data/ecp/def2-*-valence.qbas and their potentials from data/ecp/def2-*.qecp).
Geometries are the def2 ECP fixture's (angstrom, rotated off every axis) plus
H2Te and a stretched HI, rotated the same way.

Every SCF starts from PySCF's core guess, is converged to 1e-13 in the energy
and 1e-11 in the orbital gradient (a response and an orbital are first order
in it) and is checked internally stable (the stretched HI's RHF is internally
stable; its instability is the RHF -> UHF one the records describe).
Kohn-Sham runs on qemicore's own fine grid (points and weights written by
qemicore) and, for comparison, on PySCF's grid level 9 unpruned.

Moments use qemicore's model and conventions: valence density plus effective
point ions (PySCF's atom_charges(), which subtract the ECP core), about the
physical nuclear charge centre, Buckingham traceless tensors.
Polarizabilities solve the static coupled-perturbed HF/KS equations of
pyscf-properties (virtual-occupied rotations, the response of
mf.gen_response, which carries the XC kernel for KS) exactly, with the
orbital Hessian built column by column; each is checked against Richardson
finite fields of the dipole. Stability eigenvalues are of dense orbital
Hessians built column by column from PySCF's own stability operators
(scf.stability and soscf.newton_ah), in PySCF's normalization; the exact
UHF and ROHF Hessians are also taken as central differences of the exact
orbital gradient (PySCF's ROHF Newton operator omits the shared-rotation
term).
"""

import json
import sys
from datetime import date
from functools import reduce

import numpy
import scipy
import pyscf
from pyscf import dft, gto, lib, scf
from pyscf.scf import stability
from pyscf.soscf import newton_ah
from pyscf.tools import molden

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903
L = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
XC = {"PBE": "PBE", "PBE0": "PBE0"}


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


def molecule(pairs, family, atoms, charge, multiplicity):
    """atoms: [[symbol, [x, y, z]]] in angstrom."""
    light, heavy, ecp = pairs[family]
    basis, ecps = {}, {}
    for s in sorted({s for s, _ in atoms}):
        z = gto.charge(s)
        if z <= 36:
            basis[s] = light[s]
        else:
            basis[s] = heavy[s]
            ecps[s] = ecp[z]
    return gto.M(
        atom=[[s, [x * ANGSTROM_TO_BOHR for x in r]] for s, r in atoms],
        unit="Bohr", basis=basis, ecp=ecps, cart=False,
        charge=charge, spin=multiplicity - 1, verbose=0,
    )


def rot(v):
    a, b, c = 0.37, -0.81, 1.23
    rx = numpy.array([[1, 0, 0], [0, numpy.cos(a), -numpy.sin(a)], [0, numpy.sin(a), numpy.cos(a)]])
    ry = numpy.array([[numpy.cos(b), 0, numpy.sin(b)], [0, 1, 0], [-numpy.sin(b), 0, numpy.cos(b)]])
    rz = numpy.array([[numpy.cos(c), -numpy.sin(c), 0], [numpy.sin(c), numpy.cos(c), 0], [0, 0, 1]])
    return [float(x) for x in rz @ ry @ rx @ numpy.asarray(v, dtype=float)]


def stable(mf):
    for _ in range(5):
        mo, _, internal, _ = mf.stability(internal=True, external=False, return_status=True)
        if internal:
            return True
        mf.kernel(dm0=mf.make_rdm1(mo, mf.mo_occ))
    return False


def grid_file(directory, geometry):
    data = numpy.loadtxt(f"{directory}/{geometry.replace(' ', '_')}-fine.txt")
    return data[:, :3], data[:, 3]


def solve(mol, method, functional=None, grid=None, dm=None):
    if method in ("rks", "uks"):
        mf = (dft.RKS if method == "rks" else dft.UKS)(mol)
        mf.xc = XC[functional]
        if grid is None:
            mf.grids.level = 9
            mf.grids.prune = None
        else:
            mf.grids.coords, mf.grids.weights = grid
    else:
        mf = {"rhf": scf.RHF, "uhf": scf.UHF, "rohf": scf.ROHF}[method](mol)
    mf.init_guess = "1e"
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-11
    mf.max_cycle = 500
    mf.kernel(dm0=dm)
    assert mf.converged
    assert stable(mf)
    assert mf.converged
    return mf


def total_density(mf):
    dm = numpy.asarray(mf.make_rdm1())
    return dm if dm.ndim == 2 else dm[0] + dm[1]


def origin(mol):
    """The physical nuclear charge centre (not the effective-ion one)."""
    z = numpy.array([gto.charge(mol.atom_pure_symbol(i)) for i in range(mol.natm)], dtype=float)
    return z @ mol.atom_coords() / z.sum()


def moments(mol, dm):
    """Effective-ion minus valence-electron Buckingham moments, ranks 1-4."""
    o = origin(mol)
    q = mol.atom_charges().astype(float)
    r = mol.atom_coords() - o
    with mol.with_common_orig(o):
        ints = [mol.intor_symmetric("int1e_ovlp")] + [
            mol.intor(name).reshape((3,) * k + dm.shape)
            for k, name in ((1, "int1e_r"), (2, "int1e_rr"), (3, "int1e_rrr"), (4, "int1e_rrrr"))
        ]
    count = float(numpy.einsum("ij,ji->", ints[0], dm))
    raw = [
        numpy.einsum("a,ai->i", q, r) - numpy.einsum("xij,ji->x", ints[1], dm),
        numpy.einsum("a,ai,aj->ij", q, r, r) - numpy.einsum("xyij,ji->xy", ints[2], dm),
        numpy.einsum("a,ai,aj,ak->ijk", q, r, r, r) - numpy.einsum("xyzij,ji->xyz", ints[3], dm),
        numpy.einsum("a,ai,aj,ak,al->ijkl", q, r, r, r, r) - numpy.einsum("wxyzij,ji->wxyz", ints[4], dm),
    ]
    d = numpy.eye(3)
    m2 = raw[1]
    quadrupole = 0.5 * (3 * m2 - numpy.trace(m2) * d)
    m3 = raw[2]
    w = numpy.einsum("dda->a", m3)
    octupole = 0.5 * (5 * m3 - (numpy.einsum("lm,k->klm", d, w) + numpy.einsum("km,l->klm", d, w)
                                + numpy.einsum("kl,m->klm", d, w)))
    m4 = raw[3]
    w2 = numpy.einsum("ijaa->ij", m4)
    u = numpy.trace(w2)
    pairs = (numpy.einsum("ij,kl->ijkl", d, w2) + numpy.einsum("ik,jl->ijkl", d, w2)
             + numpy.einsum("il,jk->ijkl", d, w2) + numpy.einsum("jk,il->ijkl", d, w2)
             + numpy.einsum("jl,ik->ijkl", d, w2) + numpy.einsum("kl,ij->ijkl", d, w2))
    double = (numpy.einsum("ij,kl->ijkl", d, d) + numpy.einsum("ik,jl->ijkl", d, d)
              + numpy.einsum("il,jk->ijkl", d, d))
    hexadecapole = (35 * m4 - 5 * pairs + u * double) / 8
    return {
        "origin_bohr": o.tolist(), "electron_count": count,
        "dipole": raw[0].tolist(), "quadrupole": quadrupole.tolist(),
        "octupole": octupole.tolist(), "hexadecapole": hexadecapole.tolist(),
    }


def polarizability(mf):
    """Static coupled-perturbed HF polarizability, field-row tensor in au.

    The response equations are those of pyscf-properties (the virtual-
    occupied rotations, the response of mf.gen_response), solved exactly:
    the orbital Hessian is built column by column and factorized. PySCF's
    iterative cphf/ucphf solvers stop about 1e-8 short of that here."""
    mol = mf.mol
    with mol.with_common_orig(origin(mol)):
        r = mol.intor_symmetric("int1e_r", comp=3)
    vresp = mf.gen_response(hermi=1)
    unrestricted = isinstance(mf, scf.uhf.UHF)
    c = mf.mo_coeff if unrestricted else (mf.mo_coeff,) * 2
    occ = mf.mo_occ if unrestricted else (mf.mo_occ > 0,) * 2
    e = mf.mo_energy if unrestricted else (mf.mo_energy,) * 2
    spins = (0, 1) if unrestricted else (0,)
    orbo = [c[s][:, numpy.asarray(occ[s]) > 0] for s in (0, 1)]
    orbv = [c[s][:, numpy.asarray(occ[s]) == 0] for s in (0, 1)]
    shape = [(orbv[s].shape[1], orbo[s].shape[1]) for s in (0, 1)]
    size = [a * i for a, i in shape]
    offsets = numpy.cumsum([0] + [size[s] for s in spins])
    n = offsets[-1]

    def blocks(x):
        return [x[:, offsets[k]:offsets[k + 1]].reshape(-1, *shape[s]) for k, s in enumerate(spins)]

    def vind(x):
        dms = []
        for (k, s), part in zip(enumerate(spins), blocks(x)):
            dm = lib.einsum("xai,pa,qi->xpq", part, orbv[s], orbo[s])
            dms.append((dm + dm.transpose(0, 2, 1)) * (1 if unrestricted else 2))
        v1 = vresp(numpy.stack(dms) if unrestricted else dms[0])
        if not unrestricted:
            v1 = [v1]
        return numpy.hstack([lib.einsum("xpq,pa,qi->xai", v1[k], orbv[s], orbo[s]).reshape(len(x), -1)
                             for k, s in enumerate(spins)])

    diagonal = numpy.hstack([(e[s][numpy.asarray(occ[s]) == 0][:, None]
                              - e[s][numpy.asarray(occ[s]) > 0]).ravel() for s in spins])
    hessian = numpy.diag(diagonal) + vind(numpy.eye(n)).T
    assert numpy.abs(hessian - hessian.T).max() < 1e-10
    h1 = numpy.hstack([lib.einsum("xpq,pa,qi->xai", r, orbv[s], orbo[s]).reshape(3, -1) for s in spins])
    u = numpy.linalg.solve(hessian, -h1.T)
    e2 = h1 @ u
    return -(e2 + e2.T) * (1 if unrestricted else 2)


def field_dipole(mf, field, dm):
    """Electronic dipole -Tr(P r) about the charge centre at a uniform field,
    from a fresh SCF of the same method (and functional and grid)."""
    mol = mf.mol
    with mol.with_common_orig(origin(mol)):
        r = mol.intor_symmetric("int1e_r", comp=3)
    other = mf.__class__(mol)
    if hasattr(mf, "xc"):
        other.xc = mf.xc
        other.grids.coords, other.grids.weights = mf.grids.coords, mf.grids.weights
    h = other.get_hcore() + numpy.einsum("x,xij->ij", field, r)
    other.get_hcore = lambda *args: h
    other.conv_tol = 1e-13
    other.conv_tol_grad = 1e-10
    other.max_cycle = 500
    other.kernel(dm0=dm)
    assert other.converged
    return -numpy.einsum("xij,ji->x", r, total_density(other))


def finite_field(mf):
    """Richardson-extrapolated central differences of the dipole (z column)."""
    dm = mf.make_rdm1()
    column = []
    for h in (2e-3, 1e-3):
        plus = field_dipole(mf, [0, 0, h], dm)
        minus = field_dipole(mf, [0, 0, -h], dm)
        # H = h + F.r: alpha = -d2E/dF2 = d(-Tr P r)/dF.
        column.append((plus - minus) / (2 * h))
    return (4 * column[1] - column[0]) / 3


def dense(hop, size):
    columns = [numpy.asarray(hop(numpy.eye(size)[i])).real for i in range(size)]
    h = numpy.array(columns).T
    assert numpy.abs(h - h.T).max() < 1e-8, numpy.abs(h - h.T).max()
    return numpy.linalg.eigvalsh(0.5 * (h + h.T))


def lowest(values, count=3):
    return [float(v) for v in values[:count]]


def rhf_imaginary_triplet(mf):
    """The imaginary triplet: hop_real2complex with the triplet response."""
    mo, occ = mf.mo_coeff, mf.mo_occ
    orbo, orbv = mo[:, occ == 2], mo[:, occ == 0]
    fock = reduce(numpy.dot, (mo.T, mf.get_fock(), mo))
    foo, fvv = fock[occ == 2][:, occ == 2], fock[occ == 0][:, occ == 0]
    nocc, nvir = orbo.shape[1], orbv.shape[1]
    vresp = mf.gen_response(singlet=False, hermi=2)

    def hop(x1):
        x1 = x1.reshape(nvir, nocc)
        x2 = fvv @ x1 - x1 @ foo
        d1 = reduce(numpy.dot, (orbv, x1 * 2, orbo.T))
        x2 = x2 + reduce(numpy.dot, (orbv.T, vresp(d1 - d1.T), orbo))
        return x2.ravel()

    return hop, nocc * nvir


def hessians(mf, method):
    """Lowest eigenvalues of each class of dense orbital Hessian, PySCF scaling."""
    out = {}
    if method == "rhf":
        g, hop, _ = newton_ah.gen_g_hop_rhf(mf, mf.mo_coeff, mf.mo_occ, with_symmetry=False)
        out["rhf_internal"] = lowest(dense(lambda x: 2 * hop(x).real, g.size))
        complex_, _, triplet, _ = stability._gen_hop_rhf_external(mf, with_symmetry=False)
        out["rhf_real2complex"] = lowest(dense(complex_, g.size))
        out["rhf_triplet"] = lowest(dense(triplet, g.size))
        imaginary, size = rhf_imaginary_triplet(mf)
        out["rhf_imaginary_triplet"] = lowest(dense(imaginary, size))
    elif method == "uhf":
        g, hop, _ = newton_ah.gen_g_hop_uhf(mf, mf.mo_coeff, mf.mo_occ, with_symmetry=False)
        out["uhf_internal"] = lowest(dense(lambda x: 2 * hop(x).real, g.size))
        complex_, d1, ghf, d2 = stability._gen_hop_uhf_external(mf, with_symmetry=False)
        out["uhf_real2complex"] = lowest(dense(complex_, d1.size))
        out["uhf_ghf"] = lowest(dense(ghf, d2.size))
    if method in ("uhf", "rohf"):
        # The exact Hessian of E(C exp(K)) as central differences of the
        # exact orbital gradient at rotated orbitals (step 1e-4; at a
        # stationary point the local and global parametrizations agree to
        # second order). For UHF this reproduces uhf_internal; for ROHF
        # PySCF's Newton operator (gen_g_hop_rohf) is the projected UHF
        # Hessian without the shared-rotation term and is approximate.
        builder = newton_ah.gen_g_hop_uhf if method == "uhf" else newton_ah.gen_g_hop_rohf
        g0 = builder(mf, mf.mo_coeff, mf.mo_occ, with_symmetry=False)[0]
        step = 1e-4
        columns = []
        for j in range(g0.size):
            x = numpy.zeros(g0.size)
            x[j] = step
            pair_ = [builder(mf, rotate(mf, method, sign * x), mf.mo_occ, with_symmetry=False)[0]
                     for sign in (1, -1)]
            columns.append((pair_[0] - pair_[1]) / (2 * step))
        h = 2 * numpy.array(columns).T
        out[f"{method}_exact_finite_difference"] = lowest(numpy.linalg.eigvalsh(0.5 * (h + h.T)))
        out[f"{method}_finite_difference_asymmetry"] = float(numpy.abs(h - h.T).max())
    if method == "uhf":
        assert abs(out["uhf_exact_finite_difference"][0] - out["uhf_internal"][0]) < 1e-6
    if method == "rohf":
        g, hop, _ = newton_ah.gen_g_hop_rohf(mf, mf.mo_coeff, mf.mo_occ, with_symmetry=False)
        out["rohf_internal_projected"] = lowest(dense(lambda x: 2 * hop(x).real, g.size))
    return out


def rotate(mf, method, x):
    if method == "uhf":
        na = int(numpy.count_nonzero(mf.mo_occ[0] > 0) * numpy.count_nonzero(mf.mo_occ[0] == 0))
        return (stability._rotate_mo(mf.mo_coeff[0], mf.mo_occ[0], x[:na]),
                stability._rotate_mo(mf.mo_coeff[1], mf.mo_occ[1], x[na:]))
    return stability._rotate_mo(mf.mo_coeff, mf.mo_occ, x)


def read_cube(path):
    lines = open(path).read().split("\n")
    head = lines[2].split()
    natm, origin_ = int(head[0]), numpy.array([float(x) for x in head[1:4]])
    axes, counts = [], []
    for i in range(3):
        words = lines[3 + i].split()
        counts.append(int(words[0]))
        axes.append([float(x) for x in words[1:4]])
    values = numpy.array([float(x) for line in lines[6 + natm:] for x in line.split()])
    assert values.size == numpy.prod(counts)
    i, j, k = numpy.meshgrid(*[numpy.arange(n) for n in counts], indexing="ij")
    points = (origin_ + i.reshape(-1, 1) * axes[0] + j.reshape(-1, 1) * axes[1]
              + k.reshape(-1, 1) * axes[2])
    volume = abs(numpy.linalg.det(numpy.array(axes)))
    return points, values, volume, counts


def axes_of(path):
    lines = open(path).read().split("\n")
    return [[float(x) for x in lines[3 + i].split()[1:4]] for i in range(3)]


def molden_energy(path, pairs, family, method, functional, charge, multiplicity, reference, grid):
    """Read qemicore's Molden text with PySCF's loader, attach the def2 ECP
    from the same data, and evaluate the energy of the density it holds."""
    loaded, energies, coefficients, occupations, _, _ = molden.load(path)
    _, _, ecp = pairs[family]
    # The loader names atoms by symbol and index ("I2"); Molden carries no
    # potential, so the def2 ECP is attached from the same data as above.
    loaded.ecp = {label: ecp[gto.charge(label)] for label, _ in loaded._atom
                  if gto.charge(label) > 36}
    loaded.charge, loaded.spin = charge, multiplicity - 1
    loaded.build(0, 0)
    overlap = loaded.intor_symmetric("int1e_ovlp")
    basis_change = float(numpy.abs(overlap - reference.intor_symmetric("int1e_ovlp")).max())
    if method in ("uhf",):
        dm = numpy.stack([(c * o) @ c.T for c, o in zip(coefficients, occupations)])
        mf = scf.UHF(loaded)
        orthonormal = max(float(numpy.abs(c.T @ overlap @ c - numpy.eye(c.shape[1])).max()) for c in coefficients)
    else:
        c, o = coefficients, occupations
        orthonormal = float(numpy.abs(c.T @ overlap @ c - numpy.eye(c.shape[1])).max())
        if method == "rohf":
            dm = numpy.stack([(c * (o > 0)) @ c.T, (c * (o > 1)) @ c.T])
            mf = scf.ROHF(loaded)
        else:
            dm = (c * o) @ c.T
            if method == "rks":
                mf = dft.RKS(loaded)
                mf.xc = XC[functional]
                mf.grids.coords, mf.grids.weights = grid
            else:
                mf = scf.RHF(loaded)
    electrons = float(numpy.einsum("ij,ji->", overlap, dm if dm.ndim == 2 else dm[0] + dm[1]))
    return {"energy": float(mf.energy_tot(dm)), "electrons": electrons,
            "overlap_vs_reference": basis_change, "orthonormality": orthonormal}


def numeric(value):
    if isinstance(value, list):
        return all(numeric(v) for v in value)
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def render(value, depth=0):
    """JSON with one line per numeric array (tensors, samples, geometries)."""
    pad, inner = " " * depth, " " * (depth + 1)
    if isinstance(value, dict):
        items = [f"{inner}{json.dumps(k)}: {render(v, depth + 1)}" for k, v in value.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, list) and value and not numeric(value) and not all(
            isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) for v in value):
        return "[\n" + ",\n".join(inner + render(v, depth + 1) for v in value) + "\n" + pad + "]"
    return json.dumps(value)


def main():
    root, dump, out = sys.argv[1], sys.argv[2], sys.argv[3]
    pairs = {f: pair(root, f) for f in ("def2-SVP", "def2-TZVP")}
    fixture = json.load(open(f"{root}/tests/fixtures/def2-ecp/pyscf-reference.json"))
    atoms = {s["label"]: s["atoms"] for s in fixture["systems"]}
    # H2Te: 1.658 A, 90.3 degrees; stretched HI: 3.0 A (the RHF saddle).
    half = numpy.radians(90.3) / 2
    atoms["H2Te"] = [["Te", rot([0, 0, 0])],
                     ["H", rot([1.658 * numpy.sin(half), 0, 1.658 * numpy.cos(half)])],
                     ["H", rot([-1.658 * numpy.sin(half), 0, 1.658 * numpy.cos(half)])]]
    atoms["HI 3.0 A"] = [["H", rot([0, 0, 0])], ["I", rot([0, 0, 3.0])]]
    grids = {g: grid_file(dump, g) for g in
             ("HI RHF def2-SVP", "AuH RHF def2-SVP", "SrH UHF def2-SVP", "AgH RHF def2-SVP")}

    # label, family, method, functional, geometry, charge, multiplicity
    moment_cases = [
        ("HI RHF def2-SVP", "def2-SVP", "rhf", None, "HI RHF def2-SVP", 0, 1),
        ("AgH RHF def2-SVP", "def2-SVP", "rhf", None, "AgH RHF def2-SVP", 0, 1),
        ("AuH RHF def2-SVP", "def2-SVP", "rhf", None, "AuH RHF def2-SVP", 0, 1),
        ("PbH4 RHF def2-SVP", "def2-SVP", "rhf", None, "PbH4 RHF def2-SVP", 0, 1),
        ("H2Te RHF def2-SVP", "def2-SVP", "rhf", None, "H2Te", 0, 1),
        ("HI RHF def2-TZVP", "def2-TZVP", "rhf", None, "HI RHF def2-TZVP", 0, 1),
        ("SrH UHF def2-SVP", "def2-SVP", "uhf", None, "SrH UHF def2-SVP", 0, 2),
        ("SrH ROHF def2-SVP", "def2-SVP", "rohf", None, "SrH UHF def2-SVP", 0, 2),
        ("HI RKS PBE def2-SVP", "def2-SVP", "rks", "PBE", "HI RHF def2-SVP", 0, 1),
        ("AuH RKS PBE0 def2-SVP", "def2-SVP", "rks", "PBE0", "AuH RHF def2-SVP", 0, 1),
        ("SrH UKS PBE def2-SVP", "def2-SVP", "uks", "PBE", "SrH UHF def2-SVP", 0, 2),
    ]
    records = []
    for label, family, method, functional, geometry, charge, mult in moment_cases:
        mol = molecule(pairs, family, atoms[geometry], charge, mult)
        record = {"label": label, "family": family, "method": method, "functional": functional,
                  "atoms": atoms[geometry], "charge": charge, "multiplicity": mult,
                  "nao": int(mol.nao), "ecp_core_electrons": int(sum(mol.atom_nelec_core(i) for i in range(mol.natm)))}
        if functional:
            record["pyscf_xc"] = XC[functional]
            same = solve(mol, method, functional, grids[geometry])
            record["grid_points"] = int(grids[geometry][1].size)
            record["energy"] = float(same.e_tot)
            record.update(moments(mol, total_density(same)))
            level9 = solve(mol, method, functional, None, same.make_rdm1())
            record["level9_energy"] = float(level9.e_tot)
            record["level9_dipole"] = moments(mol, total_density(level9))["dipole"]
        else:
            mf = solve(mol, method)
            record["energy"] = float(mf.e_tot)
            record.update(moments(mol, total_density(mf)))
        records.append(record)
        print(f"{label:26} nao {mol.nao:3}  {record['energy']:.12f}  mu {numpy.round(record['dipole'], 6)}", flush=True)

    polar_cases = [
        ("HI RHF def2-SVP", "def2-SVP", "rhf", None, "HI RHF def2-SVP", 0, 1),
        ("AgH RHF def2-SVP", "def2-SVP", "rhf", None, "AgH RHF def2-SVP", 0, 1),
        ("Xe RHF def2-SVP", "def2-SVP", "rhf", None, "Xe RHF def2-SVP", 0, 1),
        ("HI RHF def2-TZVP", "def2-TZVP", "rhf", None, "HI RHF def2-TZVP", 0, 1),
        ("SrH UHF def2-SVP", "def2-SVP", "uhf", None, "SrH UHF def2-SVP", 0, 2),
        ("HI RKS PBE def2-SVP", "def2-SVP", "rks", "PBE", "HI RHF def2-SVP", 0, 1),
        ("AuH RKS PBE0 def2-SVP", "def2-SVP", "rks", "PBE0", "AuH RHF def2-SVP", 0, 1),
        ("SrH UKS PBE def2-SVP", "def2-SVP", "uks", "PBE", "SrH UHF def2-SVP", 0, 2),
    ]
    polar = []
    for label, family, method, functional, geometry, charge, mult in polar_cases:
        mol = molecule(pairs, family, atoms[geometry], charge, mult)
        mf = solve(mol, method, functional, grids[geometry] if functional else None)
        tensor = polarizability(mf)
        column = finite_field(mf)
        check = float(numpy.abs(column - tensor[:, 2]).max())
        assert check < 1e-4 * max(1.0, numpy.abs(tensor).max()), (label, check)
        polar.append({"label": label, "family": family, "method": method, "functional": functional,
                      "atoms": atoms[geometry],
                      "charge": charge, "multiplicity": mult, "energy": float(mf.e_tot),
                      "origin_bohr": origin(mol).tolist(), "tensor_au": tensor.tolist(),
                      "isotropic_au": float(numpy.trace(tensor) / 3),
                      "finite_field_z_column_au": column.tolist(), "finite_field_vs_analytic": check})
        print(f"{label:26} alpha_iso {numpy.trace(tensor) / 3:.8f}  finite field |d| {check:.1e}", flush=True)

    stab_cases = [
        ("HI 3.0 A RHF def2-SVP", "rhf", "HI 3.0 A", 0, 1),
        ("AgH RHF def2-SVP", "rhf", "AgH RHF def2-SVP", 0, 1),
        ("SrH UHF def2-SVP", "uhf", "SrH UHF def2-SVP", 0, 2),
        ("SrH ROHF def2-SVP", "rohf", "SrH UHF def2-SVP", 0, 2),
    ]
    stab = []
    for label, method, geometry, charge, mult in stab_cases:
        mol = molecule(pairs, "def2-SVP", atoms[geometry], charge, mult)
        mf = solve(mol, method)
        record = {"label": label, "family": "def2-SVP", "method": method, "atoms": atoms[geometry],
                  "charge": charge, "multiplicity": mult, "energy": float(mf.e_tot)}
        record.update(hessians(mf, method))
        stab.append(record)
        print(f"{label:26} {mf.e_tot:.12f}  " + "  ".join(f"{k} {v[0]:+.6f}" for k, v in record.items() if isinstance(v, list) and k not in ("atoms",)), flush=True)

    # label, geometry, method, functional, charge, multiplicity, cubes
    export_cases = [
        ("HI RHF def2-SVP", "HI RHF def2-SVP", "rhf", None, 0, 1, ["density"]),
        ("AuH RHF def2-SVP", "AuH RHF def2-SVP", "rhf", None, 0, 1, ["density", "homo"]),
        ("SrH UHF def2-SVP", "SrH UHF def2-SVP", "uhf", None, 0, 2, ["density", "spin-density"]),
        ("SrH ROHF def2-SVP", "SrH UHF def2-SVP", "rohf", None, 0, 2, []),
        ("AgH RKS PBE def2-SVP", "AgH RHF def2-SVP", "rks", "PBE", 0, 1, ["density"]),
    ]
    qemicore_energies = json.load(open(f"{dump}/energies.json"))
    exports = []
    for label, geometry, method, functional, charge, mult, cubes in export_cases:
        mol = molecule(pairs, "def2-SVP", atoms[geometry], charge, mult)
        grid = grids[geometry] if functional else None
        mf = solve(mol, method, functional, grid)
        name = label.replace(" ", "_")
        read = molden_energy(f"{dump}/{name}.molden", pairs, "def2-SVP", method, functional,
                             charge, mult, mol, grid)
        record = {"label": label, "family": "def2-SVP", "method": method, "functional": functional,
                  "atoms": atoms[geometry], "charge": charge, "multiplicity": mult,
                  "pyscf_energy": float(mf.e_tot), "qemicore_energy_at_dump": qemicore_energies[label],
                  "molden_read_back": read, "cubes": []}
        dm = numpy.asarray(mf.make_rdm1())
        for field in cubes:
            points, values, volume, counts = read_cube(f"{dump}/{name}-{field}.cube")
            ao = mol.eval_gto("GTOval_sph", points)
            if field == "density":
                exact = numpy.einsum("pi,ij,pj->p", ao, dm if dm.ndim == 2 else dm[0] + dm[1], ao)
            elif field == "spin-density":
                exact = numpy.einsum("pi,ij,pj->p", ao, dm[0] - dm[1], ao)
            else:  # homo of the closed shell, which must be nondegenerate
                index = numpy.where(mf.mo_occ > 0)[0][-1]
                assert mf.mo_energy[index] - mf.mo_energy[index - 1] > 1e-3
                homo = mf.mo_coeff[:, index]
                exact = ao @ homo
                # An orbital's sign is arbitrary: align with qemicore's.
                if numpy.dot(exact, values) < 0:
                    exact = -exact
            stride = 499
            sample = list(range(0, values.size, stride))
            biggest = int(numpy.argmax(numpy.abs(exact)))
            if biggest not in sample:
                sample.append(biggest)
            entry = {"field": field, "counts": counts, "points": int(values.size),
                     "voxel_bohr3": volume, "stride": stride,
                     "sample_indices": sample, "sample_pyscf": [float(exact[i]) for i in sample],
                     "max_abs_difference_at_dump": float(numpy.abs(values - exact).max()),
                     "max_abs_pyscf": float(numpy.abs(exact).max())}
            if field != "homo":
                entry["box_integral_pyscf"] = float(exact.sum() * volume)
                entry["box_integral_qemicore_at_dump"] = float(values.sum() * volume)
                # The same field integrated on PySCF's molecular grid, split
                # into the cube's cells (each point the centre of a voxel)
                # and the tail outside them, which the box cuts off.
                grid = dft.gen_grid.Grids(mol)
                grid.level = 8
                grid.prune = None
                grid.build()
                ao_grid = mol.eval_gto("GTOval_sph", grid.coords)
                field_dm = dm if dm.ndim == 2 else (dm[0] + dm[1] if field == "density" else dm[0] - dm[1])
                rho = numpy.einsum("pi,ij,pj->p", ao_grid, field_dm, ao_grid)
                step = numpy.diag(numpy.array(axes_of(f"{dump}/{name}-{field}.cube")))
                lo = points.min(axis=0) - 0.5 * step
                hi = points.max(axis=0) + 0.5 * step
                inside = numpy.all((grid.coords >= lo) & (grid.coords <= hi), axis=1)
                entry["cells_integral_pyscf_grid"] = float(grid.weights[inside] @ rho[inside])
                entry["tail_integral_pyscf_grid"] = float(grid.weights[~inside] @ rho[~inside])
                entry["all_space_integral_pyscf_grid"] = float(grid.weights @ rho)
            record["cubes"].append(entry)
        exports.append(record)
        print(f"{label:26} molden E {read['energy']:.12f}  qemicore {qemicore_energies[label]:.12f}  PySCF {mf.e_tot:.12f}  "
              + "  ".join(f"{c['field']} |d|max {c['max_abs_difference_at_dump']:.1e}" for c in record["cubes"]), flush=True)

    document = {
        "generator": "def2_ecp_props.py (tests/fixtures/def2-ecp-props/README.md)",
        "date": date.today().isoformat(),
        "versions": {"pyscf": pyscf.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "python": sys.version.split()[0]},
        "units": {"atoms": "angstrom", "origin_bohr": "bohr", "energy": "hartree",
                  "moments": "atomic units (e bohr^n)", "polarizability": "atomic units",
                  "stability": "hartree, PySCF's normalization of each operator",
                  "cubes": "e/bohr^3 (density), bohr^-3/2 (orbital)"},
        "angstrom_to_bohr": ANGSTROM_TO_BOHR,
        "moments": records,
        "polarizability": polar,
        "stability": stab,
        "exports": exports,
    }
    with open(out, "w") as handle:
        handle.write(render(document))
        handle.write("\n")


if __name__ == "__main__":
    main()
```
