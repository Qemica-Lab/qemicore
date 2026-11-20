# ECP multireference (def2, LANL2DZ) and LANL2DZ correlated energies: PySCF references (`pyscf-reference.json`)

Reference values for `tests/tests/ecp_multireference.rs` (ECP-CASCI,
ECP-CASSCF, ECP-NEVPT2 on the def2-SVP and LANL2DZ+6-31G pairs) and
`tests/tests/lanl2dz_correlation.rs` (ECP-MP2 and ECP-CCSD(T) on the LANL2DZ
pairs), written by **PySCF 2.13.0** (libcint and PySCF's ECP code as bundled;
NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11, macOS), generated once, offline,
on **2026-10-27** from a local PySCF installation by the script
below (about 25 s, one thread):

```sh
python -I ecp_mr.py <repo root> tests/fixtures/ecp-mr/pyscf-reference.json
```

No test runs Python. A second run on the generation date reproduced the file
byte for byte. Nothing in this directory came from any other program.

## Inputs

- **Basis sets and potentials are qemicore's own**: def2 parsed exactly as in
  `tests/fixtures/def2-ecp/README.md`; LANL2DZ (Na, Cl, Fe) from the tables
  embedded in `crates/qemicore-basis/src/ecp_library/lanl2dz.rs`, parsed as in
  `tests/fixtures/ecp-ks/README.md`; the hydrogen of LANL2DZ+6-31G from
  `data/basis/6-31g.qbas` (s shells only). Spherical harmonics throughout.
- **Geometries** (Å): HI and AgH at the def2 ECP fixture's own geometries
  (`tests/fixtures/def2-ecp`), HI also at 3.0 Å along the same axis; H2Te at
  2.6 Å and 90.3°; SrH (doublet) at the def2 fixture's geometry; NaH 1.887,
  NaCl 2.36, Cl2 1.99, HCl 1.275 Å; the Fe³⁺ sextet atom. Every record
  carries its atoms.
- **SCF**: PySCF's core guess, converged to 1e-13 in the energy and 1e-10 in
  the orbital gradient, checked internally stable: RHF for the closed shells,
  ROHF for the SrH doublet (multireference; PySCF's default effective Fock is
  Roothaan's averaged diagonal blocks, as qemicore's), UHF for Fe³⁺ (MP2 and
  coupled cluster).

## Multireference

- **Spaces**: the canonical window of `(electrons, orbitals)`, or (HI at
  equilibrium, (2,2)) qemicore's `natural` rule — the unrelaxed MP2 density
  of every valence orbital, occupied and virtual blocks diagonalised
  separately, the lowest-occupation occupied and highest-occupation virtual
  naturals active. No space splits a degenerate set: HI's (2,2) window at
  equilibrium would take one of its two π orbitals and is not used.
- **CASCI** in those orbitals with the FCI solver converged to 1e-15.
- **CASSCF** from those orbitals. PySCF's own CASSCF stops with an orbital
  gradient near 2e-6 (measured by central differences of exact CASCI
  energies); its orbitals then carry a ~1e-5 rotation error that moves the
  natural occupations by up to 1e-5 and NEVPT2 by up to 2e-8 Eh while the
  CASSCF energy, being stationary, moves by 1e-12. The orbitals are polished
  by exact-CI Newton steps on PySCF's own gradient and fixed-CI orbital
  Hessian (`gen_g_hop`) to |g| < 1e-10 (`gradient_norm` in each record).
- **SrH**: from the ROHF orbitals PySCF's CASSCF(3,4) stops at a stationary
  point 12 mEh above the lowest one found (PySCF tests the energy change and
  the gradient; qemicore's CASSCF, which also tests the sign of the lowest
  orbital-Hessian eigenvalue, reaches the lower one from the same orbitals).
  The reference starts from the ROHF orbitals rotated
  by a fixed random antisymmetric matrix (recorded as `start`) and reaches the
  minimum qemicore reaches; four of five other rotated starts reach the same
  energy (the fifth another stationary point).
- **NEVPT2**: PySCF's `mrpt.NEVPT` (strongly contracted) on the polished
  CASSCF state. PySCF's NEVPT2 has no frozen core; a frozen-core record
  (`frozen_core` 4: the 4s4p of I and Te, the conventional core less their
  28-electron ECP) is computed in the frozen-core-folded Hamiltonian — the
  lowest canonical RHF orbitals folded into an effective one-electron operator
  and constant over the remaining orbitals, whose RHF energy reproduces the
  unfolded one to 1e-9 — which is what qemicore's frozen core is: the frozen
  orbitals unrotated by CASSCF and doubly occupied in every perturber, the
  remaining core semicanonical among itself.

## Correlation (LANL2DZ)

`mp.MP2`/`mp.UMP2` (correlation and both spin components) and
`cc.CCSD`/`cc.UCCSD` converged to 1e-12 in the energy and 1e-10 in the
amplitudes, with `ccsd_t()`; no frozen core, which is the conventional core
less the ECP core for Na, Cl and Fe (their LANL2DZ potentials replace the
[Ne] core).

## Provenance and licence scope

The basis and ECP numbers are the repository's vendored Basis Set Exchange
def2, LANL2DZ and 6-31G data (BSD-3-Clause, `data/basis/LICENSE.BSE`); the
energies are PySCF's output (PySCF is Apache-2.0). They are test-only
records and certify no physical accuracy.

## Script

```python
"""ECP multireference (def2 and LANL2DZ) and LANL2DZ correlated energies:
reference values for qemicore's tests/tests/ecp_multireference.rs and
tests/tests/lanl2dz_correlation.rs, from PySCF.

Run once, offline:  python -I ecp_mr.py <repo root> <output .json path>

PySCF is fed qemicore's own numbers. def2: the all-electron H-Kr orbitals from
data/basis/def2-*.qbas, the valence orbitals of Z >= 37 from
data/ecp/def2-*-valence.qbas and their potentials from data/ecp/def2-*.qecp,
parsed exactly as in tests/fixtures/def2-ecp/README.md. LANL2DZ: the Na, Cl
and Fe orbitals and potentials embedded in
crates/qemicore-basis/src/ecp_library/lanl2dz.rs (as in
tests/fixtures/ecp-ks/README.md), and for LANL2DZ+6-31G the hydrogen 6-31G of
data/basis/6-31g.qbas. Geometries are in angstrom, handed to PySCF in bohr
with qemicore's CODATA 2018 factor (0.529177210903).

Every SCF starts from PySCF's core guess, is converged to 1e-13 in the energy
and 1e-10 in the orbital gradient and is checked internally stable.

Multireference: CASCI in the canonical window (or in the MP2 natural orbitals
of qemicore's `natural` rule: the unrelaxed MP2 density, each block
diagonalised, the lowest-occupation occupied and the highest-occupation
virtual naturals active), CASSCF from those orbitals and SC-NEVPT2
(mrpt.NEVPT) on the CASSCF state. PySCF's own CASSCF stops with an orbital
gradient near 1e-6 (measured by central differences of exact CASCI energies);
the orbitals are then polished by exact-CI Newton steps on PySCF's own
gradient and orbital Hessian (gen_g_hop) to |g| < 1e-10, which moves the
natural occupations by up to 1e-5 and NEVPT2 by up to 2e-8 Eh, and is what
the qemicore numbers are compared with. PySCF's NEVPT2 has no frozen core:
a frozen-core NEVPT2 (and its CASSCF) is computed in PySCF on the
frozen-core-folded Hamiltonian -- the lowest `frozen` canonical RHF orbitals
folded into an effective one-electron operator and constant over the
remaining orbitals -- which is what qemicore's frozen core is (the frozen
orbitals unrotated by CASSCF, doubly occupied in every perturber, the
remaining core semicanonical among itself).

Correlation (LANL2DZ): mp.MP2/UMP2, cc.CCSD/UCCSD converged to 1e-12 in the
energy and 1e-10 in the amplitudes, and ccsd_t(); frozen core zero, which
is the conventional core less the ECP core for Na, Cl and Fe.
"""

import json
import re
import sys
from datetime import date

import numpy
import scipy
import pyscf
from pyscf import ao2mo, cc, gto, mcscf, mp, mrpt, scf
from scipy.linalg import expm
from scipy.sparse.linalg import LinearOperator, cg

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903
L = {"s": 0, "p": 1, "d": 2, "f": 3, "g": 4}
def read_qbas(path, harmonic="spherical"):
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
            assert words[1] == harmonic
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


def molecule(pairs, family, atoms, charge=0, spin=0):
    light, heavy, ecp = pairs[family]
    symbols = sorted({s for s, _ in atoms})
    basis, ecps = {}, {}
    for s in symbols:
        z = gto.charge(s)
        if z <= 36:
            basis[s] = light[s]
        else:
            basis[s] = heavy[s]
            ecps[s] = ecp[z]
    return gto.M(
        atom=[[s, [x * ANGSTROM_TO_BOHR for x in r]] for s, r in atoms],
        unit="Bohr", basis=basis, ecp=ecps, cart=False,
        charge=charge, spin=spin, verbose=0,
    )


def stable(mf):
    for _ in range(5):
        mo, _, internal, _ = mf.stability(internal=True, external=False, return_status=True)
        if internal:
            return True
        mf.kernel(dm0=mf.make_rdm1(mo, mf.mo_occ))
    return False


def converge(mf):
    mf.init_guess = "1e"
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 1e-10
    mf.max_cycle = 500
    mf.kernel()
    assert mf.converged
    assert stable(mf)
    assert mf.converged
    return mf


def read_lanl2dz(path):
    """{Z: (core, PySCF basis, PySCF ECP)} from the embedded Rust tables."""
    text = open(path).read()
    text = text[text.index("pub(super) const DATA"):]
    number = lambda s: float(s.replace("_", ""))
    out = {}
    for block in text.split("Element {")[1:]:
        z = int(re.search(r"z:\s*(\d+)", block).group(1))
        core = int(re.search(r"core:\s*(\d+)", block).group(1))
        orbitals = block[block.index("orbitals:"):block.index("radial:")]
        radial = block[block.index("radial:"):]
        shells = []
        for m in re.finditer(r"\(\s*(\d+),\s*&\[([^\]]*)\],\s*&\[((?:\s*&\[[^\]]*\],?)+)\s*\]", orbitals):
            l = int(m.group(1))
            exponents = [number(x) for x in m.group(2).split(",") if x.strip()]
            for row in re.findall(r"&\[([^\]]*)\]", m.group(3)):
                coefficients = [number(x) for x in row.split(",") if x.strip()]
                shells.append([l] + [[e, c] for e, c in zip(exponents, coefficients)])
        channels = re.findall(r"&\[((?:\s*\(\s*-?\d+,\s*[-\d_.]+,\s*[-\d_.]+\s*\),?)+)\s*\]", radial)
        blocks = []
        for index, channel in enumerate(channels):
            rows = [[[] for _ in range(7)]][0]
            for p, e, c in re.findall(r"\(\s*(-?\d+),\s*([-\d_.]+),\s*([-\d_.]+)\s*\)", channel):
                rows[int(p) + 2].append([number(e), number(c)])
            # Local first, then the s-local, p-local, ... differences.
            blocks.append([index - 1 if index else -1, rows])
        out[z] = (core, shells, [core, blocks])
    return out


def lanl2dz_molecule(root, atoms, charge=0, spin=0):
    table = read_lanl2dz(f"{root}/crates/qemicore-basis/src/ecp_library/lanl2dz.rs")
    # 6-31G is Cartesian; only its hydrogen and helium (s shells) are read.
    light = read_qbas(f"{root}/data/basis/6-31g.qbas", "cartesian")
    basis, ecps = {}, {}
    for s in sorted({s for s, _ in atoms}):
        z = gto.charge(s)
        if z <= 2:
            assert all(shell[0] == 0 for shell in light[s])
            basis[s] = light[s]
        else:
            _, shells, ecp = table[z]
            basis[s], ecps[s] = shells, ecp
    return gto.M(
        atom=[[s, [x * ANGSTROM_TO_BOHR for x in r]] for s, r in atoms],
        unit="Bohr", basis=basis, ecp=ecps, cart=False,
        charge=charge, spin=spin, verbose=0,
    )


def exact_casci(mf, ncas, nelecas, C):
    ci = mcscf.CASCI(mf, ncas, nelecas)
    ci.fcisolver.conv_tol = 1e-15
    ci.fcisolver.max_cycle = 1000
    ci.verbose = 0
    e, _, civec, _, _ = ci.kernel(C)
    return e, civec


def polish(mf, ncas, nelecas, C, tol=1e-10, maxit=300):
    m = mcscf.CASSCF(mf, ncas, nelecas)
    for _ in range(maxit):
        e, civec = exact_casci(mf, ncas, nelecas, C)
        casdm1, casdm2 = m.fcisolver.make_rdm12(civec, ncas, nelecas)
        g, _, hop, _ = m.gen_g_hop(C, 1, casdm1, casdm2, m.ao2mo(C))
        norm = numpy.linalg.norm(g)
        if norm < tol:
            return e, C, civec, norm
        x, _ = cg(LinearOperator((g.size, g.size), matvec=hop), -g, rtol=1e-12, maxiter=2000)
        C = C @ expm(m.unpack_uniq_var(x))
    raise RuntimeError(f"polish did not converge: |g| = {norm}")


def casscf(mf, ncas, nelecas, start):
    mc = mcscf.CASSCF(mf, ncas, nelecas)
    mc.conv_tol = 1e-12
    mc.conv_tol_grad = 1e-6
    mc.max_cycle_macro = 300
    mc.fcisolver.conv_tol = 1e-14
    mc.kernel(start)
    assert mc.converged
    e, C, civec, norm = polish(mf, ncas, nelecas, mc.mo_coeff)
    mc.mo_coeff, mc.ci, mc.e_tot = C, civec, e
    return mc, norm


def occupations(mc):
    dm = mc.fcisolver.make_rdm1(mc.ci, mc.ncas, mc.nelecas)
    return [float(x) for x in sorted(numpy.linalg.eigvalsh(dm), reverse=True)]


def natural(mf):
    """qemicore's `natural` rule: unrelaxed all-electron-of-the-valence MP2
    density, occupied and virtual blocks diagonalised separately, each block
    by decreasing occupation."""
    pt = mp.MP2(mf)
    pt.kernel()
    dm = pt.make_rdm1()
    nocc = int(numpy.count_nonzero(mf.mo_occ > 0))
    C = mf.mo_coeff.copy()
    for block in (slice(0, nocc), slice(nocc, C.shape[1])):
        w, v = numpy.linalg.eigh(dm[block, block])
        order = numpy.argsort(-w, kind="stable")
        C[:, block] = mf.mo_coeff[:, block] @ v[:, order]
    return C


def folded(mf, frozen):
    """The frozen-core-folded Hamiltonian over the remaining canonical
    orbitals, as an RHF/ROHF object whose 'AO' basis is those orbitals."""
    mol, C, h = mf.mol, mf.mo_coeff, mf.get_hcore()
    Cf, Cr = C[:, :frozen], C[:, frozen:]
    dm = 2 * Cf @ Cf.T
    vj, vk = scf.hf.get_jk(mol, dm)
    veff = vj - 0.5 * vk
    efrozen = numpy.einsum("ij,ji", dm, h) + 0.5 * numpy.einsum("ij,ji", dm, veff)
    n = Cr.shape[1]
    heff = Cr.T @ (h + veff) @ Cr
    eri = ao2mo.kernel(mol, Cr, compact=False).reshape(n, n, n, n)
    model = gto.M(verbose=0)
    model.nelectron = mol.nelectron - 2 * frozen
    model.spin = mol.spin
    model.incore_anyway = True
    model.nao_nr = lambda *a: n
    out = scf.RHF(model) if mol.spin == 0 else scf.ROHF(model)
    out.get_hcore = lambda *a: heff
    out.get_ovlp = lambda *a: numpy.eye(n)
    out._eri = ao2mo.restore(8, eri, n)
    constant = mol.energy_nuc() + efrozen
    out.energy_nuc = lambda *a: constant
    out.mo_coeff = numpy.eye(n)
    out.mo_occ = mf.mo_occ[frozen:]
    out.mo_energy = mf.mo_energy[frozen:]
    out.e_tot = out.energy_tot(out.make_rdm1())
    assert abs(out.e_tot - mf.e_tot) < 1e-9, (out.e_tot, mf.e_tot)
    return out


def kicked(C, seed, scale=0.1):
    """C rotated by exp(A), A a fixed random antisymmetric matrix."""
    rng = numpy.random.default_rng(seed)
    a = rng.normal(size=(C.shape[1], C.shape[1])) * scale
    return C @ expm(a - a.T)


def multireference(mf, case):
    ne, no, frozen = case["electrons"], case["orbitals"], case["frozen_core"]
    spin = mf.mol.spin
    nelecas = ((ne + spin) // 2, (ne - spin) // 2)
    start = natural(mf) if case["selection"] == "natural" else mf.mo_coeff
    out = {k: v for k, v in case.items() if k != "kick"}
    if case.get("kick") is not None and case["method"] != "casci":
        # PySCF's CASSCF from these orbitals stops at a higher stationary
        # point (it tests the energy change and the gradient only); a rotated
        # start reaches the minimum qemicore's CASSCF, which also tests the
        # curvature, reaches from the same orbitals.
        assert frozen == 0
        start = kicked(start, case["kick"])
        out["start"] = f"reference orbitals rotated by exp(A - A^T), A ~ 0.1 N(0,1), numpy default_rng({case['kick']})"
    if case["method"] == "casci":
        e, _ = exact_casci(mf, no, nelecas, start)
        out["energy"] = float(e)
        return out
    host = mf if frozen == 0 else folded(mf, frozen)
    if frozen:
        start = numpy.eye(start.shape[1] - frozen)
    mc, norm = casscf(host, no, nelecas, start)
    out["casscf_energy"] = float(mc.e_tot)
    out["gradient_norm"] = float(norm)
    out["natural_occupations"] = occupations(mc)
    if case["method"] == "casscf":
        out["energy"] = float(mc.e_tot)
    else:
        correction = mrpt.NEVPT(mc).kernel()
        out["nevpt2_correction"] = float(correction)
        out["energy"] = float(mc.e_tot + correction)
    return out


def correlated(mf, reference, methods):
    out = {}
    if "mp2" in methods:
        pt = (mp.MP2 if reference == "rhf" else mp.UMP2)(mf)
        pt.kernel()
        out["mp2"] = {"correlation": float(pt.e_corr), "same_spin": float(pt.e_corr_ss),
                      "opposite_spin": float(pt.e_corr_os)}
    if "ccsd" in methods:
        mycc = (cc.CCSD if reference == "rhf" else cc.UCCSD)(mf)
        mycc.conv_tol = 1e-12
        mycc.conv_tol_normt = 1e-10
        mycc.max_cycle = 200
        mycc.kernel()
        assert mycc.converged
        out["ccsd"] = {"correlation": float(mycc.e_corr)}
        if "ccsd(t)" in methods:
            out["ccsd"]["triples"] = float(mycc.ccsd_t())
    return out


def diatomic(a, b, r):
    """`a` at the origin, `b` at r angstrom along the def2 fixture's HI axis."""
    d = numpy.array([0.185223043585551, -1.2184997459632343, 1.0343267342636169])
    d = d / numpy.linalg.norm(d)
    return [[a, [0.0, 0.0, 0.0]], [b, [float(x) for x in d * r]]]


def h2te(r, degrees=90.3):
    t = numpy.radians(degrees)
    return [["Te", [0.0, 0.0, 0.0]], ["H", [r, 0.0, 0.0]],
            ["H", [float(r * numpy.cos(t)), float(r * numpy.sin(t)), 0.0]]]


def mr(method, ne, no, frozen=0, selection="window", kick=None):
    return {"method": method, "electrons": ne, "orbitals": no, "frozen_core": frozen,
            "selection": selection, "kick": kick}


# label, family, atoms, charge, multiplicity, reference, multireference cases, correlated methods
SYSTEMS = [
    ("HI 3.0 def2-SVP", "def2-SVP", diatomic("H", "I", 3.0), 0, 1, "rhf",
     [mr("casci", 2, 2), mr("casscf", 2, 2), mr("nevpt2", 2, 2, 4), mr("nevpt2", 2, 2, 0)], []),
    ("HI def2-SVP", "def2-SVP", "HI RHF def2-SVP", 0, 1, "rhf",
     [mr("casci", 4, 4), mr("casci", 2, 2, 0, "natural"), mr("casscf", 2, 2, 0, "natural")], []),
    ("H2Te 2.6 def2-SVP", "def2-SVP", h2te(2.6), 0, 1, "rhf",
     [mr("casci", 4, 4), mr("casscf", 4, 4), mr("nevpt2", 4, 4, 4), mr("nevpt2", 4, 4, 0)], []),
    ("AgH def2-SVP", "def2-SVP", "AgH RHF def2-SVP", 0, 1, "rhf",
     [mr("casci", 2, 2), mr("casscf", 2, 2), mr("nevpt2", 2, 2, 0)], []),
    ("SrH def2-SVP", "def2-SVP", "SrH ROHF def2-SVP", 0, 2, "rohf",
     [mr("casci", 3, 4), mr("casscf", 3, 4, kick=0), mr("nevpt2", 3, 4, 0, kick=0)], []),
    ("NaH LANL2DZ+6-31G", "LANL2DZ+6-31G", [["Na", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 1.887]]], 0, 1, "rhf",
     [mr("casci", 2, 2), mr("casscf", 2, 2), mr("nevpt2", 2, 2, 0)], ["mp2", "ccsd", "ccsd(t)"]),
    ("NaCl LANL2DZ", "LANL2DZ", [["Na", [0.0, 0.0, 0.0]], ["Cl", [0.0, 0.0, 2.36]]], 0, 1, "rhf",
     [], ["mp2", "ccsd", "ccsd(t)"]),
    ("Cl2 LANL2DZ", "LANL2DZ", [["Cl", [0.0, 0.0, 0.0]], ["Cl", [0.0, 0.0, 1.99]]], 0, 1, "rhf",
     [], ["mp2", "ccsd", "ccsd(t)"]),
    ("HCl LANL2DZ+6-31G", "LANL2DZ+6-31G", [["H", [0.0, 0.0, 0.0]], ["Cl", [0.0, 0.0, 1.275]]], 0, 1, "rhf",
     [], ["mp2"]),
    ("Fe3+ LANL2DZ", "LANL2DZ", [["Fe", [0.0, 0.0, 0.0]]], 3, 6, "uhf",
     [], ["mp2", "ccsd", "ccsd(t)"]),
]


def main():
    root, out = sys.argv[1], sys.argv[2]
    pairs = {f: pair(root, f) for f in ("def2-SVP",)}
    fixture = json.load(open(f"{root}/tests/fixtures/def2-ecp/pyscf-reference.json"))
    geometry = {s["label"]: s for s in fixture["systems"]}
    records = []
    for label, family, atoms, charge, multiplicity, reference, cases, methods in SYSTEMS:
        if isinstance(atoms, str):
            atoms = [[s, list(r)] for s, r in geometry[atoms]["atoms"]]
        if family.startswith("LANL2DZ"):
            mol = lanl2dz_molecule(root, atoms, charge, multiplicity - 1)
        else:
            mol = molecule(pairs, family, atoms, charge, multiplicity - 1)
        mf = converge({"rhf": scf.RHF, "uhf": scf.UHF, "rohf": scf.ROHF}[reference](mol))
        record = {
            "label": label, "family": family, "reference": reference, "atoms": atoms,
            "charge": charge, "multiplicity": multiplicity, "nao": int(mol.nao),
            "ecp_core_electrons": int(sum(mol.atom_nelec_core(i) for i in range(mol.natm))),
            "electrons": [int(n) for n in mol.nelec],
            "scf_energy": float(mf.e_tot), "nuclear_repulsion": float(mol.energy_nuc()),
            "multireference": [multireference(mf, case) for case in cases],
        }
        record.update(correlated(mf, reference, methods))
        records.append(record)
        print(label, json.dumps({k: record[k] for k in ("scf_energy", "multireference", "mp2", "ccsd") if k in record}))
    document = {
        "generator": "ecp_mr.py (tests/fixtures/ecp-mr/README.md)",
        "date": date.today().isoformat(),
        "versions": {"pyscf": pyscf.__version__, "numpy": numpy.__version__,
                     "scipy": scipy.__version__, "python": sys.version.split()[0]},
        "units": {"coordinates": "angstrom", "energy": "hartree"},
        "angstrom_to_bohr": ANGSTROM_TO_BOHR,
        "systems": records,
    }
    with open(out, "w") as handle:
        json.dump(document, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
```
