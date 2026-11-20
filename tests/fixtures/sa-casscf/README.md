# State-averaged CASSCF: PySCF references (`pyscf-reference.json`)

Reference values for `tests/tests/sa_casscf_jobs.rs` (`CASSCF` and
`ECP-CASSCF` with `method.multireference.states`), written by **PySCF
2.13.0** (NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11, macOS), generated once,
offline, on **2026-11-06** from a local PySCF installation by the
script below (about 100 s, one thread):

```sh
python -I sa_casscf.py <repo root> tests/fixtures/sa-casscf/pyscf-reference.json
```

No test runs Python. A second run on the generation date reproduced the file
byte for byte. Nothing in this directory came from any other program.

## Inputs

- **Basis sets and potentials are qemicore's own**: the all-electron 6-31G of
  `data/basis/6-31g.qbas` (Cartesian, as qemicore uses it) for water; def2
  and LANL2DZ(+6-31G) parsed exactly as in `tests/fixtures/ecp-mr/README.md`.
- **Geometries** (Å): water at the geometry of the multireference job tests
  (O at the origin, H at (0, ±0.757, 0.587)); H2Te at 2.6 Å and 90.3° as in
  `tests/fixtures/ecp-mr`; SrH (doublet) at the def2 fixture's geometry; NaH
  at 1.887 Å. Every record carries its atoms.
- **SCF**: PySCF's core guess, converged to 1e-13 in the energy and 1e-10 in
  the orbital gradient, checked internally stable: RHF for the closed shells,
  ROHF (Roothaan's diagonal blocks, as qemicore's) for SrH.

## State averages

- **States**: the lowest states of the canonical window's sector with the
  molecule's own spin, from `direct_spin1` with PySCF's spin penalty
  (`fix_spin_`, `ss = S(S+1)`), every root checked to `<S^2> = S(S+1)`
  within 1e-8; weights normalised (`weights_normalised`).
- **No average cuts a degenerate level**: the next state of that spin is
  checked to lie above the last one averaged (`gap_to_next_state`). SrH's
  second doublet is one component of a ²Π state, so SrH averages ²Σ⁺ and
  both ²Π components (three states).
- **Several stationary points**: an average can have more than one. PySCF's
  `state_average_` CASSCF runs from the reference orbitals and from six
  rotations of them (`exp(A − Aᵀ)`, `A ~ 0.1 N(0, 1)`, numpy
  `default_rng(seed)`, seeds 0–5, `max_stepsize = 0.05`); every converged
  energy is recorded (`stationary_points`), the one from the reference
  orbitals separately (`from_reference`), and the lowest is kept, with where
  it came from (`lowest_from`). SrH runs with `max_stepsize = 0.01`
  throughout (the default step oscillates between its states).
- **Polish**: the lowest point is converged again by PySCF to an orbital
  gradient of 1e-9 from where it stopped, then polished by exact-CI Newton
  steps on PySCF's own state-averaged gradient and fixed-CI orbital Hessian
  (`gen_g_hop` with the weighted densities). The fixed-CI step leaves out the
  states' coefficient response and, for an average, can diverge slowly below
  1e-8, so the point of smallest gradient is kept and must be below 1e-8
  (`gradient_norm`, at most 1.0e-9 here). The average is stationary in the
  orbitals; the state energies and natural occupations, which are not, move
  by about the gradient over the curvature.
- **Not kept**: HI at 3.0 Å (two singlets), whose lowest point has a flat
  orbital direction (qemicore's lowest orbital curvature there is −4e-14):
  PySCF's six rotated starts agree on the average to 1e-11 but scatter its
  state energies by 1e-7, so they are not a reference.

## Provenance and licence scope

The basis and ECP numbers are the repository's vendored Basis Set Exchange
6-31G, def2 and LANL2DZ data (BSD-3-Clause, `data/basis/LICENSE.BSE`); the
energies are PySCF's output (PySCF is Apache-2.0). They are test-only records
and certify no physical accuracy.

## Script

```python
"""State-averaged CASSCF on all-electron and ECP references: reference
values for qemicore's tests/tests/sa_casscf_jobs.rs, from PySCF.

Run once, offline:  python -I sa_casscf.py <repo root> <output .json path>

PySCF is fed qemicore's own numbers: the all-electron orbitals of
data/basis/*.qbas; for def2 the valence orbitals of Z >= 37 from
data/ecp/def2-*-valence.qbas with the potentials of data/ecp/def2-*.qecp; for
LANL2DZ the Na orbitals and potential embedded in
crates/qemicore-basis/src/ecp_library/lanl2dz.rs and the 6-31G hydrogen
(exactly as tests/fixtures/ecp-mr/README.md parses them). Geometries are in
angstrom, handed to PySCF in bohr with qemicore's CODATA 2018 factor.

Every SCF starts from PySCF's core guess, is converged to 1e-13 in the energy
and 1e-10 in the orbital gradient and is checked internally stable.

State average: the lowest states of the active sector with the molecule's
spin -- direct_spin1 with PySCF's spin penalty (fix_spin_, ss = S(S+1)),
every root checked to <S^2> = S(S+1) within 1e-8 -- weighted by the
normalised weights, in the canonical window. An average can have several
stationary points: PySCF's state-averaged CASSCF is run from the reference
orbitals and from six rotations of them (max_stepsize 0.05), and the lowest
converged point is converged again by PySCF to an orbital gradient of 1e-9,
polished and recorded, with where it came from
(`lowest_from`) and every converged energy (`stationary_points`). No average cuts a degenerate
level: the next state of that spin is checked to lie above the last
(`gap_to_next_state`); SrH averages its 2-Sigma+ state and both components
of the 2-Pi state for that reason, and its PySCF CASSCF runs with
max_stepsize = 0.01 (the default step oscillates between the states). PySCF's state-averaged CASSCF
(state_average_) from the reference orbitals, then polished by exact-CI
Newton steps on PySCF's own gradient and fixed-CI orbital Hessian (gen_g_hop
with the weighted densities), keeping the point of smallest gradient, which
must be below 1e-8 (the fixed-CI step leaves out the coefficient response and
can diverge slowly below that for an average; the energies are stationary).
"""

import json
import re
import sys
from datetime import date

import numpy
import scipy
import pyscf
from pyscf import fci, gto, mcscf, scf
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




def diatomic(a, b, r):
    """`a` at the origin, `b` at r angstrom along the def2 fixture's HI axis."""
    d = numpy.array([0.185223043585551, -1.2184997459632343, 1.0343267342636169])
    d = d / numpy.linalg.norm(d)
    return [[a, [0.0, 0.0, 0.0]], [b, [float(x) for x in d * r]]]


def h2te(r, degrees=90.3):
    t = numpy.radians(degrees)
    return [["Te", [0.0, 0.0, 0.0]], ["H", [r, 0.0, 0.0]],
            ["H", [float(r * numpy.cos(t)), float(r * numpy.sin(t)), 0.0]]]




def all_electron_molecule(root, family, atoms, charge=0, spin=0):
    """An all-electron molecule in qemicore's own vendored basis numbers."""
    path = f"{root}/data/basis/{family.lower()}.qbas"
    harmonic = [l.split()[1] for l in open(path) if l.startswith("harmonic")][0]
    table = read_qbas(path, harmonic)
    basis = {s: table[s] for s in sorted({s for s, _ in atoms})}
    return gto.M(
        atom=[[s, [x * ANGSTROM_TO_BOHR for x in r]] for s, r in atoms],
        unit="Bohr", basis=basis, cart=(harmonic == "cartesian"),
        charge=charge, spin=spin, verbose=0,
    )


def target_spin(mol):
    s = 0.5 * mol.spin
    return s * (s + 1.0)


def spin_solver(mol, nstates, ss):
    """Exact FCI roots of spin S(S+1) = ss: direct_spin1 with PySCF's spin
    penalty, which leaves states of that spin untouched."""
    solver = fci.addons.fix_spin_(fci.direct_spin1.FCI(mol), shift=2.0, ss=ss)
    solver.nroots = nstates
    solver.conv_tol = 1e-15
    solver.max_cycle = 2000
    solver.max_space = 64
    solver.pspace_size = 4096
    return solver


def exact_sa_casci(mf, ncas, nelecas, C, weights):
    """The states, their energies and spins, and the weighted average, by
    exact diagonalisation in the active space of orbitals C."""
    ss = target_spin(mf.mol)
    ci = mcscf.CASCI(mf, ncas, nelecas)
    ci.fcisolver = spin_solver(mf.mol, len(weights), ss)
    ci.verbose = 0
    e, _, civecs, _, _ = ci.kernel(C)
    e = list(numpy.atleast_1d(e))
    spins = [fci.spin_op.spin_square(c, ncas, nelecas)[0] for c in civecs]
    assert all(abs(s - ss) < 1e-8 for s in spins), spins
    return e, civecs, spins


def averaged_rdm12(civecs, weights, ncas, nelecas):
    dm1 = numpy.zeros((ncas, ncas))
    dm2 = numpy.zeros((ncas,) * 4)
    for w, c in zip(weights, civecs):
        a, b = fci.direct_spin1.make_rdm12(c, ncas, nelecas)
        dm1 += w * a
        dm2 += w * b
    return dm1, dm2


def sa_polish(mf, ncas, nelecas, C, weights, tol=1e-9, maxit=200):
    """Exact-CI Newton steps on PySCF's own state-averaged orbital gradient
    and fixed-CI orbital Hessian (gen_g_hop with the weighted densities).
    The fixed-CI step leaves out the states' coefficient response, which for
    an average can make the iteration diverge slowly below 1e-8; the point of
    smallest gradient is kept, and must be below 1e-8."""
    m = mcscf.CASSCF(mf, ncas, nelecas)
    best = None
    for _ in range(maxit):
        e, civecs, spins = exact_sa_casci(mf, ncas, nelecas, C, weights)
        dm1, dm2 = averaged_rdm12(civecs, weights, ncas, nelecas)
        g, _, hop, _ = m.gen_g_hop(C, 1, dm1, dm2, m.ao2mo(C))
        norm = numpy.linalg.norm(g)
        if best is None or norm < best[4]:
            best = (e, civecs, spins, C, norm, dm1)
        if norm < tol or norm > 10 * best[4]:
            break
        x, _ = cg(LinearOperator((g.size, g.size), matvec=hop), -g, rtol=1e-12, maxiter=2000)
        C = C @ expm(m.unpack_uniq_var(x))
    if best[4] > 1e-8:
        raise RuntimeError(f"polish did not reach 1e-8: |g| = {best[4]}")
    return best


STARTS = 6


def pyscf_sa(mf, no, nelecas, weights, start, max_stepsize, gradient=1e-6):
    mc = mcscf.CASSCF(mf, no, nelecas)
    mc.fcisolver = spin_solver(mf.mol, len(weights), target_spin(mf.mol))
    mc = mc.state_average_(weights)
    mc.conv_tol = 1e-12 if gradient >= 1e-6 else 1e-14
    mc.conv_tol_grad = gradient
    mc.max_cycle_macro = 300
    mc.verbose = 0
    if max_stepsize is not None:
        mc.max_stepsize = max_stepsize
        mc.ah_start_tol = 1e-8
    mc.kernel(start)
    return mc


def sa_casscf(mf, case):
    """The lowest stationary point PySCF's state-averaged CASSCF reaches from
    the reference orbitals and from STARTS rotations of them, polished."""
    ne, no, weights = case["electrons"], case["orbitals"], case["weights"]
    spin = mf.mol.spin
    nelecas = ((ne + spin) // 2, (ne - spin) // 2)
    total = sum(weights)
    weights = [w / total for w in weights]
    step = case.get("max_stepsize")
    runs = [("reference", pyscf_sa(mf, no, nelecas, weights, mf.mo_coeff, step))]
    for seed in range(STARTS):
        runs.append((seed, pyscf_sa(mf, no, nelecas, weights, kicked(mf.mo_coeff, seed),
                                    step if step is not None else 0.05)))
    converged = [(e, origin, mc) for origin, mc in runs if mc.converged for e in [mc.e_tot]]
    assert converged
    lowest, origin, mc = min(converged, key=lambda item: item[0])
    # PySCF's own step (which carries the states' response) to 1e-9 first,
    # from that point, then the exact-CI polish.
    tight = pyscf_sa(mf, no, nelecas, weights, mc.mo_coeff, step if step is not None else 0.05, 1e-9)
    assert abs(tight.e_tot - lowest) < 1e-8, (tight.e_tot, lowest)
    e, _, spins, C, norm, dm1 = sa_polish(mf, no, nelecas, tight.mo_coeff, weights)
    # The average must not cut a degenerate level: the next state of that
    # spin lies clearly above the last one averaged.
    beyond, _, _ = exact_sa_casci(mf, no, nelecas, C, weights + [0.0])
    gap = float(beyond[len(weights)] - beyond[len(weights) - 1])
    assert gap > 1e-4, gap
    average = float(sum(w * x for w, x in zip(weights, e)))
    out = {k: v for k, v in case.items() if k != "max_stepsize"}
    out["weights_normalised"] = weights
    out["lowest_from"] = (
        "the reference orbitals" if origin == "reference"
        else f"the reference orbitals rotated by exp(A - A^T), A ~ 0.1 N(0,1), numpy default_rng({origin})"
    )
    out["stationary_points"] = sorted({round(float(x), 8) for x, _, _ in converged})
    out["from_reference"] = float(runs[0][1].e_tot) if runs[0][1].converged else None
    out["energy"] = average
    out["state_energies"] = [float(x) for x in e]
    out["spin_squared"] = [float(x) for x in spins]
    out["gradient_norm"] = float(norm)
    out["gap_to_next_state"] = gap
    out["natural_occupations"] = [float(x) for x in sorted(numpy.linalg.eigvalsh(dm1), reverse=True)]
    return out


def kicked(C, seed, scale=0.1):
    rng = numpy.random.default_rng(seed)
    a = rng.normal(size=(C.shape[1], C.shape[1])) * scale
    return C @ expm(a - a.T)


def sa(ne, no, weights, max_stepsize=None):
    case = {"method": "sa-casscf", "electrons": ne, "orbitals": no, "weights": weights,
            "selection": "window", "frozen_core": 0}
    if max_stepsize is not None:
        case["max_stepsize"] = max_stepsize
    return case


WATER = [["O", [0.0, 0.0, 0.0]], ["H", [0.0, 0.757, 0.587]], ["H", [0.0, -0.757, 0.587]]]

# label, family, atoms (or a def2 fixture label), charge, multiplicity, reference, cases
SYSTEMS = [
    ("water 6-31G", "6-31G", WATER, 0, 1, "rhf", [sa(4, 4, [1, 1]), sa(4, 4, [3, 1]), sa(4, 4, [1, 1, 1])]),
    ("H2Te 2.6 def2-SVP", "def2-SVP", h2te(2.6), 0, 1, "rhf", [sa(4, 4, [2, 1, 1])]),
    ("SrH def2-SVP", "def2-SVP", "SrH ROHF def2-SVP", 0, 2, "rohf", [sa(3, 4, [1, 1, 1], max_stepsize=0.01)]),
    ("NaH LANL2DZ+6-31G", "LANL2DZ+6-31G", [["Na", [0.0, 0.0, 0.0]], ["H", [0.0, 0.0, 1.887]]], 0, 1, "rhf",
     [sa(2, 2, [1, 1])]),
]


def main():
    root, out = sys.argv[1], sys.argv[2]
    pairs = {f: pair(root, f) for f in ("def2-SVP",)}
    fixture = json.load(open(f"{root}/tests/fixtures/def2-ecp/pyscf-reference.json"))
    geometry = {s["label"]: s for s in fixture["systems"]}
    records = []
    for label, family, atoms, charge, multiplicity, reference, cases in SYSTEMS:
        if isinstance(atoms, str):
            atoms = [[s, list(r)] for s, r in geometry[atoms]["atoms"]]
        if family.startswith("LANL2DZ"):
            mol = lanl2dz_molecule(root, atoms, charge, multiplicity - 1)
        elif family.startswith("def2"):
            mol = molecule(pairs, family, atoms, charge, multiplicity - 1)
        else:
            mol = all_electron_molecule(root, family, atoms, charge, multiplicity - 1)
        mf = converge({"rhf": scf.RHF, "rohf": scf.ROHF}[reference](mol))
        record = {
            "label": label, "family": family, "reference": reference, "atoms": atoms,
            "charge": charge, "multiplicity": multiplicity, "nao": int(mol.nao),
            "ecp_core_electrons": int(sum(mol.atom_nelec_core(i) for i in range(mol.natm))),
            "electrons": [int(n) for n in mol.nelec],
            "scf_energy": float(mf.e_tot), "nuclear_repulsion": float(mol.energy_nuc()),
            "state_average": [sa_casscf(mf, case) for case in cases],
        }
        records.append(record)
        print(label, json.dumps(record["state_average"]))
    document = {
        "generator": "sa_casscf.py (tests/fixtures/sa-casscf/README.md)",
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
