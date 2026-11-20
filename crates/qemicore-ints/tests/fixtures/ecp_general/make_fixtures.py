"""One-time PySCF 2.13 fixtures for qemicore's general semilocal ECP integrals.

Run: python -I make_fixtures.py <outdir>   (PySCF 2.13.0, NumPy 2.4.5, Python 3.13.11)

For every case the fixture records exactly the numbers PySCF used: atoms (Bohr),
every contracted shell (raw library coefficients, one column per shell), every
ECP (local `ul` and semilocal channels, actual radial power = PySCF index - 2),
the Cartesian ECP matrix `ECPscalar` rescaled to unit-normalized Cartesian
components (diag(S)^-1/2 M diag(S)^-1/2, qemicore's convention), and the
spherical RHF energy and its effective-charge nuclear repulsion.
"""
import sys
import numpy as np
from pyscf import gto, scf, __version__

OUT = sys.argv[1]

def rot(v):
    # A fixed generic rotation so no bond lies on a Cartesian axis.
    a, b, c = 0.37, -0.81, 1.23
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx @ np.asarray(v, dtype=float)


def tetra(r):
    s = r / np.sqrt(3.0)
    return [[s, s, s], [-s, -s, s], [-s, s, -s], [s, -s, -s]]


CASES = [
    # name, atoms (symbol, xyz Angstrom before rotation), basis, ecp, energy?
    ("hi_def2svp", [("H", [0, 0, 0]), ("I", [0, 0, 1.609])], "def2-svp", "def2-svp", True),
    ("agh_def2svp", [("Ag", [0, 0, 0]), ("H", [0, 0, 1.618])], "def2-svp", "def2-svp", True),
    ("xe_def2svp", [("Xe", [0, 0, 0])], "def2-svp", "def2-svp", True),
    ("auh_def2svp", [("Au", [0, 0, 0]), ("H", [0, 0, 1.524])], "def2-svp", "def2-svp", True),
    ("pbh4_def2svp", [("Pb", [0, 0, 0])] + [("H", p) for p in tetra(1.75)], "def2-svp", "def2-svp", True),
    ("agi_def2svp", [("Ag", [0, 0, 0]), ("I", [0, 0, 2.544])], "def2-svp", "def2-svp", True),
    # f projectors active: the cc-pVDZ-PP potentials of I and Ag (s, p, d, f channels, zero local part).
    ("hi_ccpvdzpp", [("H", [0, 0, 0]), ("I", [0, 0, 1.609])], {"H": "cc-pvdz", "I": "cc-pvdz-pp"}, {"I": "cc-pvdz-pp"}, True),
    ("agh_ccpvdzpp", [("Ag", [0, 0, 0]), ("H", [0, 0, 1.618])], {"H": "cc-pvdz", "Ag": "cc-pvdz-pp"}, {"Ag": "cc-pvdz-pp"}, True),
]


def build(atoms, basis, ecp, cart):
    mol = gto.Mole()
    mol.atom = [(s, tuple(rot(p))) for s, p in atoms]
    mol.unit = "Angstrom"
    mol.basis = basis
    # Only the heavy atoms carry a potential (silences PySCF's lookup for H).
    mol.ecp = ecp if isinstance(ecp, dict) else {s: ecp for s, _ in atoms if s != "H"}
    mol.cart = cart
    mol.charge = 0
    mol.spin = 0
    mol.verbose = 0
    mol.build()
    return mol


def write_case(name, atoms, basis, ecp, energy):
    mol = build(atoms, basis, ecp, True)
    lines = [f"case {name}", f"pyscf {__version__}"]
    coords = mol.atom_coords()  # Bohr
    lines.append(f"atoms {mol.natm}")
    for i in range(mol.natm):
        x, y, z = coords[i]
        lines.append(f"{int(mol.atom_charge(i) + mol.atom_nelec_core(i))} {float(x)!r} {float(y)!r} {float(z)!r}")
    shells = []
    for i in range(mol.natm):
        symb = mol.atom_symbol(i)
        for entry in mol._basis[symb]:
            l = entry[0]
            rows = entry[1:]
            if isinstance(rows[0], (int, float)):  # kappa form not expected
                raise SystemExit("unexpected kappa entry")
            exps = [r[0] for r in rows]
            ncol = len(rows[0]) - 1
            for c in range(ncol):
                coefs = [r[1 + c] for r in rows]
                keep = [(e, k) for e, k in zip(exps, coefs) if k != 0.0]
                shells.append((i, l, [e for e, _ in keep], [k for _, k in keep]))
    lines.append(f"shells {len(shells)}")
    for atom, l, exps, coefs in shells:
        lines.append(f"{atom} {l} {len(exps)}")
        lines.append(" ".join(repr(float(e)) for e in exps))
        lines.append(" ".join(repr(float(c)) for c in coefs))
    sites = [i for i in range(mol.natm) if mol.atom_symbol(i) in mol._ecp]
    lines.append(f"sites {len(sites)}")
    for i in sites:
        ncore, channels = mol._ecp[mol.atom_symbol(i)]
        lines.append(f"{i} {int(mol.atom_charge(i) + ncore)} {ncore}")
        local = []
        semi = []
        for l, by_power in channels:
            terms = []
            for index, row in enumerate(by_power):
                for e, c in row:
                    terms.append((index - 2, e, c))
            if l == -1:
                local = terms
            else:
                semi.append((l, terms))
        lines.append(f"local {len(local)}")
        for p, e, c in local:
            lines.append(f"{p} {float(e)!r} {float(c)!r}")
        lines.append(f"channels {len(semi)}")
        for l, terms in semi:
            lines.append(f"{l} {len(terms)}")
            for p, e, c in terms:
                lines.append(f"{p} {float(e)!r} {float(c)!r}")
    s = mol.intor("int1e_ovlp")
    d = 1.0 / np.sqrt(np.diag(s))
    m = mol.intor("ECPscalar") * d[:, None] * d[None, :]
    assert np.allclose(m, m.T, atol=1e-13)
    n = m.shape[0]
    lines.append(f"ecp_cart {n}")
    for i in range(n):
        lines.append(" ".join(repr(float(m[i, j])) for j in range(i + 1)))
    if energy:
        sph = build(atoms, basis, ecp, False)
        mf = scf.RHF(sph)
        mf.conv_tol = 1e-12
        mf.conv_tol_grad = 1e-9
        mf.max_cycle = 200
        e = mf.kernel()
        assert mf.converged, name
        lines.append(f"rhf_sph {sph.nao} {float(e)!r} {float(sph.energy_nuc())!r}")
    with open(f"{OUT}/{name}.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(name, "nao_cart", n, "max|M|", abs(m).max(), "E", e if energy else None)


for case in CASES:
    write_case(*case)
