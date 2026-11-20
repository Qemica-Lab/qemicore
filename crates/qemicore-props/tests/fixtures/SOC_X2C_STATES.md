# Spin-free X2C states and their spin-orbit coupling (`soc_x2c_states_pyscf.rs`)

Reference values for `tests/soc_x2c_states.rs`, written by **PySCF 2.13.0**
(NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11, macOS), generated once, offline,
on **2026-10-19** from a local PySCF installation by the script
below, with qemicore's vendored STO-3G file as the basis:

```sh
python -I x2c_states.py crates/qemicore-props/tests/fixtures/soc_x2c_states_pyscf.rs data/basis/sto-3g.qbas
```

No test runs Python. Re-running the script reproduces the file byte for byte
(checked on the generation date).

## What is in it

Water and HCl at the rotated geometries of
`qemicore-ints/tests/fixtures/SOC_X2C.md` (bohr), Cartesian STO-3G with the
Basis Set Exchange numbers of `data/basis/sto-3g.qbas` read by the script.
PySCF's speed of light is set to qemicore's (137.035999084) first. Per
molecule:

- the spin-free X2C-1e RHF energy (`scf.RHF(mol).sfx2c1e()`, decontracted
  X2C, `conv_tol 1e-12`; the script asserts its `get_hcore()` equals the core
  it decouples itself) and, for comparison, the nonrelativistic RHF energy;
- three TDA (CIS) singlets and three triplets on the X2C reference: PySCF's
  own TDA operator (`tdscf.TDA(mf).gen_vind()`) applied to every unit vector
  and diagonalised outright — the spaces hold 10 (water) and 9 (HCl) pairs,
  and PySCF's Davidson does not reach `conv_tol 1e-11` on HCl's degenerate Π
  roots; the singlet matrix is asserted equal to `tdscf.rhf.get_ab`;
- for water, the four lowest CASCI(4e,4o) roots of the `(2, 2)` sector,
  `mcscf.CASCI` on the X2C reference (its core is the X2C one), `⟨S²⟩`
  checked from the `S₊` ladder;
- for each of the three X2C operators — `x2c_one_electron`
  (`Z = −(XRC)ᵀ int1e_pnucxp (XRC)` with PySCF's spin-free `_x2c1e_xmatrix`
  and `_get_r`, as `SOC_X2C.md`), `x2c_somf` (plus the Breit–Pauli
  two-electron mean field `−vj + 1.5 vk` of `int2e_p1vxp1` over the X2C RHF
  density) and `x2c_amfi` (one-centre quartets only) — the state interaction
  over the TDA states and (water) the CASCI states, by the spin-orbital
  formulas of `SOC_STATES.md`.

Only rotation- and phase-free numbers are written. HCl's Π states are doubly
degenerate, so couplings are summed over **degenerate groups** (levels of one
multiplicity within 1e-6 Eh; the script asserts every group is more than
1e-4 Eh from the next): `group_rss[A, B] = √(Σ_{a∈A, b∈B, a<b} Σ_{M M′}
|⟨a M|H_SO|b M′⟩|²)` in cm⁻¹ (within one group, the pairs inside it), and
every coupled energy (Hartree above the lowest spin-free state).

On the generation date: water X2C RHF −75.0022385489 Eh (nonrelativistic
−74.9629239381), TDA singlets 0.484524, 0.557179, 0.616572 Eh (nonrelativistic
0.485202, 0.557306, 0.616675); HCl X2C RHF −456.2142062535 Eh
(nonrelativistic −455.1348081809), TDA singlets 0.449025 (×2, ¹Π) and
0.744747 Eh (nonrelativistic 0.449389, 0.744623), triplets 0.403929 (×2, ³Π)
and 0.458605 Eh. HCl S0–³Π group coupling 366.0 (one-electron), 291.6
(SOMF), 283.6 (one-centre) cm⁻¹; S0–³Σ⁺ vanishes (1.9e-8), as the symmetry
requires. qemicore agreed with every number to 1e-11 Eh (SCF), 4e-10 Eh
(TDA), 3e-11 Eh (CASCI), 4e-10 Eh (coupled energies) and 2.5e-8 cm⁻¹
(group couplings).

## Script

```python
"""Reference spin-free X2C states and their spin-orbit state interaction for
qemicore-props tests/soc_x2c_states.rs, from PySCF.

Run once: python -I x2c_states.py <output .rs path> <qemicore data/basis/sto-3g.qbas>.
Writes a Rust source fixture.

Water and HCl (the rotated geometries of qemicore-ints tests/fixtures/SOC_X2C.md) in
Cartesian STO-3G with the Basis Set Exchange numbers of qemicore's vendored file (read
here, so both codes integrate the same functions). PySCF's speed of light is set to
qemicore's (CODATA 2018, 137.035999084) before anything is computed.

* Reference: spin-free X2C-1e RHF, scf.RHF(mol).sfx2c1e() (decontracted X2C, PySCF's
  default), conv_tol 1e-12.
* TDA (CIS): PySCF's tdscf.TDA operator (gen_vind) on that reference, applied to every
  unit vector and diagonalised outright (the spaces hold 10 and 9 pairs; PySCF's
  Davidson does not reach 1e-11 on HCl's degenerate Pi roots); the singlet matrix is
  asserted equal to tdscf.rhf.get_ab. Three singlets and three triplets. A takes only
  orbital energies and ERIs, so the X2C core enters through the reference's orbitals
  and orbital energies.
* CASCI(4e,4o) for water: mcscf.CASCI on the same reference (its get_hcore is the X2C
  core), four lowest roots of the (2, 2) sector, <S^2> checked by the S+ ladder.
* Operators, all in qemicore's convention h_SO = -i (alpha^2/2) sum_k Z_k s_k:
  x2c_one_electron Z = -(XRC)^T int1e_pnucxp (XRC) in the decontracted basis with
  PySCF's own spin-free _x2c1e_xmatrix and _get_r (as SOC_X2C.md); x2c_somf adds the
  Breit-Pauli two-electron mean field -vj + 1.5 vk of int2e_p1vxp1 over the X2C RHF
  density (get_jk contraction strings of PySCF prop/gtensor/uhf.py, as SOC_STATES.md);
  x2c_amfi keeps only the one-centre quartets of the two-electron term.
* Elements: the spin-orbital single-excitation rule for TDA and transition densities
  from pyscf.fci.addons creation/annihilation operators for CASCI, exactly as
  SOC_STATES.md; H = diag(E) + H_SO over every M component, numpy.linalg.eigh.

Only rotation- and phase-free numbers are written: HCl's Pi states are doubly
degenerate, so couplings are summed over degenerate groups (levels of one multiplicity
within 1e-6 Eh): group_rss[A, B] = sqrt(sum_{a in A, b in B, a<b} sum_{M M'}
|<a M|H|b M'>|^2) in cm^-1, and the coupled energies (Hartree above the lowest spin-free
state). The script asserts every group is separated from the next by more than 1e-4 Eh.
"""
import sys
from functools import reduce
import numpy as np
import pyscf
import scipy
from pyscf import gto, lib, scf, tdscf, mcscf
from pyscf.fci import addons
from pyscf.x2c import x2c as X

C_AU = 137.035_999_084
WAVENUMBERS = 219_474.631_363_20
KAPPA = 0.5 / C_AU**2
lib.param.LIGHT_SPEED = C_AU

S = [np.array([[0, .5], [.5, 0]], dtype=complex),
     np.array([[0, -.5j], [.5j, 0]]),
     np.array([[.5, 0], [0, -.5]], dtype=complex)]
DEGENERATE = 1e-6
GAP = 1e-4

L = {"s": 0, "p": 1, "d": 2}


def qbas(path, symbols):
    """{symbol: [[l, [exponent, coefficient], ...], ...]} from a .qbas file."""
    out, element, shell, left = {}, None, None, 0
    for line in open(path):
        words = line.split()
        if not words:
            continue
        if words[0] == "element":
            element = words[1]
            if element in symbols:
                out[element] = []
        elif words[0] == "shell" and element in symbols:
            shell = [L[words[1]]]
            out[element].append(shell)
            left = int(words[2])
        elif left and element in symbols:
            shell.append([float(words[0]), float(words[1])])
            left -= 1
    return out


# Bohr, as qemicore-ints tests/fixtures/SOC_X2C.md.
WATER = [("O", (0.1173, -0.2061, 0.3127)), ("H", (0.7092, -0.6513, 1.9629)),
         ("H", (-1.2332, -1.3646, -0.0126))]


def hcl():
    r, d = 2.4086, np.array((0.31, 0.52, 0.80))
    d = d / np.linalg.norm(d)
    cl = np.array((0.1, -0.2, 0.3))
    h = cl + r * d
    return [("Cl", tuple(cl)), ("H", tuple(round(float(x), 12) for x in h))]


def pattern(kind):
    r = 1 / np.sqrt(2)
    c = np.zeros((2, 2), dtype=complex)
    if kind == "S":
        c[0, 0] = c[1, 1] = r
    elif kind == 1:
        c[1, 0] = -1
    elif kind == 0:
        c[0, 0], c[1, 1] = r, -r
    else:
        c[0, 1] = 1
    return c


def x2c_one_electron(mol):
    xmol, contr = mol.decontract_basis(aggregate=True)
    t = xmol.intor_symmetric("int1e_kin")
    v = xmol.intor_symmetric("int1e_nuc")
    s = xmol.intor_symmetric("int1e_ovlp")
    w = xmol.intor_symmetric("int1e_pnucp")
    x = X._x2c1e_xmatrix(t, v, w, s, C_AU)
    r = X._get_r(s, s + reduce(np.dot, (x.T, t, x)) * (0.5 / C_AU**2))
    h = reduce(np.dot, (contr.T, X._get_hcore_fw(t, v, w, s, x, C_AU), contr))
    small = reduce(np.dot, (x, r, contr))
    pnucxp = xmol.intor("int1e_pnucxp", comp=3)
    z = -np.einsum("pi,xpq,qj->xij", small, pnucxp, small)
    return h, 0.5 * (z - z.transpose(0, 2, 1))


def operator(mol, dm, kind):
    z1 = x2c_one_electron(mol)[1]
    if kind == "x2c_one_electron":
        return z1
    nao = mol.nao
    g = mol.intor("int2e_p1vxp1", comp=3).reshape(3, nao, nao, nao, nao)
    if kind == "x2c_amfi":
        atom_of = np.zeros(nao, dtype=int)
        for atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
            atom_of[p0:p1] = atom
        a = atom_of
        same = (a[:, None, None, None] == a[None, :, None, None]) & \
               (a[:, None, None, None] == a[None, None, :, None]) & \
               (a[:, None, None, None] == a[None, None, None, :])
        g = g * same[None]
    vj = np.einsum("xijkl,lk->xij", g, dm)
    vk = np.einsum("xijkl,jk->xil", g, dm) + np.einsum("xijkl,li->xkj", g, dm)
    return z1 - vj + 1.5 * vk


def spin_orbital(h_spatial, spins):
    n = h_spatial[0].shape[0]
    f = np.zeros((2 * n, 2 * n), dtype=complex)
    for h, s in zip(h_spatial, spins):
        f += np.kron(h, s)
    return f


def tda_elements(f, nocc, comps):
    n2 = f.shape[0]
    occ = [2 * i + s for i in range(nocc) for s in range(2)]
    vir = [p for p in range(n2) if p not in occ]
    f_oo, f_vv, f_ov, f_vo = f[np.ix_(occ, occ)], f[np.ix_(vir, vir)], f[np.ix_(occ, vir)], f[np.ix_(vir, occ)]
    ref = np.trace(f_oo)

    def amps(x, c):
        nv = x.shape[1]
        out = np.zeros((2 * nocc, 2 * nv), dtype=complex)
        for i in range(nocc):
            for a in range(nv):
                for sp in range(2):
                    for s in range(2):
                        out[2 * i + sp, 2 * a + s] = x[i, a] * c[sp, s]
        return out
    cs = [None if c is None else amps(*c) for c in comps]
    m = len(comps)
    out = np.zeros((m, m), dtype=complex)
    for a in range(m):
        for b in range(m):
            ca, cb = cs[a], cs[b]
            if ca is None and cb is None:
                out[a, b] = ref
            elif ca is None:
                out[a, b] = np.einsum("JB,JB->", cb, f_ov)
            elif cb is None:
                out[a, b] = np.einsum("IA,AI->", ca.conj(), f_vo)
            else:
                out[a, b] = (np.einsum("IA,IB,AB->", ca.conj(), cb, f_vv)
                             - np.einsum("IA,JA,JI->", ca.conj(), cb, f_oo)
                             + ref * np.einsum("IA,IA->", ca.conj(), cb))
    return out


def ladder(ci, norb, nelec, raise_):
    out = None
    na, nb = nelec
    for p in range(norb):
        if raise_:
            v = addons.des_b(ci, norb, (na, nb), p)
            v = addons.cre_a(v, norb, (na, nb - 1), p)
        else:
            v = addons.des_a(ci, norb, (na, nb), p)
            v = addons.cre_b(v, norb, (na - 1, nb), p)
        out = v if out is None else out + v
    return out, ((na + 1, nb - 1) if raise_ else (na - 1, nb + 1))


def apply(ci, norb, nelec, p, spin, create):
    na, nb = nelec
    if spin == 0:
        f = addons.cre_a if create else addons.des_a
        return f(ci, norb, (na, nb), p), ((na + 1, nb) if create else (na - 1, nb))
    f = addons.cre_b if create else addons.des_b
    return f(ci, norb, (na, nb), p), ((na, nb + 1) if create else (na, nb - 1))


def cas_density(bra, ket, norb):
    (cb, nb_), (ck, nk) = bra, ket
    g = np.zeros((2 * norb, 2 * norb))
    for q in range(norb):
        for t in range(2):
            if nk[t] == 0:
                continue
            v, n1 = apply(ck, norb, nk, q, t, False)
            for p in range(norb):
                for s in range(2):
                    if (s == 0 and n1[0] == norb) or (s == 1 and n1[1] == norb):
                        continue
                    w, n2 = apply(v, norb, n1, p, s, True)
                    if n2 == nb_:
                        g[2 * p + s, 2 * q + t] = np.dot(cb.ravel(), w.ravel())
    return g


def groups(levels):
    """levels: [(label, multiplicity, energy)] -> [[label, ...]] degenerate groups."""
    out = []
    for mult in sorted({m for _, m, _ in levels}):
        same = sorted([l for l in levels if l[1] == mult], key=lambda l: l[2])
        current = [same[0]]
        for l in same[1:]:
            if abs(l[2] - current[0][2]) < DEGENERATE:
                current.append(l)
            else:
                assert l[2] - current[-1][2] > GAP, ("near-degenerate levels", current, l)
                out.append(current)
                current = [l]
        out.append(current)
    return [[l[0] for l in g] for g in out]


def interaction(levels, comps_of, soc, energies):
    rss = {}
    names = [l[0] for l in levels]
    mult = {l[0]: l[1] for l in levels}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            total = 0.0
            for (ia, _) in comps_of[a]:
                for (jb, _) in comps_of[b]:
                    total += (abs(soc[ia, jb]) * WAVENUMBERS) ** 2
            rss[(a, b)] = rss[(b, a)] = total
    gs = groups(levels)
    out = []
    for i, ga in enumerate(gs):
        for gb in gs[i:]:
            if mult[ga[0]] == 1 and mult[gb[0]] == 1:
                continue
            if ga is gb:
                pairs = [(a, b) for k, a in enumerate(ga) for b in ga[k + 1:]]
                if not pairs:
                    continue
            else:
                pairs = [(a, b) for a in ga for b in gb]
            out.append(("+".join(ga), "+".join(gb), float(np.sqrt(sum(rss[p] for p in pairs)))))
    h = np.diag(energies).astype(complex) + soc
    herm = abs(h - h.conj().T).max()
    assert herm < 1e-12 * max(abs(soc).max(), 1e-300), herm
    w = np.linalg.eigvalsh(0.5 * (h + h.conj().T))
    return out, [float(x) for x in w]


def tda_block(mol, mf, z_ao, singlets, triplets):
    C = mf.mo_coeff
    nocc = mol.nelectron // 2
    z_mo = [C.T @ z @ C for z in z_ao]
    f_soc = spin_orbital([-1j * KAPPA * z for z in z_mo], S)
    comps, levels, comps_of, energies = [None], [("S0", 1, 0.0)], {"S0": [(0, 0)]}, [0.0]
    for n, (e, x) in enumerate(singlets):
        comps_of[f"S{n+1}"] = [(len(comps), 0)]
        comps.append((x, pattern("S"))); energies.append(e); levels.append((f"S{n+1}", 1, e))
    for n, (e, x) in enumerate(triplets):
        comps_of[f"T{n+1}"] = []
        for m in (1, 0, -1):
            comps_of[f"T{n+1}"].append((len(comps), 2 * m))
            comps.append((x, pattern(m))); energies.append(e)
        levels.append((f"T{n+1}", 3, e))
    soc = tda_elements(f_soc, nocc, comps)
    return interaction(levels, comps_of, soc, np.array(energies))


def cas_block(mf, z_ao, roots):
    C = mf.mo_coeff[:, 3:7]
    norb = 4
    z_act = [C.T @ z @ C for z in z_ao]
    f_soc = spin_orbital([-1j * KAPPA * z for z in z_act], S)
    vectors, levels, comps_of, energies = [], [], {}, []
    e0 = min(e for e, _, _ in roots)
    counts = {1: 0, 3: 0}
    for e, ci, s2 in sorted(roots, key=lambda t: t[0]):
        m = 1 if abs(s2) < 1e-8 else 3
        label = f"S{counts[1]}" if m == 1 else f"T{counts[3] + 1}"
        counts[m] += 1
        levels.append((label, m, e - e0))
        comps_of[label] = []
        if m == 1:
            comps = [((ci, (2, 2)), 0)]
        else:
            up, nu = ladder(ci, norb, (2, 2), True)
            dn, nd = ladder(ci, norb, (2, 2), False)
            assert abs(np.sum(up * up) - 2) < 1e-10 and abs(np.sum(dn * dn) - 2) < 1e-10
            comps = [((up / np.sqrt(2), nu), 2), ((ci, (2, 2)), 0), ((dn / np.sqrt(2), nd), -2)]
        for v, twice_m in comps:
            comps_of[label].append((len(vectors), twice_m))
            vectors.append(v); energies.append(e - e0)
    n = len(vectors)
    soc = np.zeros((n, n), dtype=complex)
    for a in range(n):
        for b in range(n):
            soc[a, b] = np.sum(f_soc * cas_density(vectors[a], vectors[b], norb))
    return interaction(levels, comps_of, soc, np.array(energies))


KINDS = ("x2c_one_electron", "x2c_somf", "x2c_amfi")


def rust_list(xs):
    return "&[" + ", ".join(repr(float(x)) for x in xs) + "]"


def emit_interaction(block):
    rss, mixed = block
    return ("Interaction { group_rss: &[" + ", ".join(f"(\"{a}\", \"{b}\", {v!r})" for a, b, v in rss)
            + f"], mixed: {rust_list(mixed)} }}")


def run(name, atoms, basis, cas):
    mol = gto.M(atom=atoms, basis=basis, unit="Bohr", cart=True, verbose=0)
    mf = scf.RHF(mol).sfx2c1e()
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    # The driver's core is the one this script decouples.
    h_sf, _ = x2c_one_electron(mol)
    assert abs(mf.get_hcore() - h_sf).max() < 1e-10
    dm = mf.make_rdm1()
    states = {}
    for singlet in (True, False):
        # PySCF's own TDA operator applied to every unit vector and diagonalised
        # outright: the spaces are tiny (10 and 9 pairs), and PySCF's Davidson does
        # not reach conv_tol 1e-11 on HCl's degenerate Pi roots.
        td = tdscf.TDA(mf); td.singlet = singlet
        vind, hdiag = td.gen_vind()
        n = hdiag.size
        a = np.asarray(vind(np.eye(n))).reshape(n, n)
        assert abs(a - a.T).max() < 1e-12
        if singlet:
            assert abs(a - tdscf.rhf.get_ab(mf)[0].reshape(n, n)).max() < 1e-12
        e, v = np.linalg.eigh(0.5 * (a + a.T))
        nocc = mol.nelectron // 2
        assert e[3] - e[2] > GAP, (name, singlet, e)
        states[singlet] = [(float(e[k]), v[:, k].reshape(nocc, n // nocc)) for k in range(3)]
    roots = []
    if cas:
        mc = mcscf.CASCI(mf, 4, 4); mc.fcisolver.nroots = 4; mc.fcisolver.conv_tol = 1e-12
        mc.verbose = 0
        mc.kernel()
        for e, ci in zip(mc.e_tot, mc.ci):
            up, _ = ladder(ci, 4, (2, 2), True)
            s2 = float(np.sum(up * up))
            assert min(abs(s2), abs(s2 - 2)) < 1e-8, s2
            roots.append((float(e), ci, s2))
    tda, casb = [], []
    for kind in KINDS:
        z = operator(mol, dm, kind)
        tda.append(f"        (\"{kind}\", {emit_interaction(tda_block(mol, mf, z, states[True], states[False]))}),")
        if cas:
            casb.append(f"        (\"{kind}\", {emit_interaction(cas_block(mf, z, roots))}),")
    # Nonrelativistic numbers on the same basis and geometry, for the README only.
    nr = scf.RHF(mol); nr.conv_tol = 1e-12; nr.kernel()
    nn = nr.mo_coeff.shape[1] - mol.nelectron // 2
    tdn = np.linalg.eigvalsh(tdscf.rhf.get_ab(nr)[0].reshape(mol.nelectron // 2 * nn, -1))[:3]
    print(name, "X2C", float(mf.e_tot), "NR", float(nr.e_tot),
          "S", [e for e, _ in states[True]], "T", [e for e, _ in states[False]],
          "NR S", [float(e) for e in tdn], "CAS", [e for e, _, _ in roots], file=sys.stderr)
    shells = []
    for atom in range(mol.natm):
        for shell in basis[mol.atom_pure_symbol(atom)]:
            prims = shell[1:]
            shells.append(f"        Spec {{ atom: {atom}, l: {shell[0]}, exponents: {rust_list(p[0] for p in prims)}, "
                          f"coefficients: {rust_list(p[1] for p in prims)} }},")
    coords = mol.atom_coords()
    atoms_text = ", ".join(
        f"(\"{mol.atom_pure_symbol(a)}\", [{float(coords[a][0])!r}, {float(coords[a][1])!r}, {float(coords[a][2])!r}])"
        for a in range(mol.natm))
    lines = [f"pub(super) const {name}: System = System {{",
             f"    atoms: &[{atoms_text}],",
             "    shells: &[", *shells, "    ],",
             f"    scf_energy: {float(mf.e_tot)!r},",
             f"    nonrelativistic_scf_energy: {float(nr.e_tot)!r},",
             f"    singlets: {rust_list(e for e, _ in states[True])},",
             f"    triplets: {rust_list(e for e, _ in states[False])},",
             "    tda: &[", *tda, "    ],",
             f"    cas_energies: {rust_list(sorted(e for e, _, _ in roots))},",
             "    cas: &[", *casb, "    ],",
             "};"]
    return "\n".join(lines)


def main(path, basis_path):
    basis = qbas(basis_path, {"H", "O", "Cl"})
    body = (f"//! Generated by x2c_states.py (tests/fixtures/SOC_X2C_STATES.md) with PySCF {pyscf.__version__}, "
            f"NumPy {np.__version__}, SciPy {scipy.__version__}. Do not edit.\n"
            "//! Spin-free X2C-1e RHF, TDA and CASCI states and their spin-orbit state interaction.\n\n"
            "pub(super) struct Spec {\n    pub(super) atom: usize,\n    pub(super) l: u32,\n"
            "    pub(super) exponents: &'static [f64],\n    pub(super) coefficients: &'static [f64],\n}\n\n"
            "pub(super) struct Interaction {\n"
            "    pub(super) group_rss: &'static [(&'static str, &'static str, f64)],\n"
            "    pub(super) mixed: &'static [f64],\n}\n\n"
            "pub(super) struct System {\n"
            "    pub(super) atoms: &'static [(&'static str, [f64; 3])],\n"
            "    pub(super) shells: &'static [Spec],\n"
            "    pub(super) scf_energy: f64,\n"
            "    pub(super) nonrelativistic_scf_energy: f64,\n"
            "    pub(super) singlets: &'static [f64],\n"
            "    pub(super) triplets: &'static [f64],\n"
            "    pub(super) tda: &'static [(&'static str, Interaction)],\n"
            "    pub(super) cas_energies: &'static [f64],\n"
            "    pub(super) cas: &'static [(&'static str, Interaction)],\n}\n\n")
    body += run("WATER", WATER, basis, True) + "\n\n" + run("HCL", hcl(), basis, False) + "\n"
    open(path, "w").write(body)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
```
