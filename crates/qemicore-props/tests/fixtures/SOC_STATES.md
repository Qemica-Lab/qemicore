# Spin-orbit state-interaction reference (`soc_states_pyscf.rs`)

Reference values for `tests/soc_states.rs`, written by **PySCF 2.13.0**
(NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11, macOS), generated once, offline,
on **2026-10-18** from a local PySCF installation by the script
below, with qemicore's vendored STO-3G file as the basis:

```sh
python -I generate_props.py crates/qemicore-props/tests/fixtures/soc_states_pyscf.rs data/basis/sto-3g.qbas
```

No test runs Python. Re-running the script reproduces the file byte for byte
(checked on the generation date).

## What is in it

Formaldehyde (C 0 0 0; O 0 0 1.208; H 0 ±0.943 −0.587, Å; Cartesian STO-3G
with the Basis Set Exchange numbers of `data/basis/sto-3g.qbas`, read by the
script — PySCF's own STO-3G carries fewer digits for carbon), RHF
(`conv_tol 1e-12`), three TDA singlets and three TDA triplets (`conv_tol
1e-11`), and the four lowest CASCI(4e,4o) roots in the `(2, 2)` sector over
orbitals 6–9 (S0, T1, S1, T2). For each of three operators — one-electron
Breit–Pauli, SOMF and one-centre — and each state set:

- every `|⟨S M|H_SO|S′ M′⟩|` in cm⁻¹ and every pair's root sum of squares;
- every coupled energy (Hartree, from the lowest spin-free state);
- the lowest triplet's three sublevel splittings (cm⁻¹), emission rates to the
  coupled ground state (s⁻¹) and their Boltzmann average at 298.15 K.

Only phase-free numbers are written. The physical constants are qemicore's
(`crates/qemicore-common/src/units.rs`), copied into the script, so that the
comparison is of the method and not of CODATA editions.

## How the reference is built (PySCF has no turnkey TDA or CASCI SOC)

See the script's docstring. In short: the spin-orbit operator from
`int1e_pnucxp` and `int2e_p1vxp1` exactly as `SOC.md` (qemicore-ints); TDA
elements by the textbook single-excitation rule written as spin-orbital
`einsum`s over PySCF's TDA vectors (renormalised from PySCF's `<X|X> = 1/2` to
one); CASCI elements from spin-orbital transition densities computed with
`pyscf.fci.addons` creation and annihilation operators, the `M = ±1`
components generated from PySCF's `M = 0` roots with `S± = Σ_p a†_{pα} a_{pβ}`
(and adjoint) built from the same operators, and `⟨S²⟩ = |S₊ψ|²` checked for
every root. The coupled problem is diagonalised with `numpy.linalg.eigh`.

On the generation date: SCF −112.3539229878446 Eh; TDA singlets 0.157876,
0.348834, 0.453944 Eh and triplets 0.117416, 0.151011, 0.286246 Eh; S0–T1
root sum of squares 85.08 (one-electron), 51.02 (SOMF), 51.05 (one-centre)
cm⁻¹ for TDA. S1–T1 and S0–T2 vanish (El-Sayed; ³A1), and S0–T1 couples only
through `M = 0`, as C2v requires.

## Script

```python
"""Reference spin-orbit state interaction for qemicore-props tests/soc_states.rs,
from PySCF: formaldehyde in STO-3G, RHF, TDA (CIS) singlets and triplets, and
CASCI(4e,4o) roots, coupled by the one-electron Breit-Pauli, SOMF and
one-centre (AMFI-style) operators.

Run once: python -I generate_props.py <output .rs path> <qemicore data/basis/sto-3g.qbas>.
Writes a Rust source fixture. The basis numbers are read from qemicore's vendored
STO-3G file (Basis Set Exchange), not PySCF's own copy, whose carbon exponents
carry fewer digits; both codes then integrate the same functions.

PySCF has no turnkey TDA or CASCI spin-orbit state interaction; this script
builds it from intors, PySCF's TDA vectors and PySCF's FCI vectors:

* Operator. Z_k = -(int1e_pnucxp + vj - 1.5 vk) in the AO basis (vj, vk from
  int2e_p1vxp1 with PySCF prop/gtensor/uhf.py's get_jk contraction strings,
  total RHF density; vj = vk = 0 for the one-electron operator; one-centre:
  only quartets with all four functions on one atom). The spin-orbital operator
  is f[(p s),(q t)] = sum_k (-i alpha^2/2) Z_k[p,q] (s_k)[s,t], s_k = sigma_k/2.
* TDA. PySCF's X (nocc x nvir, normalised to 1/2) is renormalised to one. A
  state's spin-orbital amplitudes are C[(i s'),(a s)] = X_ia c[s',s] with
  c = diag(1,1)/sqrt2 (singlet), c[b,a] = -1 (M=+1), diag(1,-1)/sqrt2 (M=0),
  c[a,b] = 1 (M=-1); elements by the textbook spin-orbital formula
  <I->A|F|J->B> = d_IJ f_AB - d_AB f_JI + d_IJ d_AB <0|F|0>, <0|F|J->B> = f_JB,
  as explicit einsums over spin orbitals.
* CASCI. PySCF's FCI vectors in the (2,2) sector; M = +-1 components by
  S+- = sum_p a+_{p a} a_{p b} (and its adjoint) from pyscf.fci.addons cre/des
  operators, normalised by 1/sqrt2; transition densities <a|a+_{p s} a_{q t}|b>
  from the same operators. <S^2> of every root is checked from these ladders.
* Coupling. H = diag(E) + H_SO over every component; eigh; transition dipoles
  of mu = -r (spin-free) from the coupled ground state; Einstein
  A = 4 w^3 |mu|^2 / (3 c^3) in atomic units, in s^-1. Constants are qemicore's
  (crates/qemicore-common/src/units.rs), so that the comparison is of the method.

Only phase-free quantities are written: element magnitudes, root sums of
squares, coupled energies, sublevel splittings and rates.
"""
import sys
import numpy as np
import pyscf
from pyscf import gto, scf, tdscf, mcscf
from pyscf.fci import addons

C_AU = 137.035_999_084
AU_TIME_S = 0.024_188_843_265_857e-15
WAVENUMBERS = 219_474.631_363_20
KB = 3.166_811_563e-6
TEMPERATURE = 298.15
KAPPA = 0.5 / C_AU**2

S = [np.array([[0, .5], [.5, 0]], dtype=complex),
     np.array([[0, -.5j], [.5j, 0]]),
     np.array([[.5, 0], [0, -.5]], dtype=complex)]
ONE = np.eye(2, dtype=complex)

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

BASIS = None

def molecule():
    atoms = [("C", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 1.208)),
             ("H", (0.0, 0.943, -0.587)), ("H", (0.0, -0.943, -0.587))]
    return gto.M(atom=atoms, basis=BASIS, unit="Angstrom", cart=True)

def operator(mol, dm, kind):
    nao = mol.nao
    d = 1 / np.sqrt(np.diag(mol.intor("int1e_ovlp")))
    pnucxp = mol.intor("int1e_pnucxp", comp=3) * d[None, :, None] * d[None, None, :]
    if kind == "one_electron":
        return -pnucxp
    g = mol.intor("int2e_p1vxp1", comp=3).reshape(3, nao, nao, nao, nao)
    g = g * np.einsum("i,j,k,l->ijkl", d, d, d, d)[None]
    if kind == "one_centre":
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
    return -(pnucxp + vj - 1.5 * vk)

def spin_orbital(h_spatial, spins):
    """f[(p s),(q t)] = sum_k h_k[p,q] spins_k[s,t], index 2p+s."""
    n = h_spatial[0].shape[0]
    f = np.zeros((2 * n, 2 * n), dtype=complex)
    for h, s in zip(h_spatial, spins):
        f += np.kron(h, s)
    return f

# ---------------------------------------------------------------- TDA

def tda_elements(f, nocc, comps):
    """<a|F|b> over components (None = ground, (X, c) = excitation)."""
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

# ---------------------------------------------------------------- CASCI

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
            if (nk[t] == 0):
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

# ---------------------------------------------------------------- coupling

def couple(energies, labels, mult, soc, dip):
    """energies/labels/mult per component; soc, dip[3] component matrices."""
    h = np.diag(energies).astype(complex) + soc
    assert abs(h - h.conj().T).max() < 1e-12 * abs(soc).max()
    h = 0.5 * (h + h.conj().T)
    w, u = np.linalg.eigh(h)
    g = u[:, 0]
    mixed = []
    for k in range(len(w)):
        d = np.array([g.conj() @ dk @ u[:, k] for dk in dip])
        mu2 = float(np.sum(abs(d) ** 2))
        om = w[k] - w[0]
        rate = 0.0 if k == 0 else 4 * om**3 * mu2 / (3 * C_AU**3) / AU_TIME_S
        mixed.append((w[k], rate, abs(u[:, k]) ** 2))
    return w, mixed

def summary(levels, comps_of, soc, dip, energies_comp):
    """Phase-free numbers: element magnitudes, RSS, mixed energies, T1 sublevels."""
    elements, rss = [], []
    names = [l for l, _ in levels]
    for i, (li, mi) in enumerate(levels):
        for j, (lj, mj) in enumerate(levels):
            if j <= i or (mi == 1 and mj == 1):
                continue
            total = 0.0
            for (ia, ma) in comps_of[li]:
                for (jb, mb) in comps_of[lj]:
                    v = abs(soc[ia, jb]) * WAVENUMBERS
                    total += v * v
                    elements.append((li, lj, ma, mb, v))
            rss.append((li, lj, np.sqrt(total)))
    w, mixed = couple(energies_comp, None, None, soc, dip)
    # T1 sublevels: the three coupled states with most T1 weight.
    t1 = comps_of["T1"]
    idx = [a for a, _ in t1]
    weights = [sum(m[2][a] for a in idx) for m in mixed]
    chosen = sorted(sorted(range(1, len(mixed)), key=lambda k: -weights[k])[:3])
    base = mixed[chosen[0]][0]
    split = [(mixed[k][0] - base) * WAVENUMBERS for k in chosen]
    rates = [mixed[k][1] for k in chosen]
    bz = [np.exp(-(mixed[k][0] - base) / (KB * TEMPERATURE)) for k in chosen]
    thermal = sum(r * b for r, b in zip(rates, bz)) / sum(bz)
    return elements, rss, list(w), split, rates, thermal

def tda_block(mol, mf, z_ao, singlets, triplets):
    C = mf.mo_coeff
    nocc = mol.nelectron // 2
    z_mo = [C.T @ z @ C for z in z_ao]
    r_mo = [C.T @ r @ C for r in mol.intor("int1e_r", comp=3)]
    f_soc = spin_orbital([-1j * KAPPA * z for z in z_mo], S)
    comps, levels, comps_of, energies = [None], [("S0", 1)], {"S0": [(0, 0)]}, [0.0]
    for n, (e, x) in enumerate(singlets):
        comps_of[f"S{n+1}"] = [(len(comps), 0)]
        comps.append((x, pattern("S"))); energies.append(e); levels.append((f"S{n+1}", 1))
    for n, (e, x) in enumerate(triplets):
        comps_of[f"T{n+1}"] = []
        for m in (1, 0, -1):
            comps_of[f"T{n+1}"].append((len(comps), 2 * m))
            comps.append((x, pattern(m))); energies.append(e)
        levels.append((f"T{n+1}", 3))
    soc = tda_elements(f_soc, nocc, comps)
    dip = []
    spin_of = [0] + [0] * len(singlets) + [m for _ in triplets for m in (1, 0, -1)]
    mult = [1] * (1 + len(singlets)) + [3] * (3 * len(triplets))
    for r in r_mo:
        d = tda_elements(spin_orbital([-r], [ONE]), nocc, comps)
        mask = np.array([[mult[a] == mult[b] and spin_of[a] == spin_of[b] for b in range(len(comps))]
                         for a in range(len(comps))])
        dip.append(d * mask)
    return summary(levels, comps_of, soc, dip, np.array(energies))

def cas_block(mol, mf, z_ao, roots):
    C = mf.mo_coeff[:, 6:10]
    norb = 4
    z_act = [C.T @ z @ C for z in z_ao]
    r_act = [C.T @ r @ C for r in mol.intor("int1e_r", comp=3)]
    f_soc = spin_orbital([-1j * KAPPA * z for z in z_act], S)
    vectors, levels, comps_of, energies, mult, proj = [], [], {}, [], [], []
    e0 = min(e for e, _, _ in roots)
    counts = {1: 0, 3: 0}
    for e, ci, s2 in sorted(roots, key=lambda t: t[0]):
        m = 1 if abs(s2) < 1e-8 else 3
        label = f"S{counts[1]}" if m == 1 else f"T{counts[3] + 1}"
        counts[m] += 1
        levels.append((label, m))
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
            vectors.append(v); energies.append(e - e0); mult.append(m); proj.append(twice_m)
    n = len(vectors)
    soc = np.zeros((n, n), dtype=complex)
    dip = [np.zeros((n, n), dtype=complex) for _ in range(3)]
    for a in range(n):
        for b in range(n):
            g = cas_density(vectors[a], vectors[b], norb)
            soc[a, b] = np.sum(f_soc * g)
            if mult[a] == mult[b] and proj[a] == proj[b]:
                for k in range(3):
                    dip[k][a, b] = np.sum(spin_orbital([-r_act[k]], [ONE]) * g)
    return summary(levels, comps_of, soc, dip, np.array(energies))

def rust_list(xs):
    return "&[" + ", ".join(repr(float(x)) for x in xs) + "]"

def emit_interaction(block):
    elements, rss, mixed, split, rates, thermal = block
    lines = ["Interaction {"]
    lines.append("            elements: &[" + ", ".join(
        f"(\"{a}\", \"{b}\", {ma}, {mb}, {float(v)!r})" for a, b, ma, mb, v in elements) + "],")
    lines.append("            rss: &[" + ", ".join(f"(\"{a}\", \"{b}\", {float(v)!r})" for a, b, v in rss) + "],")
    lines.append(f"            mixed: {rust_list(mixed)},")
    lines.append(f"            splittings: [{', '.join(repr(float(v)) for v in split)}],")
    lines.append(f"            rates: [{', '.join(repr(float(v)) for v in rates)}],")
    lines.append(f"            thermal_rate: {float(thermal)!r},")
    lines.append("        }")
    return "\n".join(lines)

def main(path, basis_path):
    global BASIS
    BASIS = qbas(basis_path, {"H", "C", "O"})
    mol = molecule()
    mf = scf.RHF(mol); mf.conv_tol = 1e-12; mf.kernel()
    dm = mf.make_rdm1()
    states = {}
    for singlet in (True, False):
        td = tdscf.TDA(mf); td.singlet = singlet; td.nstates = 3; td.conv_tol = 1e-11; td.kernel()
        states[singlet] = [(e, x / np.sqrt((x * x).sum())) for e, (x, _) in zip(td.e, td.xy)]
    mc = mcscf.CASCI(mf, 4, 4); mc.fcisolver.nroots = 4; mc.fcisolver.conv_tol = 1e-12; mc.verbose = 0
    mc.kernel()
    roots = []
    for e, ci in zip(mc.e_tot, mc.ci):
        up, _ = ladder(ci, 4, (2, 2), True)
        s2 = float(np.sum(up * up))  # <S^2> at M = 0
        assert min(abs(s2), abs(s2 - 2)) < 1e-8, s2
        roots.append((e, ci, s2))
    blocks = []
    for kind in ("one_electron", "somf", "one_centre"):
        z = operator(mol, dm, "one_centre" if kind == "one_centre" else ("one_electron" if kind == "one_electron" else "full"))
        tda = tda_block(mol, mf, z, states[True], states[False])
        cas = cas_block(mol, mf, z, roots)
        blocks.append(f"    (\"{kind}\", {emit_interaction(tda)}, {emit_interaction(cas)}),")
    shells = []
    for atom in range(mol.natm):
        sym = mol.atom_pure_symbol(atom)
        for shell in BASIS[sym]:
            l = shell[0]
            prims = shell[1:]
            shells.append(f"    Spec {{ atom: {atom}, l: {l}, exponents: {rust_list(p[0] for p in prims)}, "
                          f"coefficients: {rust_list(p[1] for p in prims)} }},")
    coords = mol.atom_coords()
    header = (f"//! Generated by generate_props.py (tests/fixtures/SOC_STATES.md) with PySCF {pyscf.__version__}, "
              f"NumPy {np.__version__}. Do not edit.\n"
              "//! Phase-free spin-orbit state-interaction numbers for formaldehyde/STO-3G.\n\n"
              "pub(super) struct Spec {\n    pub(super) atom: usize,\n    pub(super) l: u32,\n"
              "    pub(super) exponents: &'static [f64],\n    pub(super) coefficients: &'static [f64],\n}\n\n"
              "pub(super) struct Interaction {\n"
              "    pub(super) elements: &'static [(&'static str, &'static str, i64, i64, f64)],\n"
              "    pub(super) rss: &'static [(&'static str, &'static str, f64)],\n"
              "    pub(super) mixed: &'static [f64],\n    pub(super) splittings: [f64; 3],\n"
              "    pub(super) rates: [f64; 3],\n    pub(super) thermal_rate: f64,\n}\n\n")
    body = header
    body += "pub(super) const ATOMS: &[(&str, [f64; 3])] = &[" + ", ".join(
        f"(\"{mol.atom_pure_symbol(a)}\", [{float(coords[a][0])!r}, {float(coords[a][1])!r}, {float(coords[a][2])!r}])"
        for a in range(mol.natm)) + "];\n\n"
    body += "pub(super) const SHELLS: &[Spec] = &[\n" + "\n".join(shells) + "\n];\n\n"
    body += f"pub(super) const SCF_ENERGY: f64 = {float(mf.e_tot)!r};\n"
    body += f"pub(super) const TDA_SINGLETS: &[f64] = {rust_list(e for e, _ in states[True])};\n"
    body += f"pub(super) const TDA_TRIPLETS: &[f64] = {rust_list(e for e, _ in states[False])};\n"
    body += f"pub(super) const CAS_ENERGIES: &[f64] = {rust_list(sorted(e for e, _, _ in roots))};\n\n"
    body += "pub(super) const OPERATORS: &[(&str, Interaction, Interaction)] = &[\n" + "\n".join(blocks) + "\n];\n"
    open(path, "w").write(body)
    # Report what the selection rules say, for the README.
    print("SCF", float(mf.e_tot), "TDA S", [float(e) for e, _ in states[True]],
          "T", [float(e) for e, _ in states[False]], file=sys.stderr)
    print("CAS", [float(e) for e, _, _ in roots], file=sys.stderr)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
```
