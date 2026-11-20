# Open-shell coupled-cluster reference energies (`ucc_pyscf.rs`)

Reference values for `tests/ucc_factorized.rs` and `tests/ucc_rohf.rs`,
written by **PySCF 2.13.0** (NumPy 2.4.5, Python 3.13.11, macOS, no OpenMP),
generated once, offline, on **2026-11-16** from a local PySCF
installation by the script below (`python -I ucc_fixture.py`). The printed
output was transcribed into `ucc_pyscf.rs` unchanged. No test runs Python.

## What is in it

Geometries in Bohr, PySCF's own basis library, spherical functions:

- OH: `O 0 0 0; H 0 0 1.833`, doublet.
- NH2: `N 0 0 0; H 0 ±1.5178 1.1937`, doublet.
- CH2: `C 0 0 0; H 0 ±1.644403 1.32133`, triplet.

SCF converged to `conv_tol = 1e-12`, `conv_tol_grad = 1e-8`; amplitudes to
`conv_tol = 1e-11`, `conv_tol_normt = 1e-9`.

- `UHF_EXACT`: UHF, `pyscf.cc.UCCSD` and its `ccsd_t()`, exact four-index
  integrals; NH2/cc-pVDZ all-electron and OH/cc-pVDZ with one frozen
  orbital of each spin.
- `UHF_FITTED`: the same UHF determinants (converged in the exact
  integrals) through `pyscf.cc.dfuccsd.UCCSD` with
  `with_df.auxbasis = 'cc-pvdz-ri'`, and its `ccsd_t()`. That class builds
  every integral block of the amplitude equations and of `(T)` from the
  three-index tensor and takes the Fock matrices from the mean-field object,
  which is `MeanField::Canonical` in qemicore. qemicore's `cc-pVDZ-RIFIT` is
  the same set (84 functions for NH2, 70 for OH, none dropped).
- `ROHF`: ROHF, then `pyscf.cc.UCCSD` on the determinant converted to the
  unrestricted form, twice:
  - with **semicanonical orbitals** passed as `mo_coeff` — built by the
    script, per spin, by diagonalising the correlated occupied block and the
    virtual block of that spin's Fock matrix, frozen orbitals untouched —
    and `ccsd_t()` on them. This is the number qemicore is tested against.
  - with the ROHF orbitals as they are, which is what
    `cc.CCSD(rohf).ccsd_t()` does by default. Recorded for comparison only.

## Why two ROHF numbers: what PySCF's default ROHF-CCSD(T) is

Read in the installed source, PySCF 2.13.0:

- `pyscf/cc/__init__.py`: an ROHF object is converted with `mf.to_uhf()`,
  which gives both spins the one ROHF orbital set.
- `pyscf/cc/uccsd.py`, `_ChemistsERIs._common_init_`: the Fock matrices are
  rebuilt and transformed to the orbitals given, and
  `self.mo_energy = (focka.diagonal(), fockb.diagonal())`. The orbitals are
  not rotated.
- `pyscf/cc/uccsd_t.py`: the denominators are those diagonals, and the
  occupied–virtual Fock block enters through `fvo = fock[nocc:, :nocc]`
  (in `uccsd_t_slow.py`: `v += einsum('jkbc,ai->ijkabc', t2, fvo) * .5`).

So PySCF's `(T)` kernel carries the `f_ia t_jk^bc` term of Watts, Gauss and
Bartlett but, by default, evaluates it in ROHF orbitals, in which neither
spin's occupied or virtual Fock block is diagonal, and divides by the
diagonals alone. That is not the semicanonical ROHF-CCSD(T) and is not
invariant to rotations among the occupied or among the virtual orbitals.
Handed semicanonical orbitals the same kernel is the semicanonical
correction. The two differ here by 1.4e-8 Eh (OH/6-31G) to 2.7e-6 Eh
(OH/cc-pVDZ, frozen core). The CCSD energies of the two runs agree to
1e-9, as they must: CCSD is invariant.

## Script

```python
import numpy, pyscf
from functools import reduce
from pyscf import gto, scf, cc, lib
from pyscf.cc import dfuccsd

lib.num_threads(3)
GEOMETRIES = {
    'OH': ('O 0 0 0; H 0 0 1.833', 1),
    'NH2': ('N 0 0 0; H 0 1.5178 1.1937; H 0 -1.5178 1.1937', 1),
    'CH2': ('C 0 0 0; H 0 1.644403 1.32133; H 0 -1.644403 1.32133', 2),
}


def molecule(name, basis):
    atoms, spin = GEOMETRIES[name]
    return gto.M(atom=atoms, unit='Bohr', basis=basis, spin=spin, cart=False, verbose=0)


def tight(mycc):
    mycc.conv_tol = 1e-11
    mycc.conv_tol_normt = 1e-9
    mycc.max_cycle = 200
    return mycc


def uhf(mol):
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.kernel()
    assert mf.converged
    return mf


def rohf(mol):
    mf = scf.ROHF(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.kernel()
    assert mf.converged
    return mf


def semicanonical(mf, frozen):
    """ROHF orbitals rotated, per spin, within the correlated occupied and
    within the virtual space so that those blocks of F_alpha and F_beta are
    diagonal. Frozen orbitals are left as they are."""
    mol = mf.mol
    c = mf.mo_coeff
    nocc = mol.nelec
    dm = mf.make_rdm1()
    umf = mf.to_uhf()
    fock = umf.get_fock(dm=umf.make_rdm1())
    out = []
    for spin in (0, 1):
        f = reduce(numpy.dot, (c.T, fock[spin], c))
        cs = c.copy()
        for lo, hi in ((frozen, nocc[spin]), (nocc[spin], c.shape[1])):
            if hi > lo:
                e, u = numpy.linalg.eigh(f[lo:hi, lo:hi])
                cs[:, lo:hi] = c[:, lo:hi] @ u
        out.append(cs)
    return umf, tuple(out)


print('# pyscf', pyscf.__version__, 'numpy', numpy.__version__)

print('## UHF-UCCSD(T), exact integrals: name basis frozen E_UHF E_corr(UCCSD) E_(T)')
for name, basis, frozen in (('NH2', 'cc-pvdz', 0), ('OH', 'cc-pvdz', 1)):
    mf = uhf(molecule(name, basis))
    mycc = tight(cc.UCCSD(mf, frozen=frozen))
    mycc.kernel()
    assert mycc.converged
    et = mycc.ccsd_t()
    print(name, basis, frozen, repr(mf.e_tot - mf.energy_nuc()), repr(mycc.e_corr), repr(et))

print('## DF-UCCSD(T), cc-pvdz-ri, UHF in exact integrals: name basis frozen naux E_corr E_(T)')
for name, basis, frozen in (('NH2', 'cc-pvdz', 0), ('OH', 'cc-pvdz', 1)):
    mf = uhf(molecule(name, basis))
    mycc = tight(dfuccsd.UCCSD(mf, frozen=frozen))
    mycc.with_df.auxbasis = 'cc-pvdz-ri'
    mycc.kernel()
    assert mycc.converged
    et = mycc.ccsd_t()
    print(name, basis, frozen, mycc.with_df.get_naoaux(), repr(mycc.e_corr), repr(et))

print('## ROHF-CCSD(T): name basis frozen E_ROHF E_corr(CCSD) E_(T)[semicanonical orbitals] '
      'E_(T)[ROHF orbitals, PySCF default] max|f_ov|')
for name, basis, frozen in (('OH', '6-31g', 0), ('NH2', '6-31g', 0), ('CH2', '6-31g', 0),
                            ('NH2', '6-31g', 1), ('OH', 'cc-pvdz', 1)):
    mf = rohf(molecule(name, basis))
    umf, orbitals = semicanonical(mf, frozen)
    mycc = tight(cc.UCCSD(umf, frozen=frozen, mo_coeff=orbitals))
    mycc.kernel()
    assert mycc.converged
    et = mycc.ccsd_t()
    eris = mycc.ao2mo()
    na, nb = mycc.nocc
    fov = max(abs(eris.focka[:na, na:]).max(), abs(eris.fockb[:nb, nb:]).max())
    off = 0.0
    for f, n in ((eris.focka, na), (eris.fockb, nb)):
        for block in (f[:n, :n], f[n:, n:]):
            off = max(off, abs(block - numpy.diag(block.diagonal())).max())
    assert off < 1e-10, off
    plain = tight(cc.UCCSD(umf, frozen=frozen))
    plain.kernel()
    assert plain.converged
    et_plain = plain.ccsd_t()
    assert abs(plain.e_corr - mycc.e_corr) < 1e-9
    print(name, basis, frozen, repr(mf.e_tot - mf.energy_nuc()), repr(mycc.e_corr), repr(et),
          repr(et_plain), '%.3e' % fov)
```

## Output, as printed

```text
# pyscf 2.13.0 numpy 2.4.5
## UHF-UCCSD(T), exact integrals: name basis frozen E_UHF E_corr(UCCSD) E_(T)
NH2 cc-pvdz 0 np.float64(-63.14678955687386) np.float64(-0.16470911410243685) np.float64(-0.0026305409031149893)
OH cc-pvdz 1 np.float64(-79.7582692582574) np.float64(-0.16370215361106968) np.float64(-0.001730468342263158)
## DF-UCCSD(T), cc-pvdz-ri, UHF in exact integrals: name basis frozen naux E_corr E_(T)
NH2 cc-pvdz 0 84 np.float64(-0.16481417244228794) np.float64(-0.002635671456244235)
OH cc-pvdz 1 70 np.float64(-0.16381914127063144) np.float64(-0.0017323018614913348)
## ROHF-CCSD(T): name basis frozen E_ROHF E_corr(CCSD) E_(T)[semicanonical orbitals] E_(T)[ROHF orbitals, PySCF default] max|f_ov|
OH 6-31g 0 np.float64(-79.72627632003383) np.float64(-0.10014724762138923) np.float64(-0.0005581027431382703) np.float64(-0.000558116522605282) 1.728e-02
NH2 6-31g 0 np.float64(-63.109989186068624) np.float64(-0.10350886851544201) np.float64(-0.0009110668905779227) np.float64(-0.0009111297167235557) 2.273e-02
CH2 6-31g 0 np.float64(-44.88239536180312) np.float64(-0.07454025776806777) np.float64(-0.0006883869550079193) np.float64(-0.0006864555685751391) 1.652e-02
NH2 6-31g 1 np.float64(-63.109989186068624) np.float64(-0.10253222575503561) np.float64(-0.0008989784276727743) np.float64(-0.0008990078747487006) 2.273e-02
OH cc-pvdz 1 np.float64(-79.75443319962926) np.float64(-0.16747734227836059) np.float64(-0.0017586098706353225) np.float64(-0.001761357439067848) 5.499e-02
```
