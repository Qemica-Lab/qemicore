# MC-PDFT reference energies (`mcpdft_pyscf.rs`)

Reference values for `tests/mcpdft.rs`, written by **PySCF 2.13.0** with the
`pyscf.mcpdft` module of pyscf-forge as installed beside it (the package
carries no version metadata; NumPy 2.4.5, SciPy 1.17.1, Python 3.13.11,
macOS), generated once, offline, on **2026-11-15** from a local
PySCF installation by the script below (`python -I mcpdft_fixture.py`, three
OpenMP threads). The printed output was transcribed into `mcpdft_pyscf.rs`
unchanged. No test runs Python.

## What is in it

Geometries in Bohr; PySCF's own basis library; RHF converged to
`conv_tol = 1e-12`; CASSCF(2,2) on the HOMO and LUMO with the CI solver at
`conv_tol = 1e-13`; on-top quadrature on an unpruned atom grid of 250 radial
(Treutler) by 5810 Lebedev points per atom.

- `h2-1.4`, `h2-6.0`: H₂ at 1.4 and 6.0 Bohr in 6-31G.
- `lih`: LiH at 3.015 Bohr in STO-3G, one core orbital.
- `lih-sa2`: the same LiH, an equal-weight average of the two lowest
  singlets (`fci.direct_spin0`, whose symmetric CI matrix is a singlet for
  two electrons), per-state energies, `conv_tol_grad = 1e-8`.

For each: the CASSCF energy, the MC-PDFT total energy and the on-top energy
for `tPBE`, `tBLYP`, `tLDA,VWN`, `ftPBE`, `ftBLYP`, `ftLDA,VWN`, and the
hybrid `tPBE0` (for which PySCF prints the hybrid total and 0.75 of the tPBE
on-top energy).

## The grid, and the orientation the test uses

The first version of this fixture used PySCF's grid level 9 (200 radial,
1454 Lebedev). The translated integrand has a kink where `4Π/ρ²` crosses
one, and a fully translated gradient functional a much sharper feature
across `0.9 < 4Π/ρ² < 1.15`; level 9 and the grid above differ by up to
7e-7 Eh for the translated functionals and by 1.3e-5 Eh for ftPBE on the
second singlet of `lih-sa2` (1.7e-6 for ftPBE on `h2-6.0`). The values kept
are the denser grid's.

The script puts each molecule on the z axis. The energies do not depend on
orientation, and `tests/mcpdft.rs` places the same bond along
(0.48, 0.6, 0.64): qemicore's angular rule is a product rule about z, which
for a diatomic on z converges slowly across those features (the test file
gives the measured numbers).

## Names

PySCF's `LDA` is Slater exchange alone (`libxc.parse_xc('LDA')` is functional
1 only), so its `tLDA` has no correlation; `tLDA,VWN` is Slater exchange with
VWN5, which is qemicore's `tSVWN`. qemicore refuses the bare name `tLDA`.

## Script

```python
import numpy, pyscf
from pyscf import gto, scf, fci, mcpdft

FUNCTIONALS = ['tPBE', 'tBLYP', 'tLDA,VWN', 'ftPBE', 'ftBLYP', 'ftLDA,VWN', 'tPBE0']
# Radial Treutler points and Lebedev points per atom, unpruned: the translated
# integrand has a kink where 4 Pi / rho^2 crosses one, and grid level 9
# (200, 1454) leaves a few microhartree on the open-shell states.
ATOM_GRID = (250, 5810)


def molecule(atoms, basis):
    return gto.M(atom=atoms, basis=basis, unit='Bohr', verbose=0, cart=False)


def pdft(mf, otxc, ncas, nelecas):
    mc = mcpdft.CASSCF(mf, otxc, ncas, nelecas)
    mc.grids.atom_grid = ATOM_GRID
    mc.grids.prune = None
    mc.grids.build()
    assert mc.grids.coords.shape[0] == ATOM_GRID[0] * ATOM_GRID[1] * mf.mol.natm
    return mc


def state_specific(label, atoms, basis, ncas, nelecas):
    mol = molecule(atoms, basis)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    print(f'// {label}: RHF {float(mf.e_tot)!r}')
    for otxc in FUNCTIONALS:
        mc = pdft(mf, otxc, ncas, nelecas)
        mc.fcisolver.conv_tol = 1e-13
        mc.conv_tol = 1e-11
        mc.conv_tol_grad = 1e-7
        mc.kernel()
        assert mc.converged
        print(f'("{label}", "{otxc}", {float(mc.e_mcscf)!r}, {float(mc.e_tot)!r}, {float(mc.e_ot)!r}),')


def state_averaged(label, atoms, basis, ncas, nelecas, nstates):
    mol = molecule(atoms, basis)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    for otxc in ['tPBE', 'ftPBE', 'tPBE0']:
        mc = pdft(mf, otxc, ncas, nelecas)
        # Two electrons: a symmetric CI matrix is a singlet.
        mc.fcisolver = fci.direct_spin0.FCI(mol)
        mc.fcisolver.conv_tol = 1e-13
        mc = mc.state_average_([1.0 / nstates] * nstates)
        mc.conv_tol = 1e-12
        mc.conv_tol_grad = 1e-8
        mc.max_cycle_macro = 200
        mc.kernel()
        assert mc.converged
        print(f'("{label}", "{otxc}", {list(map(float, mc.e_mcscf))!r}, '
              f'{list(map(float, mc.e_states))!r}),')


print(f'// pyscf {pyscf.__version__}, numpy {numpy.__version__}, atom grid {ATOM_GRID}, unpruned')
state_specific('h2-1.4', 'H 0 0 0; H 0 0 1.4', '6-31g', 2, 2)
state_specific('h2-6.0', 'H 0 0 0; H 0 0 6.0', '6-31g', 2, 2)
state_specific('lih', 'Li 0 0 0; H 0 0 3.015', 'sto-3g', 2, 2)
state_averaged('lih-sa2', 'Li 0 0 0; H 0 0 3.015', 'sto-3g', 2, 2, 2)
```
