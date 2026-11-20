# PySCF fixtures

Files written or read by **PySCF 2.13.0** (NumPy 2.4.5, Python 3.13, macOS),
generated once, offline, on **2026-10-15** by the script below, run as

```sh
python -I generate.py crates/qemicore-interop/tests/fixtures/pyscf
```

from a local PySCF installation. No test runs Python:
`tests/pyscf_files.rs` reads these files and the results PySCF recorded.

| file | written by | what it is |
|---|---|---|
| `h2o_sto3g_full.fcidump` | PySCF `tools.fcidump.from_scf` | water RHF/STO-3G, all 7 orbitals |
| `h2o_sto3g_cas44.fcidump` | PySCF `tools.fcidump.from_mcscf` | CASCI(4e, 4o) on the same RHF |
| `pyscf_h2o_sto3g_density.cube` | PySCF `tools.cubegen.Cube.write` | RHF/STO-3G density on the grid of the next file |
| `ours_h2o_sto3g.fcidump` | `qemicore_interop::fcidump::write` | native full-space integrals of the same water |
| `ours_h2o_ccpvdz.molden` | `qemicore_props::molden::write` | native RHF/cc-pVDZ (pure d, f) |
| `ours_h2o_631gs.molden` | `qemicore_props::molden::write` | native RHF/6-31G* (Cartesian d) |
| `ours_h2o_sto3g_density.cube` | `qemicore_props::cube::write` | native RHF/STO-3G density, 0.5 bohr grid |
| `scripts/*.py` | written by hand in the style of PySCF's examples | input decks; PySCF ran each one |
| `pyscf_results.json` | the script | PySCF's arrays and energies, and what it found reading the `ours_*` files and running the scripts |

The `ours_*` files were written by the workspace code *before* the script
ran (it reads them); each test rebuilds its file from the current code and
requires the same text, so a verdict stays attached to the writer that
earned it. A change to any of those writers, or to the native SCF, therefore
needs this script run again with PySCF and the outputs replaced.

The geometry is water in bohr, rotated off every axis:
O (0.1173, −0.2061, 0.3127), H (0.7092, −0.6513, 1.9629),
H (−1.2332, −1.3646, −0.0126).

## What PySCF found (summary of `pyscf_results.json`)

- FCIDUMP, PySCF → qemicore: read to PySCF's printed digits; native CI on the
  import equals PySCF's FCI and CASCI energies to 3e-14 Eh. PySCF's writers
  emit both `(ij|kl)` and `(kl|ij)`, differing in the last digit, which the
  reader refused until this run.
- FCIDUMP, qemicore → PySCF: header and core energy read correctly (orbital
  energies sit before the core record); FCI on it is 2.5e-8 Eh from PySCF's
  own — the size of the STO-3G data difference (native RHF −74.962923938,
  PySCF −74.962923914).
- molden cc-pVDZ (`[5D]`, `[7F]`): CᵀSC = 1 to 5e-11, Roothaan residual
  3e-10, RHF energy equal to 1.3e-9 Eh.
- molden 6-31G* (Cartesian d): **not read as written** — CᵀSC off by 1.7.
  The writer gives every Cartesian component the normalisation of d_xx;
  PySCF reads each component as individually normalised.
- cube: PySCF's density at origin + i·step (bohr, z fastest) matches the
  values to 4.7e-6 relative. PySCF's own `Cube.read` rebuilds the box as
  n·step and so places its points half a bohr too far on this grid.
- scripts: molecule, charge, 2S, basis, class and functional as recorded.

## The script, verbatim

```python
"""Write the PySCF fixtures of qemicore-interop and read the files qemicore wrote.

Run once, offline, as `python -I generate.py <fixtures/pyscf>`. Everything it
learns goes to files in that directory; the Rust tests read those and never
run Python.
"""

import contextlib
import io
import json
import os
import sys

import numpy
import pyscf
from pyscf import __config__, ao2mo, fci, gto, lib, mcscf, scf
from pyscf.dft import libxc, numint
from pyscf.tools import cubegen, fcidump, molden

OUT = os.path.abspath(sys.argv[1])

# Water in bohr, rotated off every axis; the Rust tests use the same digits.
WATER = [['O', (0.1173, -0.2061, 0.3127)],
         ['H', (0.7092, -0.6513, 1.9629)],
         ['H', (-1.2332, -1.3646, -0.0126)]]


def water(basis, cart=False):
    return gto.M(atom=WATER, unit='Bohr', basis=basis, cart=cart,
                 symmetry=False, verbose=0)


def rhf(mol):
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.kernel()
    assert mf.converged
    return mf


def path(name):
    return os.path.join(OUT, name)


def full(eri, n):
    return ao2mo.restore(1, numpy.asarray(eri), n).reshape(-1)


results = {
    'pyscf_version': pyscf.__version__,
    'numpy_version': numpy.__version__,
    'B3LYP_WITH_VWN5': bool(getattr(__config__, 'B3LYP_WITH_VWN5', False)),
    'bohr_in_angstrom': lib.param.BOHR,
}

# ---- 1. FCIDUMP written by PySCF, with the arrays and energies beside it ----
mol = water('sto-3g')
mf = rhf(mol)
n = mf.mo_coeff.shape[1]
fcidump.from_scf(mf, path('h2o_sto3g_full.fcidump'))
h1 = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
eri = full(ao2mo.full(mol, mf.mo_coeff), n)
solver = fci.FCI(mf)
solver.conv_tol = 1e-13
e_fci = solver.kernel()[0]
results['fcidump_full'] = {
    'file': 'h2o_sto3g_full.fcidump', 'norb': n, 'nelec': mol.nelectron,
    'h1': h1.tolist(), 'eri': eri.tolist(), 'ecore': mol.energy_nuc(),
    'e_rhf': mf.e_tot, 'e_fci': e_fci,
}

mc = mcscf.CASCI(mf, 4, 4)
mc.fcisolver.conv_tol = 1e-13
e_cas = mc.kernel()[0]
fcidump.from_mcscf(mc, path('h2o_sto3g_cas44.fcidump'))
h1eff, ecore = mc.get_h1eff()
results['fcidump_cas44'] = {
    'file': 'h2o_sto3g_cas44.fcidump', 'norb': 4, 'nelec': 4,
    'h1': numpy.asarray(h1eff).tolist(), 'eri': full(mc.get_h2eff(), 4).tolist(),
    'ecore': float(ecore), 'e_casci': e_cas,
}

# ---- 1b. FCIDUMP written by qemicore, read by PySCF ----
ours = fcidump.read(path('ours_h2o_sto3g.fcidump'), verbose=False)
m = ours['NORB']
ours_eri = ao2mo.restore(1, ours['H2'], m)
ours_solver = fci.direct_spin1.FCI()
ours_solver.conv_tol = 1e-13
e_ours = ours_solver.kernel(ours['H1'], ours['H2'], m, ours['NELEC'],
                            ecore=ours['ECORE'])[0]
results['pyscf_reads_our_fcidump'] = {
    'file': 'ours_h2o_sto3g.fcidump',
    'norb': m, 'nelec': ours['NELEC'], 'ms2': ours['MS2'],
    'ecore': ours['ECORE'], 'energy_nuc': mol.energy_nuc(),
    # Invariants of an orthogonal change of orbitals: the spectrum of h and
    # the Frobenius norm of the two-electron tensor.
    'h1_eigenvalues_ours': numpy.linalg.eigvalsh(ours['H1']).tolist(),
    'h1_eigenvalues_pyscf': numpy.linalg.eigvalsh(h1).tolist(),
    'h1_symmetric': bool(numpy.array_equal(ours['H1'], ours['H1'].T)),
    'eri_norm_ours': float(numpy.linalg.norm(ours_eri)),
    'eri_norm_pyscf': float(numpy.linalg.norm(eri)),
    'e_fci_from_our_file': e_ours,
    'e_fci_pyscf': e_fci,
}

# ---- 2. molden written by qemicore, read by PySCF ----
def check_molden(name, basis, cart):
    mol2, mo_e, c, occ, _, _ = molden.load(path(name))
    ref = rhf(water(basis, cart=cart))
    s = mol2.intor('int1e_ovlp')
    mf2 = scf.RHF(mol2)
    dm = mf2.make_rdm1(c, occ)
    f = mf2.get_fock(dm=dm)
    residual = f @ c - s @ c @ numpy.diag(mo_e)
    return {
        'file': name, 'basis': basis, 'cart_pyscf_read': bool(mol2.cart),
        'nao': int(mol2.nao), 'nmo': int(c.shape[1]),
        'atoms_max_deviation_bohr': float(numpy.abs(
            mol2.atom_coords() - numpy.array([a[1] for a in WATER])).max()),
        'electrons_from_occupations': float(occ.sum()),
        'ctsc_max_deviation': float(numpy.abs(c.T @ s @ c - numpy.eye(c.shape[1])).max()),
        'mo_energy_max_deviation': float(numpy.abs(mo_e - ref.mo_energy).max()),
        'roothaan_residual_max': float(numpy.abs(residual).max()),
        'e_tot_from_our_orbitals': float(mf2.energy_tot(dm=dm)),
        'e_tot_pyscf': float(ref.e_tot),
    }


results['pyscf_reads_our_molden'] = [
    check_molden('ours_h2o_ccpvdz.molden', 'cc-pvdz', False),
    check_molden('ours_h2o_631gs.molden', '6-31g*', True),
]

# ---- 4. cube written by qemicore, read by PySCF; PySCF's cube on that grid ----
with open(path('ours_h2o_sto3g_density.cube')) as f:
    head = [f.readline().split() for _ in range(6)]
origin = numpy.array([float(x) for x in head[2][1:4]])
counts = [int(head[k][0]) for k in (3, 4, 5)]
steps = numpy.array([[float(x) for x in head[k][1:4]] for k in (3, 4, 5)])
cube = cubegen.Cube(mol)
values = cube.read(path('ours_h2o_sto3g_density.cube'))
idx = numpy.indices(counts).reshape(3, -1).T
points = origin + idx @ steps
rho = numint.eval_rho(mol, mol.eval_gto('GTOval', points), mf.make_rdm1())
ours_rho = values.reshape(-1)
big = rho > 1e-3
results['pyscf_reads_our_cube'] = {
    'file': 'ours_h2o_sto3g_density.cube',
    'counts': counts, 'origin': origin.tolist(), 'steps': steps.tolist(),
    'shape_pyscf_read': list(values.shape),
    'max_abs_deviation': float(numpy.abs(ours_rho - rho).max()),
    'max_rel_deviation_where_rho_gt_1e-3': float(
        (numpy.abs(ours_rho - rho)[big] / rho[big]).max()),
    'rho_max': float(rho.max()),
    'electrons_riemann_sum': float(ours_rho.sum() * abs(numpy.linalg.det(steps))),
    # Cube.read keeps nx*step as the box and spaces nx points over it with
    # endpoint=True, so its own coordinates of the last point differ from
    # origin + (nx-1)*step; recorded, not used.
    'pyscf_read_last_point': cube.get_coords()[-1].tolist(),
    'format_last_point': points[-1].tolist(),
}
own = cubegen.Cube(mol, *counts, resolution=None, origin=origin,
                   extent=numpy.diag(steps) * (numpy.array(counts) - 1))
own_rho = numint.eval_rho(mol, mol.eval_gto('GTOval', own.get_coords()),
                          mf.make_rdm1()).reshape(counts)
own.write(own_rho, path('pyscf_h2o_sto3g_density.cube'),
          comment='Electron density in real space (e/Bohr^3)')

# ---- 3. PySCF input scripts: what PySCF builds from each ----
scripts = {}
for name in sorted(os.listdir(path('scripts'))):
    text = open(os.path.join(path('scripts'), name)).read()
    space = {'__name__': '__main__'}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(text, name, 'exec'), space)
    mol_s, mf_s = space['mol'], space['mf']
    scripts[name] = {
        'symbols': [mol_s.atom_symbol(i) for i in range(mol_s.natm)],
        'coords_bohr': mol_s.atom_coords(unit='Bohr').tolist(),
        'unit': mol_s.unit, 'basis': mol_s.basis, 'cart': bool(mol_s.cart),
        'charge': mol_s.charge, 'spin': mol_s.spin,
        'nelectron': mol_s.nelectron, 'class': type(mf_s).__name__,
        'xc': getattr(mf_s, 'xc', None),
        'converged': bool(mf_s.converged), 'e_tot': float(mf_s.e_tot),
    }
results['scripts'] = scripts

# What each functional name means to this PySCF, as libxc ids and weights.
names = {v: k for k, v in libxc.XC_CODES.items()
         if isinstance(v, int) and k.split('_')[0] in ('LDA', 'GGA', 'HYB')}
xc = {}
for spelling in ['b3lyp', 'b3lypg', 'b3lyp5', 'lda,vwn', 'svwn', 'lda',
                 'pbe', 'pbe0', 'blyp']:
    (hyb, alpha, omega), terms = libxc.parse_xc(spelling)
    xc[spelling] = {
        'hf_exchange': float(hyb),
        'terms': [[i, names.get(i, '?'), float(w)] if isinstance(i, str) else
                  [int(i), names.get(int(i), '?'), float(w)] for i, w in terms],
    }
results['xc'] = xc

with open(path('pyscf_results.json'), 'w') as f:
    json.dump(results, f, indent=1)
    f.write('\n')
```
