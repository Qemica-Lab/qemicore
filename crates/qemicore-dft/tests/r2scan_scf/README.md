# PySCF reference energies for `r2scan_scf.rs` and `density_corrected.rs`

Total energies written by **PySCF 2.13.0** with its bundled **libxc 7.0.0**
(NumPy 2.4.5, Python 3.13.11, macOS), generated once, offline, on
**2026-11-15** from a local PySCF installation:

```sh
python -I gen_scf.py
```

No test runs Python. Only numbers are here; PySCF is Apache-2.0 and libxc
MPL-2.0. The constants in the two test files are copied from the output
below.

## What is in it

Water (`O 0 0 0.2211036`, `H 0 ±1.4305225 −0.8825257`, Bohr) and its cation
(doublet, unrestricted) in 6-31G, on an unpruned (200, 1454) grid with
`conv_tol = 1e-12`:

- the Hartree–Fock and the self-consistent SVWN5 (`slater,vwn5`) energies,
  which fix the two densities;
- for PBE, PBE0, r²SCAN, r²SCANh, r²SCAN0 and r²SCAN50: the self-consistent
  energy, and the functional's total energy on the Hartree–Fock and on the
  SVWN5 density matrix (`mf.energy_tot(dm=…)`), with the density sensitivity
  `S = |E[n_LDA] − E[n_HF]|` formed from the two;
- the grid dependence of the reference itself for r²SCAN and SCAN, from
  (50, 194) to (150, 974).

## Output

```text
# PySCF 2.13.0, libxc 7.0.0, grid (200, 1454) unpruned
H2O (RHF/RKS): HF -75.984077023966
H2O (RHF/RKS): SVWN5 -75.817803676407
H2O (RHF/RKS): pbe       self-consistent -76.297968114394  on HF density -76.295025463664  on LDA density -76.297261907957  S 1.403390 kcal/mol
H2O (RHF/RKS): pbe0      self-consistent -76.300980356373  on HF density -76.299526433650  on LDA density -76.300008642910  S 0.302591 kcal/mol
H2O (RHF/RKS): r2scan    self-consistent -76.342672721384  on HF density -76.341030339088  on LDA density -76.341669424340  S 0.401032 kcal/mol
H2O (RHF/RKS): r2scanh   self-consistent -76.338529193673  on HF density -76.337212484224  on LDA density -76.337394984778  S 0.114521 kcal/mol
H2O (RHF/RKS): r2scan0   self-consistent -76.332394036088  on HF density -76.331485701929  on LDA density -76.330983325435  S 0.315246 kcal/mol
H2O (RHF/RKS): r2scan50  self-consistent -76.322372599275  on HF density -76.321941064770  on LDA density -76.320297226529  S 1.031524 kcal/mol
H2O (RHF/RKS): r2scan on (50, 194): -76.342568534549  (+1.04e-04 from (200, 1454))
H2O (RHF/RKS): scan on (50, 194): -76.353804715160  (-1.50e-03 from (200, 1454))
H2O (RHF/RKS): r2scan on (75, 302): -76.342667154863  (+5.57e-06 from (200, 1454))
H2O (RHF/RKS): scan on (75, 302): -76.351579852463  (+7.25e-04 from (200, 1454))
H2O (RHF/RKS): r2scan on (99, 590): -76.342671693184  (+1.03e-06 from (200, 1454))
H2O (RHF/RKS): scan on (99, 590): -76.352242853645  (+6.18e-05 from (200, 1454))
H2O (RHF/RKS): r2scan on (150, 974): -76.342672659576  (+6.18e-08 from (200, 1454))
H2O (RHF/RKS): scan on (150, 974): -76.352327277393  (-2.26e-05 from (200, 1454))
H2O+ (UHF/UKS): HF -75.580493992332
H2O+ (UHF/UKS): SVWN5 -75.350705447118
H2O+ (UHF/UKS): pbe       self-consistent -75.842268091859  on HF density -75.839127373756  on LDA density -75.841600844192  S 1.552126 kcal/mol
H2O+ (UHF/UKS): pbe0      self-consistent -75.847433386146  on HF density -75.845724567401  on LDA density -75.846550467085  S 0.518260 kcal/mol
H2O+ (UHF/UKS): r2scan    self-consistent -75.889153017181  on HF density -75.887367614652  on LDA density -75.888209773852  S 0.528463 kcal/mol
H2O+ (UHF/UKS): r2scanh   self-consistent -75.885934531006  on HF density -75.884478908709  on LDA density -75.884883043702  S 0.253599 kcal/mol
H2O+ (UHF/UKS): r2scan0   self-consistent -75.881182404016  on HF density -75.880145849795  on LDA density -75.879892948477  S 0.158698 kcal/mol
H2O+ (UHF/UKS): r2scan50  self-consistent -75.873456382398  on HF density -75.872924084937  on LDA density -75.871576123101  S 0.845859 kcal/mol
```

## The grid floor of r²SCAN in qemicore (`functional/r2scan.rs`)

Not from PySCF. The tables on `MINIMUM_RADIAL` and `MINIMUM_ANGULAR_DEGREE`
were measured once on 2026-11-15 with a throwaway test target that is not
in the repository: Hartree–Fock/cc-pVDZ densities of H₂O (the geometry
above), N₂ (2.074 Bohr), the nitrogen atom (quartet, UHF) and the oxygen
atom (triplet, UHF), and `XcContribution::evaluate_energy` for `R2scan` and
`Pbe` on each grid, with no floor stated at the time — radial counts 35, 60,
90, 150, 250 at angular degree 41 against 400, and degrees 17 to 41 at 150
shells against degree 65.

## Script

```python
"""PySCF reference energies for qemicore-dft's r2SCAN SCF and density-corrected tests.

Run: <pyscf-venv>/bin/python -I gen_scf.py
Water and its cation, 6-31G, geometry in Bohr; total energies in Hartree.
"""
import numpy as np
import pyscf
from pyscf import gto, scf, dft
from pyscf.dft import libxc

GEOMETRY = """
O 0.0  0.0        0.2211036
H 0.0  1.4305225 -0.8825257
H 0.0 -1.4305225 -0.8825257
"""
GRID = (200, 1454)

print(f"# PySCF {pyscf.__version__}, libxc {libxc.libxc_version()}, grid {GRID} unpruned")


def ks(mol, xc, unrestricted, grid=GRID):
    mf = (dft.UKS if unrestricted else dft.RKS)(mol)
    mf.xc = xc
    mf.grids.atom_grid = grid
    mf.grids.prune = None
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.verbose = 0
    return mf


for charge, spin in ((0, 0), (1, 1)):
    mol = gto.M(atom=GEOMETRY, unit="Bohr", basis="6-31g", charge=charge, spin=spin, verbose=0)
    unrestricted = spin != 0
    label = "H2O+ (UHF/UKS)" if unrestricted else "H2O (RHF/RKS)"
    hf = (scf.UHF if unrestricted else scf.RHF)(mol)
    hf.conv_tol = 1e-12
    hf.verbose = 0
    e_hf = hf.kernel()
    dm_hf = hf.make_rdm1()
    print(f"{label}: HF {e_hf:.12f}")
    lda = ks(mol, "slater,vwn5", unrestricted)
    e_lda = lda.kernel()
    dm_lda = lda.make_rdm1()
    print(f"{label}: SVWN5 {e_lda:.12f}")
    for xc in ("pbe", "pbe0", "r2scan", "r2scanh", "r2scan0", "r2scan50"):
        mf = ks(mol, xc, unrestricted)
        e_scf = mf.kernel()
        assert mf.converged
        on_hf = mf.energy_tot(dm=dm_hf)
        on_lda = mf.energy_tot(dm=dm_lda)
        print(f"{label}: {xc:9s} self-consistent {e_scf:.12f}  on HF density {on_hf:.12f}  "
              f"on LDA density {on_lda:.12f}  S {abs(on_lda - on_hf) * 627.5094740631:.6f} kcal/mol")
    if not unrestricted:
        # The grid dependence of the reference itself.
        for grid in ((50, 194), (75, 302), (99, 590), (150, 974)):
            for xc in ("r2scan", "scan"):
                mf = ks(mol, xc, False, grid)
                e = mf.kernel()
                ref = ks(mol, xc, False)
                e_ref = ref.kernel()
                print(f"{label}: {xc} on {grid}: {e:.12f}  ({e - e_ref:+.2e} from {GRID})")
```
