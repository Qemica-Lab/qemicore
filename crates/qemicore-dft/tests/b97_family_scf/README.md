# PySCF reference energies for `b97_family_scf.rs`

Total energies written by **PySCF 2.13.0** with its bundled **libxc 7.0.0**
(NumPy 2.4.5, Python 3.13.11, macOS), generated once, offline, on
**2026-11-16** from a local PySCF installation:

```sh
python -I -u gen_scf.py
```

No test runs Python. Only numbers are here; PySCF is Apache-2.0 and libxc
MPL-2.0. The constants in the test file are copied from the output below.

## What is in it

Water (`O 0 0 0.2211036`, `H 0 ±1.4305225 −0.8825257`, Bohr) and its cation
(doublet, unrestricted) in 6-31G, the semilocal part on an unpruned
(200, 1454) grid, `conv_tol = 1e-12`:

- the Hartree–Fock energy, which shows the two programs hold the same basis
  and geometry;
- `wb97x-v` and `b97m-v` with VV10 switched off (`mf.nlc = False`) — the
  references of qemicore's ωB97X-D4 and B97M-D4 **without their D4 term** —
  and with VV10 on unpruned (50, 194) and (75, 302) nonlocal grids, which
  differ by `6e-9` Hartree or less;
- for water, the grid dependence of the reference itself without VV10.

PySCF's own `wb97x-d4` keyword is not used: it resolves to the 2008 ωB97X
(`HYB_GGA_XC_WB97X`), another functional.

## Output

```text
# PySCF 2.13.0, libxc 7.0.0, semilocal grid (200, 1454) unpruned
H2O (RHF/RKS): HF -75.984077023966
H2O (RHF/RKS): wb97x-v  VV10 off                 -76.396588128491
H2O (RHF/RKS): wb97x-v  VV10 on (50, 194)  unpruned -76.353910150779  (E - E[VV10 off] = +0.042677977712)
H2O (RHF/RKS): wb97x-v  VV10 on (75, 302)  unpruned -76.353910152242  (E - E[VV10 off] = +0.042677976249)
H2O (RHF/RKS): b97m-v   VV10 off                 -76.402302621223
H2O (RHF/RKS): b97m-v   VV10 on (50, 194)  unpruned -76.359614170462  (E - E[VV10 off] = +0.042688450761)
H2O (RHF/RKS): b97m-v   VV10 on (75, 302)  unpruned -76.359614170594  (E - E[VV10 off] = +0.042688450630)
H2O (RHF/RKS): wb97x-v VV10 off on (50, 194): -76.396586701205  (+1.43e-06 from (200, 1454))
H2O (RHF/RKS): wb97x-v VV10 off on (75, 302): -76.396588103516  (+2.50e-08 from (200, 1454))
H2O (RHF/RKS): wb97x-v VV10 off on (99, 590): -76.396588163235  (-3.47e-08 from (200, 1454))
H2O (RHF/RKS): wb97x-v VV10 off on (150, 974): -76.396588127368  (+1.12e-09 from (200, 1454))
H2O (RHF/RKS): b97m-v VV10 off on (50, 194): -76.402300298513  (+2.32e-06 from (200, 1454))
H2O (RHF/RKS): b97m-v VV10 off on (75, 302): -76.402299507123  (+3.11e-06 from (200, 1454))
H2O (RHF/RKS): b97m-v VV10 off on (99, 590): -76.402301822780  (+7.98e-07 from (200, 1454))
H2O (RHF/RKS): b97m-v VV10 off on (150, 974): -76.402302536361  (+8.49e-08 from (200, 1454))
H2O+ (UHF/UKS): HF -75.580493992332
H2O+ (UHF/UKS): wb97x-v  VV10 off                 -75.937228755202
H2O+ (UHF/UKS): wb97x-v  VV10 on (50, 194)  unpruned -75.898096230972  (E - E[VV10 off] = +0.039132524230)
H2O+ (UHF/UKS): wb97x-v  VV10 on (75, 302)  unpruned -75.898096227005  (E - E[VV10 off] = +0.039132528197)
H2O+ (UHF/UKS): b97m-v   VV10 off                 -75.942095703325
H2O+ (UHF/UKS): b97m-v   VV10 on (50, 194)  unpruned -75.902956995678  (E - E[VV10 off] = +0.039138707648)
H2O+ (UHF/UKS): b97m-v   VV10 on (75, 302)  unpruned -75.902956990373  (E - E[VV10 off] = +0.039138712952)
```

## qemicore against it, on finer grids than the tests run

Measured once on 2026-11-16 in an optimised build with a throwaway test
target that is not in the repository; SCF convergence `1e-9`. Grids are
(radial shells, angular degree), pruned; semilocal / nonlocal. Differences
are qemicore minus PySCF (VV10 on (75, 302)), in Hartree.

| molecule | grids | ωB97X-D4 (no D4) | ωB97X-V | B97M-D4 (no D4) | B97M-V |
|---|---|---|---|---|---|
| H₂O | (75, 29) / (24, 11) | `−2.3e-7` | `+1.8e-5` | `−3.4e-6` | `+1.5e-5` |
| H₂O | (75, 29) / (75, 29) | `−2.3e-7` | `−2.4e-7` | `−3.4e-6` | `−3.4e-6` |
| H₂O | (99, 41) / (75, 29) | `−1.2e-8` | `−2.1e-8` | `−2.6e-6` | `−2.6e-6` |
| H₂O | (200, 53) / (75, 29) | `−2.9e-8` | `−3.9e-8` | `+1.1e-7` | `+1.0e-7` |
| H₂O⁺ | (75, 29) / (24, 11) | `+4.0e-7` | `+1.7e-5` | `−4.2e-6` | `+1.3e-5` |
| H₂O⁺ | (75, 29) / (75, 29) | `+4.0e-7` | `+3.9e-7` | `−4.2e-6` | `−4.2e-6` |
| H₂O⁺ | (200, 53) / (75, 29) | `−5.8e-8` | `−6.6e-8` | `+2.3e-7` | `+2.2e-7` |

The first row of each molecule is what the test runs. The VV10 energy of
water on the nonlocal grids (24, 11), (40, 17), (75, 29), (99, 41):
`0.04269608`, `0.04267610`, `0.04267744`, `0.04267746` (ωB97X-V) and
`0.04270675`, `0.04268660`, `0.04268792`, `0.04268793` (B97M-V).

The ωB97X runs went through `range_separated::run_molecular` from atomic
densities. The cation needed 80 to 116 iterations there, above the driver's
default limit of sixty; so did OH and NH₂ (55 to 108), and ωB97M-V on the
same driver (71 to 92 for the cation). B97M-D4 and B97M-V on the ordinary
unrestricted driver converged the cation in 28 and 29.

## The helium dimer

Same build, aug-cc-pVDZ, no counterpoise correction, (99, 29) semilocal and
(40, 17) nonlocal grids; interaction energy, its VV10 part and the rest, in
kcal/mol:

| R / Å | ωB97X-V | VV10 | rest | B97M-V | VV10 | rest |
|---|---|---|---|---|---|---|
| 2.4 | `+0.0963` | `−0.0524` | `+0.1487` | `+0.1217` | `−0.0502` | `+0.1720` |
| 2.8 | `−0.0233` | `−0.0278` | `+0.0045` | `−0.0227` | `−0.0262` | `+0.0035` |
| 3.0 | `−0.0234` | `−0.0198` | `−0.0037` | `−0.0332` | `−0.0184` | `−0.0148` |
| 3.2 | `−0.0182` | `−0.0141` | `−0.0042` | `−0.0298` | `−0.0130` | `−0.0167` |
| 3.6 | `−0.0102` | `−0.0068` | `−0.0034` | `−0.0170` | `−0.0062` | `−0.0108` |
| 5.0 | `+0.0036` | `−0.0024` | `+0.0061` | `+0.0111` | `−0.0023` | `+0.0135` |

The entries at 5 Å are the noise of the semilocal quadrature on that grid.

## The grid floor of B97M-V and the grid sensitivity of ωB97X-V

Not from PySCF. The tables in `functional/b97m_v.rs` and in the two method
cards were measured the same day with the same throwaway target:
Hartree–Fock/cc-pVTZ densities of H₂O (the geometry above), N₂ (2.074 Bohr),
the nitrogen atom (quartet, UHF) and the oxygen atom (triplet, UHF), and the
semilocal exchange-correlation energy of each functional on each grid —
radial counts 35 to 250 at angular degree 41 against 500, and degrees 17 to
53 at 150 shells against degree 77 — with PBE and ωB97M-V on the same
densities as yardsticks.

## Script

```python
"""PySCF reference energies for qemicore-dft's wB97X-V and B97M-V SCF tests.

Run: <pyscf-venv>/bin/python -I gen_scf.py
Water and its cation, 6-31G, geometry in Bohr; total energies in Hartree.
"""
import pyscf
from pyscf import gto, scf, dft
from pyscf.dft import libxc

GEOMETRY = """
O 0.0  0.0        0.2211036
H 0.0  1.4305225 -0.8825257
H 0.0 -1.4305225 -0.8825257
"""
GRID = (200, 1454)

print(f"# PySCF {pyscf.__version__}, libxc {libxc.libxc_version()}, "
      f"semilocal grid {GRID} unpruned")


def ks(mol, xc, unrestricted, nlc, grid=GRID):
    """nlc: None switches VV10 off; otherwise the (radial, angular) VV10 grid."""
    mf = (dft.UKS if unrestricted else dft.RKS)(mol)
    mf.xc = xc
    mf.grids.atom_grid = grid
    mf.grids.prune = None
    if nlc is None:
        mf.nlc = False
    else:
        mf.nlcgrids.atom_grid = nlc
        mf.nlcgrids.prune = None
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
    print(f"{label}: HF {hf.kernel():.12f}")
    for xc in ("wb97x-v", "b97m-v"):
        mf = ks(mol, xc, unrestricted, None)
        e_off = mf.kernel()
        assert mf.converged
        print(f"{label}: {xc:8s} VV10 off                 {e_off:.12f}")
        for nlc in ((50, 194), (75, 302)):
            mf = ks(mol, xc, unrestricted, nlc)
            e = mf.kernel()
            assert mf.converged
            print(f"{label}: {xc:8s} VV10 on {str(nlc):10s} unpruned {e:.12f}  "
                  f"(E - E[VV10 off] = {e - e_off:+.12f})")
    if not unrestricted:
        # The grid dependence of the reference itself, VV10 off.
        for xc in ("wb97x-v", "b97m-v"):
            ref = ks(mol, xc, False, None).kernel()
            for grid in ((50, 194), (75, 302), (99, 590), (150, 974)):
                e = ks(mol, xc, False, None, grid).kernel()
                print(f"{label}: {xc} VV10 off on {grid}: {e:.12f}  ({e - ref:+.2e} from {GRID})")
```
