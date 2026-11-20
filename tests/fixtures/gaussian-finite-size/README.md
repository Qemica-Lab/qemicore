# Periodic HF and MP2 on five meshes: PySCF references (`pyscf-reference.json`)

Reference values for `crates/qemicore-gbloch/tests/finite_size.rs`, written
by **PySCF 2.13.0** (macOS), generated once, offline, on **2026-11-16** from
a local PySCF installation by the script below, in under a minute:

```sh
python -I pyscf_h2_box.py
```

No test runs Python. Nothing in this directory came from any other program.
The test holds the numbers as constants; this file is their record.

## What is computed

An H₂ molecule in a 6-bohr cubic cell (atoms at `(1.5, 1.5, 1.5)` and
`(1.5, 1.5, 2.9)` bohr), STO-3G, on Γ-centred `n×n×n` meshes for `n` = 1 to 5:

- `hartree_fock`: the k-point RHF energy per cell with Gaussian density
  fitting over `def2-universal-jkfit` and `exxdiv = "ewald"`, the Madelung
  (probe-charge) treatment of the exchange divergence that
  `qemicore-gbloch` also uses.
- `correlation`, `same_spin`, `opposite_spin`: the k-point MP2 correlation
  energy per cell on that reference (`pyscf.pbc.mp.KMP2`) and its two spin
  components as PySCF reports them (`e_corr_ss`, `e_corr_os`).

## What the test uses them for

- The 2×2×2 and 3×3×3 rows are compared directly: measured agreement is
  9.3e-10 and 9.0e-11 Hartree on the Hartree–Fock energy, 2.9e-11 and 4.3e-13
  on the correlation energy and 7e-12 or better on each spin component.
- The 4×4×4 and 5×5×5 rows give the reference limit of the `1/N_k` law,
  `E_∞ = E_5 + (E_5 − E_4)·64/61`: −1.11594092 (HF) and −0.01334743 (MP2). The
  test runs neither mesh; it asks that the limit extrapolated from its own
  2×2×2 and 3×3×3 energies lies closer to that reference than its 3×3×3
  energy does, and within its own step.
- The 1×1×1 row is not used by a test. It records that the zone centre alone
  is outside the law for this cell: extrapolating from 1×1×1 and 2×2×2 gives
  −1.1035, further from the limit than the 2×2×2 energy itself.

## The script

```python
import numpy as np
import pyscf
from pyscf.pbc import gto, scf, mp, df

print("pyscf", pyscf.__version__)
cell = gto.Cell()
cell.unit = "Bohr"
cell.a = np.eye(3) * 6.0
cell.atom = [["H", (1.5, 1.5, 1.5)], ["H", (1.5, 1.5, 2.9)]]
cell.basis = "sto-3g"
cell.precision = 1e-12
cell.verbose = 0
cell.build()

for n in (1, 2, 3, 4, 5):
    kpts = cell.make_kpts([n, n, n])
    mf = scf.KRHF(cell, kpts, exxdiv="ewald")
    mf.with_df = df.GDF(cell, kpts)
    mf.with_df.auxbasis = "def2-universal-jkfit"
    mf.conv_tol = 1e-12
    e_hf = mf.kernel()
    pt = mp.KMP2(mf)
    pt.kernel()
    ss = getattr(pt, "e_corr_ss", None)
    os_ = getattr(pt, "e_corr_os", None)
    print(f"{n}x{n}x{n}: E_HF {e_hf:.10f}  E_corr {pt.e_corr:.10f}  SS {ss}  OS {os_}")
```

# The range-separated fit on the 2×2×2 mesh (`pyscf-rsdf-reference.json`)

Reference values for the range-separated density fit
(`cell.gaussian.fit = "range_separated"`), used by
`crates/qemicore-gbloch/tests/range_separated.rs` and
`tests/tests/range_separated_fit_jobs.rs`. Written by **PySCF 2.13.0**
(macOS), generated once, offline, on **2026-11-17** from a local
PySCF installation by the script below. No test runs Python; the tests hold
the numbers as constants and this file is their record. The values of
`pyscf-reference.json` above are untouched.

## What is computed

The same cell, basis, auxiliary set and treatment of the exchange divergence
as above, on the 2×2×2 mesh, with `df.GDF` replaced by PySCF's range-separated
fit `df.RSDF` at its own defaults (ω = 0.3 for the three-centre integrals,
0.4 for the metric — two parameters it chooses, where `qemicore-gbloch` takes
one, 0.6 by default):

- `hartree_fock`: −1.120381827059 Hartree per cell;
- `correlation`: −0.013155444031 Hartree per cell (`pyscf.pbc.mp.KMP2`).

PySCF's own two fits differ by 1.0e-11 Hartree on that Hartree–Fock energy.

## What the tests use them for

Measured agreement of the range-separated fit at default thresholds:
+1.6e-10 Hartree on the Hartree–Fock energy and +1.1e-11 on the correlation
energy, in the engine's test and through a job alike. The tests ask for
1e-8 and 1e-9.

## The script

```python
import numpy as np
import pyscf
from pyscf.pbc import gto, scf, mp, df

print("pyscf", pyscf.__version__)
cell = gto.Cell()
cell.unit = "Bohr"
cell.a = np.eye(3) * 6.0
cell.atom = [["H", (1.5, 1.5, 1.5)], ["H", (1.5, 1.5, 2.9)]]
cell.basis = "sto-3g"
cell.precision = 1e-12
cell.verbose = 0
cell.build()

kpts = cell.make_kpts([2, 2, 2])
mf = scf.KRHF(cell, kpts, exxdiv="ewald")
mf.with_df = df.RSDF(cell, kpts)
mf.with_df.auxbasis = "def2-universal-jkfit"
mf.conv_tol = 1e-12
e_hf = mf.kernel()
pt = mp.KMP2(mf)
pt.kernel()
print(f"2x2x2 RSDF: E_HF {e_hf:.12f}  E_corr {pt.e_corr:.12f}")
```
