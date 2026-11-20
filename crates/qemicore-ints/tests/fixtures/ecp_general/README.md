# General semilocal ECP reference matrices (`*.txt`)

Reference values for `tests/ecp_general.rs`, written by **PySCF 2.13.0**
(libcint and PySCF's ECP code as bundled; NumPy 2.4.5, Python 3.13.11, macOS),
generated once, offline, on **2026-10-25** from a local PySCF
installation by the script beside this file:

```sh
python -I make_fixtures.py crates/qemicore-ints/tests/fixtures/ecp_general
```

No test runs Python. Re-running the script reproduces every file byte for byte
(checked on the generation date).

## Cases

| file | molecule | basis / ECP | ECP channels |
|---|---|---|---|
| `hi_def2svp` | HI, 1.609 Å | def2-SVP / def2-ECP (I: 28 core e) | local + s, p, d |
| `agh_def2svp` | AgH, 1.618 Å | def2-SVP / def2-ECP (Ag: 28) | local + s, p, d; Ag f shell |
| `xe_def2svp` | Xe atom | def2-SVP / def2-ECP (28) | one-centre only; f shells |
| `auh_def2svp` | AuH, 1.524 Å | def2-SVP / def2-ECP (Au: 60) | local + s, p, d; Au f shell |
| `pbh4_def2svp` | PbH4, Td, 1.75 Å | def2-SVP / def2-ECP (Pb: 60) | 5 atoms, 48 Cartesian AOs |
| `agi_def2svp` | AgI, 2.544 Å | def2-SVP / def2-ECP | two ECP centres, 64 AOs |
| `hi_ccpvdzpp` | HI | cc-pVDZ-PP (I) + cc-pVDZ (H) | **explicit f projector**, zero local |
| `agh_ccpvdzpp` | AgH | cc-pVDZ-PP (Ag) + cc-pVDZ (H) | **f projector and Ag f shell** |

Every geometry is turned by one fixed generic rotation so no bond lies on a
Cartesian axis. Coordinates are written in Bohr as PySCF holds them.

## What a file holds

Exactly the numbers PySCF used, so the test compares integrals, not data:

- atoms (Z, Bohr);
- every contracted shell in PySCF's AO order, raw library coefficients, one
  contraction column per shell (zero coefficients dropped);
- every ECP: PySCF's `ul` channel as the local part and the semilocal
  channels as stored (already `U_l − U_L`), with PySCF's radial index `n`
  (meaning `r^(n−2)`) converted to the actual power `n − 2`;
- `ecp_cart`: the lower triangle of `mol.intor('ECPscalar')` with
  `mol.cart = True`, rescaled by `diag(S)^(-1/2)` on both sides to qemicore's
  individually normalized Cartesian components;
- `rhf_sph`: the spherical AO count, PySCF's RHF energy (`conv_tol = 1e-12`)
  and its nuclear repulsion with effective charges.

## Which ECP numbers

PySCF's bundled `def2-svp.dat` ECP blocks and the Basis Set Exchange
`def2-SVP` JSON export (downloaded 2026-10-25 for the def2-ECP data vendoring) carry
identical numbers for every Rb–Rn element PySCF ships (largest exponent or
coefficient difference 0.0, checked term by term; the BSE file stores the
local part as its highest angular momentum). The cc-pVDZ-PP potentials are
PySCF's `cc-pvdz-pp.dat`; for I and Ag they have s, p, d and f channels and a
zero local part, and no g channel.

## Measured agreement (2026-10-25)

Largest |qemicore − PySCF| over each matrix: HI 3.9e-13, AgH 9.1e-13,
Xe 1.4e-12, AuH 2.2e-12 (elements up to 232 Ha), PbH4 4.1e-13,
AgI 9.0e-13, HI/cc-pVDZ-PP 1.9e-13, AgH/cc-pVDZ-PP 7.3e-14. RHF energies on
the resulting Hamiltonian agree within 1.6e-12 Ha.

## Provenance and licence scope

The basis and ECP numbers are copied from PySCF 2.13.0's bundled data files
`pyscf/gto/basis/def2-svp.dat`, `cc-pvdz-pp.dat` and `cc-pvdz.dat`, read
through `pyscf.gto` (PySCF is Apache-2.0); the matrices and energies are
PySCF's output. They are test-only records: they are not registered in
Qemicore's basis or ECP library, do not enable jobs and certify no physical
accuracy. Qemicore's evaluator and test code are original; no PySCF or
libcint implementation is imported. Production def2/def2-ECP data enter the
library separately, with their own provenance.
