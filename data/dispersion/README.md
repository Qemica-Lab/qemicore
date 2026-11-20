# Vendored DFT-D3 and DFT-D4 reference data

The native files here are the data `qemicore_dft::dispersion` needs for
DFT-D3 with Becke–Johnson damping and DFT-D4 with EEQ charges. They are
embedded in the executable at compile time and read without a data
directory, network or external program.

| File | Content | Licence |
|---|---|---|
| `d3-reference.txt` | D3: per element reference coordination numbers, `<r4>/<r2>`, Pyykkö–Atsumi covalent radius (Å); per element pair reference C6 (Hartree·Bohr⁶) and van der Waals radius (Å). Elements 1–103; Qemicore uses 1–94. | LGPL-3.0-or-later |
| `d3bj-parameters.txt` | The `[default.parameter] d3.bj` row and the `d3.bj` rows of PBE, PBE0, B3LYP, SCAN, BLYP and Hartree–Fock. | LGPL-3.0-or-later |
| `d4-reference.txt` | D4: per element effective charge, hardness, electronegativity, `<r4>/<r2>`, covalent radius; per reference system its CNs, EEQ charge, hydride charge and count, polarizability scale, secondary system and dynamic polarizability at 23 frequencies; the secondary systems used. Elements 1–86. | LGPL-3.0-or-later |
| `d4bj-parameters.txt` | The `[default.parameter] d4.bj-eeq-atm` row and the `d4.bj-eeq-atm` rows of PBE, PBE0, B3LYP, SCAN, BLYP and Hartree–Fock. | LGPL-3.0-or-later |
| `d3bj-parameters-extended.txt` | The `d3.bj` rows of 21 further functionals (below), each with its own `s6` where upstream gives one. | LGPL-3.0-or-later |
| `d4bj-parameters-extended.txt` | The `d4.bj-eeq-atm` rows of 20 further functionals (below), each with its own `s6` where upstream gives one. | LGPL-3.0-or-later |
| `eeq2019.txt` | EEQ-2019 electronegativity, hardness, CN scale and charge width per element, 1–86. | Apache-2.0 |
| `manifest.json` | BLAKE3 hashes of every upstream member used and of every file here, with the modifications made. A test (`qemicore-dft`, `the_manifest_records_every_hash`) holds it to the files. | — |
| `LICENSE-LGPL-3.0.txt`, `LICENSE-GPL-3.0.txt` | simple-dftd3's `COPYING.LESSER` and `COPYING`, unchanged (byte-identical to dftd4's). | — |
| `LICENSE-Apache-2.0-multicharge.txt` | multicharge's `LICENSE`, unchanged. | — |

## Sources

All four releases were retrieved on 2026-10-15 as the GitHub release
archives named in `manifest.json`; each commit is the one recorded in its
archive's pax header.

- **simple-dftd3**, <https://github.com/dftd3/simple-dftd3>, tag `v1.6.0`,
  commit `6004cfd62ad2a248ad32167392bd08c674da6161`, LGPL-3.0-or-later.
  Members: `src/dftd3/reference.f90`, `src/dftd3/data/r4r2.f90`,
  `src/dftd3/data/vdwrad.f90`, `assets/parameters.toml`.
- **dftd4**, <https://github.com/dftd4/dftd4>, tag `v4.3.0`, commit
  `d5f891808c2145becdcce742f67ecc7e711067d7`, LGPL-3.0-or-later. Members:
  `src/dftd4/reference.inc`, `src/dftd4/data/{covrad,zeff,hardness,en,r4r2}.f90`,
  `assets/parameters.toml`.
- **multicharge**, <https://github.com/grimme-lab/multicharge>, tag
  `v0.5.0` (the version dftd4 v4.3.0 pins), commit
  `6a5d63f9e9e29dcf13cc47cc27f33bf9015681bf`, Apache-2.0. Member:
  `src/multicharge/param/eeq2019.f90`.
- **mctc-lib**, <https://github.com/grimme-lab/mctc-lib>, tag `v0.6.1`
  (the version dftd4 v4.3.0 pins), commit
  `c86c80002e74e7cfc48b7cc9878dd9caa85d4e70`, Apache-2.0. Nothing is
  vendored from it. It was read to establish constants: its Å→Bohr factor
  is derived from CODATA 2018 (`src/mctc/io/convert.f90` lines 26–35) and
  equals Qemicore's `BOHR_PER_ANGSTROM` to `3e-12`, and its
  `covalent_rad_2009` table equals dftd4's copy line for line.

Credit: S. Grimme, S. Ehlert, E. Caldeweyher and the other contributors to
simple-dftd3, dftd4, multicharge and mctc-lib. No endorsement by them is
implied.

## Licence

The project vendors the LGPL D3/D4 data with its licence notice. The LGPL files are separately
replaceable: the embedded text is the whole of what the program reads, so a
recipient can substitute a modified table and rebuild. `eeq2019.txt` is
Apache-2.0, with that licence beside it. `deny.toml` governs crate
dependencies only and does not see these files. The code here is a
reimplementation of simple-dftd3 and dftd4 from published parameters; the
tables are copied.

## Conversion

Scripts outside the repository read the Fortran sources (they executed
nothing from them) and wrote the native text:

- every decimal literal is copied verbatim, minus the `_wp` kind suffix and
  a leading `+`, so the values parse to the binary64 numbers the Fortran
  compiler produces;
- D3: each element keeps only its declared references; curium (96) carries
  an unused seventh reference upstream never reads; the C6 array,
  column-major over `(iref, jref, pair)`, is written one row per element
  pair `Zi ≥ Zj`, reference of `Zi` outer. Mendelevium has zero C6 values
  inside its declared references, which is why the D3 code stops at Pu;
- D4: the DATA statements of `reference.inc` become one record per element,
  reference and used secondary system; only the columns of the EEQ charge
  model are kept (`clsq`, `clsh`), elements 1–86;
- radii stay in Ångström; the conversion to Bohr is in the code, with
  CODATA 2018 as in mctc-lib.

The loaders check record order, counts and positivity of the radii and D3
reference C6 values, and that every secondary system a D4 reference names
has data.

Reproduction: the D4 code reproduces dftd4's application reference files
(written by dftd4 3.3.0) to `4e-14` Hartree and the EEQ charges of
multicharge's validation files to `1.3e-12`. simple-dftd3's validation files
(written by version 0.4.2) differ from the D3 code at a relative `4e-7`,
behaving like a `2.2e-7` length rescaling whose origin was not established;
it is not the current conversion factor.

Scientific references:

- S. Grimme, J. Antony, S. Ehrlich and H. Krieg, J. Chem. Phys. 132, 154104
  (2010) — D3.
- S. Grimme, S. Ehrlich and L. Goerigk, J. Comput. Chem. 32, 1456 (2011) —
  Becke–Johnson damping for D3.
- E. Caldeweyher, S. Ehlert, A. Hansen, H. Neugebauer, S. Spicher,
  C. Bannwarth and S. Grimme, J. Chem. Phys. 150, 154122 (2019) — D4 with
  EEQ charges.
- P. Pyykkö and M. Atsumi, *Molecular single-bond covalent radii for
  elements 1–118*, Chem. Eur. J. 15 (2009); dftd4's `covrad.f90` cites it
  as pages 188–197.

The DOI attached to each damping row is the one in the upstream
`parameters.toml`.

The BLYP and Hartree–Fock rows were appended on 2026-10-30 from the same
two release archives (their SHA-256 re-checked against the manifest):
simple-dftd3 `assets/parameters.toml` lines 23 (`blyp`) and 77 (`hf`), the
Becke–Johnson fits of Grimme, Ehrlich and Goerigk (2011); dftd4
`assets/parameters.toml` lines 66 (`blyp`) and 137 (`hf`), the D4 fits of
Caldeweyher et al. (2019). Each equals its `param.f90` entry in the same
release. `qemicore-dft/tests/dispersion_crosscheck.rs` reproduces dftd3
1.4.0 and dftd4 4.2.0, which load the rows from their own compiled tables,
on the water dimer and benzene. No row exists, upstream or here, for a
local functional (SVWN): the D3 and D4 fits were made for GGAs, meta-GGAs,
hybrids and Hartree–Fock.

## Extended damping rows (2026-11-15)

`d3bj-parameters-extended.txt` and `d4bj-parameters-extended.txt` were
written on 2026-11-15 from the same two release archives, downloaded again
and checked against the `archive_sha256` values in `manifest.json`
(simple-dftd3 v1.6.0 `534919eb…`, dftd4 v4.3.0 `f904df22…`). A script outside
the repository read `assets/parameters.toml` of each and wrote one line per
functional: the upstream line number, the row's own `s6` (`default` where
upstream gives none), `a1`, `s8`, `a2` as the upstream decimal strings, and
the row's DOI (`none` where upstream gives none). The curated files are
unchanged.

| Key | D3(BJ) line | D4 line | What it is |
|---|---|---|---|
| `bp` | 16 | 76 | BP86 |
| `revpbe`, `revpbe0`, `revpbe38` | 31, 190, 97 | 328, 315, 323 | revPBE and its 25 % and 37.5 % hybrids |
| `tpss`, `tpssh`, `tpss0` | 71, 194, 81 | 389, 393, 384 | TPSS, TPSSh, TPSS0 |
| `r2scan`, `r2scanh`, `r2scan0`, `r2scan50` | 281, 284, 287, 290 | 365, 369, 373, 377 | r2SCAN and its 10 %, 25 % and 50 % hybrids |
| `wb97x` | 293 | 412 | ωB97X-D3(BJ) / ωB97X-D4: ωB97X-V's semilocal part without VV10 |
| `wb97m` | 297 | 428 | ωB97M-D3(BJ) / ωB97M-D4: ωB97M-V without VV10 |
| `b97m` | 300 | 424 | B97M-D3(BJ) / B97M-D4: B97M-V without VV10 |
| `b2plyp` | 106 | 37 | B2PLYP, `s6 = 0.64` |
| `dsdblyp_2013` (D3), `dsdblyp` (D4) | 513 | 113 | DSD-BLYP: the 2013 D3(BJ) row of Kozuch and Martin; the D4 fit of Caldeweyher et al. |
| `dsdpbep86` | 537 | 125 | DSD-PBEP86: likewise |
| `revdsdblyp`, `revdsdpbep86`, `revdodpbep86` | 123, 126, 138 | 452, 444, 456 | The 2019 refits of Santra, Sylvetsky and Martin |
| `revdodblyp` | 135 | — | revDOD-BLYP-D3(BJ); dftd4 v4.3.0 has no D4 row |

What was checked, and what was not:

- Every decimal is the upstream file's, by the script and by spot values in
  the unit tests. Unlike the six curated rows, the extended rows were **not**
  cross-checked by running simple-dftd3 or dftd4 with them.
- The revDSD/revDOD rows and the 2013 DSD D3(BJ) rows were compared with
  Tables 3 and 4 of G. Santra, N. Sylvetsky and J. M. L. Martin, J. Phys.
  Chem. A 123, 5129 (2019) (Europe PMC full text of PMC9479158). The D4
  table lists `s6`, `s8`, `a1`, `a2` and not `s9`; `s9 = 1` is dftd4's
  listing of the rows under `bj-eeq-atm`.
- The other DOIs are the upstream file's and the papers behind them were not
  opened. The `wb97x` D3(BJ) row carries no DOI upstream.
- A double-hybrid row is tied to one definition of the functional. The 2019
  D3(BJ) and D4 refits have different mixing coefficients
  (`qemicore_dft::functional::double_hybrid` carries each with its damping
  row); simple-dftd3's `dsdblyp` row (line 113, `s6 = 0.50`), fitted by
  Goerigk and Grimme for the 2010 DSD-BLYP, is a different functional again
  and is not vendored.
- Not vendored because no row was found upstream: PBE38 (neither file),
  revDOD-BLYP for D4. Not vendored because the functional would be
  ambiguous: dftd4's `wb97x-2008` (the 2008 ωB97X) and the `-rev`/`-3c`
  refits.
