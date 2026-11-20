# CM5 H–Ar parameter provenance

These 43 decimal values are extracted from the primary **CM5PAC version 2015**
distribution (software version dated May 12, 2015), by Kaining Duanmu, Bo Wang,
Aleksandr V. Marenich, Christopher J. Cramer and Donald G. Truhlar, Department of
Chemistry, University of Minnesota. Review and extraction: 2026-09-27.

The [primary homepage](https://comp.chem.umn.edu/cm5pac/) declares the software
Apache-2.0. The complete distribution license is retained in
[LICENSE-CM5PAC.txt](LICENSE-CM5PAC.txt); only trailing whitespace was removed.
The original archive, source and license checksums and the derived-file
checksums are recorded in [manifest.json](manifest.json). The inspected source
and launcher contain no additional copyright or conflicting license notice;
the archive contains no NOTICE file. This document is Qemicore's attribution
and modification record, not an upstream NOTICE file.

## Extract and modifications

[parameters.json](parameters.json) is a Qemicore adaptation of the decimal
assignments in `cm5pac.f`, subroutine `CM5MOD`: `A0(1..18)`, `RAD(1..18)`, six
explicit `D(i,j)` overrides, and `ALP`. Values are retained as decimal strings;
Fortran's `D0` exponent notation is removed from the radii. The 18 atomic
parameters and 18 radii use H-through-Ar atomic-number order. Pair rows preserve
the source's order and orientation. Alpha is in inverse angstroms, radii in
angstroms and charge-transfer parameters in elementary-charge units.

No upstream executable, Fortran implementation, launcher, manual, test output,
CM5M extension or parameter for elements above Ar is bundled or used at runtime.
Qemicore's existing Rust correction, reduction order and constants are unchanged.
This extract documents and regression-checks the supported parameters; it is not
a new runtime file requirement or a compiled-Fortran numerical comparison.

## Scientific attribution

CM5: A. V. Marenich, S. V. Jerome, C. J. Cramer and D. G. Truhlar,
“Charge Model 5: An Extension of Hirshfeld Population Analysis for the Accurate
Description of Molecular Interactions in Gaseous and Condensed Phases,”
J. Chem. Theory Comput. 8, 527–541 (2012),
[doi:10.1021/ct200866d](https://doi.org/10.1021/ct200866d).

The source attributes its covalent radii to M. Mantina, R. Valero, C. J. Cramer
and D. G. Truhlar, “Atomic Radii of the Elements,” in CRC Handbook of Chemistry
and Physics, 91st Edition (2010–2011), edited by W. M. Haynes, CRC Press,
Boca Raton, FL (2010), pp. 9-49–9-50, corrected November 17, 2010 for the 92nd
edition. These are the radii distributed with the licensed CM5PAC source,
not Qemicore's separate Cordero table. No CRC publication text or table was
independently imported.

The primary homepage requests citation of the program and/or its describing
article when publishing results obtained with CM5PAC. Qemicore does not execute
that program; its attribution is retained here as the source of this extract.

## Historical verification and scope of review

Qemicore's original 2026-09-06 parameter transcription was checked against
`xtb/src/solv/cm5.f90` and `tblite/src/tblite/solvation/cm5.f90`, documented as
LGPL-3.0 implementations. That historical record remains in the Rust module;
it is not silently replaced or retroactively relicensed by this primary-source
comparison. All 43 supported decimal entries agree with the reviewed CM5PAC
distribution. No code from those projects is added by this change.

Apache-2.0 provides royalty-free rights subject to its conditions; this is not
public-domain material. The review covers the identified distribution and
extract, not all Qemicore material, third-party patent claims or a universal
freedom-to-operate opinion. Existing source/distribution obligations remain.
Both supported release archive formats must carry this README, the manifest,
parameter extract and full license together.
