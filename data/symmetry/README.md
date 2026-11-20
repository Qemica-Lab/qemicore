# Native Hall reference data

`hall-v1.tsv` is a derived numeric/reference catalogue for a future native
space-group matcher. It does **not** introduce a Spglib/Python runtime, download
step, build dependency or external service. Native embedded loading is implemented
as `qemicore_pbc::hall::run`, with native tests and final scoped strict gates
passing. Space-group assignment is not implemented yet. Periodic jobs are unchanged.

## Provenance and redistribution

The source is Spglib v2.7.0, pinned to commit
`12355c77fb7c505a55f52cae36341d73b781a065`:

- [Operation/type/index tables](https://raw.githubusercontent.com/spglib/spglib/12355c77fb7c505a55f52cae36341d73b781a065/src/spg_database.c)
- [Independent setting catalogue](https://raw.githubusercontent.com/spglib/spglib/12355c77fb7c505a55f52cae36341d73b781a065/database/spg.csv)
- [License](https://raw.githubusercontent.com/spglib/spglib/12355c77fb7c505a55f52cae36341d73b781a065/COPYING)

The source header identifies Copyright (C) 2010 Atsushi Togo and BSD-3-Clause.
The complete upstream COPYING, Copyright (c) 2024 Spglib team, is retained byte
for byte in `LICENSE.spglib`. Preserve both notices and the license/disclaimer
in source distributions and in the documentation/materials accompanying binary
distributions of this data. No endorsement by the upstream authors is implied.
`manifest.json` records SHA-256 digests of all three source files and the derived
table. Native BLAKE3 fingerprints are recorded too, using the existing
`pseudo-vendor hash` command rather than another dependency or script.
Scoped `.gitattributes` keeps the table, manifest and license at LF line endings
across platforms, preserving those exact-byte hashes. No upstream executable
code is compiled or invoked.

## Format and extraction

After comment lines, one TSV header names nine fields. There are exactly 530
rows, ordered by `hall_index`. This is Spglib's setting index, **not** the
international space-group number. The separate `international_number` column
covers 1–230. `choice`, short/full international symbols, centering enum and
point-group index are source metadata, not claims about a supplied crystal.
The point-group index is also a source-specific index.

The `centering` TSV column is the **unmodified upstream enum field**, not a
reliable physical-centering label by itself. In this source, all forty
B-centered settings store `PRIMITIVE` in that field (for example Hall indices
13, 175 and 302). Their Hall symbols start with B and their exact pure
translations are `(0,0,0)` and `(6,0,6)/12`. The native loader therefore derives
`Metadata.centering` from the exact translation subgroup, cross-checks the Hall
lattice symbol, and retains the original enum as `Metadata.source_centering`.
Other source enum values must agree with their corresponding derived centering;
the B/`PRIMITIVE` convention is handled explicitly, not by altering source data.

Extraction used `spacegroup_types[1..=530]` and the ordinary
`symmetry_operation_index[1..=530]` count/start pairs. Each pair selects exactly
that entry's contiguous operation slice from `symmetry_operations`; dummy and
layer-group records are excluded. Source string padding is trimmed, and only
Hall-symbol `=` characters become double quotes, matching the source's public
symbol conversion. No symbols, translations or operation ordering are guessed.

Each final field is a comma-separated list of packed nonnegative integers.
For a code `v`, `r = v % 19683` has nine base-3 digits, most significant first.
Subtract one from each digit to obtain the row-major integer rotation matrix.
`v / 19683` (integer division) has three base-12 digits, most significant first;
these are the exact x/y/z fractional-translation numerators over 12. Rotations
act on fractional-coordinate columns. A setting's operations are exact modulo
integer translations; no floating-point metric or site tolerance occurs here.

## Completed source audit and remaining verification

During extraction, all setting indices/numbers/Hall strings were compared with
the independent `database/spg.csv` fields, and every count/start/index/source
setting annotation was checked. All 7,388 decoded operations match the twelve
explicit rotation/translation integers in their source comments. Each of the
530 sets has unique operations, identity and unimodular rotations. Independent
integer affine composition, reducing translations modulo 12, found all 398,298
ordered products in their respective sets.

These are completed extraction checks, not native Rust loader tests, a proof
that the reference exhausts crystallography, or evidence of matching real
crystals. Native embedded lookup and reproducible integrity/decoding/closure
tests are implemented and pass: six Hall integrations plus three private
integrity/decoder/refusal cases in the 33-test periodic library suite. The
integrations independently check every group's exact closure and all forty
B-centered entries, reference labels, origin matching, cancellation and
1/2/8-thread identity. Four-crate all-target strict lint, warnings-denied periodic/
workflow documentation and offline workspace compilation also pass. Still required:
automatic catalogue basis matching, setting selection,
structure validation and workflow integration. This catalogue contains no
Wyckoff positions or labels; those require a separate justified data/algorithm
source. Never infer a space group from the point-group class alone.

The separate native `hall::matching::run` now searches all settings for same-basis
origin compatibility. Its six native integration tests and scoped strict gates
pass; it retains all compatible Hall indices, not a unique crystal assignment.

## Separate Wyckoff reference

`wyckoff-v1.tsv` contains 3,467 ordinary coordinate maps for the same 530 Hall
settings. `wyckoff-manifest.json` pins the independent source hashes and licensing
review. The original Hall table and manifest are unchanged and still contain no
Wyckoff data. Native `wyckoff::run` loads the separate table. All four integrations
and three new private tests pass outside the checkout with empty PATH, along
with scoped strict lint/documentation/workspace and compiled capability checks.
Site assignment is not implemented by lookup.

The separate `wyckoff::site::run` now classifies a point in an explicitly chosen
Hall reference frame. Its six integrations and scoped strict gates pass,
including all generic reference labels and 13,221 special-coordinate cases.
It does not detect a crystal's Hall setting or validate physical site symmetry.

### Licensing review (2026-09-22)

The pinned [src/sitesym_database.c](https://github.com/spglib/spglib/blob/12355c77fb7c505a55f52cae36341d73b781a065/src/sitesym_database.c)
explicitly declares Copyright (C) 2011 Atsushi Togo and SPDX BSD-3-Clause. Its
numeric coordinate, multiplicity and symbol tables are the import source.
The previously retained upstream COPYING supplies the complete conditions.
Royalty-free use and redistribution are permitted under those terms, with both
copyright notices, conditions and disclaimer retained in source and accompanying
binary materials, and no implied endorsement. This is not public-domain material.
No separate patent restriction appears in the reviewed source header or license;
that observation is not proof of patent absence or a freedom-to-operate opinion.
No upstream executable code, algorithm implementation or runtime is imported.

### Extraction and exact audit

The positive `position_wyckoff` offsets select source indices 1 through 3467;
the dummy entry and subsequent layer positions are excluded. Packed coordinates,
multiplicities and site-symmetry strings come from the corresponding C arrays.
Letters are reversed per-setting position indices: a..z, then uppercase A.
The pinned `database/Wyckoff.csv`, used only as an independent cross-check and
not redistributed, agrees on every label, multiplicity and first-coordinate
formula. Its postamble after `end of data` is not part of the reference.

For packed v, split `r = v % 91125`, `t = v / 91125`. The three base-45 rows of r
decode to `(row/9-2, (row%9)/3-1, row%3-1)`. The three base-24 digits of t are
translation numerators over 24. The resulting affine maps are idempotent
projectors, not invertible symmetry operations; their rank counts are
1,259 / 1,304 / 374 / 530 for ranks 0 / 1 / 2 / 3. Applying every setting's Hall
operation to each map yields 60,675 exact symbolic products; all distinct orbit
sizes equal their reference multiplicities. These completed extraction checks
do not replace native tests or physical crystal/site-classification validation.
