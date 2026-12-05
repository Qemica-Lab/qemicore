# Bundled basis-set data and attribution

The 40 `.qbas` files in this directory are Qemicore-native conversions of Basis
Set Exchange JSON exports: fourteen basis-set families as an H-Ar file and a
fourth-period (`-row4`) file, two (6-311G\*\* and 6-311++G\*\*) as H-Ne,
Na-Ar (`-row3`) and fourth-period files, and the all-electron H-Kr part of
def2-SVP, def2-TZVP, def2-TZVPP and def2-QZVP in one file each, and
cc-pV5Z and cc-pV5Z-RIFIT as an H-Ar file each (the
valence-only Rb-Rn part and def2 ECP of def2-SVP and def2-TZVP are in
[`../ecp`](../ecp/README.md)). The numerical data and per-file provenance are
embedded in the executable and loaded without Python, a data directory or a
network connection. Binary archives also retain these files, `manifest.toml`
and the notices here for attribution and inspection, not runtime lookup.

## Repository license evidence

The upstream project [README](https://github.com/MolSSI-BSE/basis_set_exchange/blob/4adaf1372c7101620ca1a9f3130be9ae97fb8f30/README.md#license)
declares BSD-3-Clause for the project containing the basis library and data.
The complete, unchanged [license notice](LICENSE.BSE) is retained from its
[LICENSE](https://github.com/MolSSI-BSE/basis_set_exchange/blob/4adaf1372c7101620ca1a9f3130be9ae97fb8f30/LICENSE)
at that revision, reviewed 2026-09-25. Credit: The Molecular Sciences Software
Institute, Virginia Tech, with the Environmental Molecular Sciences Laboratory
collaboration and the original basis authors identified by each `.qbas` file.
No endorsement by those organizations or authors is implied.

This retains the repository's notice conservatively for the imported data and
provenance. It does not declare every original scientific table public domain,
replace its scientific citation, or provide patent clearance. No BSE Python
implementation is included or needed. Qemicore's own code license is separate.
The pinned revision identifies the license evidence, not the origin revision
of the previously retrieved basis exports.

## Fourth-period retrieval (2026-10-20)

On 2026-10-20, the same twelve families were exported
once more from the Basis Set Exchange API for Z 1-36, pinned to BSE basis
version 1 (`/api/basis/<name>/format/json/?version=1&elements=...`), with
their bibliography from `/api/references/<name>/format/json/`. Nothing else
was downloaded: no other family, no ECP. The exports were converted with
`tools/basis-vendor`; the K-Kr elements became the `*-row4.qbas` files, and the
H-Ar elements, re-converted as a check, reproduced the existing H-Ar files byte
for byte, so those files are unchanged. The same BSD-3-Clause repository notice
([LICENSE.BSE](LICENSE.BSE)) covers this retrieval.

Coverage stops short of krypton where BSE publishes no data (K for the
cc-pVXZ sets, K-Ca or K-Zn for some auxiliary sets) and where the published
data cannot be carried in one file honestly (6-31G* and 6-31G** on Sc-Zn mix
Cartesian d with spherical f; cc-pVQZ-RIFIT on Sc-Zn reaches l = 7). The
`manifest.toml` coverage table lists every case; nothing was filled in from
another source.

PySCF's bundled basis files (Apache-2.0) were read, not copied, to spot-check
exponents; they are not a source of any vendored number.

## cc-pV5Z retrieval (2026-11-22)

On 2026-11-22, cc-pV5Z and its matching cc-pV5Z-RIFIT were exported once from
the Basis Set Exchange API for H-Ar, pinned to BSE basis version 1
(`/api/basis/<name>/format/json/?version=1&elements=1-18`), with their
bibliography from `/api/references/<name>/format/json/`. Nothing else was
downloaded: not the fourth period, no cc-pV5Z-JKFIT, no core-valence set. The
exports were converted with `tools/basis-vendor` into `cc-pv5z.qbas` and
`cc-pv5z-rifit.qbas`. The same BSD-3-Clause repository notice
([LICENSE.BSE](LICENSE.BSE)) covers this retrieval.

## def2-SVP and def2-TZVP retrieval (2026-10-25)

On 2026-10-25, def2-SVP and def2-TZVP were exported
once from the Basis Set Exchange API for H-Rn, pinned to BSE basis version 1
(revision 2018-09-07, "Data from Turbomole 7.3"), with their bibliography.
Nothing else was downloaded: not def2-QZVP, no fitting set, no LANL2DZ
extension. `def2-svp.qbas` and `def2-tzvp.qbas` here hold H-Kr, which is
all-electron (Weigend and Ahlrichs 2005, doi:10.1039/b508541a). The exact
URLs, the sha256 of the downloads and the cross-checks against the export and
PySCF are in [`../ecp/manifest.toml`](../ecp/manifest.toml). The same
BSD-3-Clause repository notice ([LICENSE.BSE](LICENSE.BSE)) covers this
retrieval.

## Six more families (2026-10-29)

On 2026-10-29, six more families were exported once
from the Basis Set Exchange API for Z 1-36 only, with their bibliography from
`/api/references/<name>/format/json/` under the same query:

| family | API name | BSE version, revision | elements requested | conversion | not vendored through Kr |
|---|---|---|---|---|---|
| 3-21G | `3-21g` | 1, 2019-02-21 (Gaussian 09) | 1-36 | H-Ar, K-Kr; Cartesian | - |
| 6-311G\*\* | `6-311g**` | 0, 2007-01-15 (original BSE) | 1-20,31-36 | H-Ne, Na-Ar, K-Ca/Ga-Kr | Sc-Zn: not in BSE |
| 6-311++G\*\* | `6-311++g**` | 0, 2007-01-15 (original BSE) | 1,3-20 | H/Li-Ne, Na-Ar, K-Ca | He, Sc-Kr: not in BSE |
| def2-TZVPP | `def2-tzvpp` | 1, 2018-09-07 (Turbomole 7.3) | 1-36 | H-Kr; spherical | - (stops at Kr) |
| def2-QZVP | `def2-qzvp` | 1, 2018-09-07 (Turbomole 7.3) | 1-36 | H-Kr; spherical | - (stops at Kr) |
| aug-cc-pVTZ | `aug-cc-pvtz` | 1, 2018-10-03 (ccRepo/Grant Hill) | 1-18,21-36 | H-Ar, Sc-Kr; spherical | K, Ca: not in BSE |

The URLs are `/api/basis/<name>/format/json/?version=<v>&elements=<list>`,
pinned to version 1 except for 6-311G\*\* and 6-311++G\*\*, which BSE
publishes only as version 0 (it answers `version=1` with "Version 1 does not
exist") and are pinned to that. Where BSE lacks an element the request named
only the elements its metadata lists for that version. Nothing else was
downloaded: no element past Kr, no ECP, no fitting set. The exact URLs, the
sha256 of all twelve downloads, the citations per element range and the
conversion commands are in [`manifest.toml`](manifest.toml).

Each file keeps the convention BSE's shell tags give its elements. For the
6-311 sets that differs by period (spherical d on Li-Ne, K-Ca and Ga-Kr,
Cartesian d on the McLean-Chandler Na-Ar), so they are split by element into
three files, each one convention; `tools/basis-vendor` refuses them as one
H-Ar file. def2-TZVPP and def2-QZVP are vendored all-electron through Kr and
stop there: their Rb-Rn basis is valence-only with the def2 ECP, and a pair
needs its own Rb-Rn valence export, which this retrieval did not include, so
they are not paired with the def2-SVP/TZVP ECP files. As before, nothing was
filled in from another source.

Every number equals the export bitwise, and RHF energies in these files agree
with PySCF 2.13 given the same numbers (see `manifest.toml`). The same
BSD-3-Clause repository notice ([LICENSE.BSE](LICENSE.BSE)) covers this
retrieval.

## Provenance and native conversion

Each `.qbas` header retains the basis name, upstream data version/revision and
retrieval date, original scientific references and a native content hash.
`manifest.toml` indexes these records. Its `upstream_hash` values are hashes of
the parsed Qemicore representation, **not** hashes of upstream download bytes;
they establish consistency, not authenticity or legal clearance.

The existing `tools/basis-vendor` converter re-expresses the JSON as native
text, expands shared-exponent SP shells into separate shells, preserves the
source's harmonic convention and serializes floating-point values for exact
round trips. It does not regenerate or refit basis parameters. This notice
repair changes no `.qbas` numbers, header, hash, schema or scientific method.

For the database and curation project, see Pritchard et al., *A New Basis Set
Exchange: An Open, Up-to-date Resource for the Molecular Sciences Community*,
[J. Chem. Inf. Model. 59, 4814–4820 (2019)](https://doi.org/10.1021/acs.jcim.9b00725).
The individual basis references in the files remain necessary scientific
attribution; the database reference is not a substitute for them.
