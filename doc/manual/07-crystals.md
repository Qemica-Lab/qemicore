# Crystals and periodic structure

This chapter covers periodic structure in Qemicore: the `qemicore-pbc` crate
and the `cell` block of a job. It describes the classical point-charge `EWALD`
job (`cell.periodic`, `cell.charges_e`, `cell.ewald`), the `Crystal` structure
type and its POSCAR and CIF readers (`mol.format`), regular k meshes
(`cell.kmesh`), the bulk, slab and wire Ewald sums, the bundled
pseudopotential data, and the structural symmetry diagnostics
(`cell.symmetry`, `cell.automatic_symmetry`) with the Rust building blocks
beneath them.

Read "Point-charge jobs, plans and containers" first for what a job accepts
and returns. The symmetry material is the second half of the chapter: the job
blocks come first, the library API after, ordered from the cell-preserving
search through cell reduction and the Hall and Wyckoff references to the
noisy-structure pipeline. Periodic electronic-structure methods on a cell are
in [Periodic methods](08-periodic-methods.md).

**Contents**

- [Point-charge jobs, plans and containers](#point-charge-jobs-plans-and-containers)
  - [Structure input, charges and boundary selection](#structure-input-charges-and-boundary-selection)
  - [Slab and wire jobs](#slab-and-wire-jobs)
  - [Symmetry blocks require three periodic axes](#symmetry-blocks-require-three-periodic-axes)
  - [Accepted tasks and job identity](#accepted-tasks-and-job-identity)
  - [Result fields](#result-fields)
  - [Uncertainty reporting and the truncation bound](#uncertainty-reporting-and-the-truncation-bound)
  - [Planning, limits and cache reuse](#planning-limits-and-cache-reuse)
  - [What remains open](#what-remains-open)
- [Periodic structure API](#periodic-structure-api)
- [Structure import](#structure-import)
  - [POSCAR import](#poscar-import)
  - [CIF import](#cif-import)
- [Regular k meshes](#regular-k-meshes)
  - [k meshes in periodic jobs](#k-meshes-in-periodic-jobs)
  - [Mesh construction and symmetry reduction (Rust API)](#mesh-construction-and-symmetry-reduction-rust-api)
- [Ewald point-charge sums](#ewald-point-charge-sums)
  - [Bulk sum: energy, forces and stress](#bulk-sum-energy-forces-and-stress)
  - [Energy truncation bound of the bulk sum](#energy-truncation-bound-of-the-bulk-sum)
  - [Slab sum: two periodic axes, vacuum along the normal](#slab-sum-two-periodic-axes-vacuum-along-the-normal)
  - [Wire sum: one periodic axis, vacuum all around it](#wire-sum-one-periodic-axis-vacuum-all-around-it)
- [Pseudopotential data and offline vendoring](#pseudopotential-data-and-offline-vendoring)
- [Symmetry diagnostics in periodic jobs](#symmetry-diagnostics-in-periodic-jobs)
  - [Operation search and primitive-cell diagnostics](#operation-search-and-primitive-cell-diagnostics)
  - [Conventional-cell diagnostics](#conventional-cell-diagnostics)
  - [Hall and Wyckoff assignment](#hall-and-wyckoff-assignment)
  - [Fitting to a supplied Hall reference](#fitting-to-a-supplied-hall-reference)
  - [Automatic symmetry diagnostics](#automatic-symmetry-diagnostics)
- [Cell-preserving symmetry search](#cell-preserving-symmetry-search)
  - [Point-group classification](#point-group-classification)
  - [Operation search in the input cell](#operation-search-in-the-input-cell)
- [Cell reduction and conventional cells](#cell-reduction-and-conventional-cells)
  - [Primitive-cell reduction](#primitive-cell-reduction)
  - [Niggli lattice reduction](#niggli-lattice-reduction)
  - [Site-preserving reduced crystal representation](#site-preserving-reduced-crystal-representation)
  - [Conventional lattice-basis selection](#conventional-lattice-basis-selection)
  - [Conventional motif and affine-group transport](#conventional-motif-and-affine-group-transport)
- [Hall and Wyckoff references](#hall-and-wyckoff-references)
  - [Same-basis origin matching](#same-basis-origin-matching)
  - [Embedded Hall reference catalogue](#embedded-hall-reference-catalogue)
  - [Same-basis Hall reference matching](#same-basis-hall-reference-matching)
  - [Wyckoff reference lookup](#wyckoff-reference-lookup)
  - [Reference-frame Wyckoff point classification](#reference-frame-wyckoff-point-classification)
  - [Minimal independent reference-point parameters](#minimal-independent-reference-point-parameters)
  - [Physical Hall and Wyckoff assignment of a conventional crystal](#physical-hall-and-wyckoff-assignment-of-a-conventional-crystal)
- [Noisy structures: candidate actions and translation frames](#noisy-structures-candidate-actions-and-translation-frames)
  - [Exact translation recovery for lifted site actions](#exact-translation-recovery-for-lifted-site-actions)
  - [Guarded candidates for noisy symmetry search](#guarded-candidates-for-noisy-symmetry-search)
  - [Anchored site/image candidates](#anchored-siteimage-candidates)
  - [Compatible anchored action groups](#compatible-anchored-action-groups)
  - [Pure-translation candidate discovery](#pure-translation-candidate-discovery)
  - [Exact translation-subgroup frames](#exact-translation-subgroup-frames)
  - [Source-bound translation-frame families](#source-bound-translation-frame-families)
  - [Guarded supplied-primitive action search](#guarded-supplied-primitive-action-search)
  - [Source-bound primitive-search families](#source-bound-primitive-search-families)
- [Noisy structures: fitting](#noisy-structures-fitting)
  - [Explicit-reference-frame lattice and site fitting](#explicit-reference-frame-lattice-and-site-fitting)
  - [Bounded joint metric/site/origin fitting](#bounded-joint-metricsiteorigin-fitting)
  - [Typed bounded fitting attempts](#typed-bounded-fitting-attempts)
  - [Source-relative supplied primitive fitting](#source-relative-supplied-primitive-fitting)
  - [Typed source-relative primitive attempts](#typed-source-relative-primitive-attempts)
  - [All-candidate source-relative fitting](#all-candidate-source-relative-fitting)
  - [Joint fitting with original-source variables](#joint-fitting-with-original-source-variables)
  - [Complete original-source fitting families](#complete-original-source-fitting-families)
  - [Validate a stored source against a target representation](#validate-a-stored-source-against-a-target-representation)
  - [Complete-family donor-target evidence](#complete-family-donor-target-evidence)
- [Noisy structures: exact comparison of candidate groups](#noisy-structures-exact-comparison-of-candidate-groups)
  - [Exact rational origin matching](#exact-rational-origin-matching)
  - [Directional exact-origin inclusion](#directional-exact-origin-inclusion)
  - [Source-bound affine canonical representation](#source-bound-affine-canonical-representation)
  - [Source-bound cross-frame affine comparison](#source-bound-cross-frame-affine-comparison)
  - [Exact cross-frame infinite-group containment](#exact-cross-frame-infinite-group-containment)
  - [Exact original-source site constraints](#exact-original-source-site-constraints)
  - [Full-rank source-site projection in a working frame](#full-rank-source-site-projection-in-a-working-frame)
- [Noisy structures: selection and automatic orchestration](#noisy-structures-selection-and-automatic-orchestration)
  - [Witness-backed candidate selection](#witness-backed-candidate-selection)
  - [Automatic symmetry orchestration](#automatic-symmetry-orchestration)

## Point-charge jobs, plans and containers

The ordinary `JobSpec`/`CalcResult` and `qemicore plan`/`qemicore run` paths now
support the native finite Ewald sum of [Bulk sum: energy, forces and stress](#bulk-sum-energy-forces-and-stress). This is an explicit classical
point-charge model, not a periodic electronic-structure engine. Molecular HF/DFT
engines refuse periodic input instead of discarding the lattice. The bounded
CIF/POSCAR readers are reached through `mol.format`, with cell geometry supplied
by that text rather than a second, potentially conflicting copy of the lattice.

For example, this synthetic two-site cell uses Angstrom in POSCAR and atomic
units in the typed Ewald settings. It is not a model of the electronic energy
or experimental crystal structure of sodium chloride:

```json
{
  "mol": {
    "format": "poscar",
    "geom": "synthetic\n1\n2 0 0\n0 2 0\n0 0 2\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n"
  },
  "method": {"method": "EWALD", "basis": "none"},
  "cell": {
    "periodic": [true, true, true],
    "charges_e": [1, -1],
    "ewald": {
      "screening_length_bohr": 1,
      "real_cutoff_bohr": 6,
      "reciprocal_cutoff_hartree": 12,
      "charge_policy": "require_neutral",
      "max_real_trials": 1000000,
      "max_reciprocal_trials": 1000000
    }
  }
}
```

Run `qemicore plan --request job.json`, then
`qemicore run --request job.json --output result.json --report report.md`.
The same canonical schema reads/writes TOML and the existing SQLite campaign
container. No new command family, executable, database lookup, download or script
is required. `capabilities.periodic` names the supported methods/formats, and
its `electronic_engine_scope` states that the EWALD method runs no electronic
structure.

### Structure input, charges and boundary selection

For CIF, set `mol.format = "cif"` and supply a positive finite
`cell.cif_tolerance_bohr`; optionally select `cell.cif_block` without `data_`.
These CIF-only controls are refused for POSCAR. Charges must be supplied for
**every expanded site in result order**, not merely each asymmetric source row.
`mol.charge` and `mol.mult` retain their default placeholders (`0`, `1`); nondefault
electronic charge/spin is refused. The native Ewald routine validates exact
neutrality unless `uniform_background` is explicitly requested. `cell.periodic`
selects the boundary: three periodic axes run the bulk sum, exactly two run the
slab sum of [Slab sum: two periodic axes, vacuum along the normal](#slab-sum-two-periodic-axes-vacuum-along-the-normal) and exactly one the wire sum of [Wire sum: one periodic axis, vacuum all around it](#wire-sum-one-periodic-axis-vacuum-all-around-it), both of which
accept `require_neutral` only and report no stress. A cell with no periodic axis
is refused with a message naming the three supported boundaries, even though the
native structure readers also accept caller-declared isolated cells.

### Slab and wire jobs

A slab job differs from the bulk example only in its flags and geometry. This
flat checkerboard sheet returns the exact square-lattice Madelung energy,
`-1.6155426267128 / d` Hartree with `d = sqrt(2)` Angstrom in Bohr:

```json
{
  "mol": {
    "format": "poscar",
    "geom": "sheet\n1\n2 0 0\n0 2 0\n0.3 -0.2 9\nNa Cl\n1 1\nDirect\n0 0 .5\n.5 .5 .5\n"
  },
  "method": {"method": "EWALD", "basis": "none"},
  "cell": {
    "periodic": [true, true, false],
    "charges_e": [1, -1],
    "ewald": {
      "screening_length_bohr": 1.5,
      "real_cutoff_bohr": 14,
      "reciprocal_cutoff_hartree": 100,
      "charge_policy": "require_neutral",
      "max_real_trials": 1000000,
      "max_reciprocal_trials": 1000000
    }
  }
}
```

Its result has `cell.ewald.boundary = "2d_vacuum"`, `cell.ewald.schema =
"ewald/0.2"`, three-component forces and no `cell.ewald.stress`. The plan
rationale and the report name the boundary, and the report adds a
"Point-charge slab sum" section. `capabilities.periodic.ewald_boundaries` lists
every boundary with its charge policies and outputs, and states that the
method-level `included_point_charge_outputs` and `stress_*` entries describe the
bulk boundary only. A cached slab result is
reused only if its document carries the slab boundary and schema and no stress
block; a cached bulk result still requires its current stress block.

A wire job has one periodic flag. This alternating chain, one Angstrom between
neighbours, returns the Madelung energy of the linear chain, `-2 ln 2 / d`
Hartree with `d = 1` Angstrom in Bohr:

```json
{
  "mol": {
    "format": "poscar",
    "geom": "chain\n1\n2 0 0\n0.3 5 0\n-0.2 0.4 7\nNa Cl\n1 1\nDirect\n0 .3 .2\n.5 .3 .2\n"
  },
  "method": {"method": "EWALD", "basis": "none"},
  "cell": {
    "periodic": [true, false, false],
    "charges_e": [1, -1],
    "ewald": {
      "screening_length_bohr": 1.5,
      "real_cutoff_bohr": 14,
      "reciprocal_cutoff_hartree": 60,
      "charge_policy": "require_neutral",
      "max_real_trials": 1000000,
      "max_reciprocal_trials": 1000000
    }
  }
}
```

Its result has `cell.ewald.boundary = "1d_vacuum"`, `cell.ewald.schema =
"ewald/0.3"`, three-component forces, no `cell.ewald.stress` and no
`cell.ewald_truncation_bound`. The plan rationale and the report name the
boundary, and the report adds a "Point-charge wire sum" section.
`capabilities.periodic.ewald_boundaries.supported[2]` describes it, including
the argument range of its reciprocal kernel (`reciprocal_kernel.argument_min`,
`argument_max`). A screening length and reciprocal cutoff that put an included
wavevector outside that range are refused by `plan` and `run` with the same
`INVALID_INPUT` error ([Wire sum: one periodic axis, vacuum all around it](#wire-sum-one-periodic-axis-vacuum-all-around-it)). A cached wire result is reused only if its
document carries the wire boundary and schema, no stress block, no bound and no
budget term.

### Symmetry blocks require three periodic axes

`cell.symmetry` and `cell.automatic_symmetry` require three periodic axes. On a
slab, wire or isolated cell either block is refused during job resolution
(`INVALID_INPUT`, field `cell.symmetry` or `cell.automatic_symmetry`), with the
same error from `plan`, `run` and a cache lookup and before any search starts.
Primitive reduction, conventional cells, space-group assignment, fitting and the
automatic history are bulk-only. The plain detector is refused as well: it
admits only integer matrices in the supplied three-vector basis, so for the
sheet above it would report `-1` with the tilted third vector and `4/mmm` with
a perpendicular one, although the slab energy is the same. No layer-group
detection is implemented.

### Accepted tasks and job identity

`task.prop = "energy"` is the only task of an EWALD job; the native force array
is always retained with the Ewald result. `intent` and `experiment` are supported
as run provenance and do not fork identity. Basis must explicitly be `none`;
functional, solvent, correlation, SCF engine, target/budget, export, reaction-path,
nonzero RNG and unused task controls are refused. All finite-sum settings and
charges are explicit rather than guessed from atoms or method defaults.

`settings::canonical_spec` resolves both job families for plan/store/campaign
identity; the older `settings::resolve` is molecular-only and refuses periodic
requests. Method/format spelling and CIF block selection are normalized without
rewriting source text. Unset `JobSpec.cell` and `CalcResult.cell` fields are
elided, preserving legacy molecular JSON and identities. Native periodic runs
record `run.engine = "native-ewald"`; CIF/POSCAR source text still belongs in
the retained input job, not an external path.

### Result fields

The result's typed `cell` block holds the native crystal hash, ordered Bohr cell
vectors, periodic flags, fractional sites, source hash and format. CIF additionally
retains its selected block, validated operations, expanded-to-source row map,
source measurement uncertainties and omitted-tag names. `cell.ewald` retains
the complete native `ewald/0.1` (bulk), `ewald/0.2` (slab) or `ewald/0.3` (wire) document, including explicit charges/settings,
energy components, forces and work counts. Electronic SCF and nuclear-repulsion
fields are JSON null: arbitrary point charges are not nuclear charges. Completion
of the finite sum sets the diagnostic completed/converged flag; it does **not**
certify cutoff convergence. Runtime failures after resolution carry the canonical
run id and retain parsed cell provenance when available, with no partial Ewald
document when the sum fails.

### Uncertainty reporting and the truncation bound

Successful finite sums have status `warn` and warning
`EWALD_UNCERTAINTY_UNESTIMATED`; the warning message repeats the omission text.
For a bulk result whose bound the native code refused, the message continues
with `; ` and the refusal ("energy truncation bound refused: ..."), so such a
result says that a bound was attempted and why there is none. The omission
string in `unc.omitted` does not carry the reason.
A bulk result carries the bound of [Energy truncation bound of the bulk sum](#energy-truncation-bound-of-the-bulk-sum) in `cell.ewald_truncation_bound`
(`method`, `boundary`, `real_hartree`, `reciprocal_hartree`, `total_hartree`),
beside `cell.ewald` and never inside it, and `unc.terms` holds one term for it:
`kind = "numeric"`, `basis = "bound"`, `minus = plus = total_hartree`, with a
`source` naming the derivation. `unc.omitted` is then narrowed to what the term
does not cover: "Ewald floating-point error and force/stress truncation errors
are not estimated; point-charge energies exclude electronic structure". A slab
or wire result, and a bulk result whose bound is refused, has no
`cell.ewald_truncation_bound`, no term, and the omission "Ewald real/reciprocal
cutoff errors and floating-point error are not estimated; point-charge energies
exclude electronic structure". The report prints the bound in a "Point-charge
energy truncation bound" section and the term in the uncertainty table. It
prints that section only for a `3d_tin_foil` document whose bound names the
same boundary: a `cell.ewald_truncation_bound` block found beside any other
document was not written by this code, and the report names it as not reported
instead of presenting it as a bound on that energy.
`capabilities.periodic.ewald_boundaries.supported[].truncation_bound` says which
boundary carries it. Either way the budget is incomplete.
A budget with known missing terms returns unavailable (NaN)
totals and no confidence/dominant-term claim; the omission strings serialize
normally, without NaN-valued error terms. Reports print “not estimated,” not ±0.
SQLite indexes unavailable uncertainty as NULL; numerical accuracy/confidence
filters exclude it, and default queries sort unavailable uncertainty last.
Query JSON preserves unavailable energy/uncertainty as null and reads it back
as NaN, not zero. Existing budgets with no omission metadata retain their prior
behavior and wire representation.

### Planning, limits and cache reuse

Planning parses the same native structure and calls `ewald::work_plan`, which
validates controls, charges, wrapping and candidate ceilings without evaluating
the real/reciprocal sums. It reports no fictitious AO basis or calibrated timing
model. Pair collisions and cutoff convergence are not certified by planning.
`workflow::plan_with_ctx` provides caller-controlled periodic planning cancellation;
the legacy memory-limit-only `plan` entry remains available. The job boundary caps
source text at 1 MiB and explicit/expanded point-charge arrays at 4096 sites, in
addition to the stricter CIF limits of [CIF import](#cif-import). CIF block selection is limited to
1–75 bytes, and intent/experiment to 4096 bytes each. A conservative combined admission
ceiling covers workflow provenance and native scratch reservations; it is not an
RSS prediction. Cached periodic hits revalidate native input, cancellation and
admission, preserve cell provenance, and attach the current caller's intent and
memory limit. Current hits also require the versioned stress convention, finite
symmetric tensor and consistent pressure; older stress-free documents remain
readable and are recomputed on reuse. The truncation bound is recomputed from
the cell, charges and controls on every lookup, and a hit requires the stored
`cell.ewald_truncation_bound`, budget term and omission to be exactly what
those inputs give: a bulk result stored before the bound existed is readable
and recomputed, a slab result stored before it is unchanged and still a hit,
and a slab result carrying a bound or a rigorous term is not. The warning
message is not part of that comparison. The report renders the Cartesian stress
and configurational pressure with their sign, held-coordinate and cutoff
limitations. Failures are not cached.

### What remains open

This closes the standard container/dispatch connection for the implemented
point-charge engine, not the full periodic scope. Slab and
wire stress, slab and wire geometry diagnostics, a wire k mesh, cell
optimization, electronic stress, slab and wire truncation bounds, force/stress
truncation bounds, floating-point error bounds (and with them a complete
error budget),
broader CIF coverage and the cross-engine basis
representation trait remain open.

## Periodic structure API

`qemicore-pbc` supplies a native Rust structure representation, separate from the
molecular calculation stack. It does not perform periodic SCF and its documents
are not accepted as molecular `JobSpec` input or through `mol.format`.

```rust
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::{Crystal, Lattice, Site};

let ctx = Ctx::new();
let lattice = Lattice::new([
    [5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 20.0],
].map(|v| v.map(Length::angstrom)))?;
let crystal = Crystal::new(&ctx, lattice, [true, true, false], vec![
    Site { z: 14, fractional: [0.0, 0.0, 0.5] },
])?;
let json = crystal.to_json(&ctx)?;
let restored = Crystal::from_json(&ctx, &json)?;
assert_eq!(crystal.content_hash(&ctx)?, restored.content_hash(&ctx)?);
```

The example defines a slab-like representation only, not an electronic model.
Vectors are ordered `[a, b, c]`, each a Cartesian vector. Typed lengths convert
once to Bohr; fractional coordinates satisfy `r = f[0] a + f[1] b + f[2] c`.
`cartesian` and `fractional` convert without wrapping. `reciprocal_vectors`
includes `2π`, so `a_i · b_j = 2π δ_ij`; `volume_bohr3` is positive for either
handedness. The input basis is never reordered or reduced.

All three vectors must form a finite, nondegenerate cell, even for a slab, wire
or fully nonperiodic structure. Vector norms must lie in `1e-6..=1e6` Bohr and
the absolute determinant of their unit directions must exceed `1e-12`. These
are numerical-domain guards, not crystallographic or electronic accuracy claims.
Conversions reject nonfinite inputs and unrepresentable results. Sites must be
nonempty and use supported H–Rn atomic numbers; no charge, spin or basis is inferred.

Periodicity flags refer to lattice directions, not Cartesian axes.
`Crystal::wrapped` copies sites into `[0, 1)` on periodic axes only, preserving
nonperiodic coordinates and site order. It is not a minimum-image distance
algorithm: in a skew cell the nearest Cartesian image can be outside this
representative cell. Periodic fractional magnitudes at least `2^52` are refused
by wrapping because floating-point storage has lost subcell precision.
`cartesian_atoms` returns the stored, possibly unwrapped positions, without
replication or conversion to a validated electronic molecule.

The native JSON document has required fields `schema: "crystal/0.1"`,
`vectors_bohr`, `periodic` and `sites` (each with `z` and `fractional`). Reading
validates the schema, lattice and sites; unknown additive fields are ignored.
Canonical hashing uses the common hash implementation and normalizes signed
zero, but preserves site order, basis-vector order, flags and unwrapped
coordinates. This is representation identity, not an equivalence test under
rotations, translations, permutations or supercell transformations.

Variable-sized operations require a `Ctx`, admit temporary memory and check
cancellation; ownership of returned data passes to the caller when admission
is released. Construction consumes the caller's site vector without cloning.
The crate reuses existing native workspace dependencies and requires no external
chemistry engine, service, runtime data download or new script. Broader CIF coverage,
universal basis-setting coverage for space-group assignment,
periodic field jobs and basis-trait generalization remain open. Native Hall/Wyckoff assignment and its opt-in job adapter
are described in §[Physical Hall and Wyckoff assignment of a conventional crystal](#physical-hall-and-wyckoff-assignment-of-a-conventional-crystal)–4.17.14. Native
point-charge job/result/container integration is described in [Point-charge jobs, plans and containers](#point-charge-jobs-plans-and-containers); offline
pseudopotential data and tooling are described in [Pseudopotential data and offline vendoring](#pseudopotential-data-and-offline-vendoring).

## Structure import

Both readers take caller-supplied text and return a `Crystal`. Jobs reach them
through `mol.format`.

### POSCAR import

`qemicore_pbc::poscar::parse(&ctx, text, periodic)` reads a bounded structure-only
POSCAR subset into `Crystal`. It reads text supplied by the caller, never opens
POTCAR or another file, and does not invoke VASP. Explicit H–Rn element symbols
are authoritative for this import; it does not verify the species of a VASP run.

```rust
use qemicore_common::ctx::Ctx;
use qemicore_pbc::poscar;

let text = "silicon\n1\n5 0 0\n0 5 0\n0 0 5\nSi\n1\nDirect\n0 0 0\n";
let ctx = Ctx::new();
let crystal = poscar::parse(&ctx, text, [true; 3])?;
let native_json = crystal.to_json(&ctx)?;
```

The caller supplies the periodic lattice axes explicitly, including for slabs
and wires; vacuum spacing is not used to guess them. Site order, left-handed
bases and unwrapped fractional coordinates are retained. The first free comment
and empty species groups are excluded from crystal identity. `crystal/0.1`
serialization/hashing then works exactly as for a directly constructed crystal.
Equivalent direct/Cartesian source coordinates can acquire different low bits
during conversion; the hash preserves these representation differences.

Following the [official POSCAR scaling conventions](https://vasp.at/wiki/POSCAR),
the reader accepts one positive overall scale, one negative target volume in Å³,
or three positive scales applied to Cartesian x/y/z components. Cartesian site
coordinates receive the same scaling as cell components before conversion to
Bohr; direct coordinates remain fractional. Negative-volume scaling normalizes
the raw cell before computing its determinant. The resulting lattice must satisfy
the existing numerical-domain guards; unrepresentable effective scales are refused.

Accepted mode words are `Direct`/`D`, `Cartesian`/`C` and `Kartesian`/`K`, ignoring
case. An unknown mode is an error, not an implicit direct-coordinate fallback.
Finite decimal/scientific numbers include `D`/`d` exponents. Counts must be
nonnegative integers, one per symbol, with a nonzero total and exactly that many
three-component position records. CRLF and trailing blank lines are accepted;
blank records inside the structure and inline extra columns/comments are refused.

Species-less legacy files, decorated labels such as `Si_pv` or `Si1`, unsupported
elements, selective dynamics (even all-`T` flags), velocities, predictor/corrector
records and extra atoms are refused. This avoids silently losing constraints or
restart state. Errors locate malformed records by source line. Parsing admits
input scratch and declared site storage before allocation and checks cancellation
per record/site; returned data becomes caller-owned after admission is released.
There is no POSCAR writer, and the reader runs no periodic electronic calculation.
Native CIF import is described in [CIF import](#cif-import); explicit point-charge jobs now reach
both readers through `mol.format` and the standard CLI/containers ([Point-charge jobs, plans and containers](#point-charge-jobs-plans-and-containers)).

### CIF import

`qemicore_pbc::cif::parse(&ctx, text, periodic, tolerance)` imports one CIF 1.1
data block. `parse_block` selects a block by case-insensitive name without the
`data_` prefix; all blocks are syntax-checked, but only the selected one is
interpreted as geometry. Both functions operate on caller-supplied text, without
opening files, contacting services or invoking external engines/databases.

The reader follows the [IUCr CIF 1.1 syntax](https://www.iucr.org/what-we-do/digital-standards/cif/cif1/file-syntax):
case-insensitive tags/control words, complete loop rows, 2048-character lines,
75-character tags/block names, comments, quoted values
and semicolon text fields. Numeric geometry requires unquoted finite numbers;
`?`, `.`, quoted numerals, nonfinite values and nonzero underflow are refused.
Standard uncertainties such as `4.000(12)` and `1.25e-1(2)` are retained in the
source tag's units, including the zero-based coordinate row. Exponents precede
parenthesized uncertainty digits. These are reported source measurements, not
propagated uncertainty on expanded coordinates or a certified geometry error.

Required cell tags are `_cell_length_a/b/c` (Angstrom) and
`_cell_angle_alpha/beta/gamma` (degrees). `Lattice::from_parameters` also exposes
the construction directly with typed `Length` and `Angle` inputs. The conventional
right-handed setting places a along +x, b in the xy plane with positive y, and c
at positive z. It refuses nonpositive lengths and impossible/degenerate metrics;
it does not reduce or standardize the crystallographic cell.

Sites require `_atom_site_type_symbol` and `_atom_site_fract_x/y/z` in the same
loop (single-site scalar records also work). Only plain H–Rn symbols are accepted;
labels and ionic/decorated type strings are not used to infer elements or charges.
Occupancy may be absent (the [CIF core default is one](https://it.iucr.org/Ga/ch4o1v0001/Iatom_site_occupancy.html))
or explicitly exact one. Partial/unknown occupancy and nonzero occupancy uncertainty
are refused, as are disorder/calculation flags, Cartesian sites/transformations,
modulation/magnetic fields and unrecognized atom-site fields. Labels and thermal
displacement fields may be omitted but are named in the import report.

Symmetry comes from `_space_group_symop_operation_xyz` or its legacy alias
`_symmetry_equiv_pos_as_xyz`. Listed operations allow signed sums of x/y/z and
decimal or integer-ratio translations, e.g. `-x,y+1/2,-z` or `-y,x-y,z`.
No expression evaluator is used. Both aliases, if present, must agree; duplicate
operations are collapsed modulo periodic translations. Without operations, an
explicit P1 IT-number, Hermann–Mauguin or Hall declaration is required and
contradictory declarations are refused. With operations, space-group names/numbers
are unverified, omitted annotations: no international type assignment is claimed.

Expansion preserves source-site order and operation-list order, wrapping only
caller-periodic axes. Special positions are deduplicated within each source orbit
using the explicit Cartesian length tolerance. Overlap between distinct source
rows is refused, even for the same element: supply asymmetric sites, not redundant
full-cell rows. The resulting group must contain identity, preserve the cell
metric and sites bijectively, and close under composition. Tolerance must resolve
unique periodic images (`tol * dual-vector norm < 0.25`); no general minimum-image
search or coordinate symmetrization is implied.

The returned `Import` exposes the expanded `Crystal`, selected block, complete
source-text hash, validated operations, source-row mapping, measurement uncertainties
and sorted omitted-tag names. Retain the source text to preserve metadata values;
neither the import report nor `crystal/0.1` is a full archival CIF document.
Different source formatting changes source identity, not necessarily crystal identity.
The report has no standalone serialization schema in this slice; the crystal uses
its existing context-aware JSON/hash API and feeds native k meshes/Ewald directly.

Limits are 1 MiB source, 384 listed operations, 1024 bytes per affine expression,
512 expansion candidates (source rows times unique operations), and 8 million
operation/candidate-pair checks. These conservative pre-expansion ceilings may
refuse a small special-position output. Large input/work storage is admitted
before allocation under the shared small-allocation exemption, with cancellation
checks throughout; returned storage becomes caller-owned when admission releases.
Malformed input and exhausted limits never return a partial crystal. CIF 2.0,
save frames, disorder, broader species/coordinate formats and CIF writing
remain open. Native point-charge `mol.format`/CLI/
job/result/container integration is described in [Point-charge jobs, plans and containers](#point-charge-jobs-plans-and-containers).

## Regular k meshes

The job block comes first; the mesh construction and symmetry-reduction API it
calls follows.

### k meshes in periodic jobs

An EWALD job may add a `cell.kmesh` block. It builds the regular reciprocal
mesh of [Mesh construction and symmetry reduction (Rust API)](#mesh-construction-and-symmetry-reduction-rust-api) for the calculation cell and reduces it by the structural
operations the native search of [Cell-preserving symmetry search](#cell-preserving-symmetry-search) finds in that cell. It is a geometry
diagnostic: nothing is sampled on the mesh, no k-point convergence is implied,
and the Ewald cell, charges, energy, forces and stress are those of the same
job without the block.
[`examples/periodic-kmesh.toml`](../examples/periodic-kmesh.toml) is a complete
request: rock salt in its face-centred cubic primitive cell with a 4 x 4 x 4
Gamma-centred mesh, whose 64 points reduce to the 8 special points of the fcc
lattice.

```toml
[cell.kmesh]
divisions = [4, 4, 4]
centering = "gamma"            # or "monkhorst_pack"
half_shift = [false, false, false]
time_reversal = false
tolerance_bohr = 1e-7
max_vector_trials = 1000000
max_rotation_trials = 1000000
max_site_tests = 100000
```

Every control except `half_shift` is required; there is no default sampling
density, tolerance or work ceiling. `time_reversal = true` is the caller's
assertion that the eventual observable permits `k -> -k`; the structure alone
cannot establish it, and `false` leaves the mesh unreduced by it. The full mesh
is limited to 262144 points (64 cubed). Without the block, request
serialization, job identity and results are unchanged; with it, every control
is part of the job identity.

Centering and half shifts can spell one mesh in two ways. An axis is offset by
half a grid step exactly when Monkhorst-Pack centering with an even count and
its half shift disagree, so an odd Monkhorst-Pack mesh is the Gamma-centred
one, an even Monkhorst-Pack mesh with every half shift set is the unshifted
Gamma-centred one, and an even Gamma-centred mesh with every half shift set is
the Monkhorst-Pack one. Job resolution keeps a single spelling per point set:
`gamma` without shifts when no axis is offset, `monkhorst_pack` without shifts
when exactly the even axes are, and otherwise `gamma` with the offsets as
explicit half shifts. Equivalent requests are therefore one job, with one run
id, one cache key and one `mesh_hash`, and the result's `settings` and the
report show the resolved spelling, which can differ from the one written. The
native `kmesh/0.1` document itself still identifies a mesh by the spelling it
is given; the job always gives it the resolved one.

The result's `cell.kmesh` records the convention
`native-periodic-kmesh-diagnostics/1`, the settings, the calculation-cell hash,
the number of full-mesh points and of detected operations, the search counts,
and every irreducible representative with its reciprocal fractional coordinates
in `[0,1)`, exact multiplicity and weight. Representatives are ordered by the
lowest full-grid address of their orbit. `mesh_hash` is the identity of the
complete native `kmesh/0.1` document, including the validated operations and
the full-to-irreducible map. The map itself is stored in the result only for
meshes of at most 4096 points (16 cubed); above that it is covered by the hash
alone, and `full_to_irreducible_limit` states the cap. The list of
representatives has no cap: every irreducible point is stored. A mesh that no
operation reduces therefore stores every point, and the largest one, 262144
points on a cell with the identity alone, writes about 50 MB of result JSON;
the report embeds the same payload and is as large. The report adds a
"Reciprocal mesh diagnostic" section with at most the first 32 representatives.

The reduction is relative to the operations found in the supplied cell basis. A
nonprimitive input lattice can hide rotations, and the result is then
irreducible only with respect to the smaller group. A mesh or shift that the
detected group does not preserve is refused by the run (`INVALID_INPUT`, field
`kmesh.symmetry`), never reduced by a smaller group. An even Monkhorst-Pack
mesh on the fcc primitive cell is such a case, because a fourfold rotation moves
its half-step offset off the grid; the Gamma-centred mesh, or the same mesh with
all three half shifts set, is accepted. For that cell the Gamma-centred meshes
with 2, 4 and 8 subdivisions have 3, 8 and 29 irreducible points.

Three periodic axes or exactly two are accepted. On a slab the open axis takes
one unshifted subdivision, so the mesh is `n x m x 1` along the periodic vectors
in whichever positions the flags put them, and every representative has a zero
component along the open vector. The open lattice vector must also be
perpendicular to both periodic vectors, to relative `1e-12` of the product of
their lengths. This is a limit of the search, not of the slab sum: the search
admits only integer matrices in the supplied three-vector basis, so with a
tilted open vector it finds fewer in-plane operations, and the reduction would
follow a vector that no slab quantity depends on. A tilted slab is refused
(`INVALID_INPUT`, field `cell.kmesh`) by `plan`, `run` and a cache lookup once
the cell has been read; the slab job without the block still runs. With a
perpendicular open vector the search finds every operation of the slab that
preserves the supplied in-plane cell, with the same caveat as in bulk: a
nonprimitive in-plane cell can hide rotations. The group is that of the slab,
not of the crystal obtained by stacking the cell along the open vector. Four
atoms on a fourfold helix about the normal of a square cell have 8 operations
when the third axis is periodic, where the screw axis closes, and a `4 x 4 x 1`
Gamma-centred mesh then has 6 irreducible points; as a slab the same cell has 2
operations and the same mesh has 10. For the
checkerboard sheet of the slab example with the third vector `0 0 9`, the
search finds 16 operations and a Gamma-centred `4 x 4 x 1` mesh has 6
irreducible points. A hexagonal boron-nitride sheet has 12 operations and a
Gamma-centred `3 x 3 x 1` mesh 4 irreducible points, 3 once time reversal is
asserted; an even Monkhorst-Pack mesh on a hexagonal sheet is refused as
incompatible, like the fcc case above. Wires and isolated cells, a subdivided or shifted open
axis, an oversized mesh and non-positive controls are refused during job
resolution, with the same error from `plan`, `run`, a cache lookup and the job
identity. `cell.symmetry` and `cell.automatic_symmetry` remain bulk-only and
may be requested beside the mesh on a bulk cell. PERIODIC-BADER jobs refuse the
block.

Planning builds the requested mesh under the identity alone, which applies the
native subdivision, shift and unique-image tolerance checks, and admits the
search ceiling, the quadratic site workspace and the per-point mesh storage. It
does not run the symmetry search, so search exhaustion and mesh incompatibility
are failures of the run, which then carries no partial mesh and no Ewald
document. The run and a cache lookup repeat the planning check before any
search, and reduce the mesh before the automatic history of
`cell.automatic_symmetry` is computed, so a mesh refusal is not preceded by
that work. Admission is a ceiling, not a forecast: it charges 64 bytes per
vector trial of the requested ceiling and about 2.7 kB per full-mesh point,
most of it the native reservation for hashing the mesh document. A cache lookup
recomputes the mesh and compares the stored block before reuse.

`capabilities.periodic.kmesh` lists the request and result paths, both limits,
the spelling rule, the uncapped representative list, the accepted boundaries
and each refusal text. `capabilities.periodic.pseudopotentials`
lists the bundled pseudopotential registry of [Pseudopotential data and offline vendoring](#pseudopotential-data-and-offline-vendoring): the `.qpp` format
identifier, the collection, the 18 symbols, the data licence and, per element,
the recorded native hash and upstream source hash from the embedded manifest.
By default a plane-wave job ([Plane-wave DFT jobs](08-periodic-methods.md#plane-wave-dft-jobs)) takes the bundled standard
one of each element in its cell, through the library loader;
`cell.plane_wave.pseudopotentials` opts into the semicore and
refitted-model-core sets.

### Mesh construction and symmetry reduction (Rust API)

`qemicore_pbc::kpoints::build` supplies native Γ-centered and Monkhorst–Pack grids,
optional additional half-grid-step shifts, and weighted orbits under a supplied
complete crystal symmetry group. `build_detected` first runs the native operation
search described in [Cell-preserving symmetry search](#cell-preserving-symmetry-search); neither entry point runs periodic electronic
calculations. Grid conventions follow the
[regular-mesh definitions](https://vasp.at/wiki/KPOINTS): odd Monkhorst–Pack
subdivision counts give the same point set as Γ centering; even counts offset
each axis by half a grid step. An additional half shift toggles that offset.

```rust
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::kpoints::{self, Centering, MeshSpec};

let mesh = kpoints::build(&ctx, &crystal, MeshSpec {
    divisions: [4, 4, 4],
    centering: Centering::MonkhorstPack,
    half_shift: [false; 3],
}, &[], false, Length::bohr(1e-7))?;
let json = mesh.to_json(&ctx)?;
```

An empty operation list means identity only. Full grid addresses are ordered
lexicographically with the third axis fastest. Representatives are the lowest
full-grid index in each orbit; their reciprocal fractional coordinates lie in
`[0,1)`, not necessarily the geometric first Brillouin zone. Use the lattice's
`2π` reciprocal vectors to obtain Cartesian wave vectors in inverse Bohr.
Each representative retains its exact integer multiplicity and the rounded
weight `multiplicity / full_count`; no spin factor is included. The complete
`full_to_irreducible` map permits expansion back to the original grid.

`symmetry::Operation` means `f' = W f + t` in direct fractional coordinates.
Before reduction, each integer matrix must be unimodular, preserve the cell
metric to relative `1e-10`, and not mix periodic/nonperiodic axes. Every operation
must map atoms bijectively onto the same elements within the supplied typed
distance tolerance. Matching uses augmenting paths rather than greedy nearest
neighbors. The complete supplied group must contain identity (translations
compared modulo periodic axes to `1e-12` in fractional coordinates) and be
closed under composition. A product of two listed operations must meet a listed
operation with the same rotation and a translation within three times the site
tolerance — as a fractional displacement, three times the tolerance times each
dual-vector norm, and never less than `1e-12`. Each listed operation carries
every site onto a site within the tolerance, so a product does within twice it
and three is the most its translation can be from the listed one's; the
unique-image guard keeps two listed operations with one rotation further apart.
(Until 2026-12-04 closure was held to `1e-12`, which refused every structure
whose screw or glide translation was read from rounded coordinates: α-quartz
with its thirds written to ten digits composes two screw operations to a
translation `3e-11` from the third.) A generator-only list is refused. Group
validation checks every operation independently, so composed rotations cannot
bypass site checks.

Reciprocal coordinates transform by `W^{-T}`; translations do not move a k point.
Mesh membership and orbit merging use exact integer arithmetic, not coordinate
rounding. Every supplied rotation must preserve the chosen grid and shift;
incompatible meshes are refused, not silently reduced with a different group.
The result is irreducible with respect to the supplied group, which may be a
proper subgroup of the crystal's symmetry. The `time_reversal` argument explicitly
permits `k -> -k`; a crystal structure alone cannot establish that an eventual
magnetic state or observable permits this reduction. Users must leave it false
unless that additional physical symmetry is justified.

Each dimension is `1..=1_000_000`; nonperiodic directions require one unshifted
point. Validation currently admits at most 384 supplied operations, matrix entries
of magnitude at most 1024, and positive finite site tolerances satisfying
`tolerance * dual_vector_norm < 0.25` on periodic axes. This last bound guarantees
a unique nearby periodic image for tolerance matching even in a skew cell; it
does not implement general minimum-image distances. Unknown electronic/magnetic
symmetries, space-group type assignment, arbitrary real mesh shifts,
generalized generating grids and k-paths remain open. EWALD jobs reach the
mesh as the geometry diagnostic `cell.kmesh` of [k meshes in periodic jobs](#k-meshes-in-periodic-jobs); the plane-wave and
Gaussian Bloch engines build their sampling meshes through the same entry.

Variable work takes a `Ctx`, admits memory before allocation and checks cancellation.
The `kmesh/0.1` JSON/hash includes the crystal hash, requested grid, time-reversal
choice, tolerance, canonical validated operations, representatives and full map.
Operation ordering or duplicate
operations do not affect output identity. Returned storage is caller-owned after
temporary reservations are released. These utilities do not estimate k-point
integration error or certify convergence of a sampled physical observable.
Reproduction requires the crystal identified by `crystal_hash`; its coordinates
are not embedded in the mesh document.

## Ewald point-charge sums

`ewald::compute` is the engine behind the `EWALD` job. The crystal's periodic
flags select the bulk, slab or wire sum.

### Bulk sum: energy, forces and stress

`ewald::compute(&ctx, &crystal, &charges, settings)` evaluates the 3D conducting
(tin-foil) Ewald sum for explicit `Charge::elementary(value)` inputs, one per
site. Atomic numbers do not imply charges, oxidation states or an electronic
Hamiltonian. The crystal's periodic flags select the boundary and nothing else
does: `[true, true, true]` selects this bulk sum, exactly two periodic axes select
the slab sum of [Slab sum: two periodic axes, vacuum along the normal](#slab-sum-two-periodic-axes-vacuum-along-the-normal), exactly one selects the wire sum of [Wire sum: one periodic axis, vacuum all around it](#wire-sum-one-periodic-axis-vacuum-all-around-it), and a cell
with no periodic axis is refused, not silently treated as bulk.
`ewald::boundary(periodic)` reports the choice.

`Settings` requires a typed screening length `s = 1/alpha`, a real-space distance
cutoff, a reciprocal kinetic cutoff `|G|²/2`, a charge policy and two work ceilings.
The energy components are the real erfc pair sum, reciprocal structure-factor
sum, Gaussian self correction `-sum(q_i²)/(s sqrt(pi))`, and, only for the explicit
`UniformBackground` policy, `-pi Q² s²/(2 V)`. `RequireNeutral` requires exactly
zero charge under the common deterministic sum; it does not round a residual
charge away. Both policies use tin-foil outer boundaries and omit a surface term.
The convention follows the [bulk Ewald construction](https://arxiv.org/abs/1709.07753)
and the [uniform-background Ewald appendix](https://doi.org/10.1103/PhysRevC.85.015807).

The reported Cartesian forces are in Hartree/Bohr, in input site order. They are
minus the position derivative of the finite sum at fixed lattice, charges and
settings, away from cutoff crossings. Self images and a uniform background exert
no position-dependent force. Real pairs update both sites consistently; all
energy/structure-factor/force accumulation uses the shared fixed-order reduction
primitives. The native erfc and screened radial kernels are scalar-generic, with
dual-derivative checks; this is not a full differentiable periodic driver.

`stress()` returns the configurational cell derivative as `Some` for the bulk
boundary (and `None` for a slab, [Slab sum: two periodic axes, vacuum along the normal](#slab-sum-two-periodic-axes-vacuum-along-the-normal), or a wire, [Wire sum: one periodic axis, vacuum all around it](#wire-sum-one-periodic-axis-vacuum-all-around-it)). With Cartesian
`F = I + strain`, transform each lattice vector by `F` and hold fractional sites,
charges and screening width fixed. The convention is
`sigma_ij = (1/V) dE/dF_ij`; positive stress is the positive energy derivative,
and configurational pressure is `-trace(sigma)/3`. Units are Hartree/Bohr^3.
Off-diagonal values are tensor components: varying both symmetric off-diagonal
strain entries together gives twice the corresponding derivative.

This differentiates the actual truncated real and reciprocal sums away from
cutoff crossings. Periodic self images have half weight in the real derivative.
For each reciprocal energy term `e_G`, its strain derivative is
`e_G * [(2/G^2 + s^2/2) G_i G_j - delta_ij]`: fractional structure-factor phases
stay fixed while `G` transforms by `F^-T`. The background derivative is
`-E_background delta_ij`; the fixed-width Gaussian self energy has zero cell
derivative. Explicit volume dependence matters, as discussed by
[Onegin, Demyanov and Levashov](https://arxiv.org/abs/2309.05427); the implementation
above is a direct derivative of Qemicore's finite-sum energy factors.
No kinetic, electronic, Pulay or surface contribution is implied. A converged
Coulomb sum obeys configurational `pressure = E/(3V)`; this is a validation limit,
not a replacement for the finite-cutoff derivative or an error certificate.

Dual-basis real-image boxes and direct-basis reciprocal boxes include all modes
within the specified spheres in skew cells. `max_real_trials` limits unordered
atom-pair/image-box candidates including self; `max_reciprocal_trials` limits
reciprocal-box/site pairs, each covering the structure-factor and force passes.
These conservative candidate counts and retained-term counts are returned in
`work()`. Exhaustion returns `UNSUPPORTED`, never an incomplete result. The
algorithm is a direct finite sum, not particle-mesh Ewald or a performance-tuned
large-system engine.

Screening and real-cutoff lengths must lie in `1e-6..=1e6` Bohr, reciprocal cutoff
in `(0,1e12]` Hartree, and charge magnitudes must not exceed `1e6` elementary
charges. Charges and controls must be finite. Image bounds above one million and
overflowed work counts are refused. Periodic pair distances below `1e-12` Bohr
are unresolved and refused, including duplicate sites. Large buffers and metadata
are admitted before allocation, using the shared small-allocation exemption;
cancellation is checked throughout. Returned storage is caller-owned after the
temporary reservations release.

`ewald/0.1` JSON/hash retains the crystal hash, explicit charges, boundary policy,
cutoff/work controls, energy components, forces and a versioned `stress` block.
Native result hashes include the additive block; job input identities are unchanged.
The source crystal must be
retained separately. Increasing both cutoffs and varying the screening length
can diagnose convergence; no cutoff, damping factor or finite-refinement change
is itself an error bound. The energy truncation of this bulk sum has a rigorous
bound of its own ([Energy truncation bound of the bulk sum](#energy-truncation-bound-of-the-bulk-sum)); force and stress truncation and floating-point error
have none. Cell optimization,
slab and wire stress, dielectric surface corrections, particle-mesh acceleration,
periodic electronic terms remain open. Native point-charge job/container integration
is described in [Point-charge jobs, plans and containers](#point-charge-jobs-plans-and-containers). No external
engine, special-function runtime, database, download or script is required.

### Energy truncation bound of the bulk sum

`ewald::truncation_bound(&ctx, &crystal, &charges, settings)` returns a rigorous
upper bound on the magnitude of the energy that the real and reciprocal cutoffs
of the bulk (`3d_tin_foil`) sum omit, for the inputs `compute` takes, without
evaluating either sum. A completed bulk `Calculation` carries the same value in
`truncation_bound()`. With `E(cutoffs)` the energy of the finite sum and
`E(no cutoffs)` the tin-foil energy under the same charge policy and screening
length, both in exact arithmetic,

```text
|E(cutoffs) - E(no cutoffs)| <= real + reciprocal = total
```

```rust
use qemicore_common::{ctx::Ctx, units::{Charge, Energy, Length}};
use qemicore_pbc::{poscar, ewald::{self, ChargePolicy, Settings}};

let ctx = Ctx::new();
let salt = poscar::parse(&ctx,
    "salt\n1\n5 0 0\n0 5 0\n0 0 5\nNa Cl\n1 1\nDirect\n0 0 0\n.5 .5 .5\n", [true; 3])?;
let charges = [Charge::elementary(1.0), Charge::elementary(-1.0)];
let settings = Settings {
    screening_length: Length::bohr(2.0), real_cutoff: Length::bohr(12.0),
    reciprocal_cutoff: Energy::hartree(12.0), charge_policy: ChargePolicy::RequireNeutral,
    max_real_trials: 1_000_000, max_reciprocal_trials: 1_000_000,
};
let bound = ewald::truncation_bound(&ctx, &salt, &charges, settings)?;
assert_eq!(bound.method, ewald::BOUND_METHOD);
assert!(bound.total.as_hartree() < 1e-9);
assert_eq!(ewald::compute(&ctx, &salt, &charges, settings)?.truncation_bound(), Some(bound));
```

The derivation compares each omitted lattice point with an integral over its own
unit cell. For a decreasing radial kernel `f`, a lattice of cell volume `V` shifted
by any offset, and `h` the largest half body diagonal of the cell,

```text
sum over points beyond R of f(|x|)
    <= (4 pi / V) [ f(R) ((R+h)^3 - max(R-h, 0)^3) / 3 + integral_R^inf f(u) (u+h)^2 du ]
```

The real part applies this to `erfc(r/s)/r` for every ordered site pair with
weight `|q_i q_j|/2`; the reciprocal part applies it to `exp(-s^2 k^2/4)/k^2` on
the reciprocal lattice with `|S(G)|^2 <= (sum |q_i|)^2`. With `U(x) = (2/sqrt(pi))
exp(-x^2) / (x + sqrt(x^2 + 4/pi))`, the Abramowitz-Stegun 7.1.13 upper bound on
`erfc(x)`, `Q1 = sum |q_i|`, `R` the real cutoff, `K = sqrt(2 E_cut)` and `h*`
the half body diagonal of the reciprocal cell:

```text
real       = (2 pi / V) Q1^2 U(R/s) [ ((R+h)^3 - max(R-h,0)^3) / (3R) + (s^2/2) (1 + h/R)^2 ]
reciprocal = (1 / pi)   Q1^2 [ exp(-s^2 K^2/4)/K^2 ((K+h*)^3 - max(K-h*,0)^3)/3
                               + (1 + h*/K)^2 (sqrt(pi)/s) U(s K/2) ]
```

Both radii are first reduced by a relative `1e-6`, so that a lattice point
rounding placed on the wrong side of a cutoff sphere is still covered, and each
part is multiplied by `1.000001` for the rounding of the bound's own arithmetic.
Every term is positive; nothing cancels. A part that underflows for nonzero
charges is reported as the smallest positive normal `f64`, and all-zero charges
give exactly zero.

What the bound is not:

- It is not tight. Every omitted term is counted at its largest magnitude, with
  no cancellation between charges of opposite sign and no vanishing structure
  factor, and a whole shell of thickness `2h` is placed at the cutoff value of
  the kernel. On the test ladders, wherever the error is resolved (at least
  1e-8 Hartree), it exceeds the actual error by a factor of about 7 to 730 for
  the one-component plasma, where nothing cancels (median 18), by 30 to 75 for
  an irregular five-site triclinic cell, by 16 to 1.4e4 for the two-site CsCl
  cell (median about 40; one rung of 44 above 1e3) and by 43 to 2.4e7 for the
  eight-site NaCl cell (median about 300; 14 rungs of 46 above 1e3). The
  structure factor vanishes for half of the reciprocal vectors of that CsCl
  cell and for seven in eight of that NaCl cell, which the bound cannot know:
  on the loosest rung of each salt the omitted reciprocal terms counted at full
  structure factor are 580 and 1.5e5 times their actual sum.
  The closest it comes to a lattice sum in the tests is a single charge in a
  cell far smaller than the screening length, where each part is about 1.5
  times the omitted sum (1.47 for both). Against a numerical quadrature of the
  right side of the cell-comparison inequality, which is what the closed forms
  replace, each term of each part is within 3 per cent where that term
  dominates five screening widths out.
  It is a certificate, not an estimate, and not a rule for choosing cutoffs.
- It does not cover floating-point rounding of the retained terms. At converged
  cutoffs the bound falls far below the resolution of the sum, and the
  remaining difference from the exact energy is rounding.
- It does not cover forces or stress, whose truncation is not bounded.
- Each part depends on its own cutoff only. The reciprocal part falls
  monotonically with the reciprocal cutoff. The real part is checked to fall
  with the real cutoff from one screening length upward; for a smaller real
  cutoff it is still a valid bound but need not be monotone.
- It depends on the lattice, the charge magnitudes and the three controls only,
  never on the site positions or the computed sums, and it is the same for both
  charge policies: the background term is closed-form.

Refusals. `truncation_bound` first applies every check of `work_plan`. It then
refuses the slab and the wire boundary by name (`UNSUPPORTED`): the derivation
above does not carry over to the two-dimensional or the one-dimensional sum, and
a slab or wire `Calculation` reports `None`.
For a bulk cell it refuses (`UNSUPPORTED`, "energy truncation bound refused") when
`256 eps (3 shape^2 + (|a|+|b|+|c|)/R) > 1e-6`, where `shape = |a||b||c|/V`: for
such a cell, rounding does not resolve which lattice points lie inside a cutoff
sphere to the `1e-6` radius margin. That happens for a unit-direction determinant
below about `4e-4`, or a real cutoff below about `6e-8` of the summed lattice
vector lengths. `compute` still returns the sum for such a
cell, with `truncation_bound() == None`; no looser bound is substituted.
A completed sum without a bound keeps the reason:
`Calculation::truncation_bound_refusal()` returns the slab refusal for a slab,
the wire refusal for a wire and, for a bulk cell, the text with which
`truncation_bound` refuses the same inputs. It is `None` exactly when
`truncation_bound()` is `Some`.

The bound is not part of the `ewald/0.1` document: `to_json` and `content_hash`
are those of the sum alone, and their field order pin is unchanged.

### Slab sum: two periodic axes, vacuum along the normal

A crystal with exactly two periodic flags, in any of the three positions, is
summed as an isolated slab: periodic along those two lattice vectors and open on
both sides along the normal of their plane. This is the two-dimensional Ewald sum
of Parry and of Heyes, Barber and Clarke in the form written by
[Yeh and Berkowitz](https://doi.org/10.1063/1.479595). It is not their
dipole-corrected three-dimensional approximation, and its energy and forces do
not depend on the length or tilt of the third lattice vector. That independence
is a property of this sum only: the symmetry diagnostics of [Point-charge jobs, plans and containers](#point-charge-jobs-plans-and-containers) work in the
supplied three-vector basis and are refused for a slab job, and the k mesh of
[k meshes in periodic jobs](#k-meshes-in-periodic-jobs) requires a third vector perpendicular to the plane.

```rust
use qemicore_common::{ctx::Ctx, units::{Charge, Energy, Length}};
use qemicore_pbc::{poscar, ewald::{self, Boundary, ChargePolicy, Settings}};

let ctx = Ctx::new();
let sheet = poscar::parse(&ctx,
    "sheet\n1\n2 0 0\n0 2 0\n0.3 -0.2 9\nNa Cl\n1 1\nDirect\n0 0 .5\n.5 .5 .5\n",
    [true, true, false])?;
let result = ewald::compute(&ctx, &sheet,
    &[Charge::elementary(1.), Charge::elementary(-1.)],
    Settings {
        screening_length: Length::bohr(1.5), real_cutoff: Length::bohr(14.),
        reciprocal_cutoff: Energy::hartree(100.), charge_policy: ChargePolicy::RequireNeutral,
        max_real_trials: 1_000_000, max_reciprocal_trials: 1_000_000,
    })?;
assert_eq!(result.boundary(), Boundary::Slab);
assert!(result.stress().is_none());
```

With `s` the screening length, `A` the area of the periodic cell, and `rho_ij`,
`z_ij` the in-plane and signed normal separation of a pair, the energy is the real
erfc sum over in-plane images, minus the same Gaussian self energy as in bulk, plus

```text
E_h = pi/(2A) sum_ij q_i q_j sum_{h != 0} cos(h.rho_ij)/|h|
      [e^{h z} erfc(h s/2 + z/s) + e^{-h z} erfc(h s/2 - z/s)]
E_0 = -pi/A sum_ij q_i q_j [z erf(z/s) + (s/sqrt(pi)) e^{-z^2/s^2}]
```

with both sums over all ordered pairs including `i = j`. The vectors `h` belong
to the two-dimensional reciprocal lattice of the two periodic vectors: they lie
in the plane and satisfy `a_i . g_j = 2 pi delta_ij` for those two vectors only.
The reciprocal vectors of the full three-dimensional cell are perpendicular to
the third lattice vector, not in the plane, and are not used. The third lattice
vector only locates sites: its fractional coordinate is converted to a height
above the plane and to an in-plane offset when the vector is tilted, and it is
never wrapped. Two sites one such vector apart are distinct sites.

The settings keep their meaning. `reciprocal_cutoff` bounds `|h|²/2`. The
reported `reciprocal` component is `E_h + E_0`; `background` is exactly zero.
`max_real_trials` limits unordered site pairs times the in-plane image box.
`max_reciprocal_trials` limits unordered site pairs, including self, times the
in-plane reciprocal box, because the dependence on `z` does not factor into one
structure factor per vector: the reciprocal part costs site pairs times
reciprocal vectors. For every height the bracket is largest for a coplanar pair,
where it is `2 erfc(|h| s/2)`, so a pair far apart along the normal never needs
a larger reciprocal cutoff than a coplanar one. Thickness adds pairs, not
reciprocal vectors.

Forces are analytic in all three Cartesian directions, including along the
normal, and sum to zero. No stress is implemented for this boundary, so none is
reported. The product `e^{h|z|} erfc(h s/2 + |z|/s)` is evaluated without
overflow at any thickness: the native erfc is exactly zero from argument 28, a
positive exponent is at most half the squared argument, and a vanished factor is
set to zero before the exponential is formed. The native erfc first returns
zero near argument 27.2, so the dropped value is below `1e-160`. Just below that
point the erfc factor is subnormal and keeps only its leading digits, where the
product is already below `1e-150`.

Refusals specific to this boundary: a nonzero net charge (the energy per cell
of a charged sheet diverges), and the `UniformBackground` policy even for a
neutral cell, because no background convention exists for a slab
(`INVALID_INPUT`, field `ewald.charge_policy`). In-plane coordinates of magnitude
`2^52` or more, including the offset contributed by a tilted third vector, are
refused. All bulk limits on charges, lengths, cutoffs, image bounds, collisions,
work, memory and cancellation apply unchanged.

A slab document has `schema = "ewald/0.2"`, `boundary = "2d_vacuum"` and no
`stress` block. Bulk documents keep `ewald/0.1`, `3d_tin_foil`, their field
order and their hash domain. Tests pin the emitted field order of both
documents at every depth and recompute each identity from the JSON text under
its own domain. No bulk hash was recorded before the slab boundary existed, so
"unchanged" rests on those pins and on the unchanged bulk code path, not on a
comparison with an earlier value.

The slab sum is checked against the exact alternating square-lattice Madelung
constant `4 (sqrt(2) - 1) zeta(1/2) beta(1/2) = -1.6155426267128`, against a
brute-force bare Coulomb sum over whole neutral image cells, and against the
bulk sum plus the Yeh-Berkowitz term `2 pi M_z² / V` in the vacuum limit. The
brute-force image sum converges absolutely in two dimensions for every neutral
cell when charges are grouped by cell: a neutral cell interacts with a distant
image no more strongly than `R^-3` while the number of images grows as `R dR`.
Its truncation error is `O(1/R)` while the cell has a dipole in any direction
and `O(R^-3)` with zero dipole. This is a statement about that reference sum,
not an error bound on the Ewald result: no cutoff error of the slab sum is
estimated or certified. The bound of [Energy truncation bound of the bulk sum](#energy-truncation-bound-of-the-bulk-sum) is derived for the bulk sum only.

### Wire sum: one periodic axis, vacuum all around it

A crystal with exactly one periodic flag, in any of the three positions, is
summed as an isolated wire: periodic along that lattice vector and open in every
direction across it. Its energy and forces do not depend on the length or tilt
of the other two lattice vectors, which only locate sites and are never wrapped;
two sites one such vector apart are distinct sites. As for a slab, the symmetry
diagnostics and the k mesh of [Point-charge jobs, plans and containers](#point-charge-jobs-plans-and-containers) are refused for a wire job.

```rust
use qemicore_common::{ctx::Ctx, units::{Charge, Energy, Length}};
use qemicore_pbc::{poscar, ewald::{self, Boundary, ChargePolicy, Settings}};

let ctx = Ctx::new();
let chain = poscar::parse(&ctx,
    "chain\n1\n2 0 0\n0.3 5 0\n-0.2 0.4 7\nNa Cl\n1 1\nDirect\n0 .3 .2\n.5 .3 .2\n",
    [true, false, false])?;
let result = ewald::compute(&ctx, &chain,
    &[Charge::elementary(1.), Charge::elementary(-1.)],
    Settings {
        screening_length: Length::bohr(1.5), real_cutoff: Length::bohr(14.),
        reciprocal_cutoff: Energy::hartree(60.), charge_policy: ChargePolicy::RequireNeutral,
        max_real_trials: 1_000_000, max_reciprocal_trials: 1_000_000,
    })?;
assert_eq!(result.boundary(), Boundary::Wire);
assert!(result.stress().is_none() && result.truncation_bound().is_none());
```

With `s` the screening length, `L` the period, and `x_ij`, `rho_ij` the signed
separation of a pair along the axis and its distance across it, the energy is
the real erfc sum over images along the axis, minus the same Gaussian self
energy as in bulk, plus

```text
E_k = (1/L) sum_ij q_i q_j sum_{k > 0} cos(k x_ij) K(k^2 s^2/4, rho_ij^2/s^2)
E_0 = -(1/(2L)) sum_ij q_i q_j Ein(rho_ij^2/s^2)
K(x, y) = int_1^inf exp(-x t - y/t) dt/t,    Ein(u) = int_0^u (1 - e^-t) dt/t
```

with both sums over all ordered pairs including `i = j` and `k = 2 pi m / L`,
`m = 1, 2, ...`. This is the one-dimensional Ewald sum (Porto, J. Phys. A 33,
6211 (2000)), re-derived here: the Gaussian-screened part of every image is
Poisson-resummed along the axis. The `k = 0` integral diverges logarithmically;
its divergent part is the same constant for every pair, cancels for a neutral
cell and leaves `-Ein/L`, which far beyond the screening length is the potential
`-(2/L) ln(rho)` of a line charge. For `i = j` the pair lies on the axis of its
own images, where `K(x, 0) = E1(x)` and `Ein(0) = 0`.

#### Reciprocal kernel and its admitted range

`K` is the incomplete Bessel (leaky aquifer) function. It has no closed form and
its arguments range over many decades: `x = (pi m s/L)²` is far below one when
the screening length is well below the period, and `y = (rho/s)²` is far above
one for sites more than a few screening lengths off the axis of each other. It
is evaluated by quadrature in `w = ln t`, where the integrand `exp(-x e^w - y e^-w)`
is entire. With `z = 2 sqrt(x y)` and `v = sqrt(x) e^{w/2} - sqrt(y) e^{-w/2}`
the exponent is exactly `z + v²` and

```text
K(x, y) = 2 e^-z int_{sqrt(x) - sqrt(y)}^inf e^{-v^2} dv / sqrt(v^2 + 2z)
```

so the three regimes of the integrand are told apart by `v`: a plateau of length
about `ln(1/x)` in `w`, a Gaussian of width `1/sqrt(z)` around the stationary
point when `y > x`, and a double-exponential tail. The path is cut into panels,
each integrated with one 16-point Gauss-Legendre rule whose nodes are generated
natively, and a panel ends at the first of one unit of `w`, one unit of `v` and
six units of the exponent. Integration stops 42 units of exponent beyond the
smallest exponent on the path. All terms are positive, so nothing cancels. The
same points give `-dK/dy`, which the forces across the axis need. `Ein` is its
power series up to one and `gamma + ln u + E1(u)` beyond, with `E1(u) = K(u, 0)`.

The admitted range of the kernel is `1e-12 <= x <= 700` for any `y >= 0`, and
the sum refuses settings outside it before any work (`INVALID_INPUT`):

- `ewald.lengths` when `(pi s/L)² < 1e-12`, a screening length below about
  `3.2e-7` of the period. Such a sum would also need more than a million
  wavevectors.
- `ewald.controls` when the last wavevector inside the reciprocal cutoff has
  `(k s/2)² > 700`. Every refused term is below `1e-304`, so lowering the cutoff
  loses nothing. The bulk and slab sums accept such a cutoff; the wire sum
  refuses it instead of evaluating its kernel outside the range it was tested on.

Both are decided before the image and wavevector boxes are sized, so they are
the refusals returned even where the box would also exceed the image limit of
one million. Inside the kernel range that limit still applies
(`UNSUPPORTED`, "integer image bounds exceed 1000000"): a cutoff that carries
`(k s/2)²` to 40 needs about `2.0 L/s` wavevectors, so a converged sum is
refused by it for a screening length below about `2.0e-6` of the period, which
is above the lower end of the kernel range. Where the kernel range ends beyond
wavevector one million, a screening length below about `8.4e-6` of the period,
a cutoff that reaches past the range is refused by the image limit as well.

Neither kernel refusal applies when no wavevector lies inside the cutoff: the
energy is then the real sum, the line term and the self energy, which is
converged when the screening length is several periods. Where the smallest
exponent on the path exceeds 700 (sites far apart across the axis) the kernel
and its derivative are below `1e-304` and are returned as exact zeros; only the
line term remains between such sites. That happens for every `x` in the range
once `y` exceeds `1.2e17`. Just under that threshold the derivative integral,
which is the kernel over about `sqrt(y/x)` when `y` is far above `x`, can be
below the smallest normal number `2.2e-308` while the kernel is not. It is then
a subnormal number, right to some tens of the subnormal spacing `4.9e-324` and
with no relative precision; the force term it enters is hundreds of orders of
magnitude below the line term between the same sites.

#### Measured kernel accuracy

Measured against an independent reference quadrature of the defining integral
(the trapezoid rule after a tanh-sinh change of variable, the step halved until
three successive values agree), at 1194 argument pairs with `x` from `1e-12` to
`700` and `y` zero and from `1e-12` to `1e8`, the largest error of `K` and of
`-dK/dy` is `2.6e-15` relative, times one plus the smallest exponent on the
path. That factor is the conditioning of an exponential: a value of order
`e^-E` cannot be more accurate than `E` rounding errors. That grid of half
decades meets the branches of the evaluation only at `x = y`, and its reference
stops at values of order `e^-650`, so a second sweep of 434 pairs straddles each
branch (the stationary point entering the path at `y = x`, and the path starting
short of `t = 1` from `sqrt(y) - sqrt(x) = sqrt(42)`), takes both ends of the
range of `x` and values down to `e^-700`, the smallest that are not replaced by
zero, and adds a fixed scatter uniform in `ln x` and `ln y`; its largest error
is `2.9e-15` in the same measure. Neither sweep goes beyond `y = 2.3e9`, which
a screening length one ten-thousandth of the period reaches with sites five
periods apart across the axis, so a third sweep of 405 pairs takes `y` from
`3e8` to `1.2e17`, the largest at which any value is left, over every `x` at
which one is; its largest error over normal values is `1.9e-15` in the same
measure, and the twelve derivative integrals that are subnormal there are within
31 subnormal spacings. These are measurements over the stated range, not a
proved bound. No evaluation in any sweep uses more than 40 panels, and the
tests pin the pair counts and that maximum; the cost of a pair term is therefore
tens of panels of sixteen points, and it grows like `ln(L/s)`.

#### Settings, forces, refusals and document

The settings keep their meaning. `reciprocal_cutoff` bounds `k²/2`. The reported
`reciprocal` component is `E_k + E_0`; `background` is exactly zero.
`max_real_trials` limits unordered site pairs times the axial image box.
`max_reciprocal_trials` limits unordered site pairs, including self, times the
box of wavevectors counted with both signs and zero, as for a slab, because the
dependence on `rho` does not factor into one structure factor per wavevector.
`work.reciprocal_vectors` counts both signs of every included wavevector.

Forces are analytic in all three Cartesian directions and sum to zero. No stress
is implemented for this boundary, so none is reported, and no truncation bound
is derived for it: `truncation_bound()` is `None`, and
`truncation_bound_refusal()` says so by name.

Refusals specific to this boundary, besides the two above: a nonzero net charge
(the energy per cell of a charged line diverges logarithmically), and the
`UniformBackground` policy even for a neutral cell, because no background
convention exists for a wire (`INVALID_INPUT`, field `ewald.charge_policy`).
An axial coordinate of magnitude `2^52` periods or more, including the part
contributed by open vectors that lean along the axis, is refused. All bulk
limits on charges, lengths, cutoffs, image bounds, collisions, work, memory and
cancellation apply unchanged.

A wire document has `schema = "ewald/0.3"`, `boundary = "1d_vacuum"` and no
`stress` block; its fields and their order are those of a slab document, hashed
under its own domain. Bulk and slab documents, identities and numbers are
unchanged.

#### Validation and rounding

The wire sum is checked against the Madelung constant `2 ln 2` of the alternating
chain at screening lengths from one ten-thousandth of the period to longer than
the period, against a brute-force bare Coulomb sum over whole neutral image cells
at screening lengths from a third to one five-thousandth of the period (the
thin ones with every pair of sites off a common axis, `y` between `2e4` and
`1e7`), against the logarithmic interaction of distant opposite charges, and
against finite-difference forces. The brute-force image sum converges absolutely in one
dimension for every neutral cell when charges are grouped by cell: a neutral
cell interacts with its `n`-th image no more strongly than `|n|^-3`, and there
are two images at each distance. Its truncation error after `N` cells is
`O(N^-2)` while the cell has a dipole and `O(N^-4)` with zero dipole. This is a
statement about that reference sum, not an error bound on the Ewald result: no
cutoff error of the wire sum is estimated or certified.

Rounding is not estimated either, and it grows as the screening length shrinks,
because the reciprocal and self terms that cancel grow like `1/s` and the axial
force terms like `1/s²`. For the two-site chain at one ten-thousandth of the
period the two energy terms are 5600 Hartree each and their sum is right to
`4e-13` Hartree, while the forces, which vanish by symmetry, come out as
`1e-9` Hartree/Bohr (`1e-11` at one thousandth). A screening length of a tenth
of the period to a few periods avoids this and costs fewer kernel integrals.

## Pseudopotential data and offline vendoring

`qemicore_pbc::pseudo::library::load(&ctx, "pd04-pbe-sr-standard", "Si")`
loads the bundled PseudoDojo NC scalar-relativistic PBE standard v0.4 data.
All H–Ar elements are embedded; no installed files, Python packages, chemistry
engines, subprocesses or downloads are used. This is a data API, not periodic SCF.

`Loaded::document()` exposes the immutable verified payload and content hash.
`Loaded::parse(&ctx, native_json)` validates a user-supplied `.qpp` document;
`upf::import(&ctx, upf_text, provenance)` converts the supported UPF 2.0.1 subset.
Both refuse invalid shapes, unsupported physical sections, nonfinite samples,
unknown native fields, duplicate map keys and mismatched hashes. Native documents
fix the radial/operator conventions through `qemicore-pseudo/0.1`. The embedded
loader additionally checks the element, collection and complete manifest entry.

Local-potential and D-matrix samples are converted from Rydberg to Hartree.
UPF's r-beta projectors retain their normalization gauge; the beta D beta
operator is preserved, including signed and same-angular-momentum off-diagonal
couplings. Radii/integration factors are in Bohr. Core density (`PP_NLCC`) and
radially weighted atomic density (`PP_RHOATOM`) remain distinct. Original
attributes, including energy attributes, remain in their original UPF units.
No interpolation, projector normalization or tail truncation is performed.

Input is bounded to 32 MiB, 65,536 radial samples, 64 projectors/orbitals and
angular momenta through six. Parsing, validation and hashing admit conservative
workspace and check cancellation; the loaded object retains its reservation
until dropped. Serialized output is caller-owned. The offline tool uses a
512 MiB context and smaller provenance-input limit. Unsupported XML dialects,
PAW, ultrasoft, short projector arrays and unknown operator sections
are explicitly refused; a fully relativistic file is accepted only with its
`PP_SPIN_ORB` section and `j` labels. Full-mesh arrays and a symmetric full D matrix are
required; unsupported data is never silently dropped.

`tools/pseudo-vendor` provides `import`, `verify`, `hash` and `manifest` commands.
Import requires explicit local provenance with an expected source hash and
checks a native round trip before writing. Outputs must not already exist.
It has no downloader or external chemistry dependency. See
[`data/pseudo/README.md`](../../data/pseudo/README.md) for commands, attribution,
licenses and the exact source/validation identities.

The first set is CC BY 4.0 **data**, separate from PseudoDojo's GPL/LGPL Python
software, which is not included or required. Original generation inputs and
notices are retained. `pseudo::library::{NOTICE, LICENSE}` expose the attribution
and full data license offline. The release recipe stages the 18 potentials,
per-element provenance, manifest and notices under `data/pseudo/`, preserving
their relative layout. The executable embeds its data and does not read these
archive files at runtime. Development-only upstream validation artifacts are not
included in binary archives. Local staging/tar checks, expanded release-target
build/strict lint and PBC documentation pass; the native release runtime is pending.
Published rounded Delta/Delta1/GBRV values and cutoff
hints are upstream evidence, not native EOS calculations, physical-accuracy
certificates or achieved job error bounds. This API contains no periodic pseudopotential operator
or electronic engine; the plane-wave engine consumes its data.

## Symmetry diagnostics in periodic jobs

A bulk `EWALD` job can request structural symmetry diagnostics. They are
element-resolved geometry diagnostics: none of them changes the calculation
cell, the charges or the Ewald result. The blocks nest: `cell.symmetry` runs
the cell-preserving search, optionally with primitive reduction;
`cell.symmetry.conventional`, `cell.symmetry.space_group` and
`cell.symmetry.fit` build on it; `cell.automatic_symmetry` is an independent
block that needs no supplied group. The library entries each block calls are
described in the sections that follow.

### Operation search and primitive-cell diagnostics

**Numerical/CLI and final strict verification passed.**
All 24 periodic integration tests, 183 workflow unit tests, 82 current-schema
common tests and both standalone periodic CLI tests pass; the new cases
cover native agreement, unchanged Ewald data, containers, identity, cache
tampering, memory/refusals and thread equality. Existing explicit
EWALD jobs may add the following block inside `cell`:

```json
"symmetry": {
  "tolerance_bohr": 1e-7,
  "primitive": true,
  "max_vector_trials": 1000000,
  "max_rotation_trials": 1000000,
  "max_site_tests": 100000
}
```

The tolerance and all three positive work ceilings are required; `primitive`
defaults to false. Without the entire block, existing serialization and job
identity remain unchanged. Supplied diagnostic controls are part of job identity.
No external symmetry library or data download is used.

`cell.symmetry` in the result records the workflow convention
`native-periodic-symmetry-diagnostics/1`, input and analyzed crystal hashes, actual
settings, affine operations, the native point-group class and search counts.
With `primitive=false`, operations act on the original cell's fractional
coordinates. With `primitive=true`, they act on the separately retained primitive
cell; its vectors, sites, integer transformation numerator, multiplicity, original
site mapping, representative indices and measured residual are included. Search
counts describe the analyzed cell only, not the sum of both reduction searches.

This is **element-resolved geometry**, not symmetry of point charges, spins or
electronic states. Two equal-element sites with different Ewald charges may be
geometrically equivalent. The Ewald computation therefore continues on its
original cell, original site order and complete explicit charge vector; no charges
are averaged, inferred or transferred to the primitive cell. No space-group/Hall,
Wyckoff or standardized-setting assignment is implied.

Planning validates the matching-tolerance domain and reserves conservative memory
from the requested vector ceiling and quadratic site-matching storage. It does not
run either search or promise search completion. A larger requested ceiling can
increase admission even when the realized search is small. Search exhaustion or
ambiguous reduction is a failure without partial symmetry diagnostics. Geometry
diagnostics are recomputed on cache lookup and compared before reuse, so a warm
cache does not bypass these work, memory, cancellation or geometry checks. These
diagnostics do not add an energy error bound or certify Ewald cutoff convergence.

### Conventional-cell diagnostics

**All five new workflow tests pass within the 29-case periodic integration suite,
and all three standalone periodic CLI tests and 82 common-library tests pass.
Final strict lint and workflow/CLI reruns after the equivalent validator and
CLI-helper lint repairs pass.** The earlier
verified primitive diagnostic path is unchanged when this option is absent.
With `cell.symmetry.primitive=true`, add the following nested object inside
`cell.symmetry`:

```json
"conventional": {
  "relative_metric_tolerance": 1e-10,
  "max_niggli_steps": 10000,
  "max_plane_steps": 10000,
  "site_tolerance_bohr": 1e-9,
  "max_matching_steps": 1000000000
}
```

All five controls are required and part of job identity. The metric tolerance
is dimensionless, in `1e-14..=1e-6`; it is distinct from both the primitive search
tolerance and the positive Cartesian reconstruction/group tolerance. Basis work
ceilings may be zero when no transformation is needed. The positive matching
ceiling bounds `m*n^2*(n+1)` target visits for the expanded group and motif.
Missing `primitive=true` is refused instead of silently changing the analyzed
basis. Absent/null conventional controls preserve prior job serialization.

`cell.symmetry.conventional` retains its own crystal hash, ordered vectors and
sites, input-relative integer transform, centering and exact coset numerators,
source primitive hash, site lineage, affine operations, measured residuals and
work diagnostics. Its integer transform refers to the retained primitive basis.
For each output site, `sources` names a primitive-site index and centering-coset
index; compose the former with `primitive.representatives` to find an original
input representative. The sibling `primitive.mapping` relates all original sites
to primitive sites. No point-charge or electronic mapping is inferred.

Nested conventional operations act only in the nested conventional basis.
The parent `cell.symmetry.operations` and `analyzed_crystal_hash` continue to
refer to the primitive cell. Ewald geometry, charges, forces, stress, energy and
uncertainty remain untouched. No origin shift, metric fitting, Hall/space-group
number or Wyckoff label is assigned.

Planning includes the worst-case fourfold motif expansion and quadratic matching
storage but does not run the symmetry searches or promise work-limit success.
Cache lookup recomputes the full conventional diagnostics, including lineage and
operation translations, before accepting a stored result. JSON/TOML input,
additive result fields, SQLite containers and Markdown use the same adapter.
All five new workflow tests pass, including source reconstruction, unchanged
Ewald data, identity, containers, cache tampering, resource/refusal controls and
thread equality. The standalone audited-cache CLI test also passes, including
plan/run, reports, TOML and 1/2/8-thread cache audit. Common-schema tests,
warnings-denied documentation, offline workspace compilation and final strict
lint also pass. Repeated workflow/CLI execution after the equivalent
validator repair and the final CLI helper-layout rerun pass; no broader periodic
milestone is closed by this implementation.

### Hall and Wyckoff assignment

**Version-3 scoped native/common/workflow/CLI numerical and strict checks pass.**
`cell.symmetry.space_group` requests the physical assignment described below. It requires
`primitive = true` and explicit `cell.symmetry.conventional` controls. All search
ceilings and tolerances are required; only `preferred_hall_index` is optional:

```toml
[cell.symmetry.space_group]
# preferred_hall_index = 529 # optional; require this exact compatible setting
origin_tolerance_fractional = 1e-10
max_origin_candidates = 2000000
max_origin_pair_tests = 2000000000
point_tolerance_fractional = 1e-10
max_point_pair_tests = 1000000
max_projector_tests = 100000
cartesian_tolerance_bohr = 1e-9
max_validation_steps = 1000000000
max_site_tests = 1000000
max_permutation_products = 10000000
```

These are example controls, not implicit defaults or a promise that every input
will fit their work limits. The origin, point and physical tolerances have
different units and purposes; none is silently converted or relaxed. An absent
or null block preserves legacy request serialization and adds no output field.
Every supplied control contributes to request/cache identity. Job input rejects
unknown fields; result settings and nested diagnostics accept additive fields.

The result's `cell.symmetry.space_group` retains the international number,
selected Hall setting/symbol/choice/origin, the integer `reference_basis_transform`
P, every algebraically compatible setting in the selected basis and its
deterministic origin, reference operations, unwrapped transformed/shifted
sites, per-site Wyckoff labels, physical equivalent-site representatives and
primitive-site/centering-coset lineage. The parent operations remain in the
primitive basis; nested conventional operations remain in their unshifted basis;
the new reference operations act only on the new reference sites. Only the
selected setting receives physical validation and labels. A smallest-index
selection policy within the first passing basis does not assert a unique origin
or universally standard setting. `work.basis_trials` records attempted bases;
existing origin counts are aggregate across all attempts. Historical version-1
documents read with identity P and absent basis-trial metadata, while cache
recomputation refreshes their obsolete method convention.

Version 3 adds `wyckoff[].parameterization`: the extraction method, an ordered
`parameters` list of `axis`/`direction`/`value` entries, exact
`offset_twenty_fourths`, unwrapped `reconstructed` representative and measured
fractional-torus `max_residual`. Its list length is exactly the actual position
rank. Historical absence remains `None`, not an empty list: zero parameters mean
a fixed position only when the metadata is present. Old and tampered cache
documents are recomputed in full. The report lists independent values and
distinguishes fixed positions from unavailable historical metadata. These fields
never replace original, conventional or reference calculation sites.
Retained output admission reserves 2048 bytes per possible index-four site,
plus fixed catalogue/provenance space. The native per-site allowance is covered
by a passing layout guard. All four new whole-job/cancellation/cache/thread
tests pass within the 44-case periodic workflow suite.

The source conventional hash and shifted crystal hash distinguish those frames.
Pinned Hall/Wyckoff table hashes and source commit accompany the result. These
are native geometric diagnostics, not charge, spin or electronic symmetry:
the original Ewald sites, signed charges, energies, forces and stress are unchanged.
Planning includes extra output storage and conservative index-four action/hash
scratch; it does not run or certify completion of the symmetry search. Fresh and
cached jobs obey the same admission and cancellation checks. Cached diagnostics
are recomputed and compared in full, including labels, alternatives, lineage and
reference provenance. Exhaustion or ambiguity returns no partial assignment.

The adapter imports no new methodology, implementation, data, dependency or
script: it composes the native APIs and already reviewed BSD-3-Clause reference
data described below. The licensing obligations and patent-review limits remain
unchanged. Version 1 passed all 37 periodic workflow tests, including eight assignment
regressions, alongside all four standalone periodic CLI cases and the rebuilt
82-test common and 183-test workflow libraries. Executables ran outside the
checkout with empty PATH. All-target common/periodic/workflow/CLI Clippy and
common/periodic/workflow documentation passed with warnings denied; offline
workspace compilation also passed. Version-2 fallback/requested-axis, aggregate
work, cache and standalone-CLI regressions also pass: 40 periodic workflows and
five standalone CLI cases, including the three new workflow cases and one new
CLI case. The actual compiled binaries run outside the checkout with empty PATH.
These checks do not establish universal basis-setting coverage or physical
accuracy.

### Fitting to a supplied Hall reference

For an ordinary EWALD job, add explicit controls under `cell.symmetry.fit`:

```json
{
  "hall_index": 6,
  "matching_tolerance_bohr": 0.01,
  "validation_tolerance_bohr": 1e-9,
  "max_principal_strain": 0.05,
  "max_site_displacement_bohr": 0.01,
  "max_site_tests": 16,
  "max_permutation_products": 16
}
```

This is a fitting-controls fragment, not a complete job. These work ceilings
cover a two-site motif with the two-operation Hall-6 reference: both site-map
passes require `2*m*n*n` visits, and both lifted-action checks require
`2*m*m*n` products. Larger motifs/groups need explicitly larger ceilings.
The reference **must already be expressed in the input basis and origin**;
its index is a supplied constraint, not detected maximal symmetry.

Fitting runs before detection or primitive reduction. The result's
`cell.symmetry.fit` retains original/fitted hashes, fitted vectors/sites,
fractional corrections, principal strain, measured residuals and aggregate work.
If primitive reduction is enabled, `primitive.source_crystal_hash` names the
fitted source; its transform/reconstruction must not be applied to the original
unfitted geometry. Conventional and Hall frames follow that primitive lineage.
Site indices/species still trace to the original input order. With primitive
reduction disabled, parent operations act directly on the fitted cell.

The calculation cell, point charges, energy, forces and stress remain unchanged.
Cache reuse recomputes and compares the full fitted diagnostic tree. Planning
admits both native fitting actions and retained output, but does not perform the
fit or guarantee matching, acceptable strain, or search completion. Omission or
`null` preserves legacy request identity and admission. Unknown input fields are
refused; result fields remain additive. This integration does not supply automatic
noisy basis/origin discovery, nor a physical or patent-clearance certificate.

### Automatic symmetry diagnostics

The optional `cell.automatic_symmetry` block requires `workspace_bytes` and every
physical/work control in `policy`; no discovery ceiling has an implicit default.
See [the complete standalone example](../examples/automatic-symmetry.toml). The
result uses the same `cell.automatic_symmetry` path. This is an element-resolved
geometry diagnostic, not electronic or point-charge symmetry. Ewald always uses
the original cell, sites and ordered charges. Optional legacy `cell.symmetry`
diagnostics run independently from that same original crystal.

Planning validates controls and geometry and admits the combined storage budget;
it does not run discovery or promise that the supplied work ceilings will suffice.
With legacy retained allowance L and combined admission A, and native report
retained/peak allowances R/P, the workflow retains L+R and admits
`max(A+2R, L+R+P)`. New arithmetic is checked. Returned calculation documents are
caller-owned, as for other workflow results.

Completed unresolved or ambiguous decisions retain their full histories and add
an `AUTOMATIC_SYMMETRY_UNSELECTED` warning; they neither fail Ewald nor substitute
a lower-symmetry fit. Native errors fail the job. Selected operation matrices are
in the explicitly named supplied-primitive basis, not necessarily the input basis.

The report names no space-group type and is not composed with the legacy
`cell.symmetry` assignment. Its acceptance evidence is a perturbed-catalogue
cohort over 142 space-group types: all 139 whose first reference setting has at
most twelve operations, plus P4/mmm (16), I23 and Pm-3 (24), under one explicit
policy. Every selected bound, transport and operation is recomputed from the
report, and the selected geometry is typed by the separate Hall chain. Larger
settings are not exercised, nor the other 16- and 24-operation settings. In an
unpinned exploratory run under that cohort's ceilings, I4/mmm (32 operations)
was refused as an error by the aggregate cross-validation ceiling, after the
fitting stage had completed (about a minute in a debug build).

The identity group is an ordinary candidate of the family, not a fallback. When
discovery proposes nothing larger, the decision is a selection of P1 with one
operation and no warning: the cohort pins this for one general site moved fifty
displacement bounds. Unresolved and ambiguous decisions still select nothing,
and P1 is never substituted for them. That matters near the bound, where a
larger candidate is still proposed but may not be witnessed. A nine-type cohort
with one site moved by one and a half bounds, where the whole reference group is
provably inside the bounds, accepts only that whole group or a typed
non-selection, which an ordinary job reports with the warning; with the site
moved by three bounds it accepts a recomputed selection or a non-selection. In
an exploratory run of those nine types, R3 was
unresolved at one and a half bounds although its group is admissible, all but
P-1 were unresolved at three bounds, and all were P1 at five and ten. Those
three observations are not pinned and are not a threshold. The capability
registry reports `periodic.automatic_symmetry.verification_in_progress = false`
on this scope, and `accuracy_certified`, `nearest_or_unique_fit` remain false.

Only `workspace_bytes` is excluded from scientific job/cache identity; all
physical and search/fitting/selection policies remain included. JSON, TOML and
campaign submissions retain the quota. Cache lookup checks current admission and
recomputes complete requested diagnostics before reuse. Missing, altered or
obsolete diagnostics cause recomputation; an insufficient current quota is an
error even when a matching scientific cache key exists. The existing cache guard
also requires an unchanged parent memory ceiling; changing that ceiling causes
recomputation even when the scientific key is unchanged. Quota-only reuse is
tested within the same sufficient parent ceiling. No external runtime,
download, new dependency or accuracy certificate is introduced. Integration
regressions are connected.

## Cell-preserving symmetry search

The remaining sections describe the `qemicore_pbc` library entries behind the
job diagnostics above.

### Point-group classification

**Point-group classification (native numerical verification passed).**
`qemicore_pbc::point_group::from_detection(&ctx, &detection)` classifies the
rotational quotient of an existing native detection. Alternatively,
`point_group::classify(&ctx, &crystal, &operations, tolerance)` first validates
a complete supplied affine group using the native metric/site/closure checks.
An empty supplied list denotes the identity subgroup, not automatic detection.
The classifier covers all 32 geometric crystal classes, with ASCII
Hermann–Mauguin symbols (`-` means an overbar), crystal system, order,
centrosymmetry, handedness preservation and exact operation-type counts.
Translations are factored out; centering does not inflate the point-group order.
The operation counts are ordered `[1, 2, 3, 4, 6, -1, m, -3, -4, -6]`.
The method is `native-crystallographic-point-group/1`; no runtime symmetry
library or database lookup is used. The optional job adapter in [Operation search and primitive-cell diagnostics](#operation-search-and-primitive-cell-diagnostics) records
this classifier's output without changing its native API.

Classification describes the supplied group, which can be a proper subgroup.
The crystal system describes that class, not the lattice's metric or centering.
Detection still inherits the input-cell/nonprimitive-cell limitation below.
Space-group numbers, Hall symbols, standard settings, primitive cells, Wyckoff
positions and magnetic groups are not supplied by this classifier. All seven
corrected native tests pass outside the checkout with empty PATH, including all
32 independent generator families and serialized equality at 1/2/8 threads.
Initial execution exposed an incorrect `3m` operation-count slot; the corrected
table and focused mirror/rotoinversion regression now pass without changing
tolerances. All-target strict lint, warnings-denied documentation and offline
workspace compilation also pass. Generated-reference checks and the separate
primitive-cell verification are pending. No periodic
electronic-engine support is implied.

### Operation search in the input cell

`qemicore_pbc::spacegroup::detect(&ctx, &crystal, tolerance, SearchLimits::default())`
returns canonically ordered affine operations and deterministic search-work counts.
It requires no external symmetry engine, database or executable. Use
`kpoints::build_detected(&ctx, &crystal, spec, time_reversal, tolerance, limits)`
to detect operations and build the corresponding reduced regular mesh. The
resulting mesh retains the validated operations in its JSON/hash provenance.

The detector exhausts integer cell-vector images within dual-basis bounds, tests
the resulting unimodular metric-preserving matrices, and proposes translations
from a deterministic rare-species anchor to every same-element site. Each accepted
operation must admit a whole-structure element-preserving bijection. The final
set is independently validated for identity and closure using [Mesh construction and symmetry reduction (Rust API)](#mesh-construction-and-symmetry-reduction-rust-api)'s unchanged
metric, translation and site-tolerance contracts. Nonperiodic translations are
retained and periodic/nonperiodic axes cannot mix.

Default search ceilings are 1,000,000 integer-vector trials, 1,000,000 candidate
column triples and 100,000 candidate site-matching tests. All limits must be
positive. Exhaustion, search bounds beyond 1024, or more than 384 accepted
operations return `UNSUPPORTED`, never a truncated group. Difficult cell bases
may require caller-side basis reduction. Memory admission and cancellation apply
throughout. Work counters exclude final group revalidation.

This is a search for operations preserving the **input cell**, not international
space-group number/Hall-symbol assignment, primitive/standardized-cell conversion
or Wyckoff labeling. A nonprimitive cell can hide symmetries that do not preserve
its translation lattice. Translations are anchored to the stored positions;
noisy coordinates are not silently symmetrized, and a tolerance that produces a
nonclosed accepted set is refused. Magnetic/electronic symmetry is not inferred.

## Cell reduction and conventional cells

### Primitive-cell reduction

**Native numerical and doctest verification passed; generated metadata pending.**
`qemicore_pbc::primitive::run(&ctx, &crystal, tolerance, limits)` finds a primitive
representation from the complete pure-translation subgroup of a native bulk
crystal detection. It uses the existing `spacegroup::SearchLimits` for both the
original search and a second search in the reduced cell. It does not load an
external symmetry library or database. The algorithm identity is
`native-primitive-cell/1`.

All seven integration tests and two integer tests pass outside the checkout with
empty PATH and private scratch. Independent checks cover lattice indices, motif
reconstruction, centerings, hidden supercell rotations, species, handedness,
resource refusals and thread determinism at unchanged tolerances. All-target
strict lint, warnings-denied documentation and offline workspace compilation also
pass.

The returned `Reduction` borrows the context for its storage reservations and
exposes:

- `crystal()`: the reduced lattice and wrapped representative sites.
- `multiplicity()`: the input-to-primitive volume and site-count ratio, an integer.
- `numerator()`: an integer row matrix `H`; new vector `i` is
  `sum_j H[i][j] * old_vector[j] / multiplicity`.
- `mapping()`: one primitive site index per input site, in original input order.
- `representatives()`: the first input index retained for each primitive site.
- `max_site_residual()`: a typed length measuring the largest periodic Cartesian
  displacement from an input site to its retained representative.
- `symmetry()`: the completed native detection in the reduced basis, directly
  accepted by `point_group::from_detection`. Its operations refer to the reduced
  crystal, not the original supercell.

For example, two identical sites at `[0,0,0]` and `[0.5,0.5,0.5]` in a cubic
cell reduce to one site with multiplicity two and mapping `[0,0]`. The API's
Rust documentation includes an executable example of this construction and
point-group classification; it passes with all ten periodic doctests.

The native integer reduction constructs an input-relative row Hermite basis.
It preserves handedness and keeps the first representative without averaging,
rotating the crystal body or shifting its origin. This is **not** a conventional,
Niggli-reduced or space-group-standardized setting. Equivalent input bases and
site orders need not produce identical output representations or hashes.
Redetection must find no remaining pure translations; it may reveal rotations
that the original supercell's translation lattice hid.

Bulk periodicity is required. Existing detector bounds apply to each search,
including the 384-operation ceiling and unique-image tolerance guard. Finite
translations must resolve on their group-order denominator within the existing
`1e-12` fractional composition tolerance; their Cartesian discrepancy must also
fit the caller's tolerance, and the rationalized subgroup is checked against the
original sites. Ambiguous, coincident, mixed-element or unequal site orbits are
refused rather than merged. A tolerance-induced extra translation in the reduced
motif is also refused. Search exhaustion never returns a partial primitive cell.
Large site-dependent storage remains reserved until `Reduction` is dropped;
small allocations follow the shared reservation threshold. Search scratch is
admitted separately, and cancellation returns no partial reduction.

The residual is a geometric diagnostic, not an energy or physical-accuracy bound.
The API does not transform electronic state, point charges or other site fields:
callers must establish their compatibility with the site mapping separately.
International space-group numbers, Hall symbols and Wyckoff labels are provided
by the separate assignment APIs in §[Physical Hall and Wyckoff assignment of a conventional crystal](#physical-hall-and-wyckoff-assignment-of-a-conventional-crystal)–4.17.14, not by primitive reduction.
Universal standardized-setting selection remains open.

### Niggli lattice reduction

**Seven lattice integration tests pass; final strict gates pending.**
`qemicore_pbc::niggli::run(&ctx, &lattice, settings)` reduces the metric of a
three-dimensional lattice without changing its translation lattice. Explicit
`Settings` contains `relative_tolerance` (`1e-14..=1e-6`) and `max_steps`, the
maximum number of nonidentity elementary basis transformations. Zero work admits
an already reduced input only. There is no implicit tolerance or iteration limit.

The algorithm identity is `native-niggli-lattice/1`. `Reduction` retains the
reduced `Lattice`, integer row transformation `U`, actual step count, absolute
metric tolerance in Bohr squared, and measured relative volume discrepancy.
Its basis convention is `new_vector[i] = sum_j U[i][j] input_vector[j]`, with
determinant +1: Cartesian body axes and input handedness are preserved. Every
iterate is reconstructed from the original input vectors. No sites, point
charges or electronic fields are transformed by this lattice-only API.

Metric comparisons use the dimensionless tolerance times input volume to power
2/3, not a Cartesian site distance. Integer entries are limited to magnitude
2^26; all intermediate lattices must satisfy the ordinary lattice domain, and
relative volume discrepancy above 1e-8 is refused. Work exhaustion and
cancellation return no partial reduction. Fixed-size stack storage requires no
input-dependent heap allocation. These are numerical guards, not physical
accuracy or outward-rounding certificates.

Apply primitive motif reduction first if translation multiplicity must change.
Niggli reduction alone neither finds primitive motifs nor assigns conventional
settings, space-group/Hall identifiers or Wyckoff labels. Reduced Cartesian
bases need not be unique at metric boundaries, so this is not a canonical hash
for every equivalent crystal. Ordinary periodic jobs are unchanged. The native
eight-step reducer follows the [documented mathematical algorithm](https://atztogo.github.io/niggli/)
without importing a C/Python implementation or requiring an external runtime.

### Site-preserving reduced crystal representation

**All five integration cases, the inverse unit test and final scoped strict
verification pass.** The initial
admission fixture incorrectly expected tracking below the shared 1 MiB threshold;
the corrected fixture exercises actual tracked storage without changing that
policy. The independent test helper also received an arithmetic-preserving lint
repair. The corrected five-case suite passes outside the checkout with empty PATH.

`niggli::crystal::run(&ctx, &crystal, settings, tolerance)` applies the native
lattice reducer to a bulk crystal and rebases every fractional site. `settings`
contains the independent Niggli metric tolerance and work ceiling; `tolerance`
is an explicit nonnegative typed Cartesian length for reconstruction checks.
Zero accepts exact reconstruction only. The method identity is
`native-niggli-crystal/1`.

The result retains the reduced crystal, lattice-reduction metadata, exact integer
inverse `U^-1`, supplied Cartesian tolerance and largest measured same-index
Cartesian residual. New fractional rows equal old rows times `U^-1`. Elements
and site order are unchanged, with no wrapping, averaging, merging, origin shift
or body rotation. Identity reductions preserve the original fractional arrays.
Input/output fractional magnitudes must be below 2^52; inverse integer entries
must be exactly representable in f64. Output site storage at or above the shared
1 MiB reservation threshold remains admitted until the result is dropped;
smaller buffers follow the existing untracked-allocation policy.
Partial periodicity, reconstruction loss, exhausted work,
memory failures and cancellation return no partial crystal.

The returned geometry may be supplied to native symmetry detection and primitive
reduction; a reduced basis can lower their candidate-search cost. Neither this
adapter nor its lattice reducer assigns a space-group/Hall symbol or conventional
setting. Site multiplicity is unchanged until an explicit primitive reduction is
performed. No ordinary Ewald geometry or charge vector is automatically changed.

### Conventional lattice-basis selection

**Native unit/integration numerics, compiled registry and scoped strict gates pass.**
`conventional::run(&ctx, &primitive_reduction, settings)` consumes a completed
native primitive reduction and selects a symmetry-oriented conventional lattice
basis. The result is relative to `primitive_reduction.crystal()`, not the original
input crystal. No second motif search, atom expansion or electronic calculation
is performed by this lattice-only API.

The native algorithm uses exact proper-rotation axes and saturated integer
perpendicular planes, with bounded two-dimensional metric reduction. Triclinic
cells use Niggli reduction. Monoclinic cells use unique b and P/C centering;
tetragonal and hexagonal cells use principal c; orthorhombic and cubic cells use
the corresponding twofold/fourfold axes. Rhombohedral output uses obverse
hexagonal R axes. All output bases are right handed, without rotating or fitting
the Cartesian body; a negative determinant records a left-handed input basis.

`Settings` requires Niggli controls and `max_plane_steps`, the total permitted
basal-plane swaps/shears across candidate selection. The result retains the
integer row transform, exact volume index, point-group class, centering, complete
centering translations as integer numerators over that index, both work counts
and measured relative volume discrepancy. Integer entries are bounded by 2^26,
indices by one through four, and volume discrepancy by 1e-8. These numerical
guards are not physical or outward-rounding certificates.

This is a prerequisite for conventional crystal and space-group standardization,
not its completion. The separate adapter below implements motif expansion and
affine-operation conjugation with passing native and strict verification. The
separate physical Hall/Wyckoff assignment and job adapter in §[Physical Hall and Wyckoff assignment of a conventional crystal](#physical-hall-and-wyckoff-assignment-of-a-conventional-crystal)–4.17.14
passed scoped verification, including the proper-axis extension (now version 3).
Optional conventional-only
JobSpec integration above is verified. Axis
signs and equal-length choices are input-relative; no universal equivalent-cell
hash or compatibility with another engine's setting convention is promised.

### Conventional motif and affine-group transport

**Both private regressions, all four integrations, compiled registry and scoped
strict verification pass.**
`conventional::crystal::run(&ctx, &primitive_reduction, settings)` selects the
conventional basis, expands each primitive site by every exact centering coset,
and conjugates the full affine group into the new basis. The integer rotation
numerators must divide exactly; transformed translations include all centering
copies. Native metric, whole-motif bijection and closure validation are repeated
against the output crystal, with the same point-group class required afterward.

`Settings` contains the lattice-basis settings, a positive typed `site_tolerance`
and explicit `max_matching_steps`. The latter bounds `m*n^2*(n+1)` adjacency and
augmenting-matching target visits for m output operations and n output sites,
before motif allocation. Separate group-closure work retains the existing finite
operation cap. Temporary matching storage is quadratic in the site count; the
large retained site/group reservations remain owned by the result until drop.
The existing shared 1 MiB accounting threshold is unchanged.

The result exposes the conventional crystal and basis, canonical validated
operations, maximum Cartesian reconstruction residual, tolerance and admitted
matching-work bound. `source(output_index)` returns the primitive source site
and centering-coset index, or None outside the output range. Sites remain
unwrapped and in primitive-site-major/coset-minor order; each position is checked
against its original primitive position plus the recorded centering translation.
No atom averaging, origin shift, body rotation or electronic assignment occurs.

This completes neither Hall/space-group identification nor Wyckoff labeling.
The relation to an original nonprimitive motif still uses the supplied primitive
result's mapping. Ewald charges and ordinary calculation geometry are not
automatically transformed. The optional job adapter above exposes a separate
conventional representation without replacing the calculation cell.

## Hall and Wyckoff references

### Same-basis origin matching

Implementation is available as a Rust API. All seven integration cases and the
private rank/pivot regression pass again after the equivalent endpoint lint
repair; compiled registry and final scoped strict verification also pass.
`qemicore_pbc::origin::run(&ctx, source, target, settings)`
compares supplied affine operation sets without a reference database or runtime
symmetry library. Both sets must already use the same three-dimensional periodic
basis. The returned origin obeys `f_target = f_source - origin`, so transformed
translations are `t_target = t_source + (R-I)*origin` modulo integers.

`Settings` requires a dimensionless `fractional_tolerance` in `[1e-12, 1e-6]`
and positive `max_candidates` and `max_pair_tests` ceilings. Inputs contain
1–384 unimodular operations, with rotation entries bounded by 1024 and finite
translation magnitudes below 2^52. Duplicate or tolerance-ambiguous entries are
refused. Canonical sorting removes input-order dependence; the zero origin is
tried first, followed by streamed integer-image/pivot candidates. Work exhaustion
returns a typed error, not a partially searched result.

The result carries the integer constraint rank, candidate/pair counts and an
optional match with its largest fractional translation residual. Free origin
directions are set to zero before wrapping; an accepted origin need not be
unique. This does not validate metric/site symmetry or group closure, fit noisy
coordinates, search basis settings, assign a Hall/space-group type or produce
Wyckoff labels. Those are responsibilities of the separate assignment APIs below.
A missing match is not an
outward-rounded nonexistence certificate, and the fractional tolerance is not
a Cartesian site tolerance or physical accuracy guarantee. Only explicit
`cell.symmetry.space_group` jobs invoke the origin-search/assignment path;
ordinary and conventional-only diagnostics do not.

### Embedded Hall reference catalogue

`qemicore_pbc::hall::run(&ctx)` loads the bundled ordinary reference catalogue
without reading files or invoking an external symmetry engine. All six native
Hall integrations and three private integrity/decoder/refusal tests pass, along
with the 33-test periodic library, seven origin integrations and rebuilt 183-test
workflow library. Four-crate all-target strict lint, warnings-denied periodic/
workflow documentation and offline workspace compilation also pass.
This is a reference API, not a space-group assignment job.

The returned caller-owned catalogue provides `entries()` and `entry(hall_index)`.
Each entry exposes immutable metadata and exact operations, retaining upstream
ordering. `hall_index` is the source-specific setting index from 1 through 530;
it is not the separate `international_number` from 1 through 230. Hall symbol,
short/full international symbols, source choice label, centering and source
point-group index remain distinct. Centering is derived from exact pure
translations and checked against the Hall lattice symbol. The raw enum is
separately retained as `source_centering`: all forty B-centered settings in the
pinned source use `PRIMITIVE` there. No source table bytes are changed to hide
that distinction. `ExactOperation::fractional()` converts the
integer rotation and translation numerators over twelve to the existing affine
operation type for consumers such as the native origin matcher.

Every load verifies pinned BLAKE3 fingerprints for the data, provenance manifest
and license, then checks complete coverage, unimodularity, identity, duplicate
absence, centering translations and all 398,298 exact ordered products. The
fixed catalogue contains 7,388 operations. `hall::MANIFEST`, `hall::LICENSE`,
`hall::SOURCE_COMMIT` and `hall::DATA_BLAKE3` expose the bundled provenance without
filesystem access. Preserve the reference notices/license in distributions.

The conservative 949,760-byte storage reservation is below the shared 1 MiB
tracking threshold and intentionally uncharged by that policy. No global cache
retains a hidden dynamic allocation. Entry-level progress and product/hash-loop
cancellation are cooperative; cancellation returns no partial catalogue.

The catalogue alone does not search crystal bases/origins, select a standard
setting, validate sites or assign a space group. It contains no Wyckoff positions,
magnetic groups or layer groups. Existing periodic jobs remain unchanged.

### Same-basis Hall reference matching

`hall::matching::run(&ctx, &catalogue, operations, origin_settings)` searches all
530 reference settings for origin compatibility in the supplied fractional basis.
All six native regression cases pass outside the checkout with empty PATH
(12.21 s), along with scoped warnings-denied lint/documentation and offline
workspace checks. The identity is `native-hall-origin-search/1`.
Both compiled capability tests pass, including registration of this module and
its entry point/citations; this metadata check does not verify the search numerics.

The caller loads a validated catalogue once and supplies explicit origin tolerance
and positive candidate/pair ceilings. Input validation and every reference search
share those ceilings; they do not reset for each setting. Exact rotation-multiset
inequality skips an impossible setting. Every remaining setting uses the native
full-operation origin matcher. Exhaustion returns an error, never partial matches.

`Matches::entries()` retains every compatible Hall index in ascending order and
one deterministic origin per setting. Subtract that origin from input fractional
sites to reach the reference operations. Recover the setting's separate symbols,
international number and origin-choice label through `Catalogue::entry(index)`.
Multiple compatible origin choices are retained; the API does not select one.
`origin_searches()`, `candidates()` and `pair_tests()` expose bounded search work,
with validation included in the latter two counters. The `hall-matching` context
emits progress for each visited setting and checks final-event cancellation.

This is not automatic space-group assignment: metric/site symmetry and group
completeness remain the caller's responsibility, and no basis-setting change is
searched. An empty list can mean that the basis needs changing. No preferred
setting, Wyckoff labels, physical accuracy, noisy-geometry fitting or periodic job
dispatch is implied. The API borrows the embedded catalogue and needs no external
symmetry engine, data download or additional dependency.

### Wyckoff reference lookup

`wyckoff::run(&ctx, &hall_catalogue)` loads the embedded ordinary reference:
3,467 positions across all 530 Hall settings. All seven new native cases pass:
four integrations (3.23 s) and three private cases in the 36-test periodic library
suite (0.92 s; latest rerun 0.93 s), outside the checkout with empty PATH. Scoped
warnings-denied lint/documentation, offline workspace compilation and both
compiled capability checks also pass. This is **not** assignment of Wyckoff letters to atoms.

`Catalogue::setting(hall_index)` returns a general-to-special slice; `positions()`
returns the complete table. Each position retains its case-sensitive letter
(including uppercase A), multiplicity, site-symmetry symbol, exact coefficient
matrix, translation numerators over 24 and rank. The coordinate convention is
`f = coefficients * parameters + translation / 24`. These matrices may be
singular: they are coordinate projectors, not crystallographic rotations.

The loader checks exact-byte hashes of data, manifest and retained license;
projector idempotence, rank, ordering and general positions; and all 60,675
symbolic group-action products against the caller's validated Hall catalogue.
Every distinct symbolic orbit must have the stated multiplicity. Cancellation
is checked during each product and after the final progress event. The bounded
936,704-byte retained reservation follows the unchanged sub-1-MiB allocation
policy; no hidden cache, filesystem access, external engine or download is used.

Reference multiplicities are generic. Special parameter values can have smaller
orbits and must be reclassified; applying a coordinate map alone does not assign
a site's letter. Point classification, physical Hall/Wyckoff assignment and job
integration are separate APIs described below, as is minimal parameter
extraction; additional basis-setting search remains open. No magnetic/layer data is included.

The explicit BSD-3-Clause source notice and project license were reviewed before
import. `data/symmetry/wyckoff-manifest.json` pins sources, hashes, obligations and
review limits. Notices must accompany source and binary distributions; royalty-free
redistribution is neither public-domain status nor a patent-clearance opinion.

### Reference-frame Wyckoff point classification

`wyckoff::site::run(&ctx, &hall, &wyckoff, hall_index, fractional, settings)`
classifies one fractional point in an **explicitly chosen reference basis and
origin**. All six native integrations pass outside the checkout with empty PATH
(5.16 s), covering all 3,467 generic reference labels and 13,221 distinct special
coordinates, including 4,263 reduced-multiplicity cases. Scoped strict lint,
documentation, workspace and capability checks also pass. This is a verified
assignment building block, not automatic identification of a crystal's Hall setting.

The point's complete reference-group orbit determines its actual multiplicity.
Only coordinate maps with that multiplicity are considered. A candidate passes
when some group image is a fixed point of its idempotent affine coordinate map.
Consequently special parameter values are reclassified rather than retaining a
general position's larger multiplicity. The result gives the case-sensitive
letter, actual multiplicity, group-order/multiplicity stabilizer size, reference
site-symmetry text, free-parameter rank and first lexicographically passing image.
The image is not snapped; it also supplies a redundant projector parameter
vector to within the recorded componentwise residual.

Settings require a fractional tolerance in `1e-12..=1e-6` and positive whole-call
pair/projector test ceilings. Pair separations in `(tolerance, 2*tolerance]`,
non-equivalence, unequal orbit-class sizes, multiple passing letters or a competing
near-matching letter are refused. Exhaustion returns `UNSUPPORTED`, never a partial
label. Cancellation includes the final progress event. The bounded scratch
reservation is at most 319,488 bytes under the unchanged small-allocation policy.

There is no lattice metric, species or whole-crystal validation in this API. The
caller must establish the reference frame and complete physical symmetry before
using the label for an atom. No Cartesian tolerance, coordinate idealization,
minimal parameter extraction, automatic basis/origin matching or job dispatch is
implied. Floating-point classifications are measured, not symmetry certificates.

Licensing review (2026-09-22): this is native elementary orbit/fixed-point
algebra using the already reviewed and attributed BSD-3-Clause reference data.
No new upstream implementation, data source, dependency or runtime is imported;
the retained license obligations and patent-review limits still apply.

### Minimal independent reference-point parameters

**Scoped numerical and strict checks pass.**
`wyckoff::parameters::run(&ctx, &hall, &wyckoff, hall_index, fractional, settings)`
uses the same explicit reference frame and `site::Settings` as the point
classifier. It classifies first, so a special coordinate gets the actual lower
rank rather than the free parameters of its generating general position.

`assignment()` retains the unchanged point classification. `parameters()` is a
slice of exactly that position's rank: each entry gives the original x/y/z
parameter `axis`, an integer affine `direction`, and its `value` in `[0,1)`.
Fixed positions return an empty slice. `offset_twenty_fourths()` retains the
exact affine offset, and `reconstructed()` evaluates
`offset/24 + sum(direction * value)` without wrapping or changing the input.
Its fractional-torus discrepancy from the selected representative is reported
as `max_residual()` and must pass the original classification tolerance.

Column independence is checked exactly: the selected columns must number the
reference rank, their corresponding rows must form an identity minor, and their
free-axis offsets must vanish. The current reviewed maps all have this structure;
unsupported maps are refused instead of using approximate rank truncation.
This is a minimal coordinate parameterization of the selected representative,
not uniqueness across settings, noisy-geometry fitting or a physical certificate.
Whole-call classification work limits remain unchanged, extra work/output is
constant-size, and final cancellation returns no result.

All-reference generic/special-coordinate, reconstruction, refusal, cancellation
and thread tests pass: ten point-suite cases include the four new parameter
integrations covering 3,467 generic references and 13,221 special-coordinate
cases. Private exact-selector guards pass within the 42-case periodic library.
The crystal/job adapter in §[Physical Hall and Wyckoff assignment of a conventional crystal](#physical-hall-and-wyckoff-assignment-of-a-conventional-crystal)–4.17.14 retains this metadata; all-type,
workflow and CLI parameter checks also pass. Citation-registry repair passed its
rebuilt common-library and strict checks. Final capability-metadata refresh also
passes. The licensing review reuses the existing attributed
BSD-3-Clause tables and native elementary algebra; no new source material,
dependency, script or runtime is introduced. Retained notices and patent-review
limits remain unchanged.

### Physical Hall and Wyckoff assignment of a conventional crystal

`hall::crystal::run(&ctx, &conversion, &hall, &wyckoff, settings)` consumes a
completed native `conventional::crystal::Conversion`. Version 3 first tries the
unchanged conventional basis, then the other 23 proper signed-axis permutations
in lexicographic matrix order when needed. Each attempt searches all 530 Hall
settings with shared origin ceilings. The first basis admitting the requested
setting, or any setting when no preference is supplied, supplies the separate
reference frame. Version-3 native tests pass: seven batches covering all 230
international types, four proper-axis regressions, all six existing physical
integrations and 42 library cases, outside the checkout with empty PATH. The
all-type tests use rational orbit fixtures from the reviewed catalogue, not an
independent experimental or reference-source validation. The four basis cases
cover the observed type-205 mismatch, global origin limits, first/final-attempt
cancellation, requested monoclinic settings and chirality/basis/thread invariants.
The rebuilt 183-test workflow library, all 44 periodic workflows and all five
standalone CLI cases also pass. The common library exposed a duplicate citation
key for an existing source; the card now shares the existing key and generated
references are refreshed. All 82 fresh common-library cases now pass, including
citation uniqueness, bringing this selected verification set to 383 distinct
passing tests. Refreshed library lint, common documentation and offline workspace
compilation also pass. Final compiled capability tests, standalone capability
JSON and metadata-library lint pass.

All compatible settings in the selected basis must agree on one international
number. The caller can request a Hall index; otherwise the smallest compatible
index in the first passing basis is chosen. `matches()` retains that basis's
algebraic alternatives and local origin-search counts. `diagnostics()` reports
basis attempts and total origin searches/candidates/pair comparisons across all
attempts. Only `selected()` receives physical validation and site labels.
No unique universal origin or standard setting is claimed.

The selected exact reference operations are checked against the shifted crystal's
metric and atomic sites with an independent Cartesian tolerance. Each operation
must map every site to exactly one same-element target, bijectively. Every pair
of site permutations must compose to the permutation of the corresponding exact
reference operation product. Mere existence of a site bijection is insufficient.
The subsequent integer-image guard also retains each wrapped site's lattice
image `n_gi`. For every product it checks, exactly,
`n_g,pi_h(i) + R_g*n_hi - n_gh,i = t_g + R_g*t_h - t_gh`;
the right-hand side is the integer translation carried by the chosen reference
representatives. Discarding that carry would incorrectly reject screws/glides;
discarding the image lifts would miss inconsistent periodic branches. Four new
private regressions for this guard pass in the 46-case library snapshot before
the fitting refactor; that shared-action refactor needs fresh verification,
separate from the earlier 383-test parameter-integration record above. This guard does not
fit lattice vectors or site coordinates and is not automatic noisy-group search.
Physical orbit sizes must then equal the point classifier's multiplicities, and
all members of an orbit must have consistent Wyckoff labels.

`sites()` retains conventional-site order, the smallest equivalent-site index,
and primitive-site/centering-coset lineage. `crystal()` preserves the species and
Cartesian body, with only the recorded lattice-axis change and origin shift.
`reference_transform()` returns the proper signed permutation P. Reference
lattice rows are `P * conventional_rows` and fractional sites are
`P * f_conventional - origin`; the origin is expressed in the new axes.
`basis()` retains the **source** conventional matrix relative to the primitive
input. Compose P with that matrix for the reference basis, and use the caller's
primitive reduction to connect it to the original input cell.
Neither the source geometry nor ordinary-job charges/energies are changed.

Settings provide aggregate origin and point-classifier ceilings; origin budgets
do not reset per basis and point budgets do not reset per atom. Separate limits
bound the physical site validator's
`m*n²*(n+1)` matching work, `m*n²` unique-map target visits and `m²*n` permutation
and integer-image products. The image records fit the existing 32-byte per-map
scratch allowance, checked by a layout regression. The shared validator's separate affine closure work is bounded by the
reference operation count. Output and variable-sized action scratch use the
shared reservation policy; cancellation after the final site discards all output.

Arbitrary shears, rescaling and reflections are not searched; universal basis
coverage and noisy-coordinate fitting remain open. Minimal point parameters
are implemented in [Minimal independent reference-point parameters](#minimal-independent-reference-point-parameters) and retained with each site in version 3, verified
within the stated reference-frame domain. A missing match within the proper signed-axis family returns
`UNSUPPORTED`, not “no space group.” Results
are tolerance-validated diagnostics, not outward-rounded physical certificates.

Licensing review (2026-09-22): the retained BSD-3-Clause reference terms and
the workspace's Apache-2.0 native-code policy were checked before this composition.
No new upstream implementation, reference source, dependency, script or runtime
is introduced; required notices and the existing patent-review limits apply.

## Noisy structures: candidate actions and translation frames

The entries from here to the end of the chapter form the pipeline for
structures whose coordinates only approximately obey a symmetry. This section
has the algebraic stages: lifted site actions, conservative candidate pools,
compatible action groups, and the translation frames and primitive searches
built from them. None of them selects or fits a physical symmetry.

### Exact translation recovery for lifted site actions

`symmetry::lifted::run(ctx, rotations, images, site_count, max_products)`
constructs an exact multiplication table and rational translations from a
supplied closed rotation/permutation action and consistent integer image lifts.
Images are operation-major; each maps one source site to a target and an i32
lattice image. Rotations are unimodular, with coefficients bounded by 1024;
group order is at most 384. Identity, bijections and distinct rotation/permutation
pairs are required. Output translations are integer numerators divided by the
group order, in input operation order, without wrapping or origin adjustment.

The carry `n_g,pi_h(i)+R_g*n_h,i-n_gh,i` must be independent of source site.
Its finite average gives a translation cochain, whose exact rational composition
relations are separately verified using checked arithmetic. Explicit work
admission counts `m*m*(2*n+1)` permutation/carry site visits and final pair
checks; initial indexing and ordered-map comparisons are additional work.
Scratch and retained-output allowances are documented on the API. Overflow,
resource exhaustion and final cancellation return no partial result.

The 59-case native library suite passes, including all seven new algebraic and
resource regressions and the expanded all-530 Hall-action check. Final-source
warnings-denied lint and documentation pass; broader integration and compiled
registry refresh are pending. This is a prerequisite for
unknown-origin fitting, not a complete fitter or automatic symmetry search.
It takes no lattice, coordinates or species, so accepted actions may still be
physically impossible for the intended crystal. Coordinate/image matching,
noncollapsing motif projection, metric fitting, origin policy and final physical
revalidation remain separate requirements. No external runtime or new data is
needed; a scoped native-algebra rights review was made.

### Guarded candidates for noisy symmetry search

`symmetry::candidates::run(ctx, lattice, strain, limits)` returns a conservative
pool of integer rotations for a requested principal-strain bound in `0..=0.25`.
This library API does not add a job control or change the original cell. It
encloses arithmetic on the stored lattice using adjacent binary64 endpoints,
including the cofactor inverse, integer-column bounds and necessary length/Gram
filters. It requires Rust's normal IEEE rounding/gradual-underflow environment;
representative runtime checks reject observed violations. Unsupported arithmetic,
unresolved inverses and possible coefficients beyond 1024 are refused. There is
no empirical epsilon, rounded reciprocal-basis oracle or silent box clipping.

Callers provide `Limits { vector_trials, rotation_trials }`. The first counts
all vectors in the three complete boxes; the second counts all triples of
retained columns. Every output has exact determinant ±1, and matrices are sorted
lexicographically. Output reports both counts and inclusive component bounds.
Scratch admits `128*vector_trials+4096` bytes; output retains
`64*rotation_trials+4096` until drop, under the existing small-allocation policy.
Work/memory exhaustion and cancellation never return a partial pool.

Necessary filters deliberately admit false positives, including possible
infinite-order shears. The pool need not close, preserve one common strained
metric, match sites, or respect slab/wire periodic-axis flags. It is not a group,
Hall assignment, primitive reduction, origin solution or physical certificate.
Compatible group selection, lifted site matching, metric/motif fitting and
independent final validation remain required. The implementation uses
only reviewed existing Rust APIs and native algebra; a scoped rights/adoption
review was made. No external package, data or runtime is required.

### Anchored site/image candidates

`symmetry::site_candidates::run(ctx, crystal, settings, limits)` constructs a
conservative edge pool for one explicitly supplied rotation and anchor pair.
Settings name the integer rotation, `[source, target]` anchor indices, finite
principal-strain bound in `0..=0.25` and nonnegative fitted-metric site-displacement
bound. Rotation entries are bounded by 1024, determinant is ±1 and periodic and
nonperiodic axes cannot mix. This does not assert that a nearby metric makes
the rotation a physical isometry.

For site correction bound `d` and strain `s`, the necessary anchored radius is
`4*d/(1-s)` in the original metric. Exact periodic integer floor gauges and
enclosed remainders preserve the stored coordinate, including rounding at a
cell face. The cofactor inverse bounds complete image boxes; every possible
same-species image is tested. The anchor has its requested target and zero lift,
and other rows cannot use that target. Multiple images and ambiguous targets
are retained. Returned `SiteImage` lifts refer to the original unwrapped sites,
not a rounded canonical copy. Periodic coordinates require magnitude below
`2^52`; image boxes and transported lifts must fit i32. Unsupported boxes refuse
instead of clipping. Nonperiodic image components remain zero.

Callers provide positive `Limits { site_pairs, image_trials }`. Pair work is
`2*N*N`, counting both full passes and rejected pairs. Image work counts every
complete box visit, including Cartesian rejections. Scratch reserves
`128*N+4096` bytes; output retains `64*(image_trials+N+1)+4096` until drop, under
the existing small-allocation policy. Counts exclude fixed-size bounds,
coordinate preparation and bookkeeping. Work/memory exhaustion, arithmetic
refusal and cancellation never return partial rows.

The result provides ordered alternatives by source, request settings, both work
counts and the radius upper endpoint. Empty rows mean an anchored bijection is
impossible; nonempty rows do not prove that one exists. A compatible selection
is still needed before using `lifted::run`, followed by physical fitting and
validation. No ordinary-job control, automatic-discovery flag, geometry change,
external dependency or runtime is added. A native methodology adoption and
licensing review was made.

### Compatible anchored action groups

`symmetry::action_groups::run(ctx, crystal, settings, limits)` composes the
guarded rotation and site/image pools with complete bijection enumeration and
finite subgroup closure. It uses the first least-populous-species site as one
fixed source anchor and visits every same-species target anchor. Image lifts
remain in original unwrapped site coordinates. Distinct image branches are
not merged just because their rotations and permutations agree.

Each product is normalized by subtracting its anchor image vector. A branch
with a missing product or conflicting lifts for one rotation/permutation is
incompatible with a finite group. All closed finite subgroups are retained,
including nonmaximal groups; action indices and groups have deterministic
lexicographic ordering, not a physical ranking. An attempted closure needing
more than 384 members refuses the whole request. It does not silently truncate
or establish that the larger closure would be finite.

Settings supply total prospective principal-strain and site-displacement
bounds. Every work/output limit is explicit: guarded vectors/triples, aggregate
site pairs and image visits across anchors, retrieved assignment edges,
retained actions, subgroup/action extension visits, weighted product work and
retained groups. Assignment work includes used-target rejects, extension work
includes already-present generators, and each attempted ordered product costs
`N+1` units even on early rejection. Comparisons, sorting and preparation are
additional. Nested pools keep their own admissions; outer scratch reserves
`128*(N+385)+4096` bytes, retained actions `64*max_actions*(N+2)+4096`, and
retained groups `64*max_groups*(384+8)+4096`. Existing small-reservation
exemptions apply. Cancellation, overflow or any exhausted ceiling returns no
partial output, best-so-far group or P1 fallback.

These are algebraic candidates, not verified physical symmetries. A common
metric/motif, origin, primitive frame and source-relative physical corrections
still need to be fitted and validated. Original geometry, detector tolerances,
Ewald calculations and job controls are unchanged. This API does not enable an
automatic-discovery or accuracy-certification capability flag. Its selected
438-case native/integration cohort, strict checks and standalone 59-method
capability audit pass. These checks predate and do
not validate the subsequent joint fitter below.

### Pure-translation candidate discovery

`qemicore_pbc::symmetry::translation_search::run(ctx, source, settings, limits)`
accepts an original bulk crystal, `action_groups::Settings`, and explicit
`translation_search::Limits` for aggregate site-pair, image, bijection, action,
extension, product and group work/storage. There is no rotation-search ceiling:
the native search fixes `R=I` before enumeration and its rotation vector/triple
counters are exactly zero. An elongated supercell need not fit an unused
full-rotation coefficient box; the existing site/image numerical guards still
apply.

The result exposes `groups()` and original `source_hash()`. Every candidate
action retains all source-site images, and every compatible finite subgroup is
kept, including nonmaximal groups and alternative image branches. Candidate
ordering is deterministic, not a choice of physical symmetry. Source coordinates,
species, lattice, charges and ordinary-job behavior remain unchanged.

These are algebraic translation hypotheses, not a selected primitive lattice.
A group may be nonfaithful on physical positions or lack a common bounded fit.
Use the separate exact translation-frame and original-source fitting APIs for
subsequent checks, and never interpret an undifferentiated downstream refusal as
proof of infeasibility. No partial best group or P1 fallback is returned after
exhaustion. Physical selection and the ordinary-job adapter are separate,
later entries.

The wrapper adds only fixed-size source identity; existing action/group scratch,
retained output, source-hash and nested site-pool admissions apply. No rotation
pool is allocated. Work counters remain aggregate across all anchors/branches;
overflow, unsupported domains, memory/work exhaustion and cancellation refuse
the whole request. The pre-code review found reuse of existing native
algorithms and reviewed Rust APIs, with no import, dependency or external runtime.

### Exact translation-subgroup frames

`symmetry::translation_frame::run(ctx, crystal, rotations, images, max_products)`
extracts an exact integer frame from a supplied complete lifted action. It reads
the crystal's species, order and periodicity, not its coordinates. The returned
frame contains the translation multiplicity `k`, integer row matrix `H` with
primitive basis `(H/k)*B_source`, integral coordinate transform `A=(H/k)^-T`,
translation-operation indices and source-ordered orbit representatives. Every
original site retains its representative index and integer image `ell_i`.

The identities and divisions are checked with integer arithmetic. Translation
residues must be distinct and their orbits free and same-species. Residues build
the lattice, but unwrapped cochain and image gauges determine site transport;
no wrapping or rational rounding is used. The original geometry is unchanged.
This frame is primitive only relative to the supplied translation subgroup;
it does not establish automatic discovery, maximal physical translations or a
validated fit. Future primitive fitting must keep **every** observation
`A*f_i-ell_i` as a separate displacement constraint, not only representatives.

The explicit product ceiling bounds the lifted resolver's `M*M*(2*N+1)` work.
Additional frame/orbit validation costs `O(M*N+k*N+k*k)` plus three-column
Euclidean row reduction. Separate scratch/output reservations are
`256*(N+M+1)+4096` and `128*(N+M+1)+4096` bytes; the latter is retained until drop.
The lifted resolver has its own reservations during construction. Existing
small-reservation exemptions apply. Cancellation, overflow, resource exhaustion
or inconsistent algebra returns no partial frame. The scoped rights review
found existing native routines only, no new dependency, runtime or script.

`symmetry::translation_frame::classify` accepts the same arguments and returns
`Result<Candidate>`. `Candidate::Frame` has the identical accepted frame;
`Candidate::Rejected` contains either a nondivisible source-site count/kernel
order or two supplied operation indices with the same exact residue/denominator.
These are obstructions to this candidate's faithful/free frame, not proof that
the physical geometry cannot have a different group or quotient. Callers must
keep the supplied ordered action/source identity with the outcome. The public
classifier boxes only the fixed-size frame header within the existing retained
allowance; `run` remains unboxed. No new large allocation is required.
Rejection releases all reservations; accepted
frames retain the usual storage. All other failures—including invalid inputs,
species, orbit/index/image inconsistencies, integer arithmetic, exhausted limits
and cancellation—remain errors. Never filter candidates by catching arbitrary
errors. Classification checks cancellation after either complete outcome; the
existing `run` API keeps its original rejection text and progress behavior.

### Source-bound translation-frame families

`qemicore_pbc::symmetry::translation_frames::run(ctx, source, candidates, limits)`
classifies every group in a borrowed `translation_search::Candidates` family.
The source hash is recomputed with its normal admission and must match the
search's original ordered/unwrapped source identity. Changed stored gauges,
site order, species or lattice require a matching new search.

The output exposes `candidates()`, `source_hash()`, `group_count()`,
`outcome(group_index)` and `product_tests()`. Every original group keeps one
`translation_frame::Candidate` outcome, including both exact rejection variants
and nonmaximal accepted groups. Local operation indices refer to that group's
members in the borrowed search, which remains alive with its original storage.
No group is ranked or silently omitted. An accepted frame is not a physical fit,
proof of maximal translations or a selected primitive cell. All original sites
still require separate downstream fitting constraints.

`Limits` requires positive `max_groups` and `max_products`. Before classifying
any group, preflight the group count and the aggregate resolver work
`sum_g m_g*m_g*(2*N+1)`. These ceilings are not reset per candidate. Positive
ceiling exhaustion is `UNSUPPORTED`; other input, arithmetic, memory or
cancellation errors propagate without a partial family or a physical
infeasibility claim. Source hashing, packing and additional exact classifier
algebra are separate from this resolver-work counter.

Retained outer admission is `128*(max_groups+1)+4096` bytes, even if fewer
groups are present. Packing scratch admits `64*max_g(m_g)*(N+2)+4096`.
Normal source hashing precedes these reservations; nested classifier storage
and every accepted frame's retained admission are additional. Borrowed search
storage is neither released nor double-charged. Existing small-reservation
exemptions apply. Entry, per-group and completion cancellation release all new
storage on error. No ordinary-job automatic-fitting flag is enabled. A
pre-code licensing review was made; no dependency, external runtime or import
is added.

### Guarded supplied-primitive action search

`qemicore_pbc::symmetry::primitive_search::run(ctx, source, frame, settings, limits)`
accepts an original bulk crystal, a supplied exact `translation_frame::Frame`,
and the existing `action_groups::Settings` and aggregate `Limits`. It returns
conservative algebraic candidate groups acting on unwrapped primitive
representatives, not a selected physical symmetry or fitted crystal.

The native implementation encloses `B_p=(H/k)*B_source` and `y_r=A*f_r-ell_r`
directly from stored source values. Both candidate pools use that enclosed
basis, with cofactor-derived inverse bounds and full coordinate-gauge remainders
across cell faces. A rounded primitive cell or reciprocal is never used as the
exact candidate oracle. All admitted image branches and nonmaximal subgroups
remain candidates, under the same aggregate counters as ordinary action search.

The result exposes `groups()`, original `source_hash()`, exact frame matrices,
translation multiplicity, representatives and **every** original mapping/image.
Representatives suffice for necessary search bounds only: physical fitting must
still keep all original observations and independently validate original-source
strain/displacement. An unresolved fit is not evidence of infeasibility and
must not eliminate a competitor or justify selecting a smaller group.

Outer scratch reserves `256*(N+P+1)+4096` bytes and retained lineage reserves
`128*(N+P+1)+4096`, alongside normal source-hash and nested search admissions.
The supplied frame retains its own reservation. Extra preparation is O(N+P);
search ceilings use P representative sites and never reset between anchors.
Existing IEEE, finite-enclosure, coefficient, coordinate/image and small-memory
exemption domains apply. Unsupported arithmetic, unresolved determinants,
exhaustion or cancellation returns no partial result or P1 fallback.

A scoped methodology review was made. This reuses native
code and reviewed Rust APIs, with no new dependency, imported code/data or
external runtime. Automatic translation discovery, physical selection, Hall
classification and ordinary-job dispatch are not enabled. No physical accuracy
certificate is claimed.

### Source-bound primitive-search families

`qemicore_pbc::symmetry::primitive_searches::run(ctx, source, frames, limits)`
searches every accepted frame in a borrowed `translation_frames::Frames`.
The original ordered/unwrapped source hash must match. Necessary strain and
displacement bounds are inherited from the original translation search, so this
stage cannot silently substitute incompatible bounds for its input universe.

The output exposes `frames()`, `source_hash()`, `frame_count()`, `outcome(index)`,
`work()`, `action_count()` and `group_count()`. Each frame keeps either its exact
rejection or complete `primitive_search::Candidates`, in unchanged order. The
borrow preserves original frame/action binding. Group and action totals are
sums, not deduplicated physical symmetries. No candidate is ranked or selected;
all original observations remain required for source-relative fitting.

`Limits` requires positive `max_frames` and all nine `search` ceilings. Each
accepted frame receives the componentwise remaining allowances after earlier
actual work and output counts. Exact rejected frames consume no search work,
including after an allowance reaches zero. A further accepted frame requires
positive remainders. Positive ceiling exhaustion returns `UNSUPPORTED`; every
other unresolved error propagates, without a partial family or inferred
infeasibility. Preparation, hashing and comparisons are extra to work counters.

Outer retained admission is `128*(max_frames+1)+4096`, plus nested search
reservations based on remaining action/group ceilings. The sum of those
reservations can exceed a count-based estimate of the retained results; this
API makes no compact-memory claim. Borrowed inputs keep separate reservations.
Normal source hashing precedes outer storage; nested hashing and small-allocation
exemptions remain unchanged. Entry, per-frame and final cancellation drop all
new storage. No ordinary-job automatic-fitting flag is enabled. A pre-code
licensing review was made; no import, dependency or runtime is added.

## Noisy structures: fitting

Fitting entries return a separate fitted crystal, or a typed unresolved
outcome, for a supplied reference or candidate action. The first needs a Hall
reference already in the crystal's frame; the rest fit candidate actions from
the previous section.

### Explicit-reference-frame lattice and site fitting

`hall::fit::run(&ctx, &crystal, &reference, settings)` returns a separate fitted
crystal. The caller must supply a complete embedded Hall reference already
expressed in the crystal's basis and origin; this is not automatic noisy-space-
group discovery. Opt-in ordinary job/CLI dispatch is described above; its native
workflow and standalone CLI numerical regressions pass.

The native policy averages `R^T G R` over the group and realizes that invariant
metric through a positive symmetric Cartesian strain. It then averages the
validated lifted affine action to project coordinates in a fixed periodic-image
branch. Input species, order, handedness and unwrapped images are preserved.
Final rotations, unique element-preserving site maps and all exact image/permutation
products are revalidated. Crossing a representative-cell face is handled as an
integer gauge change; changing the selected physical image branch is refused.

Settings require explicit initial and final Cartesian tolerances, a principal-
strain bound no larger than 0.25, an internal-displacement bound and aggregate
two-pass work ceilings. Realized-metric residuals use a fixed relative `1e-10`
guard, separate from the caller's Cartesian site tolerances; final rotation
validation independently applies the existing relative `1e-10` metric policy.
Neither threshold is relaxed for noisy input. `fractional_corrections()` reports actual output-minus-
input fractions. Diagnostics distinguish homogeneous strain from internal-site
displacement measured in the fitted lattice, and report original/final operation
residuals. Nothing replaces calculation geometry or changes an energy budget.
This is neither a global closest-crystal/minimum-strain optimizer nor a physical
or outward-rounded symmetry certificate. Ambiguity, excess changes, invalid
metrics, exhausted resources and final cancellation return no partial fit.

All six fitting regressions pass in the initial 52-case library run: analytic
cubic/screw cases, all 530 explicit settings, refusals/work limits, orientation/
handedness/order/image/thread invariants, memory admission and final cancellation.
All four basis, seven all-type and six physical-crystal integrations also pass,
for 69 distinct selected tests. The repaired final-source 52-case library rerun
also passes (61.78s), alongside warnings-denied periodic all-target lint and
documentation. The separate public fit-before-detection integration also passes.
The job-adapter cohort passes 321 distinct cases: 82 common-library, 183
workflow-library, 50 periodic-workflow and six standalone CLI tests. This includes
all six new fitting workflow cases and the standalone fitting CLI case, covering
unchanged Ewald quantities, source lineage, 16 cache mutations, admission,
cancellation and 1/2/8-thread identity. Tests run outside the checkout with empty
PATH; standalone CLI child commands clear the environment. Repeat cases are not
counted as new tests.
A scoped licensing check was made for native algebra and existing
BSD-3-Clause data. Notices remain; no new code/data imports, dependencies, runtime
services or scripts are introduced, and patent clearance is not claimed.

### Bounded joint metric/site/origin fitting

`symmetry::joint_fit::run(ctx, crystal, rotations, images, settings, limits)`
fits one supplied complete lifted action on a bulk crystal. It jointly adjusts
the inverse metric, unwrapped fractional sites and a uniform origin, using
native affine/positive-semidefinite product projections with correction buffers.
The exact lifted solver first validates products and rational carries; species
changes and duplicate affine operations with different permutations are refused.

Every request supplies strain in `0..=0.25`, a nonnegative internal displacement,
a positive Cartesian validation tolerance, a positive iteration ceiling and an
exact-product ceiling. Validation tolerance does not enlarge the strain or
displacement bound. Each affine iterate is independently realized as a positive
Cartesian strain; actual stored output coordinates, metric, supplied image
branches and translation products are checked. The first passing witness is
returned as a separate crystal, with translations, fractional corrections,
origin and measured diagnostics. Original geometry, charges and jobs are unchanged.

Small steps are not success, and exhausted iterations mean unresolved—not
infeasible. Positive-displacement blocks are normalized by their search radius.
The search subtracts the validation tolerance from displacement and `1e-10` from
strain only when each result is positive; final acceptance uses the unchanged
original bounds. This explicit interior-search policy may leave exact-boundary
or ill-conditioned feasible inputs unresolved.
The `1e-10` relative numerical frame/metric guard and floating eigensolver checks
are not outward certificates, a nearest-fit guarantee or physical accuracy
validation. This API does not discover/select actions, primitive cells or Hall
settings, and enables no automatic-discovery job flag. Verification is in progress.

Separate scratch admissions are `2048*(N+M+1)+4096` and `16*M*N+4096` bytes;
output retains `128*(N+M+1)+4096`. The exact lifted solver keeps its own
admissions. Small-allocation exemptions are unchanged. At most the requested
number of cycles performs `O(M*N+M*M+N)` fixed-size projection/validation work;
native eigensolver limits also apply. Cancellation and any refusal return no
partial or best-so-far geometry. No external optimizer, runtime, data or
dependency is required; a scoped methodology review was made.

`joint_fit::run_observed` additionally takes a slice of
`Observation { site, fractional }` before `settings` and `limits`. An observation
shares an existing variable site's fitted coordinate and uses the same source
lattice. Original crystal sites remain implicit observations; extras add
constraints, not replacements. Counts per variable must be invariant under
every supplied site permutation. Each observation retains a separate PSD block,
and final acceptance checks its original unwrapped coordinate against the actual
stored fitted site and lattice. A satisfied average is insufficient.

The returned `additional_corrections()` are fractional output-minus-observation
differences in caller order. The maximum-displacement diagnostic covers both
implicit and additional observations. With `Q` extras, the first scratch/output
admissions use `N+Q+M+1`; the mapping admission and exact-product ceiling still
use `N` variable sites. Each iteration costs `O(M*N+M*M+N+Q)`, using deterministic
source-indexed gathers. An empty extra list keeps the original numerical and
admission path. This API does not construct rounded primitive observations or
certify their relation to another source frame. Those transformations and their
independent physical witness remain downstream obligations. Extension verification
is in progress.

### Typed bounded fitting attempts

`qemicore_pbc::symmetry::joint_fit::attempt` and `attempt_observed` accept the
same supplied-action inputs and explicit controls as `run` and `run_observed`.
The observed form retains every original and additional observation as a
separate physical constraint. The empty-observation path is unchanged.

An attempt returns `Result<Attempt>`. `Attempt::Fitted` owns the existing
independently validated witness in a box. `Attempt::Unresolved` carries an
`IterationExhaustion` only when the bounded numerical loop finishes without
a witness. Its `iterations` counts actual affine candidates checked, and its
`products` is the actual initial lifted resolver work, not the caller's ceiling
or a total instruction counter. It contains no approximate output geometry.

Unresolved means feasibility is unknown: a larger allowance may find a witness,
and a failed attempt must not be treated as an excluded physical competitor.
Every other invalid-input/action/observation, numerical/domain, product/memory
or cancellation error remains an outer error. No broad error filtering,
automatic retries, modified tolerances or best-so-far/P1 fallback is performed.
The legacy entry points still return unboxed witnesses and their existing
exhaustion error, using the same evaluator and arithmetic.

Existing memory admissions apply. Only the successful header is newly boxed,
within the existing retained 4096-byte allowance; an exhausted outcome retains
no large allocation. Entry and completion cancellation guard both outcomes.
The separate `symmetry/joint_fit/attempt` completion event means the attempt
finished, not that a fitted structure or certificate was obtained. No ordinary-
job automatic-fitting flag or physical selection policy is enabled. The scoped
adoption reuses existing native code/APIs and adds no import or dependency.

### Source-relative supplied primitive fitting

`symmetry::joint_fit::primitive::run(ctx, source, frame, rotations, images,
settings, limits)` composes a supplied exact translation frame with a supplied
primitive rotation/image action. It is not automatic frame or group discovery.
The primitive source is a rounded numerical realization of `(H/k)*B_source`.
Every original observation `A*f_i-ell_i` remains separate: representatives are
implicit sites, and all others are additional observations in source order.
Integer coefficient/image conversions must be exact or are refused; subsequent
floating arithmetic is not an exact-source candidate-search oracle.

The observed joint fitter proposes a primitive witness. Independently reconstruct
the source-order lattice `A^T*B_primitive_fit` and each site
`(H^T/k)*(z_mapping(i)+ell_i)`, then check actual stored strain and every movement
against the original, unchanged bounds. Reverse lattice and site/image transport
must also meet the inherited numerical frame guard and explicit Cartesian
validation tolerance. Those residual tolerances never increase physical bounds.
A rounded primitive witness can pass while the source reconstruction fails;
in that case no fitted result is returned. This does not prove infeasibility,
and the first primitive witness is not a search for every possible witness.

The output retains both fitted geometries, the unchanged original source hash,
all representative/mapping/image lineage, actual source-relative corrections and
source diagnostics. Nested primitive diagnostics refer to rounded primitive
inputs and remain separate. No source geometry, point charge or ordinary job is
modified, and no maximal translation, nearest fit, automatic selection or
physical accuracy claim is made.

For `N` original and `P` primitive sites, outer scratch/output admissions are
`256*(N+P+1)+4096` and `128*(N+P+1)+4096` bytes, separately from source hashing,
the supplied frame and nested fitter reservations. Output admissions live until
drop. Extra transport/validation work is linear in `N`; the nested exact-product
ceiling uses the primitive count `P`. Resource exhaustion, cancellation or any
unresolved original-source check returns no partial geometry. A pre-code
rights review was made; existing native code only, no new dependency, runtime,
data import or script.

### Typed source-relative primitive attempts

`symmetry::joint_fit::primitive::attempt` accepts the same inputs as `run` and
returns `Result<primitive::Attempt>`. A boxed `Fitted` still requires both the
primitive witness and independent checks against every original source site and
the original lattice. Rounded primitive acceptance alone is never sufficient.

`Unresolved(IterationExhaustion)` exposes only exact primitive iteration-loop
exhaustion, without partial geometry. Its product count uses the P-site primitive
action even though all N original observations remain constrained. Preparation,
numerical, source-composition, work/memory and cancellation failures remain outer
errors. Neither exhaustion nor composition failure proves infeasibility; callers
must not silently discard unresolved competitors.

Legacy `run` retains its unboxed witness, arithmetic, error text, progress and
admissions. The successful typed header fits the existing outer 4096-byte
allowance; exhaustion releases all new large storage. The new
`symmetry/joint_fit/primitive/attempt` completion event is followed by a final
cancellation check for either outcome. It indicates completed execution, not a
physical certificate. Scoped native reuse was reviewed before implementation; no
new method, imported material, dependency or external runtime is added. Candidate-
family fitting, physical selection and ordinary-job integration are separate,
later entries.

### All-candidate source-relative fitting

`symmetry::primitive_fits::run(ctx, source, searches, validation_tolerance, limits)`
composes a source-bound primitive-search family with native source-relative
fitting. It rechecks the original source hash and inherits strain/displacement
bounds from the translation search. No separate, wider physical bounds are
accepted. The output borrows the original family, preserving exact frame and
group/action indexing.

Every frame returns its existing exact rejection or an ordered vector of group
outcomes. A group is either an existing primitive `Attempt` (fitted or iteration-
unresolved), or an `AffineCollision` rejection with local operation indices and
their common exact rational translation residue. Equal rotations and equal
translation residues identify the same affine operation for every free origin.
That witness excludes this representation as a group of distinct operations;
it does not establish general infeasibility of point fitting. Other failures,
including original-source reconstruction failures, abort without a partial family.
Unresolved competitors are never silently discarded.

All positive limits are explicit. Products include one exact classification
resolver pass for every primitive group and a second resolver pass inside every
faithful numerical attempt. `classification_products` is a subset of total
`products`, not an additional charge. Classification and required fitting work
are admitted before numerical fitting. Each numerical attempt gets the lesser
of the per-group iteration ceiling and the remaining aggregate iterations;
actual iterations are debited. Exact rejected groups/frames use no iterations.
Insufficient work before another faithful group refuses the entire family.

Outer metadata admits `128*(max_frames+max_groups+1)+4096` bytes, including
classification records live alongside output. Reused packing scratch admits
`64*max_g(m_g*(P_g+2))+4096`; nested resolver/fitter and source-hash admissions
remain, and successful nested witnesses retain their storage. Borrowed input
storage is independent. Entry, classification, group/frame and final completion
cancellation release all new storage. Fitted copies do not mutate the original
geometry or ordinary job. No physical winner, maximality or accuracy certificate
is declared; selection is a separate, later entry. A native-reuse review was
made; no external runtime, dependency, data or script is added.

### Joint fitting with original-source variables

`symmetry::joint_fit::source::attempt` accepts the unchanged original crystal,
source-bound exact constraints, existing explicit physical settings, and positive
iteration/product/projector limits. It rechecks source identity, transports the
canonical point action to the original basis, and uses the rank-preserving site
projector inside the native affine/PSD iteration. Every original observation
keeps its own displacement constraint; representative reduction does not replace
those bounds. The supplied primitive frame remains part of witness validation.

Success returns separate stored source and primitive crystals, source corrections,
supplied-primitive origin/translations, and measured diagnostics. Acceptance
independently checks actual source strain and every displacement, primitive
transport, metric invariance, all supplied image equations and translation
products. All original physical bounds remain unchanged. Matrix inputs are
scaled before native eigensolves; unresolved conditioning is refused without
dropping exact site constraints.

`Attempt::Unresolved` means exactly that the explicit iteration loop ended
without a validated witness. It carries actual iteration/product counts and no
best-so-far geometry. Invalid inputs, source mismatch, numerical/domain/resource
failures and cancellation remain errors. Neither outcome proves infeasibility
or authorizes discarding another candidate. Equivalent source equations alone
do not equate representation-specific physical validation paths. Family-level
fitting, physical selection and the ordinary-job adapter are separate, later
entries.

This native API adds no external runtime, dependency, table or script. Scoped
licensing, numerical and resource contracts were fixed before the code was
written.

### Complete original-source fitting families

`symmetry::joint_fit::source::family::run` attempts every group of an immutable
source-bound primitive-search family against the unchanged original crystal.
Strain and displacement bounds are inherited from the original translation
search; validation tolerance and all work limits are explicit caller inputs.
Each frame retains its exact rejection or all group outcomes in original order:
an independently checked fitted witness, typed iteration exhaustion, or an exact
affine-operation collision. No outcome is silently discarded or ranked.

Successful witnesses own their source/primitive geometry and retain the original
source hash and frame/group indices. The family borrows the search universe;
temporary canonical forms and row spaces are released between groups. Geometry
and its memory reservation move from the attempt without cloning or retaining
references to temporary constraints. Exact rows do not authorize fit reuse.

Aggregate work records classification, canonicalization and fitting products
separately: three resolver passes per faithful group, one per exact collision.
Canonical pairs, generated rows, nonzero reductions and actual iterations have
independent whole-family ceilings. Nested memory admissions remain additional to
outer metadata. Invalid input, arithmetic/domain/resource failure and cancellation
abort the whole call without returning a prefix. Iteration exhaustion is retained
as unresolved, not a proof of physical infeasibility.

This native composition introduces no dependency, external runtime or imported
material. Scoped licensing and accounting/ownership contracts were fixed
before the code was written. Physical maximality and ambiguity resolution
remain open here; the ordinary-job adapter is `cell.automatic_symmetry`.

### Validate a stored source against a target representation

`symmetry::joint_fit::source::validation::run` accepts an unchanged original
crystal, a stored proposed source, a source-bound target canonical form, explicit
physical bounds and a positive resolver-work ceiling. It does not project,
iterate, clone or alter the stored source. Instead it independently checks its
actual strain and every original-site displacement, source metric invariance,
target primitive transport, recovered-origin images and translation products.

`Outcome::Validated` borrows the exact stored source and target form and owns a
separately checked primitive witness, corrections/translations and measured
diagnostics. It reports actual resolver products, not a fictitious iteration
count. `Outcome::NotValidated` means only that this particular stored geometry
failed a physical check: another geometry may validate the same target. Invalid
inputs, numerical/domain/resource failures and cancellation remain errors.

This supports target-specific evidence even when exact row spaces agree;
equality alone does not replace physical validation. Family-wide reuse and
physical selection remain separate consumers. No ordinary-job flag or external
runtime is added. Its scoped native licensing and resource contract was fixed
beforehand.

### Complete-family donor-target evidence

`symmetry::joint_fit::source::family::cross::run(&ctx, &original, &fits, limits)`
checks every original fitted donor against every faithful target. The immutable
`Fits` now exposes `settings()`, retaining the exact strain, displacement and
validation tolerance used for its original attempts. Cross-validation inherits
these values; it cannot request looser ones. It canonicalizes each target once
and uses the unchanged stored-source validator for each donor.

The returned `Evidence` borrows `Fits`, preserving every original fitted,
iteration-unresolved and exact-rejection outcome. Its ordered donor indices and
per-frame/group checks retain the complete matrix, including `NotValidated`
entries and exact rejections. A successful receipt borrows the exact donor source
and owns its target primitive witness, corrections, translations, origin and
diagnostics. No source geometry is cloned, wrapped, projected or refitted.
A previously unresolved target can gain a validated receipt without erasing its
original attempt. Neither non-validation nor an empty donor list excludes it.

All six ceilings are explicit and positive: frames, groups, donors, checks,
resolver products and canonical pair tests. With D donors, total resolver work
is `(D+1)*sum_target(m*m*(2*P+1))`; canonical pairs are counted once per target.
Both are zero with no donors. Metadata admits
`256*(max_frames+max_groups+max_donors+max_checks+1)+4096` bytes independently of
nested admissions and retained validator outputs. Overflow, budget or numerical
failure and cancellation return no partial matrix. Evidence is not a physical
winner, maximality certificate or ordinary-job automatic-fitting feature.

## Noisy structures: exact comparison of candidate groups

These entries compare candidate groups in exact rational arithmetic: origin
matching and inclusion for operation sets in one basis, then canonical forms,
comparison, containment and site constraints for groups found in different
primitive frames of one source.

### Exact rational origin matching

The separate `origin::exact::run(ctx, source, target, limits)` API compares two
rational affine-operation sets in the same fully periodic basis. Each
`Operations` input borrows 1--384 unimodular integer rotations and equally many
`i64` translation-numerator triples, with one positive `u32` denominator.
Rotation coefficients have magnitude at most 1024. Integer translation images
are accepted; exact duplicate affine operations are refused. The caller remains
responsible for physical validity and group closure.

A completed `Search` contains the first verified rational `Origin`, or `None`
when no origin relates the exact supplied sets. It also reports source constraint
rank and actual candidate/pair counts. Subtract the returned origin from source
coordinates: `t_target = t_source + (R-I)*origin` modulo integers. The returned
origin has nonnegative `i128` numerators and a positive jointly reduced common
denominator. It need not be unique or smallest. Rotation-multiset mismatch is
an exact immediate exclusion. This API does not change the existing floating
matcher, whose absence must not be treated as an exact non-equivalence proof.

The exact search uses native integer rank selection, bounded image enumeration,
checked `i128` Cramer solves and full modular bijection verification. No rational
translation is converted to floating point. Positive `max_candidates` and
`max_pair_tests` limits cover the complete search: zero and repeated candidate
tests, input duplicate checks, and all matching target visits, including used
targets. Sorting, rank selection, fixed-size algebra and enumeration traversal
are additional work. Work exhaustion or overflow returns an unresolved outer
error, never `None` or a partial match. Entry, pair/candidate and final completion
cancellation are checked, including the immediate rotation-mismatch outcome.

Scratch admits `192*(source_count+target_count)+4096` bytes, below the shared
small-reservation threshold. Candidates are streamed; output owns no dynamic
storage, and input arrays are unchanged. Equivalent denominator rescaling,
operation ordering and thread count do not change the result or work counts.
No physical symmetry winner, fitting-feasibility certificate, basis search,
translation-lattice canonicalization or ordinary-job flag is supplied. A
licensing review was made before code; no external resource, dependency,
imported data or script is introduced.

### Directional exact-origin inclusion

`origin::exact::inclusion::run(&ctx, source_operations, target_operations, limits)`
finds a common rational origin under which every source operation occurs in the
target set. Extra target operations are allowed; the reverse direction need not
hold. Subtract the returned origin from source coordinates, with
`t_target=t_source+(R-I)*origin` modulo integers. Duplicate inputs are invalid,
not multiplicities to be greedily assigned. No floating tolerance is used.

The four explicit positive ceilings bound source and target counts, complete
candidate-origin tests and all duplicate-validation/matching pair visits.
Expanded inclusion sets may exceed 384 operations; the existing equality API
keeps its original 384-operation limit and behavior. Rotations remain integer,
unimodular and coefficient-bounded by 1024. Input translations have signed i64
numerators over positive u32 denominators; internal arithmetic is checked i128.
Scratch admits `192*(source_count+target_count)+4096` bytes independently of
borrowed inputs, and no dynamic allocation is retained by the fixed-size result.

`Search::included_at` is either a verified rational origin or completed exact
absence for these supplied sets in this common basis. Work, overflow, memory
and cancellation failures remain errors, never exclusions. This API neither
checks group closure nor establishes physical fitting, site-action equivalence,
cross-frame infinite-group containment or a maximal candidate. Those consumers
must preserve their separate proof obligations and unresolved competitors.

### Source-bound affine canonical representation

`symmetry::affine_canonical::run(ctx, source, candidates, group_index, limits)`
constructs an exact representation of one group from native primitive-search
candidates. It rechecks the unchanged bulk source, ordered source hash,
all-observation lineage and supplied primitive-frame identities. The returned
`Form` borrows those exact candidates and retains the local group index, so all
original representatives, mappings and primitive images remain accessible.
It does not fit, transform or remove any source site.

For supplied primitive index `k`, group order `m` and representative count `P`,
the identity-rotation kernel has order `q`. Native checked row-Hermite algebra
constructs the full source-relative translation lattice `F/(q*k)`, its integral
coordinate transform `A`, and the supplied-to-full transform `M=A*H^T/k`.
Exact inverse/index identities are checked. Canonical rotations satisfy
`R_full*M=M*R`; translations are transformed and reduced modulo integers.
Canonical rotations use `i128`: supported input can produce coefficients above
the original bound 1024. Each point-quotient class must have exactly `q`
original operations with the same full-lattice translation residue.

The form retains the original bounded rotations and translations, kernel
operation indices, sorted point-quotient representatives and the original-
operation-to-quotient map. Translation numerators use common denominator `m`;
point representatives retain their first local original-operation index.
`translation_numerators()` returns wrapped affine residues for group comparison.
The separate `lifted_translation_numerators()` returns the native resolver's
unwrapped carry-average values, paired with the original candidate image shifts
under the same denominator and operation order. Do not substitute wrapped
residues into unchanged site/image equations: a negative half translation and
its positive wrapped residue represent the same periodic operation but differ
by one in such an equation. Both arrays fit the existing retained allowance;
there is no extra resolver pass or changed work counter.
Equal translation indices alone do not imply equal lattices. Neither equal
forms nor equal affine groups alone establish equivalence of site actions or
fitted geometries.

Positive `max_products` and `max_pair_tests` are explicit ceilings. Actual
work is `m*m*(2*P+1)` lifted-resolver products and `m*(m-1)/2` separation visits,
including unequal-rotation pairs. Hash/lineage scans, packing, sorting, matrix
and Hermite algebra and linear quotient checks are additional work. Admission
reserves `64*m*(P+2)+4096` packing bytes, `512*(m+4)+4096` canonical scratch
and `512*(m+1)+4096` retained output, alongside the existing hash and resolver
admissions. Borrowed inputs have independent storage; the shared small-buffer
policy is unchanged. Dropping the form releases its retained reservation.

Nonfaithful operations, invalid source/binding/controls, nonexact division,
overflow, inconsistent identities, resource exhaustion or cancellation return
no partial form. They do not establish physical infeasibility or pairwise
non-equivalence. Cancellation covers entry, intermediate stages and completion.
This API supplies no origin alignment, conventional setting, Hall label,
physical winner or automatic job option. A scoped licensing review was made
before code; no new dependency, data import, external runtime
or script is introduced.

### Source-bound cross-frame affine comparison

`symmetry::affine_canonical::compare::run(ctx, source_form, target_form, limits)`
compares two successful native canonical forms with the same original source
hash. They may represent different supplied primitive frames and candidate
groups. The fixed-size `Comparison` borrows both exact forms, retaining their
original candidates, group indices and every original observation. It does not
rehash a crystal, rerun resolution/canonicalization, fit sites or select a winner.

`DifferentLattice` establishes unequal full source-relative translation lattices;
equal index alone is insufficient. `DifferentRotations` establishes unequal point
rotation sets in a shared full primitive basis. Neither runs origin matching.
For equal sets, `OriginSearch` contains the existing exact matcher's rational
witness or completed exhaustive absence, together with its actual counts.
Every failure remains an outer error rather than a completed exclusion.

Any returned origin is expressed in the **source form's supplied primitive
coordinates**, not original-source or full-canonical coordinates. Subtract it
from source supplied-primitive coordinates, using
`t_target=t_source+(R-I)*origin` modulo that supplied lattice. `source()` retains
the exact form that defines this basis; `target()` retains the target lineage.
The origin need not be unique. This comparison concerns affine groups, not
equivalence of their site permutations, image branches or fitted geometries.

For source translation-kernel order `q`, original orders `m1,m2` and source
supplied-to-full transform `M`, the target point representatives pull back by
`adj(M)/q`. Adding every source kernel translation constructs exactly `m1`
target operations modulo the source supplied lattice. Their common denominator
is `D=lcm(q*m2,m1)<=m1*m2<=147456`. Checked integer arithmetic verifies
determinant/inverse identities, exact rotation division and equality to the
source original bounded rotations, and reduces translations before narrowing.
Canonical rotations themselves may exceed 1024 and are never narrowed to fit
the matcher's domain; the pullback, not a relaxed bound, makes comparison valid.

`max_rotation_tests`, `max_expanded_operations` and both nested `origin` limits
must be positive, even for immediate exclusions. Actual rotation visits include
the first unequal pair; a lattice or point-count mismatch visits none. Complete
expansion is preflighted against its ceiling. `Work` reports rotation visits,
expanded operations and the exact matcher's actual candidate/pair visits.
Fixed-size identity, coefficient and denominator preparation is additional;
the forms' earlier construction work remains separate. An exhausted bound is
unresolved, never evidence of non-equivalence.

Expansion admits `128*(m1+1)+4096` scratch bytes alongside the nested matcher's
existing scratch; both are released before return. Output has no retained
dynamic allocation, and borrowed forms retain their independent storage. The
shared small-reservation policy is unchanged. Entry, rotation, point/kernel,
nested-search and final completion cancellation return no partial comparison,
including cancellation on an early-exclusion completion event.

No physical symmetry selection, Hall label, fitting-feasibility certificate or
ordinary-job flag is introduced. Affine equivalence cannot by itself justify
discarding an unresolved competitor. A scoped native-reuse licensing review
was made before code; existing notices remain, without a universal
patent-clearance claim. No solver import, data, dependency, runtime or script
is added. Native source-bound tests and private algebra-domain fixtures have
separate roles.

### Exact cross-frame infinite-group containment

`symmetry::affine_canonical::containment::run(&ctx, &source_form, &target_form,
limits)` decides whether the source infinite affine group is contained in the
target after an origin shift. Both forms must bind the same original source.
The result borrows both complete candidate lineages. It first checks full
translation-lattice inclusion and source-to-target rotation membership, then
expands the complete target translation quotient in the source's supplied
primitive basis and runs directional exact-origin inclusion.

`Outcome::LatticeNotIncluded`, `RotationNotIncluded` and `OriginSearch` distinguish
the completed stages. An origin-search absence is exact non-inclusion, whereas
work, memory, integer/denominator and cancellation failures stay outer errors.
`group_index()` is available only for a verified inclusion: one means equality
under an origin shift, and larger values mean proper containment. The returned
origin is in **source supplied-primitive coordinates**, using the unchanged
subtract-from-source convention, not original-source or target-full coordinates.

Equal supplied operation counts and equal translation indices are insufficient.
Hidden primitive rotations can produce proper containment despite equal supplied
orders; distinct equal-index lattices can exclude containment altogether. Large
canonical rotations are compared exactly through `Q*M=M*R` and are never narrowed
into the origin matcher. Complete cosets, not selected representatives, are used.

Explicit positive limits bound rotations, cosets, coset membership pairs,
expanded operations and nested origin input counts/candidates/pairs. Scratch is
`128*(q+source_point_count+expanded_operations+1)+4096` bytes, plus the separate
origin-matcher admission. Borrowed forms remain caller-owned; returned metadata
retains no dynamic allocation. This relation is not physical fitting, site-action
equivalence or permission to discard unresolved competitors or select a geometry.

### Exact original-source site constraints

`symmetry::affine_canonical::constraints::run(ctx, form, limits)` retains the
ideal site/image equations of one source-bound affine form after eliminating
its shared unknown origin. It borrows the exact original form; no source is
wrapped, reordered or refitted, and no group resolution or hash is repeated.
Original nonrepresentative observations remain explicit equations. Action rows
use `lifted_translation_numerators()`, not wrapped affine residues.

For N original observations, P supplied representatives and group order m,
the routine streams `3*N+3*m*P` scalar rows. The three origin coordinates precede
source-ordered fitted coordinates. Checked i128 gcd-reduced cross multiplication
produces a reduced rational row space in primitive integer representation.
Nonzero rows have gcd one, positive increasing pivots and zeros at every other
pivot. Origin-pivot rows are removed, then the three zero origin columns.

`rows()` multiplies `[f_0x,f_0y,f_0z,...,f_(N-1)z,1]` and equals zero; the last
column multiplies the constant one, not another unknown. `origin_rank()` reports
how many independent origin coordinates were eliminated. `form()` retains the
original source identity, group and all-site lineage. Compare rows only for
the same original source identity and ordering. Equal rows establish equal ideal
rational row spaces. A constant-only row means inconsistent ideal equations;
different inconsistent row spaces can still describe the same empty solution set.

`max_rows` and `max_reductions` must both be positive. The exact generated-row
count is checked before allocation. `Work` includes every generated scalar row,
even zero/dependent rows, and every nonzero forward/backward pivot elimination.
Coefficient construction, normalization and scans are additional O(C) work per
row/reduction, where `C=3*N+4`. The retained memory admission is
`16*(C*C+8*C+256)+4096` bytes, covering at most C rows, one incoming row and
headers. Borrowed form/source storage is separate; the existing small-reservation
exemption remains unchanged. Overflow, exhaustion and cancellation produce no
partial result and are not non-equivalence or physical infeasibility.

This is not physical symmetry selection or permission to reuse a floating fit:
equal ideal equations can have different floating residual scales and acceptance
regions. Independent original-source witness checks and handling of unresolved
competitors remain necessary. Even the same affine group can impose different
site constraints: an inversion that fixes both labelled sites differs from one
that exchanges them. No external solver, dependency, reference data or script
is added. A scoped pre-code licensing review was made; selection work
remains.

### Full-rank source-site projection in a working frame

`symmetry::affine_canonical::constraints::projector::run` borrows exact source
constraints and accepts a fixed matrix T with original fractional `f_i=T*y_i`.
It builds a Euclidean affine projector in working coordinates y, retaining
every original site and every exact constraint direction. Positive coordinate
and rank ceilings bound construction. `Projector::project_into` validates all
equations before replacing the caller's buffer; failures leave it unchanged.

The native implementation normalizes transformed rows and applies two
fixed-order orthogonalization passes to coefficients and constants together.
It independently checks orthonormality, equation reconstruction and each result.
Integers outside [-2^53,2^53], singular/poorly scaled frames, collapsed directions,
nonfinite arithmetic and failed residuals are unresolved refusals, never silent
rank reduction or physical infeasibility. The fixed 1e-10 algebra checks are
not distance/strain tolerances or outward certificates.

This API does not choose or construct an invariant frame, fit a physical crystal,
select symmetry, merge validation regions or discard unresolved competitors.
Physical fitting still requires independent stored-lattice/site/image checks.
Scaling, resource and cancellation contracts were specified, and a scoped
native/API licensing review was made. No outside solver, data,
dependency, runtime or script is required.

## Noisy structures: selection and automatic orchestration

### Witness-backed candidate selection

`symmetry::joint_fit::source::family::selection::run(&ctx, &original, &evidence,
limits)` consumes the complete cross-validation evidence by immutable borrow.
It compares every ordered pair of faithful candidates, including diagonals,
using exact source-bound infinite-group containment. Original rejections,
fitted geometries and unresolved attempts remain accessible through `evidence()`.

The policy seeks maximal symmetry **within the supplied candidate family**.
A candidate is dominated only by a strictly larger exact group that has an
independent positive physical receipt. This does not reject that candidate's
other physical branches or prove infeasibility. `frontier()` identifies every
undominated position in `candidates()`, and `relation(i,j)` retains each complete
directional result and its actual work.

`Decision::Unresolved` preserves any frontier candidate without a positive
receipt. `AmbiguousGroups` reports witnessed inequivalent maximal groups.
When the groups agree, selection still requires one unchanged donor independently
validated against **every** frontier representation. Pairwise donor overlap,
equal group orders or equal ideal rows are insufficient. No common donor gives
`AmbiguousWitnesses`; no faithful candidates gives `NoCandidates`, not physical
infeasibility. `Selected { target, donor }` chooses the first common donor and
first frontier representation in original order. `selected_witness()` borrows
that existing checked receipt, without copying or changing its crystal.

This deterministic representative is not a nearest, unique, minimum-strain or
minimum-displacement geometry. It does not claim equal site actions or floating
acceptance regions. All alternate donor receipts remain available. This API
itself adds no ordinary-job option or Hall assignment; the job adapter is
`cell.automatic_symmetry`.

Positive limits bound original frames/groups, aggregate canonical products/pairs
and total comparisons. `per_comparison` explicitly bounds each containment call;
it is not a shared aggregate nested-work ceiling. Actual nested work is summed
in `work()`. Metadata admits
`1024*(max_frames+max_groups+max_comparisons+1)+4096` bytes, plus separate temporary
canonical storage and containment scratch. Errors and cancellation return no
partial selection. Upstream fitting and physical validation are not repeated.

### Automatic symmetry orchestration

`symmetry::automatic::run(&ctx, &original, settings, &limits, consume)` runs the
complete native path: guarded translation discovery, exact translation frames,
all-frame primitive search, original-source family fitting, complete physical
cross-validation and witness-backed candidate selection. No Hall index or supplied
group is required. All six stage policies are explicit; no retry, hidden default,
tolerance widening or fallback P1 is introduced.

After complete selection, `consume` receives a read-only reference to the native
selection and its entire upstream lineage. It is invoked exactly once for every
completed decision, including unresolved or ambiguous results, but never for a
partial family or failed stage. The consumer returns independently owned data;
temporary pipeline references cannot escape. The wrapper clones no crystal and
changes no calculation geometry or charges. Existing stage work remains
available through `selection.evidence().fits().searches().frames()` and the
associated work accessors.

Every nested reservation shares the caller's budget. Earlier stage outputs stay
alive until consumption ends, so one stage's isolated allowance is not a bound
on total peak storage. Consumer allocations and external effects are its own
responsibility. Consumer errors propagate unchanged; cancellation before or
after consumption prevents a returned result and releases intermediates. It
cannot undo arbitrary external callback effects.

These are native library entries: they dispatch no job themselves and assign no
Hall type. The ordinary-job adapter that calls them is described under
"Automatic symmetry diagnostics" above. Selection retains its
scoped maximality and representative policy,
not nearest/unique geometry or outward accuracy claims. The owned-report entry
below explicitly names the selected primitive operation basis and retains
all-original-observation transport.

#### Controls schema

The standalone `qemicore_common::schema::automatic_symmetry` controls provide a
strict `Spec { workspace_bytes, policy }` and additive `Settings` views. The
policy explicitly includes all six stages and their nested rotation, projector,
containment and exact-origin limits. There are no inferred ceilings or defaults;
the workspace quota is not part of the scientific result settings. Integer wire
ceilings are `u64`, except the per-group `u32` iteration ceiling. Deserialization
does not perform native numerical/domain validation or checked platform-size
conversion. `symmetry::automatic::controls(&policy)` performs checked native-size
conversion and the same original control validation used by `automatic::run`,
returning native settings and limits without searching or admitting memory.
It preserves every supplied bound/ceiling, rejects unrepresentable sizes without
clipping, and does not validate source-dependent domains or predict completion.
These types dispatch nothing on their own: the ordinary-job adapter described
above accepts them as `cell.automatic_symmetry` and owns workflow dispatch, job
identity and cache validation.

#### Owned report

The standalone `automatic_symmetry::report::Report` is the owned wire format for
the complete history. It retains every original frame/group outcome, every donor
check, all ordered exact relations, candidates/frontier, the complete decision,
and separate actual counters for all six stages. Original iteration exhaustion
is preserved even when another donor validates that target. A failed donor check
does not prove that the target is physically infeasible. These additive data
types do not validate arbitrary deserialized histories or provide memory admission.

Only `Decision::Selected` contains geometry: the unchanged stored donor in its
original-source representation and the independently validated target supplied
primitive, with separate hashes and all-original-site transport/corrections.
Selected operations name that supplied-primitive basis and its geometry hash;
they are not original-cell integer rotations. A supplied primitive can still
contain additional translations. Exact relation origins instead use the relation
source candidate's supplied frame, whose exact basis is retained even when no
geometry is selected. `ExactInteger` transports signed i128 values as canonical
decimal strings through JSON, TOML and content hashing. It rejects numeric tokens,
leading zeros, plus signs, negative zero and overflow; it does not itself check
positive/reduced rational-origin semantics.

`symmetry::automatic::run_report(&ctx, &original, &spec)` produces this complete
document through the native six-stage pipeline, without repeating a search, fit
or physical validation. `report.document()` borrows its immutable data. The report
records both its schema version and the native orchestration method version.
The adapter hashes nonselected geometries for outcome summaries; those hashing
costs are additional to the recorded native work counters. It never clones all
donor geometries or redetects a lower-symmetry group for display.

#### Memory planning

`symmetry::automatic::memory_plan(site_count, &spec)` validates controls and returns
conservative charged-storage bounds. Retained report allowance is
`R = 1 MiB + 16384*(F+G+D+K+C+N+384)`, where F/G are fitting frame/group ceilings,
D/K cross-validation donor/check ceilings, C the selection comparison ceiling,
N original observations and 384 the native maximum group order. Records include
all original outcomes, donor checks, exact relations and selected geometry/transport;
fixed-schema keys, exact-integer/hash strings, vector growth and serialization
temporaries are covered separately. This is an intentionally conservative
accounting envelope, not process RSS or a prediction that search will finish.

Before search the entry probes combined parent capacity `R+max(workspace_bytes,R)`,
reserves R for output, and separately funds the whole native workspace. All
arithmetic is checked. The native workspace drops before return; R remains charged
until the report is dropped. `report.to_json()` and `report.content_hash()` each
re-admit temporary R on the same parent, honor cancellation and leave retained
storage unchanged on failure. Other parent allocations may make these calls fail
even after successful report production. Returned JSON strings and caller-made
document clones require caller-owned storage after return. The workspace quota is
not included in the scientific report/hash; every physical/work control remains.
The ordinary periodic-job adapter above connects dispatch, job-hash projection
and independent cache revalidation. Verification status is the capability flag
`periodic.automatic_symmetry.verification_in_progress`; what it was cleared on
is stated under "Automatic symmetry diagnostics".
