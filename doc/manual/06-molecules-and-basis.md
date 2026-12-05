# Molecules and basis sets

This chapter covers everything upstream of the integrals: the element table,
geometry and units, the `Molecule` type, the structure-file readers behind
`mol.geom` and `mol.format`, point-group detection, the advisory geometry
checks, and the Gaussian basis layer behind `method.basis` (shells and their
normalization, AO ordering, the vendored basis library, the `.qbas` file
format and its hash-verifying loader). The crates are `qemicore-mol` and
`qemicore-basis`.

Read "AO ordering" before writing any code that indexes a basis function, and
"The vendored basis library" for which basis sets exist and which elements
each covers. Effective core potentials and their paired valence sets are in
[Effective core potentials](14-ecp.md); crystal structures are in
[Crystals](07-crystals.md).

**Contents**

- [The two crates](#the-two-crates)
- [Elements](#elements)
- [Geometry and units](#geometry-and-units)
- [The `Molecule` type](#the-molecule-type)
  - [Validation](#validation)
  - [Occupation](#occupation)
  - [Nuclear repulsion](#nuclear-repulsion)
  - [Identity and formula](#identity-and-formula)
- [Structure I/O](#structure-io)
  - [XYZ](#xyz)
  - [Z-matrix](#z-matrix)
  - [PDB](#pdb)
  - [SDF / MDL molfile](#sdf--mdl-molfile)
  - [MOL2](#mol2)
- [Point-group symmetry](#point-group-symmetry)
  - [The full group and its abelian subgroup](#the-full-group-and-its-abelian-subgroup)
  - [Character tables](#character-tables)
  - [The detection algorithm](#the-detection-algorithm)
  - [Frame and axis convention](#frame-and-axis-convention)
  - [Tolerance](#tolerance)
  - [What this does not do](#what-this-does-not-do)
- [Advisory geometry checks](#advisory-geometry-checks)
- [Shells and normalization](#shells-and-normalization)
  - [`component_norm` and why d functions need it](#component_norm-and-why-d-functions-need-it)
- [AO ordering](#ao-ordering)
- [The vendored basis library](#the-vendored-basis-library)
  - [Vendoring another basis set](#vendoring-another-basis-set)
  - [The harmonic convention belongs to the file](#the-harmonic-convention-belongs-to-the-file)
  - [What re-vendoring STO-3G found](#what-re-vendoring-sto-3g-found)
- [The `.qbas` basis-file format](#the-qbas-basis-file-format)
  - [The content hash](#the-content-hash)
- [The loader](#the-loader)
- [Basis ladders and automatic selection](#basis-ladders-and-automatic-selection)
- [Validity domain](#validity-domain)

## The two crates

Two crates hold everything upstream of the integrals: `qemicore-mol` (elements,
geometry, the `Molecule` type, structure file readers, point-group detection,
advisory geometry checks) and `qemicore-basis` (shells, normalization, AO
ordering, the vendored basis library and the native basis-file format).

`qemicore-mol` depends on two internal crates, `qemicore-common` and
`qemicore-tensor`; `qemicore-basis` depends on those two and `qemicore-mol`.
Neither crate contains `unsafe`.

## Elements

The element table lives in `crates/qemicore-mol/src/element.rs` and is **two
parallel constants covering Z = 1–86** (H–Rn): `SYMBOLS: [&str; 87]` with `"X"` in slot
0 as a placeholder, and `MASSES: [f64; 87]` in unified atomic mass units, each
the most abundant isotope. `MAX_Z = 86` is named once and quoted in every error
message, so the three cannot drift apart.

The H–Ar masses are legacy values historically attributed to the NIST *Atomic
Weights and Isotopic Compositions* database (`physics.nist.gov/Comp`),
retrieved 2026-08-13; the module documentation records that the earlier
AME2020 / IUPAC 2021 attribution was not substantiated. K–Kr (added
2026-10-20) and Rb–Rn (added 2026-10-25) were read from RDKit's table and
cross-checked against PySCF's. "Most
abundant" means largest isotopic composition, which is why chlorine is `34.969`
— the mass of $^{35}$Cl, 75.76% abundant — and not the `35.45` of the standard
atomic weight. These masses identify a **nuclide**, because that is what a
center of mass and a vibrational frequency depend on.

The first eighteen entries:

| Z | Symbol | Mass / u | | Z | Symbol | Mass / u |
|---|--------|----------|---|---|--------|----------|
| 1 | H | 1.007825032 | | 10 | Ne | 19.99244018 |
| 2 | He | 4.002603254 | | 11 | Na | 22.98976928 |
| 3 | Li | 7.01600344 | | 12 | Mg | 23.9850417 |
| 4 | Be | 9.0121831 | | 13 | Al | 26.98153853 |
| 5 | B | 11.0093054 | | 14 | Si | 27.97692653 |
| 6 | C | 12.0 | | 15 | P | 30.9737620 |
| 7 | N | 14.003074004 | | 16 | S | 31.97207117 |
| 8 | O | 15.99491462 | | 17 | Cl | 34.96885268 |
| 9 | F | 18.99840316 | | 18 | Ar | 39.96238312 |

Ten tests guard the table, and the interesting one is
`every_mass_is_the_most_abundant_nuclide`: nuclear binding keeps every
nuclide in this range within 0.1 u of an integer (tin-120 is the extreme, 0.098 u
below 120), so that bound catches a mass typed against the wrong *quantity*. Chlorine is
the case it exists for — `35.45` is 0.45 off and fails — because a standard
atomic weight where a nuclide mass belongs would misplace every chlorine center
of mass without changing a single energy.

Three functions are exposed: `atomic_number(symbol)`, `symbol(z)` and `mass(z)`.
Symbol lookup normalizes by trimming whitespace, upper-casing the first character
and lower-casing the rest, so `"he"`, `"HE"` and `" He "` all resolve to `He`. An
unrecognized symbol is `QError::InvalidInput` on field `mol.geom.element` with the
message *"unknown element …; recognized symbols are H-Rn (Z = 1-86); …"*. There is no
fallback and no default element — the module comment states the reason: a
mistyped symbol that silently became carbon would produce a plausible wrong
answer.

The practical consequence is that **anything heavier than radon cannot be read
at all**, in any structure format, and the failure happens at the element layer
before a basis set is ever consulted. A recognized symbol is identity, not
method coverage: basis sets, ECPs, SAD configurations, DFT grids and methods
keep their own per-element coverage checks and refuse by name, and the
named-isotope data stay H–Ar.

Extending the range widened one existing test rather than breaking it. The PDB
reader distinguishes `" NA "` from `"NA  "` by which column the letters start in
— nitrogen named *NA* against sodium — and that test used to assert the second
spelling *failed*, because sodium was unknown and the column arithmetic could
only be observed through the resulting error. Now both parse, to different
elements, which is what the naming convention exists for.

## Geometry and units

`Point` (`crates/qemicore-mol/src/geometry.rs`) is a plain `{x, y, z}` triple
**always stored in Bohr**. It has two constructors: `Point::bohr` (a `const fn`, no
conversion) and `Point::angstrom`, which routes each component through
`qemicore_common::units::Length`. The conversion constant is

$$\text{BOHR\_PER\_ANGSTROM} = \frac{1}{0.529\,177\,210\,903}$$

declared once, at `crates/qemicore-common/src/units.rs:22`. The unit test in
`geometry.rs` pins 1 Å to 1.8897261246 bohr to within 1e-9.

`Point` deliberately exposes **no vector algebra** — no `+`, no `-`, no scaling. It
offers `distance`, `distance_squared`, and `weighted_mean(wa, other, wb)` (the
Gaussian product centre). The Z-matrix reader, which genuinely needs cross
products, carries its own private `V3` type rather than widening `Point`; the
stated reason is that giving a *position* arithmetic invites mixing positions with
displacements.

**Conversion happens in exactly two places.** `crate::io` converts Ångström to Bohr
on read and back on write (`xyz::write` and `zmatrix::write` call
`Length::bohr(..).as_angstrom()`); `validate::CovalentRadii::from_angstrom`
converts a caller-supplied radius table. Nothing else in either crate touches
Ångström. Basis-set exponents are in Bohr⁻².

## The `Molecule` type

```rust
pub struct Molecule { atoms: Vec<Atom>, charge: i32, multiplicity: u32 }
pub struct Atom     { z: u32, position: Point }
```

Field order in `Molecule` is the serialization order and serialization feeds the
content hash, so the declaration is documented as **append-only**: reordering
fields changes every job's identity. `atoms` is in input order and that order is
significant — it fixes shell order, hence basis-function order, hence every matrix
index downstream ([AO ordering](#ao-ordering)).

### Validation

`Molecule::new` calls `validate()` and cannot be bypassed by any reader (every
structure reader ends at `Molecule::new`). `validate` returns the *first* violation
found, in this order:

| Check | Field | Condition |
|---|---|---|
| non-empty | `mol.geom` | `atoms.is_empty()` |
| multiplicity floor | `mol.mult` | `multiplicity == 0` (it is $2S+1$) |
| electron count | `mol.charge` | $N = \sum_A Z_A - q$ must be representable as `u32`, i.e. non-negative |
| parity | `mol.mult` | $N \bmod 2 \neq (\text{mult}-1) \bmod 2$ |
| range | `mol.mult` | $\text{mult}-1 > N$ |

The parity check is what turns "odd electron count declared as a singlet" from a
confusing SCF failure into an input error at construction. Note that a `Molecule`
**can** be built by struct literal without validation — the
`coincident_atoms_are_rejected` test does exactly that — but every public
constructor and every reader goes through `new`.

`n_occupied_closed_shell()` is stricter still: it requires `multiplicity == 1`
*and* an even electron count, and returns $N/2$.

### Occupation

`occupation()` returns `Occupation { alpha, beta }` from

$$n_\alpha = \left\lfloor \tfrac{N + (\text{mult}-1)}{2} \right\rfloor, \qquad
n_\beta = N - n_\alpha$$

computed with `u32::midpoint(n, unpaired)` so there is no intermediate overflow.
Alpha is always the larger count. The type carries `total()`, `unpaired()`
($n_\alpha - n_\beta$), `is_closed_shell()`, `spin_z()`
($=\tfrac{1}{2}(n_\alpha - n_\beta)$) and `exact_s_squared()` ($S(S+1)$ for the
high-spin determinant, which is what UHF spin contamination is measured against).
The pair is stored rather than re-derived at each call site because, as the doc
comment says, every open-shell method indexes orbitals by spin and re-deriving the
split is how the two get out of step.

### Nuclear repulsion

$$V_{NN} = \sum_{i}\sum_{j<i} \frac{Z_i Z_j}{r_{ij}}$$

accumulated into a `Vec` in `(i, j)` index-pair order and summed left to right, so
the value is bitwise reproducible. `qemicore-mol` sits *below* `qemicore-tensor` in
the dependency DAG and therefore cannot call `reduce::sum`; it carries a four-line
`qemicore_tensor_free_sum` with the same ordering discipline, and says so in a
comment.

A pair closer than **1e-8 bohr** is refused with
`QError::InvalidInput { field: "mol.geom" }` naming both indices and the
separation. Unit test: two protons at 1.4 bohr give $1/1.4$ Ha to within 1e-12.

### Identity and formula

`content_hash()` hashes the molecule through `qemicore_common::hash::content_hash`
with schema tag `"job/0.1"`; the construction is
[`hash.rs` — content hashing](05-foundation.md#hashrs--content-hashing). A geometry change of one ulp changes the
identity but a reformat does not.

`formula()` puts carbon first, then hydrogen, then everything else by symbol,
alphabetically (`H2O`, `C2H6O`). That is Hill notation when carbon is present;
without carbon Hill sorts hydrogen with the rest (`ClH`), and here it still leads
(`HCl`).

## Structure I/O

`crates/qemicore-mol/src/io/` provides five readers behind a common dispatcher.
Two rules hold across all of them, stated in `io/mod.rs`:

* A malformed file produces `QError::InvalidInput` naming the field **and the
  line**. Never a panic, and never a molecule that is quietly not the one in the
  file.
* Information the format carries that `Molecule` cannot hold — bond blocks,
  residues, partial charges — is either checked and dropped with that fact
  documented, or refused. It is never ignored silently.

Charge and multiplicity are **arguments to every reader**, including the formats
that can encode charge themselves. The job specification is authoritative about the
electronic state; SDF cross-checks its `M  CHG` records against the argument rather
than overriding it.

`Format::from_extension` (and `Format::from_name`, which calls it) maps a name to
a format. When a job omits `mol.format`, `Format::classify` collects the formats
whose structural signature the text matches and returns one only when exactly one
matches; it never tries parsers in turn, because the formats overlap enough that a
guess would sometimes be wrong rather than merely unhelpful:

| Extensions (case-insensitive, leading dot optional) | Format |
|---|---|
| `xyz` | XYZ |
| `zmat`, `zmatrix`, `gzmat` | Z-matrix |
| `pdb`, `ent` | PDB |
| `sdf`, `sd`, `mol` | MDL molfile / SDF V2000 or bounded V3000 |
| `mol2` | Tripos MOL2 |

Anything else is `QError::Unsupported` with the hint
`"supported: xyz, zmat, pdb, sdf/mol, mol2"`.

Only XYZ and Z-matrix have writers. PDB, SDF and MOL2 are read-only, because
`Molecule` holds no residue, chain, B-factor or bond information and anything
written would be invented.

> **All five readers are reachable from a job.** `crates/qemicore-workflow/src/execute.rs`
> takes the format from `mol.format` when it is present and from
> `Format::classify` otherwise, then calls `io::parse` on the `geom` string of
> the job file.

### XYZ

Accepts both the standard three-part form (count line, comment line, atom lines)
and a **bare list of atom lines**, because inline `geom = """..."""` blocks in a job
file carry neither header. The discriminator is trivial: if the first line parses
as a bare integer, the first two lines are skipped — and the integer is then
**enforced**, not discarded: a file whose body holds more or fewer atoms than its
header declares is refused with both numbers named. (It used to be decoration; a
file declaring 2 atoms with 4 bodies parsed as H₃O, and a truncated download
parsed as the surviving fragment — the audit's demonstration of exactly the
"quietly not the molecule in the file" failure this module's contract forbids.)

Blank lines and lines whose first non-blank character is `#` are skipped anywhere
and do not count against the header. Each atom line is split on whitespace and
must yield at least four fields; extra trailing fields are ignored. Fields 2–4 are
Ångström and must be **finite** — `parse::<f64>` accepts `nan` and `inf`, and a
NaN coordinate passes every comparison on its way into the integrals, so all the
geometry readers refuse them (with `Atom::new` as the backstop for paths that
bypass a parser). `write(mol, comment)` emits
`{symbol:<3} {x:>14.8} {y:>14.8} {z:>14.8}` in Ångström.

### Z-matrix

This is the only non-Cartesian reader, so it does real work. Two conventions are
hard-coded because the format carries no way to state them:

* **Units are Ångström and degrees.** Every dialect in circulation agrees and no
  file declares it. A configuration knob is deliberately absent — it would only let
  a caller silently reinterpret a file.
* **Torsion sign is IUPAC**: looking along $B \to C$, the torsion
  $A\!-\!B\!-\!C\!-\!D$ is positive when $A\!-\!B$ must be rotated clockwise to
  eclipse $C\!-\!D$. Equivalently
  $\operatorname{sign}(\phi) = \operatorname{sign}\big((B-A)\cdot((C-B)\times(D-C))\big)$,
  which is the form the code computes. Getting this backwards builds the mirror
  image — same distance matrix, same formula, same energy for every achiral
  property — so it survives any test that does not look at a signed volume.

**Gauge.** A Z-matrix fixes geometry only up to a rigid motion. The reader pins the
remainder by putting entry 1 at the origin, entry 2 on $+z$, and entry 3 in the
$x \ge 0$ half of the $xz$ plane. Nothing downstream may depend on that choice; it
exists so output is deterministic.

**File structure.** Lines are split into a geometry body and an optional variable
block. The body ends at the first blank line *after* at least one entry (so leading
blank lines are harmless), or at a `Variables:` / `Constants:` header — matched
case-insensitively with an optional trailing colon. Variable lines are
`name = value` or `name value`, stored in a `BTreeMap` so that error messages do
not depend on a hash seed. A repeated variable name is an error, not last-wins.

**Entry syntax.** Entry $k$ (1-based) must carry **exactly** $1 + 2\min(k-1,3)$
whitespace-separated fields: the symbol, then reference/value pairs. So entry 1 has
1 field, entry 2 has 3, entry 3 has 5, and entries 4 and beyond have 7. A torsion
cannot be omitted. References are one-based, must point strictly backwards, and
must be distinct within an entry. A value field is either a literal float or a
variable name, optionally prefixed with `-` to negate it (which is how mirror-image
torsions are normally written). The bond length must be strictly positive.

**Construction**, in Ångström, one entry at a time:

| rank | Placement |
|---|---|
| 0 | $(0,0,0)$ |
| 1 | $(0,0,r)$ |
| 2 | `place_with_angle` |
| ≥3 | `place_with_torsion` |

`place_with_angle`, given bond reference $C$, angle reference $B$, length $r$ and
angle $\theta$, computes $\hat{u} = \widehat{B - C}$, picks a seed vector $\hat{x}$
(falling back to $\hat{y}$ if the component of $\hat{x}$ perpendicular to $\hat{u}$
is shorter than 1e-6), Gram-Schmidts it to $\hat{p}$, and returns

$$D = C + r\cos\theta\,\hat{u} + r\sin\theta\,\hat{p}.$$

`place_with_torsion`, given torsion reference $A$, angle reference $B$, bond
reference $C$, length $r$, angle $\theta$ and torsion $\phi$, is the
natural-extension formula:

$$b_1 = B - A,\quad b_2 = C - B,\quad \hat{bc} = \widehat{b_2},\quad
\hat{n} = \widehat{b_1 \times b_2},\quad \hat{m} = \hat{n} \times \hat{bc}$$

$$D = C - r\cos\theta\,\hat{bc} + r\sin\theta\cos\phi\,\hat{m}
      + r\sin\theta\sin\phi\,\hat{n}.$$

The minus sign on the first term is not a typo and is documented in the source:
$\theta$ is the interior angle $B\!-\!C\!-\!D$, so its cosine is taken against
$C \to B$, while the frame's first axis points the other way.

**Degeneracy thresholds** (all in `io/zmatrix.rs`):

| Constant | Value | Meaning |
|---|---|---|
| `MIN_REFERENCE_SINE` | 1e-6 | reading: a torsion is refused when $\lVert b_1 \times b_2 \rVert \le \text{sine} \cdot \lVert b_1\rVert\lVert b_2\rVert$ |
| `WRITER_MIN_SINE` | 1e-3 | writing: minimum $\lvert\sin\rvert$ for an acceptable torsion reference |
| `MIN_SEPARATION_ANGSTROM` | 1e-10 | two points closer than this carry no direction |

The reader's floor is justified quantitatively in the source: the torsion-plane
normal direction has error $\sim \epsilon/\sin$, so the placement error is
$\sim r\epsilon/\sin$ — at 1e-6 that is 1e-10 Å, four orders below anything
chemically meaningful, growing linearly as the threshold is relaxed. The writer's
floor is three orders tighter because the writer *chooses* its references and
should therefore choose well.

**Dummy atoms.** `X` and `XX` (case-insensitive) are read, used to carry the frame,
and dropped once construction finishes. They are not decoration: a torsion whose
three references are collinear has no value at all, so a linear fragment can only
be extended through an off-axis dummy. A file containing only dummies is refused.

**The writer** picks references greedily: the nearest previously written atom for
the bond (ties broken by index, using a total order on `(distance, index)` so the
output does not depend on sort stability); that atom's nearest neighbour for the
angle; then, among all previously written atoms, the one maximizing
$\lvert\sin\rvert$ of the angle at the angle reference, requiring it to exceed
`WRITER_MIN_SINE`. If no angle candidate admits any torsion reference, the writer
returns `QError::Unsupported` — **a strictly linear molecule such as acetylene has
no Z-matrix representation here**, because expressing it needs dummy atoms and
`Molecule` has no representation for those. Write XYZ instead.

Internal coordinates are re-measured with numerically careful formulas: the angle
is $\operatorname{atan2}(\lVert u \times v\rVert, u\cdot v)$ rather than $\arccos$
of the normalized dot product, because `acos` loses half its significant digits
near 0° and 180° — exactly where Z-matrix angles cluster. The torsion numerator is
$\lVert b_2\rVert\, b_1\cdot(b_2\times b_3)$, a scalar triple product, so the sign
is manifestly the handedness of the three bond vectors.

**Measured accuracies**, from the test doc comments in `io/zmatrix.rs`:

| Case | Measured error |
|---|---|
| CO₂ from a 180° angle | 1.4e-16 Å max deviation (dominated by the Å/Bohr round trip, not the construction) |
| H₂O₂-like unit-cube walk, +90° torsion | 2.5e-16 Å |
| Perfect tetrahedron, six ligand–ligand distances | 1.0e-12 Å (larger because `109.4712206344`° is itself a truncation of $\arccos(-1/3)$) |
| Bond lengths recovered by the law of cosines | 0 |
| Angle recovered by the law of cosines | 1.4e-14 degrees |
| Ethane distance matrix, write → reparse, 28 pairs | 1.9e-12 Å |
| Chiral fragment signed volume, write → reparse | 0 relative error (bit for bit) |

### PDB

**PDB is column-positional, not whitespace-delimited**, and the module doc calls
splitting on whitespace "the classic PDB bug" — it works on every well-spaced file
and then reads garbage the first time two fields touch. The coordinate fields are
`Real(8.3)`, so any coordinate at or past 1000 Å, or below −99.999 Å, butts against
its neighbour with no separator. Everything is sliced by column through a shared
`column(line, first, last)` helper (one-based, inclusive, clipped to the line
length — real files are routinely truncated after the last non-blank column, so a
missing tail is normal input rather than an error).

Any line containing non-ASCII is refused outright (`require_ascii`), because byte
columns would no longer correspond to characters.

| Columns | Field |
|---|---|
| 1–6 | record name (`ATOM  `, `HETATM`) |
| 13–16 | atom name |
| 17 | alternate location indicator |
| 31–38 | x, Å |
| 39–46 | y, Å |
| 47–54 | z, Å |
| 77–78 | element symbol, right-justified |

A record shorter than 54 characters is an error naming "columns 31-54". Records are
dispatched on `column(1,6).trim_end()`: `ATOM`/`HETATM` are parsed, `MODEL`
increments a counter (a second `MODEL` breaks out), `ENDMDL` and `END` break, and
everything else is skipped.

Three documented policies:

* **Element symbol** comes from columns 77–78 when non-blank. Otherwise it falls
  back to the atom name using the rule the format itself defines: a one-letter
  symbol is right-justified into column 14, leaving column 13 blank or holding a
  branch digit. So column 13 blank or numeric ⇒ the element is the single character
  in column 14; column 13 holding a letter ⇒ the element is the letters in columns
  13–14. This is what distinguishes ` CA ` (alpha carbon) from `CA  ` (calcium).
  Columns 77–78 outrank the name, and there is a test for that precedence
  specifically. One name is refused rather than read: a four-character name that
  begins with `H` and a second letter (`HE21` in glutamine) fills all four columns
  whether it is a hydrogen or a two-letter element with a two-digit suffix, and
  `HE` is a supported symbol, so with columns 77–78 blank it is `INVALID_INPUT`
  asking for the element columns.
* **Alternate conformations**: only altLoc blank or `A` is read. Taking all of them
  would place two atoms a fraction of an Ångström apart and quietly double the
  electron count; taking none would drop atoms.
* **Only the first `MODEL`** is read. An NMR ensemble holds tens of complete copies
  of the same molecule.

Charge is *not* taken from columns 79–80: per-atom formal charges do not determine
the total, which the job specification states.

Measured: at magnitude 1234 Å the Ångström/Bohr round-trip error is **0**; the test
tolerance is 1e-9 only because the round trip is a multiply and a divide by the
same constant, which is not required to be exact at every magnitude.

### SDF / MDL molfile

V2000 is column-positional, for the same reason: the coordinate fields are `F10.4`, so
any coordinate at or below −1000 fills its field completely. Non-ASCII lines are
refused. Layout: 3 header lines (title, program, comment), then the counts line,
then the atom block, then the bond block, then property lines.

| Block | Columns |
|---|---|
| counts: atom count | 1–3 |
| counts: bond count | 4–6 |
| counts: version tag | 34–39 (blank or `V2000` uses this layout; `V3000` uses the shared reader below; other versions are refused) |
| atom: x, y, z (Å) | 1–10, 11–20, 21–30 |
| atom: symbol | 32–34 |
| atom: deprecated charge code | 37–39 |
| bond: endpoints | 1–3, 4–6 |

The `M  ...` property lines are the one part that is *not* column-positional — they
are defined as space-separated groups after a fixed six-character tag, and the
reader splits them on whitespace accordingly.

Three decisions, each a place a reader can lose information:

* **Bonds are validated and discarded.** `Molecule` has no bond concept — bonding
  is an *output* of a calculation here, not an input — so the block is parsed far
  enough to prove it is well formed (endpoints in `1..=n_atoms`, endpoints
  distinct) and then dropped. A corrupt bond block is rejected rather than silently
  truncated.
* **`M  CHG` is cross-checked, not applied.** Every `M  CHG` value is summed; if any
  such record was seen and the sum differs from the caller's `charge`, the file is
  refused with *"these describe different species"*. The format is a count followed
  by that many `index value` pairs; a wrong field count is an error.
* **`M  CHG` supersedes the deprecated atom-block charge codes (37–39).** Without
  that property, nonzero legacy codes remain refused: ignoring them would drop
  the file's only charge statement. With `M  CHG`, valid legacy codes do not
  override the explicit property. Overflow of the property sum is a typed error.

Only the first record is read — scanning of property lines stops at `$$$$` or
`M  END`, and the atom/bond blocks are sized by the first counts line.

**Bounded V3000.** Both geometry and
explicit-topology import use one original native parser after checking the
fourth-line version tag. The V3000 version tag and record markers are
case-insensitive; automatic detection when `mol.format` is omitted uses the
same version predicate, while still refusing ambiguous format signatures.
It validates the complete first connection table before
returning anything: 1–256 H–Ar atoms, explicit bond orders 1–4, positive unique
atom/bond identifiers, finite coordinates and no duplicate/self/unknown-endpoint
bonds. Atom order is the input record order, not sorted identifier order.
Continued `M  V30` records join without inserting spaces. Physical lines and
assembled logical records are bounded to 4096 bytes; the whole input, including
later SDF records, is bounded to one MiB and 40000 lines. Chemical records must
be ASCII; SDF data after the first `M  END` is not chemical input.

`CHG` supplies integer formal charges in −15..15; `MASS` supplies a positive
integer isotope label at least the atom's atomic number and fitting `u16`.
This label is not an isotope-existence certificate or a dynamics mass override.
Charge labels must sum to the caller's molecular charge; multiplicity remains
caller-owned. Geometry-only reading validates then drops bonds/isotope labels;
`io::topology::parse` retains them. Only known default-zero annotations may be
ignored; nonzero stereo/query/valence/implicit-H/radical/mapping annotations,
query or coordination bonds, Sgroups, collections, templates, Rgroups, 3D
constraints, unknown attributes and counts extensions are refused. No implicit
bond, valence, aromaticity or stereochemical perception is performed.

The reader and synthetic fixtures are original project code, not a port or an
external runtime dependency. A scoped format/reference-license review and
native public-job verification were carried out.

### MOL2

Unlike PDB and SDF, Tripos MOL2 **really is free-format**: records are
whitespace-separated and sections are introduced by `@<TRIPOS>` tags. So this
reader splits on whitespace — the source is explicit that this is a decision about
*this* format, not a habit carried over.

* Sections recognized: `MOLECULE`, `ATOM`, `BOND`. Anything else puts the reader
  into a "skip" state. A second `@<TRIPOS>MOLECULE` after atoms have been read ends
  parsing — a multi-molecule MOL2 is a database, not a system.
* The second line of the `MOLECULE` block must begin with the atom count, and that
  count is cross-checked against the number of `ATOM` records.
* An `ATOM` record needs at least 6 fields: `id name x y z type`. Coordinates are
  fields 3–5 (Å).
* **The element comes from the SYBYL atom type (field 6), not the atom name (field
  2)**, taking the part before the first `.`: `C.3` → `C`, `N.am` → `N`, `O.co2` →
  `O`, `Cl` → `Cl`. Names are `C1`, `HN2`, `O5*`, which no element table can read.
  Reading the name works on simple files and then quietly mis-assigns elements on
  real ones; there is a test where the name says `C1` and the type says `N.ar`, and
  nitrogen must win.
* A `BOND` record needs at least 4 fields (`id from to type`). Endpoints must be
  distinct, declared positive atom IDs, not row numbers. Atom IDs must be unique;
  endpoints are checked after parsing completes, because the
  `BOND` section may precede the `ATOM` section in a hand-written file.
* Partial charges (field 9) are dropped **without** a cross-check: they are fitted
  electrostatic parameters, not formal charges, so there is nothing to check them
  against.

These are geometry-only reader rules. `io::topology::parse` and `task.resp_import`
add bounded, topology-preserving import with stricter chemical-annotation
validation, described in the RESP section.

## Point-group symmetry

`crates/qemicore-mol/src/symmetry/`. `detect(&mol)` returns a `Symmetry` carrying
the group, the charge-centroid origin, a right-handed orthonormal frame, the
tolerance used, and the operations in character-table column order — each with its
**lab-frame** 3×3 matrix and the atom permutation it induces.

The ordinary workflow reports the strict group and probes `1e-4` and `1e-2`
Bohr for a near-symmetry advisory, retaining the tightest probe that identifies
each improvement. Detection does not constrain the SCF or change the geometry.
Thermochemistry uses only the strict group's rotational symmetry number, never
the near-symmetry advisory; explicit-mass thermochemistry uses mass-preserving
operations instead.

`detect_with_ctx` and `detect_with_tolerance_ctx` admit the complete electronic
candidate/frame workspace and honor caller cancellation. Ordinary reporting,
RRHO and supplied-rotor thermochemistry use these native paths. Operation arrays
are released before the next reporting probe; ordinary plans include the
geometry-independent search peak and cached ordinary jobs must pass full-plan
admission. A scientific advisory refusal remains optional; memory exhaustion
or cancellation, including a final stage-exit callback, fails the job rather
than silently removing symmetry. The original caller-owned detector APIs and
all numerical tolerances remain available and unchanged. Returned library
symmetry storage is caller-owned; this is not full input/cache ownership or
physical symmetry certification.

### The full group and its abelian subgroup

`Symmetry` carries a pair, and which one a caller wants depends on the question.

`group` is the molecule's point group in full Schoenflies notation — the whole
classification: `C1`, `Ci`, `Cs`, the families `Cn`, `Cnv`, `Cnh`, `Dn`, `Dnd`,
`Dnh` and `S2n` parameterized by order, the linear `Cinfv` and `Dinfh`, the cubic
`T`, `Th`, `Td`, `O`, `Oh`, the icosahedral `I` and `Ih`, and `Kh` for a lone
atom. It carries `rotational_symmetry_number()`, which a rigid-rotor partition
function divides by.

`abelian` is the largest subgroup from the D2h family: **C1, Ci, Cs, C2, C2h,
C2v, D2, D2h**. These are exactly the point groups whose every irreducible
representation is one-dimensional and real, which is what lets an SCF classify
orbitals by a single sign per operation: the projector becomes a signed sum of
permutations with no complex phases and no degenerate-partner bookkeeping.
`operations` and `irreps` belong to this one, and only to it.

So for a molecule whose group is larger than D2h the two differ:

| Molecule | `group` | σ | `abelian` |
|---|---|---:|---|
| NH₃ | C3v | 3 | Cs |
| C₆H₆ | D6h | 12 | D2h |
| CH₄ | Td | 12 | D2 |
| SF₆ | Oh | 24 | D2h |
| CO₂ | D∞h | 2 | D2h |
| CO | C∞v | 1 | C2v |
| allene | D2d | 4 | D2 |
| ethane (staggered) | D3d | 6 | C2h |

| a single atom | Kh | — | **D2h** |

The σ column is why the distinction is not cosmetic. Taking the symmetry number
from the abelian subgroup gives methane 4 instead of 12 — an entropy error of
`R ln 3`, about 0.65 kcal/mol in a free energy at room temperature, with nothing
anywhere in the calculation to show it.

The returned operation list belongs to the detected abelian subgroup and is
tested at the stated tolerance. The full classification can identify groups
such as `Td`, but this does not supply multidimensional character tables or a
complete operation list for those larger groups. A tolerance-based geometric
classification is not proof of exact physical symmetry.

Where two abelian subgroups of the same order are both available — methane's Td
contains both a D2 and a C2v, and so does allene's D2d — the tie is settled by
`PointGroup::precedence`, a fixed ranking C1 < Ci < Cs < C2 < C2h < C2v < D2 < D2h,
not by search order. A test asserts that precedence refines order, so the tie-break
can never hand back a smaller group than one that was available.

### Character tables

`operations()` fixes the column order, and it is a public contract —
`Irrep::characters` and `Symmetry::operations` are both indexed by it:

| Group | Columns |
|---|---|
| C1 | E |
| Ci | E, i |
| Cs | E, σ(xy) |
| C2 | E, C2(z) |
| C2h | E, C2(z), i, σ(xy) |
| C2v | E, C2(z), σ(xz), σ(yz) |
| D2 | E, C2(z), C2(y), C2(x) |
| D2h | E, C2(z), C2(y), C2(x), i, σ(xy), σ(xz), σ(yz) |

`OperationSpec::Reflection(Axis)` names the axis **perpendicular** to the plane, and
`symbol()` prints the plane: `Reflection(Z)` → `"sigma(xy)"`. Symbols are ASCII on
purpose — they land in `result.json` and report tables, where a Greek sigma buys
nothing and costs an encoding question.

Characters are `i8` (always ±1), which makes the one-dimensional-real claim a
type-level statement and keeps later orbital classification exact. The tables are
*verified rather than recited*: tests check each row against products of the actual
3×3 operation matrices ($\chi(pq) = \chi(p)\chi(q)$), check row and column
orthogonality with norm $\lvert G\rvert$, check closure of the operation lists under
matrix multiplication, and check label uniqueness. Flipping any single sign in any
table fails them.

### The detection algorithm

Detection **proposes and tests**; it never deduces. Nothing is believed until it
has been applied to every atom.

1. **Origin and weights.** Weight each atom by its nuclear charge $Z$, not its
   mass, and take the charge centroid as the origin. Any weight constant across
   atoms of the same element defines a point every operation must fix, and $Z$ is
   the one that cannot change under isotopic substitution — the *electronic* point
   group of HDO is that of H₂O, which a mass-weighted centroid would quietly
   disagree with. It also works for elements the mass table does not cover.
2. **Reject ambiguity.** Two atoms of the same element closer together than the
   tolerance make "which atom did this one map onto?" unanswerable; that is an
   `InvalidInput` error before anything else runs.
3. **Principal axes.** Diagonalize the charge-weighted inertia tensor
   $T_{ij} = \sum_A w_A (\delta_{ij} r_A^2 - r_{A,i}r_{A,j})$ with a cyclic Jacobi
   solver (`symmetry/linalg.rs` — a *separate* solver from
   [`linalg.rs` — eigensolver, orthogonalizer, matrix exponential](05-foundation.md#linalgrs--eigensolver-orthogonalizer-matrix-exponential)), fixed
   traversal `(0,1), (0,2), (1,2)`, at most 50 sweeps, relative convergence test
   $\sum_{i<j}|a_{ij}| \le \epsilon \sum_i |a_{ii}|$, eigenvalues sorted ascending
   with ties broken by column index. These are candidates, never answers: they are
   indispensable for the axis perpendicular to a planar molecule (which passes
   through no atom and swaps no off-axis pair) and useless for a spherical top,
   whose isotropic tensor makes the solver return the lab axes unchanged.
4. **Candidate C2 axes.** The principal axes, plus every $\widehat{r_A}$, plus
   every $\widehat{r_A + r_B}$ over same-element pairs. Complete by construction: a
   C2 either fixes some atom off the origin (so that atom's position vector *is* the
   axis) or pairs every atom with a partner (so the midpoint of any pair lies on the
   axis); the midpoint degenerates to the origin only when the molecule is planar
   and the axis is the plane normal, which is a principal axis.
5. **Candidate mirror normals.** The principal axes plus every
   $\widehat{r_A - r_B}$ over same-element pairs, by the mirror image of the same
   argument.
6. **Test each candidate.** $C_2(\hat{n}) = 2\hat{n}\hat{n}^\mathsf{T} - I$ and
   $\sigma(\hat{n}) = I - 2\hat{n}\hat{n}^\mathsf{T}$ — both sign-invariant in
   $\hat{n}$, so an axis never has to be direction-canonicalized before its
   operation is built. `map(M)` computes each image $M r_A$, restricts the search to
   atoms of the same $Z$ whose radius differs by at most
   $\text{tol} + 10^{-14}\,\text{extent}$ (an orthogonal matrix preserves
   $\lVert r\rVert$, so this prune is conservative), takes the nearest with a strict
   `<` so ties keep the first index, requires the distance to be $\le$ tol, and
   **requires the result to be a bijection**. The bijection check is not free — it
   is precisely what rejects a "symmetry" that folds two atoms onto one.
7. **Frames.** For every surviving direction $u$: a frame completed against the
   least-aligned principal axis, plus, for every surviving $v$ with
   $\lvert u \cdot v\rvert \le \max(2\,\text{tol}/\text{extent},\,10^{-9})$, the
   frame $(u, v)$. The perpendicularity screen is loosened by the tolerance's
   angular slop ($\text{tol}/\text{extent}$) because two genuinely real axes can be
   that far from perpendicular; it can afford to be generous, since a wrongly paired
   proposal is orthonormalized and then fails its own operation tests. Gram-Schmidt
   requires a residual longer than 1e-6.
8. **Assignment.** For each frame, test C2 about each of the three axes, σ
   perpendicular to each, and inversion — then emit *every* group fully realized on
   that frame (D2h, D2, and per-axis C2v, C2h, C2, Cs, then Ci, then C1). The
   enumeration is exhaustive rather than greedy, which is what guarantees the answer
   is the largest group present and not merely the first found.
9. **Rank and rebuild.** Best by precedence, then by the axis convention. Operation
   matrices are then rebuilt from the *canonically ordered* frame and the
   permutations recomputed; an operation that passed the search but fails the rebuild
   is `QError::Internal`, i.e. a bug here rather than anything the caller did.

The critical structural point, stated twice in the source: a tolerance-based test is
**not** closed under composition — two operations each accurate to `tol` compose to
one accurate to `2 tol` — so a set assembled by collecting whatever individually
passes can fail to be a group near the boundary. Building the candidate group
*first* and requiring all of its operations to pass makes closure structural instead
of hopeful. Tests verify closure both on the matrices and on the composed atom
permutations, which is the stronger claim.

Cost is $O(\text{candidates} \times N^2)$ with $O(N^2)$ candidates. The source names
the structural fix for when it is needed: bucket atoms by $(Z, r)$ once and search
only the matching bucket.

### Frame and axis convention

The frame is right-handed orthonormal with $z$ the principal axis where the group
has one, $x$ chosen from the two remaining axes, and $y = z \times x$ determined
rather than chosen. Among axes the group does not distinguish, `better_axis` orders
by:

1. **More atoms lying on the axis** (perpendicular distance $\le$ tol) — "the axis
   runs through the molecule" is what a chemist reads off a picture.
2. **Smaller second moment about the axis**,
   $\sum_A w_A (r_A^2 - (r_A\cdot \hat{n})^2)$ — the long direction of the molecule.
   Compared with a relative slack of $10^{-10} \times \sum_A w_A r_A^2$, so two axes
   related by a symmetry of the molecule tie here rather than being ordered by
   floating-point noise.
3. **Lexicographic on the sign-canonicalized components** (larger component first;
   the sign is flipped so the first component with $\lvert c\rvert > 10^{-8}$ is
   positive). Pure convention, reached only when two axes are physically
   indistinguishable — methane's three C2 axes, for instance.

The first two criteria are physical, so rotating the input rotates the frame instead
of reshuffling it. **This convention decides Mulliken labels**: which of B1/B2/B3 an
orbital carries in D2, D2h or C2v depends on which C2 is called $z$ and which plane
is called $xz$, and no convention is universal across programs. The source names this
as the one place to change to match another code's labels; the block structure, the
operations and the physics do not depend on it.

### Tolerance

| Constant | Value | File |
|---|---|---|
| `DEFAULT_TOLERANCE` | **1e-6 bohr** | `symmetry/detect.rs` |
| `DIRECTION_FLOOR` | 1e-8 bohr | `symmetry/detect.rs` |
| `PARALLEL_SIN` | 1e-8 | `symmetry/detect.rs` |
| `MAX_SWEEPS` (Jacobi) | 50 | `symmetry/linalg.rs` |

The tolerance is an **absolute distance in Bohr** with a directly readable meaning —
how far an atom may be displaced and still count as symmetric — and is deliberately
not scaled by molecular size: a relative tolerance would make the same 0.001-bohr
distortion acceptable in a protein fragment and fatal in H₂. 1e-6 bohr is about
5e-7 Å: far below any meaningful distortion, far above the rounding a rotation or
unit conversion introduces (~1e-15 bohr), and far above the error in a geometry
printed to the eight decimals `xyz::write` emits. It is deliberately *not* loose
enough to symmetrize a converged optimization that ended slightly off-symmetry. A
non-positive or non-finite tolerance is rejected.

Two properties make the sensitivity predictable, and both are asserted:

1. **Monotonicity.** Loosening the tolerance can only add operations; group order is
   a non-decreasing step function of the tolerance. Tested over the scan
   `[1e-9, 1e-7, 1e-5, 5e-4, 2e-3, 1e-2, 1e-1]` on thirteen reference molecules.
2. **Every reported operation is real at the reported tolerance**, because the
   search picks a candidate *group* and requires all of it to pass.

Worked example from the tests: ethene with both hydrogens on one carbon pushed 1e-3
bohr along the C=C axis is **C2v at tolerance 1e-6** and **D2h at 1e-2**, while
undistorted ethene is D2h at both. Water with one O–H stretched by 1e-3 bohr is
**Cs at 1e-6** and **C2v at 1e-2**.

`Symmetry::tolerance` records the value used, because the group alone does not
determine the answer and a provenance record that omitted it would be unreplayable.

### What this does not do

* **It does not symmetrize.** A nearly symmetric geometry is reported at the
  tolerance asked for and returned untouched. Snapping coordinates onto the detected
  group is a separate, explicit operation that belongs to whoever decided the
  tolerance was generous enough to justify it.
* **It does not classify orbitals.** `Symmetry` carries what that needs — the
  ordered operations aligned with the character table, their lab-frame matrices, and
  the atom permutations. Still missing: the transformation of each shell's angular
  functions under the operation matrix (Wigner-D / real solid harmonic rotation, or
  the Cartesian monomial transform), the AO permutation-with-signs matrix that comes
  from lifting the atom permutation through the basis ordering in `qemicore-basis`,
  and the projector $P_k = \frac{1}{|G|}\sum_R \chi_k(R)D(R)$. The workflow's
  orbital labels (`crates/qemicore-workflow/src/irreps.rs`) do not use them: they
  measure each character by quadrature on the molecular grid.
* **It does not constrain anything.** The workflow calls it for the symmetry
  report, for orbital labels and for the rotational symmetry number in
  thermochemistry; no SCF is symmetry-adapted.

Jacobi solver accuracy, measured in `symmetry/linalg.rs`: worst residual of
$V\,\mathrm{diag}(\lambda)\,V^\mathsf{T} - A$ over four test matrices is
**1.14e-13**, dominated by the case with $O(10^2)$ entries — i.e. the residual
tracks $\epsilon\lVert A\rVert$, as it should.

## Advisory geometry checks

`crates/qemicore-mol/src/validate.rs` holds checks that are **advisory, never
structural**. The structural invariants live on `Molecule::validate`
([Validation](#validation)) and run at construction. A molecule can fail every check
here and still be a legal input someone means to run: a transition state has
stretched bonds, a van der Waals dimer has contacts a bonded picture would call
impossible.

The enforcement mechanism is the signature: `check` returns `Vec<Finding>` and
**has no `Result` at all**, so there is no way for a caller to promote an advisory
finding into an error and no way for a future edit here to start rejecting
geometries.

**The check ships no radii of its own.** The element table carries symbols and
masses only. Radii are published data and must be vendored from a cited source with
the citation next to the numbers; inventing them would produce a check that looks
like it works and flags the wrong structures. So `CovalentRadii` is **supplied by
the caller**, built from `(Z, radius in Å)` pairs (Ångström because every published
table is in Ångström, and transcription is where a units slip happens).
Non-positive, non-finite or duplicated entries are rejected at construction — a
duplicate is not resolved by last-wins, because which row of a transcribed table
survived would be invisible. The table callers pass in practice is
`qemicore_mol::radii::cordero()`, vendored with its citation (Cordero *et al.*,
Dalton Trans. 2008) in `crates/qemicore-mol/src/radii.rs`.

`Policy` defaults:

| Field | Default | Meaning |
|---|---|---|
| `close_contact_fraction` | **0.7** | a pair closer than this fraction of the summed covalent radii is reported |
| `bond_fraction` | **1.2** | a pair closer than this fraction counts as bonded for the coordination check |
| `absolute_floor_bohr` | **0.5** | applied with no radii at all |

The contact threshold for a pair is `max(sum * 0.7, 0.5)` when both radii are known,
and `0.5` bohr otherwise. The fraction must sit well below 1 because multiple bonds
are appreciably shorter than the sum of *single*-bond radii, and flagging every
triple bond would train the reader to ignore the channel. The absolute floor exists
for two mechanical failures no chemical threshold catches: the same atom listed
twice, and a geometry in Ångström read as Bohr (or the reverse), which compresses
everything by 1.89. It is set at 0.5 bohr rather than near the 1.4 bohr H–H bond so
that it stays a statement about impossibility rather than about chemistry.

Three findings, with stable codes in the same namespace as `QError::code`:

| Variant | Code |
|---|---|
| `CloseContact { i, j, distance_bohr, threshold_bohr }` | `GEOM_CLOSE_CONTACT` |
| `Overcoordinated { atom, z, neighbours, limit }` | `GEOM_VALENCE` |
| `RadiusUnavailable { z, atoms }` | `GEOM_CHECK_DEGRADED` |

The valence limit is **derived, not tabulated**: it is the number of valence
orbitals. H and He get 1 (1s); Li–Ne get 4 (2s and three 2p — the octet rule stated
as an orbital count); beyond neon the function returns `None` and the check goes
quiet, because $d$ participation and hypervalency make the bound underivable this
way. This is deliberately the loosest possible bound, so a report means the geometry
is impossible under *any* bonding picture.

`RadiusUnavailable` is the important one: a check that quietly did not run is
indistinguishable from a check that passed, so a missing radius is reported rather
than skipped. `CovalentRadii::none()` degrades `check` to the checks needing no data
— and says so in its output.

Findings come back in a fixed order — contacts by atom index, then coordination by
atom index, then missing radii by atomic number — so two runs on the same molecule
produce byte-identical output. Cost is $O(N^2)$ with no neighbour list, which is
stated as the right trade for small systems; the check runs once per job, not once
per SCF iteration. `Finding::to_warning(stage)` renders a
`qemicore_common::error::Warning` at `Severity::Warning` always — nothing this
module produces may fail a job.

> **Wired in.** `crates/qemicore-workflow/src/execute.rs` calls
> `qemicore_mol::validate::warnings` with `radii::cordero()` and the default
> `Policy` when it prepares the molecule, and appends the findings to the job's
> warnings.

## Shells and normalization

`crates/qemicore-basis/src/shell.rs`:

```rust
pub struct Shell {
    l: u32,                  // 0 = s, 1 = p, 2 = d, ...
    exponents: Vec<f64>,     // Bohr^-2
    coefficients: Vec<f64>,  // normalization already folded in
    center: Point,           // Bohr
    atom: usize,             // index into Molecule::atoms
}
```

**Normalization is applied exactly once, at construction.** Doing it anywhere else —
or twice — produces integrals wrong by a smooth factor, which looks like a bad basis
rather than a bug.

`Shell::new` takes the **raw library coefficients**, which by the Basis Set Exchange
convention (and every published STO-3G/def2 table) are defined against *normalized*
primitives. Step 1 folds each primitive's normalization in, in the $(l,0,0)$ sense:

$$N_l(a) = \left(\frac{2a}{\pi}\right)^{3/4}\sqrt{\frac{(4a)^l}{(2l-1)!!}}$$

which reduces to $(2a/\pi)^{3/4}$ at $l = 0$. Step 2 scales the whole contraction so
the contracted $(l,0,0)$ function has unit self-overlap, using

$$\langle g_i | g_j \rangle_{(l,0,0)}
 = \frac{(2l-1)!!}{\big(2(a_i+a_j)\big)^{l}}\left(\frac{\pi}{a_i+a_j}\right)^{3/2},
\qquad c \leftarrow \frac{c}{\sqrt{\textstyle\sum_{ij} c_i c_j \langle g_i|g_j\rangle}}.$$

Rejections (all `QError::InvalidInput`, field `basis.shell`): exponent/coefficient
length mismatch, empty contraction, any exponent $\le 0$, non-positive contraction
norm.

`double_factorial_odd(n)` returns $(2n-1)!!$ as an `f64`, with $(-1)!! = 1$. It
stays exact in `f64` well past any angular momentum a basis uses —
$(2\cdot20-1)!! \approx 8\times10^{21}$, while $l = 6$ (i functions) needs only
10395. Tested against $1, 1, 3, 15, 105, 945, 10395$.

`Shell::size()` is the **Cartesian** count $\tfrac{(l+1)(l+2)}{2}$: 1, 3, 6, 10 for
s, p, d, f.

### `component_norm` and why d functions need it

The contraction is normalized for the $(l,0,0)$ component. Every other Cartesian
component $x^i y^j z^k$ of the same shell has a different self-overlap, differing by
$\frac{(2i-1)!!(2j-1)!!(2k-1)!!}{(2l-1)!!}$. `component_norm(i, j, k)` returns the
reciprocal square root,

$$N_{ijk} = \sqrt{\frac{(2l-1)!!}{(2i-1)!!\,(2j-1)!!\,(2k-1)!!}},$$

so every Cartesian function ends up normalized and the overlap matrix comes out with
ones on the diagonal.

It is **1 for every s and p component**, and first bites at d, where $d_{xy}$ picks
up the familiar $\sqrt{3}$ relative to $d_{xx}$ (asserted directly in
`d_shell_has_the_expected_sqrt_three`). Forgetting it produces a basis that looks
fine for H and C–H systems and is quietly wrong the moment a d function appears. A
test checks all Cartesian components of shells with $l = 0\ldots4$ against the
closed-form contracted self-overlap, to 1e-12.

This factor is applied in two independent places, and both are documented as final
passes rather than folded into an earlier step: `mcmurchie_davidson.rs`
([Normalization](09-integrals.md#normalization)) and `basis_eval.rs`
([Per-component normalization — the d-function factor](13-dft.md#per-component-normalization--the-d-function-factor)). The second was a
real, recently fixed bug.

## AO ordering

`crates/qemicore-basis/src/ordering.rs` opens with the sentence that explains why it
exists: **"This is the single most common source of multi-week debugging in a new
quantum chemistry code."** Cartesian vs spherical functions, the ordering of
components within a shell, and contraction normalization each look like an
implementation detail, and each silently permutes or rescales every downstream
number when wrong — while making the bug appear to live somewhere else entirely.
Read this subsection before writing any code that indexes a basis function.

The four conventions, fixed:

1. **Shell order follows atom order, then the library's shell order within an
   atom.** Atom order is input order, which is why `Molecule::atoms` is documented as
   significant. Both `BasisSet::build` and `BasisFile::instantiate` implement exactly
   this.
2. **Cartesian components within a shell are ordered by decreasing power of $x$,
   then $y$, then $z$**:

   | $l$ | Order |
   |---|---|
   | 0 | $s$ |
   | 1 | $x,\; y,\; z$ |
   | 2 | $xx,\; xy,\; xz,\; yy,\; yz,\; zz$ |
   | 3 | $xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz$ |

   `cartesian_components(l)` generates this by iterating $i$ from $l$ down to 0 and,
   for each, $j$ from $l-i$ down to 0, emitting $(i, j, l-i-j)$.
   `cartesian_size(l) = (l+1)(l+2)/2`.
3. **Normalization is applied once**, in `Shell::new` ([Shells and normalization](#shells-and-normalization)).
4. **Spherical vs Cartesian**: **both** are supported, and which one applies is
   a property of the *basis set*, carried in the `.qbas` file's `harmonic` key and
   inside its content hash. The distinction is numerically vacuous through $l = 1$
   (3 Cartesian p functions = 3 spherical p functions), and first bites at $d$: six
   Cartesian monomials against five real solid harmonics.
5. **Pure component order** is ascending $m$, from $-l$ to $+l$ —
   `pure_components(l)`. Two conventions are live in the field (libcint and PySCF
   use ascending $m$; Gaussian and molden use $0, +1, -1, +2, -2$), and choosing
   one without writing it down permutes every downstream matrix column silently.
   Below $l = 2$ the transform is the identity rather than the literal ascending-$m$
   permutation, so one basis set gives one AO order regardless of which convention
   its file declares — which is also what libcint and PySCF do.

The rule that ties it together: **every external boundary converts explicitly** —
libcint, PySCF golden values, molden, fchk, FCIDUMP. In particular, "whatever
libcint returns" must not become Qemicore's convention by default; that would couple
the core to a backend that is meant to be replaced.

`crates/qemicore-basis/src/contraction.rs` now supplies `decontract(ctx, basis,
max_functions)`. It retains normalized single-primitive shells and a read-only
primitive-to-contracted AO matrix, preserving original columns and the requested
basis name. Exact shared exponents are coalesced; mixed pure/Cartesian occurrences
share Cartesian primitives with explicit harmonic coefficients. Normalization
still lives only in `shell.rs`. The utility uses the existing tensor crate for
deterministic reductions, dense storage and retained memory reservations.

## The vendored basis library

`crates/qemicore-basis/src/library.rs` holds the **registry**: twenty basis sets
in 38 `.qbas` files under `data/basis` (a family is split by retrieval or by
harmonic convention, one convention per file), each compiled in with
`include_str!` and hash-verified on every load. `BasisSet::build(name, mol)` folds the requested
name — trim, lower-case, delete `-`, `_`, space, `(`, `)`, `,` — and looks it up.
Anything not in the registry is `QError::Unsupported`, **never a silent
substitution**, and the message names what *is* available by published name.

| Requested as | Also | Files | Elements |
|---|---|---|---|
| `STO-3G` | — | `sto-3g.qbas`, `sto-3g-row4.qbas` | H–Kr |
| `3-21G` | — | `3-21g.qbas`, `3-21g-row4.qbas` | H–Kr |
| `6-31G` | — | `6-31g.qbas`, `6-31g-row4.qbas` | H–Kr |
| `6-31G*` | `6-31G(d)` | `6-31g-d.qbas`, `6-31g-d-row4.qbas` | H–Ca, Ga–Kr |
| `6-31G**` | `6-31G(d,p)` | `6-31g-dp.qbas`, `6-31g-dp-row4.qbas` | H–Ca, Ga–Kr |
| `6-311G**` | `6-311G(d,p)` | `6-311g-dp.qbas`, `6-311g-dp-row3.qbas`, `6-311g-dp-row4.qbas` | H–Ca, Ga–Kr |
| `6-311++G**` | `6-311++G(d,p)` | `6-311ppg-dp.qbas`, `6-311ppg-dp-row3.qbas`, `6-311ppg-dp-row4.qbas` | H, Li–Ca |
| `cc-pVDZ` | — | `cc-pvdz.qbas`, `cc-pvdz-row4.qbas` | H–Ar, Ca–Kr |
| `cc-pVTZ` | — | `cc-pvtz.qbas`, `cc-pvtz-row4.qbas` | H–Ar, Ca–Kr |
| `aug-cc-pVDZ` | — | `aug-cc-pvdz.qbas`, `aug-cc-pvdz-row4.qbas` | H–Ar, Sc–Kr |
| `aug-cc-pVTZ` | — | `aug-cc-pvtz.qbas`, `aug-cc-pvtz-row4.qbas` | H–Ar, Sc–Kr |
| `cc-pVQZ` | — | `cc-pvqz.qbas`, `cc-pvqz-row4.qbas` | H–Ar, Ca–Kr |
| `cc-pV5Z` | — | `cc-pv5z.qbas` | H–Ar |
| `cc-pVDZ-RIFIT` (auxiliary) | `cc-pVDZ-RI` | `cc-pvdz-rifit.qbas`, `cc-pvdz-rifit-row4.qbas` | H–Ar, Ga–Kr |
| `cc-pVTZ-RIFIT` (auxiliary) | `cc-pVTZ-RI` | `cc-pvtz-rifit.qbas`, `cc-pvtz-rifit-row4.qbas` | H–Ar, Sc–Kr |
| `cc-pVQZ-RIFIT` (auxiliary) | `cc-pVQZ-RI` | `cc-pvqz-rifit.qbas`, `cc-pvqz-rifit-row4.qbas` | H–Ar, Ga–Kr |
| `cc-pV5Z-RIFIT` (auxiliary) | `cc-pV5Z-RI` | `cc-pv5z-rifit.qbas` | H–Ar |
| `def2-universal-JKFIT` (auxiliary) | `def2-JKFIT` | `def2-universal-jkfit.qbas`, `def2-universal-jkfit-row4.qbas` | H–Kr |
| `def2-SVP` | — | `def2-svp.qbas` | H–Kr (Rb–La, Hf–Rn paired with the def2 ECP, `data/ecp`) |
| `def2-TZVP` | — | `def2-tzvp.qbas` | H–Kr (Rb–La, Hf–Rn paired with the def2 ECP, `data/ecp`) |
| `def2-TZVPP` | — | `def2-tzvpp.qbas` | H–Kr |
| `def2-QZVP` | — | `def2-qzvp.qbas` | H–Kr |

Each gap is a published absence or a format limit, and the refusal for a missing
element names it: the Basis Set Exchange has no cc-pVXZ for K, no aug-cc-pVXZ
for K or Ca, no 6-311G\*\* for Sc–Zn, no 6-311++G\*\* for He or Sc–Kr, no
cc-pVTZ-RIFIT or cc-pVQZ-RIFIT for K or Ca and no cc-pVDZ-RIFIT for K–Zn;
6-31G\* and 6-31G\*\* on Sc–Zn mix 6d with 7f, which one file cannot record,
and cc-pVQZ-RIFIT on Sc–Zn reaches l = 7, past the l = 6 ceiling. cc-pV5Z and
cc-pV5Z-RIFIT (added 2026-11-22) were retrieved for H–Ar only; they reach h
and i functions (l = 5, 6).
Conventions follow the source's shell tags: 3-21G and the 6-31G family are
Cartesian, STO-3G is Cartesian on H–Ar and spherical from K, 6-311G\*\* and
6-311++G\*\* are spherical except for Cartesian Na–Ar, and the rest are
spherical. `data/basis/manifest.toml` has the coverage table and the reasons.

The four auxiliary tables fit products, not orbital wavefunctions, and are
refused as an orbital basis. The release recipe includes these files
unchanged, their manifest, the retained upstream repository BSD-3-Clause notice
and scoped attribution under `data/basis/`. The executable still embeds its data;
these archive files are not runtime dependencies. See
[`data/basis/README.md`](../../data/basis/README.md) for the pinned license evidence,
native-conversion record and distinction between scientific attribution,
repository permissions and patent clearance. Local staging/tar checks pass;
the expanded native release regression is pending.

The folding deletes punctuation that varies between publications but **keeps
`*`**, which is the only thing distinguishing `6-31G` from `6-31G*`. Folding it
away would silently hand a caller polarization functions they did not ask for.

Shells per element, which is what fixes every downstream matrix index:

| Basis | H | C | Na |
|---|---|---|---|
| STO-3G | 1 (1s) | 5 (1s 2s 2p) | 9 (1s 2s 2p 3s 3p) |
| 6-31G | 2 | 9 | 13 |
| 6-31G\* | 2 | 15 | 19 |
| 6-31G\*\* | 5 | 15 | 19 |

The `6-31G*` `d` shell is **six functions, not five** — the Cartesian "6d"
convention the Pople family is defined with — and a test asserts that
explicitly, because it is the one place the harmonic convention is visible from
outside the basis crate.

The 2s and 2p of every second-row element **share exponents** — STO-3G's "SP" shell
— but carry different contraction coefficients, and are stored as *two shells over
one exponent set* rather than a fused shell type. The stated reason: that keeps
`Shell` uniform, and the shared-exponent optimization belongs in the integral
engine, not the data model.

Contraction coefficients are the same for every second-row element (they are the
STO-3G fit to a Slater function; only the exponents are scaled by the Slater zeta):

| Shell | Coefficients |
|---|---|
| 1s | 0.15432897, 0.53532814, 0.44463454 |
| 2s | **−0.09996723**, 0.39951283, 0.70011547 |
| 2p | 0.15591627, 0.60768372, 0.39195739 |

**The 2s leading coefficient is negative**, because the Slater 2s has a radial node
and the fit reproduces it. A normalization routine that assumed positive
coefficients would silently mangle all eight second-row elements; both the library
and the file carry a warning about it, and a test pins the sign.

Worked example — water, `O` first then two `H`:

```
n_functions   = 7
n_shells      = 5
shell_offsets = [0, 1, 2, 5, 6]
shells[0] = O 1s   shells[1] = O 2s   shells[2] = O 2p (3 functions)
shells[3] = H 1s   shells[4] = H 1s
```

`BasisSet` exposes `shells`, `name` (as requested, for provenance),
`n_functions()`, `n_shells()` and `shell_offsets()` (the first basis-function index
of each shell).

### Vendoring another basis set

`tools/basis-vendor` converts a Basis Set Exchange JSON export into a stamped
`.qbas`; `data/basis/manifest.toml` carries the exact commands, including the
bibliography endpoint that supplies the citation. Nobody types an exponent.

The tool absorbs the traps the format module lists, so they are worth knowing
but not worth meeting:

* **General contractions.** BSE writes one shell block with N coefficient
  *columns* over a shared exponent list. `.qbas` is one contraction per shell, so
  a three-column block becomes three shells.
* **Fused SP shells.** Pople sets write `angular_momentum: [0, 1]` with two
  columns. These become two shells, in that order, which is what puts `2s` before
  `2p` in the AO ordering.
* **Fortran `D` exponents** (`1.0D+03`) are refused by the parser; the converter
  translates `D` to `E` rather than teaching the format a dialect.
* **Element order.** BSE keys elements by *string*, so a 1–18 export arrives as
  1, 10, 11 … 18, 2, 3. The hash and the renderer both order internally, so an
  unsorted document stamps and verifies and only fails as a document that does
  not equal its own re-parse. The converter re-parses what it wrote before
  saving, which is how this one was caught.

One constraint needs an explicit flag:

* **Effective core potentials.** def2 sets from Rb onward carry one. The `.qbas`
  format has no ECP block, and vendoring the orbital part alone would produce an
  all-electron calculation with a valence-only basis, so such an export is
  refused unless `--ecp-out` is given. With it the export is split: valence
  orbitals to a `.qbas` and potentials to a `.qecp` set bound to it by content
  hash, as for the def2-SVP and def2-TZVP pairs under `data/ecp`
  ([Effective core potentials](14-ecp.md)). This does not arise below Rb.

### The harmonic convention belongs to the file

This section used to say, following `manifest.toml`:

> Spherical vs Cartesian d functions is **not** a property of the file. The
> exponents and coefficients are the same either way; only the shell
> transformation differs, and it belongs to the integral layer.

That was wrong, and wrong in the dangerous direction. The integral layer can
*implement* either convention, but only the source knows which one a set's
coefficients were fitted for, and a fact only the source knows has to travel in
the file. Anyone following the old instruction would have vendored cc-pVDZ,
watched it load and converge, and obtained an energy below every published
reference with nothing anywhere to indicate why — a *better-looking* wrong
answer, which is the worst failure shape this codebase has.

The `.qbas` format now carries a `harmonic` key (`cartesian` or `spherical`),
inside the content hash. It began life as a *refusal* — the engine was
Cartesian-only, so a spherical file was rejected rather than run — and became a
*decision* once `ordering::cart_to_pure` landed. The key was right either way,
which is the point: it records what only the source knows.

### What re-vendoring STO-3G found

The previous `sto-3g.qbas` was transcribed from the inline table rather than
retrieved, and the manifest wrote down what a real retrieval would mean before
anyone attempted one:

> Re-vendoring STO-3G from BSE should reproduce the same numbers; if it does not,
> the discrepancy is the finding.

It did not. The inline table is a **rounded** copy of the published data, and
unevenly so — nine significant figures on hydrogen's leading exponent
(`3.425_250_91` for `3.425250914`), six on beryllium's outermost 2sp
(`0.099_370_7` for `0.0993707456`), worst relative deviation `4.6e-7`. Golden
energies moved by between `1e-10` (H₂, whose exponents barely round) and `1.4e-6`
(water at its optimum, where the search grid moved too), all inside existing
tolerances and none large enough for any test to have complained.

The cross-check in `loader.rs` is consequently no longer bitwise. It is a
relative tolerance of `1e-6` — the measured worst case plus a margin — with the
specific known difference pinned in its own test, so that re-transcribing the
inline table at full precision fails loudly with instructions rather than
silently turning the comparison into a tautology.

Independently, cross-checking the new third-row atoms against PySCF surfaced the
same class of defect *there*: its bundled STO-3G stores magnesium's outermost
exponent to five significant figures where BSE gives ten, which moves that atom
by `6.4e-7` Ha. Two codebases, the same silent rounding, both landing right at
the edge of a plausible tolerance.

## The `.qbas` basis-file format

`crates/qemicore-basis/src/format.rs`. The format's job is stated bluntly: a basis
set is the one input a user almost never inspects and always trusts, and a wrong
exponent does not crash — it produces a converged energy wrong by an amount nobody
can distinguish from a method error. So the format exists to make **corruption
impossible to miss**.

```text
# Comments are lines whose first non-blank character is '#'.
format            qemicore-basis/0.2
name              STO-3G
harmonic          cartesian
upstream          Basis Set Exchange
upstream_version  1.dev, retrieved 2026-01-01
citation          doi:10.1063/1.1672392
content_hash      blake3:0f1e...          (64 lowercase hex)

element H 1
  shell s 3
            3.42525091          0.15432897
            0.62391373          0.53532814
             0.1688554          0.44463454
```

Header of `key value` lines, then one block per element, then one block per shell
holding exactly the declared number of `exponent coefficient` rows. Indentation is
decorative. Constants:

| Constant | Value |
|---|---|
| `FORMAT_VERSION` | `qemicore-basis/0.2` |
| `HASH_SCHEMA` | `basis-file/0.2` |
| `HASH_PREFIX` | `blake3:` |
| `SHELL_LETTERS` | `s p d f g h i` (l = 0…6) |
| `HEADER_KEYS` | `format`, `name`, `harmonic`, `upstream`, `upstream_version`, `citation`, `content_hash` |

**All seven header keys are required. There are no optional keys** — a basis file with
no citation is a basis file nobody can trace, and accepting one makes it the norm. A
duplicate header key is an error (last-wins would let an appended line quietly
override a citation or a hash, which is the entire attack surface of a provenance
header). An unknown key is an error naming the line and listing the accepted keys. A
`format` value other than `qemicore-basis/0.2` is `QError::Unsupported`, refused
rather than parsed on a guess, since a future version might reinterpret a column.
Both versions moved together when `harmonic` was added: `FORMAT_VERSION` because
the text gained a required key, `HASH_SCHEMA` because the hash gained a field, and
the module's own doc states that adding a field to `HashedBasis` **must** be
treated as a breaking change to the schema.

`harmonic` is `cartesian` or `spherical`, and there is deliberately **no
default**: the two are different function spaces above $l = 1$, a basis run in
the wrong one converges to a wrong energy with no other symptom, and a format
whose job is making corruption impossible to miss cannot guess at that. One key
for the whole file rather than a flag per shell, because that is how basis sets
are published — cc-pVDZ is spherical throughout, 6-31G\* Cartesian throughout —
and a per-shell flag would make `s` and `p` shells, where the conventions
coincide exactly, hash to different identities for the same data. Mixed
conventions within one set (6d with 5f) exist in the wild and are *not*
representable; that is what the format version is for.

Shell letters stop at `i` (l = 6) **deliberately**: the conventional sequence
continues `k`, `l`, `m` — skipping `j` — and that skip is exactly the kind of detail
worth getting from a source rather than from memory. Nothing in the workspace uses
l > 6, so the sequence is refused past the point where it is certain, and the error
message says so.

Structural rules enforced by `parse_unverified`:

| Rule | Failure |
|---|---|
| `element <symbol> <Z>` with exactly two arguments | line error |
| $1 \le Z \le 118$ | "outside 1-118" |
| symbol matches Z, *where the element table knows Z* | "symbol … does not match atomic number …" |
| `shell <letter> <n>` with exactly two arguments, $n \ge 1$ | line error |
| exactly $n$ primitive rows follow | "promised N primitives but M rows follow" / "this row is extra" |
| each row is exactly two whitespace-separated numbers | line error |
| exponent > 0 | "a Gaussian with a non-positive exponent does not decay and every integral over it diverges" |
| exponents and coefficients finite | `inf`/`nan` parse as floats and are rejected explicitly |
| Fortran `D` exponents | rejected, with the message "translate D to E" |
| at least one element, each with at least one shell | whole-file error |
| no element appears twice | "merging or last-wins would both be guesses" |
| `content_hash` is `blake3:` + 64 **lowercase** hex | syntax checked before comparison |

The symbol/atomic-number redundancy is the point: they are cross-checked so a
transcription slip that moves oxygen's exponents under nitrogen's symbol is caught.
The atomic number is authoritative, and the cross-check is skipped for elements
outside `qemicore-mol::element` — a file may legitimately cover elements this build
cannot compute on. **Parsing is a question of syntax, support is a question of
capability, and they fail at different layers**: the capability failure comes later,
at `instantiate`.

A trailing `#` is *not* a comment marker, only a leading one, because DOIs and URLs
contain `#` and a citation silently truncated at one is a provenance record that
lies.

### The content hash

The hash covers the **parsed content, not the file bytes**. Hashing bytes would make
identity depend on whitespace, comments and line endings — a Windows checkout with
CRLF would fail verification on a file nobody touched, and the first person to hit
that would learn to bypass the check. Hashing the parsed numbers through
`qemicore_common::hash::content_hash` (IEEE-754 bit patterns, canonical `+0.0` and
NaN, `BTreeMap` only) means reformatting and adding comments are free while changing
a single digit is fatal.

**Provenance is inside the hash.** `name`, `upstream`, `upstream_version` and
`citation` hash together with the numbers, so relabelling STO-3G data as def2-SVP
changes the identity. The price is that fixing a typo in a citation requires
re-stamping; that is a deliberate, visible act, and the mismatch error prints the
value to paste.

The hashed projection is a separate explicit struct (`HashedBasis` / `HashedElement`
/ `HashedShell`) rather than a `Serialize` derive on the public `BasisFile`, so that
adding a public field cannot silently invalidate every hash on disk.
`recorded_hash` is deliberately absent from it — that is what makes the hash well
defined at all.

**Element block order is not part of the identity; shell order within a block is.**
`ordered_elements()` sorts by atomic number and is the single place that order is
decided, so the hash and the renderer cannot disagree. The source records that this
was a real bug: a converter that assembled a `BasisFile` in input order, stamped it,
and rendered it produced a file that parsed back in sorted order and therefore
hashed to something other than the stamp it had just written — "a corrupt file at
first read, from code that did nothing wrong."

Sensitivity is pinned by tests that mutate exponents and coefficients by **one ulp**
— the smallest change the format can express — and by tests that alter each
provenance field and the shell letter, all of which must change the hash; and by a
test that reflows the file to CRLF, re-indents it and inserts comments, which must
not.

`render(file)` writes canonical text using Rust's shortest round-tripping float
representation, so text → `f64` → text is bitwise stable.
`parse_unverified(render(f)) == f` exactly, floats included. This is the intended
way to produce a `.qbas` file: build a `BasisFile`, render it, and paste the hash
from `BasisFile::stamp()`. Comments are not preserved — they belong to the file, not
the document. Do not "tidy" the digits by hand.

## The loader

`crates/qemicore-basis/src/loader.rs` enforces one rule: **no basis data reaches
`Shell` without its content hash checked first.** Silent basis corruption is
described as the worst failure available to this code — a converged energy wrong by
an amount indistinguishable from a method error, on every job since the corruption,
with no diagnostic anywhere. So verification is not a flag: there is no entry point
here that skips it. `format::parse_unverified` exists under a name that says what it
is, for the one caller that legitimately needs it — a tool stamping a freshly
converted file.

| Entry point | Behaviour |
|---|---|
| `load_str(source, text)` | parse, then `verify` |
| `load_path(path)` | read (`QError::Io` on failure), then `load_str` |
| `builtin_sto3g()` | `load_str(STO3G_PATH, STO3G_TEXT)` |
| `BasisFile::instantiate(&mol)` | apply a verified file to a molecule |

`STO3G_PATH = "data/basis/sto-3g.qbas"` and `STO3G_TEXT` is that file pulled in with
`include_str!`. It is **embedded rather than read at runtime** because a basis set is
not configuration: a binary that finds no `data/` directory must still reproduce a
published number, and a `data/` directory that has drifted from the binary must not
be able to change one silently. `include_str!` also means editing the file triggers a
rebuild, so the tests cannot go stale against it.

`instantiate` produces shells in atom order and, within an atom, in file order — the
same convention `BasisSet::build` uses. An element the file does not cover is
`QError::Unsupported` naming the covered set, *never* a substitution and never a
skipped atom.

`verify` is a hard failure with no override. The error message carries the computed
hash so that re-stamping an intentionally edited file is a copy-paste — deliberately
easier than working around the check.

**What the vendored files actually are.** The first four, shown here, were all
retrieved from the Basis Set Exchange on 2026-08-13 and cover Z = 1–18; the full
registry of 38 files is in the table under "The vendored basis library" and in
`data/basis/manifest.toml`. Each header records
the BSE data version and revision date alongside the retrieval date, because BSE
revises entries and a name alone does not identify a table.

| File | Name | Harmonic | Shells | Content hash (first 8) |
|---|---|---|---|---|
| `sto-3g.qbas` | STO-3G | cartesian | 66 | `44e39854` |
| `6-31g.qbas` | 6-31G | cartesian | 100 | `32807377` |
| `6-31g-d.qbas` | 6-31G\* | cartesian | 116 | `9002b8d1` |
| `6-31g-dp.qbas` | 6-31G\*\* | cartesian | 118 | `6e20f084` |

Citations come from BSE's own bibliography endpoint rather than from memory, and
so name the paper per element range — 6-31G's entry credits Ditchfield, Hehre
and Pople for the original, Hehre/Ditchfield/Pople for C–F, Dill and Pople for
Li and Be, and Francl *et al.* for Na–Ar.

**The two-source check.** A file verified only against its own hash is
self-consistent by construction and proves nothing about whether the converter
mangled the data. So the inline STO-3G table in `library.rs` is retained purely
as a second, independent transcription, and
`the_vendored_file_agrees_with_the_inline_transcription` builds a ten-atom
molecule with one of each element H–Ne (26 shells, checked explicitly so the test
cannot pass by comparing two empty lists) and compares every exponent and
coefficient after the parse *and* after `Shell::new`'s normalization.

That comparison was bitwise while the file was transcribed *from* the inline
table. Re-vendoring from BSE ended that, and correctly — see
[The vendored basis library](#the-vendored-basis-library) for the rounding it exposed. It is now a
relative tolerance of `1e-6`, chosen as the measured worst deviation (`4.59e-7`)
plus a margin, and still four orders of magnitude tighter than any real error it
guards against: a transposed exponent and coefficient, a shell in the wrong
order, or one element's data under another's all differ by tens of percent. The
sign of every coefficient is checked separately, because a relative tolerance on
magnitudes is exactly what would let the 2s node's minus sign through.

A companion test pins the known difference itself, so that re-transcribing the
inline table at full precision fails loudly with instructions rather than
quietly turning the tolerance into something nothing needs.

Negative controls, both directions: corrupting one exponent by one ulp is refused
(and the corrupted text is confirmed to still parse cleanly, so it is the hash doing
the work and not the parser), and intact data with one flipped hex digit in the stamp
is also refused. The corruption chosen changes water's energy in the twelfth decimal,
which no downstream test would notice; the hash notices.

`data/basis/manifest.toml` is a human-facing index — the `.qbas` files are the truth
— and a test asserts that **every** hash recorded in the manifest matches its file's,
iterating the real registry rather than a hand-maintained second list. An index that
is right about one entry and stale about three is worse than no index, because it
reads as maintained.

> **This is the energy path.** Every basis set reaches the engine through
> `loader::load_str`, so every number in every result came from data whose content
> hash was checked first. `BasisSet::build` parses and verifies on each call rather
> than caching, which keeps it a pure function of its arguments — no cache to
> invalidate, no shared state a job can observe — at a cost that does not appear
> next to an SCF.

## Basis ladders and automatic selection

`crates/qemicore-basis/src/auto/` holds three submodules: `ladder.rs` (the
correlation-consistent ladder cc-pVDZ / cc-pVTZ / cc-pVQZ / cc-pV5Z, requested in
bracket notation — `cc-pV[DT]Z`, `cc-pV[DTQ]Z`, `cc-pV[Q5]Z` — and parsed by `ladder::parse`, with
`extrapolate_reference` and `extrapolate_correlation` for the
complete-basis-set estimate), `select.rs` (the choice of a basis treatment for
a job that names none, below) and `adapt.rs` (a set re-contracted for the
molecule, further below).

### The engine chooses the basis treatment (`method.basis = "auto"`)

*Added 2026-11-22. Library: `qemicore_basis::auto::select` (the policy),
`qemicore_workflow::basis_auto` (the job). Tests:
`tests/tests/basis_auto_jobs.rs`.*

A job may leave the basis set to the engine:

```json
{"mol": {"geom": "H 0 0 0\nH 0 0 0.741"},
 "method": {"method": "MP2", "basis": "auto"}}
```

The choice is a deterministic policy, not a prediction. Each class of method
has an ordered list of treatments, and the first one is taken that (a) the job
naming it can be planned with — every refusal `qemicore plan` gives — (b) is
within the size the policy offers it at, counted in basis functions of its
largest set on the molecule, and (c) fits the memory ceiling.

| Class | Methods | Treatments, best first (largest size offered) |
|---|---|---|
| `correlated` | every method but the ones below | `cc-pV[TQ]Z` (120 functions of cc-pVQZ), `cc-pV[DT]Z` (300 of cc-pVTZ), `cc-pVTZ` (300), `def2-TZVP` (300), `cc-pVDZ`, `def2-SVP` |
| `reference` | `HF`, `RHF`, `UHF`, `ROHF`, `KS`, `RKS`, `UKS`, `ROKS`, `DFT`, and those behind `ECP-` or `X2C-` | `def2-QZVP` (200 functions), `def2-TZVP` (1000), `def2-SVP` |

Why these lists. A correlation energy converges as `X⁻³` in the cardinal
number and two rungs remove the leading term; on MP2 single points of five
small molecules the `cc-pV[DT]Z` ladder was closer to `cc-pV[TQ]Z` than
cc-pVTZ and than every re-contracted set, at the cost of cc-pVTZ (the table
under *Against basis-set extrapolation*, below). A one-determinant energy
converges exponentially, so one set of triple-zeta quality or better is taken
and nothing is extrapolated. A ladder is offered to energy jobs only. A job that
cannot take a treatment — a method whose lower rungs are not wired, a member
that refuses ladders — passes it over and takes the next; the refusal is
recorded as the reason. That holds for a refusal the plan gives and for one
only the run gives (`UNSUPPORTED`): the run's refusal moves the choice on,
until the last treatment of the list, whose outcome is the job's.
The sizes are fixed thresholds, policy rather than a cost model.

**The core is frozen unless the job says otherwise** (2026-11-22). For MP2,
its named variants and coupled cluster, a job that says nothing of its core
runs with the conventional core of its atoms frozen
(`method.frozen_core = "conventional"`); `basis_selection.frozen_core` reports
the number of orbitals. Every set offered is a valence set: it has no
functions for core correlation, the energy of a correlated core converges
through them with an effective exponent near 1.5 instead of 3, and its
basis-set error cannot be estimated (below). `method.frozen_core = "none"`
keeps all electrons, and a count is taken as given. This is a default of
`"auto"` only: a job that names its basis set correlates all electrons unless
told otherwise, as before. Multireference methods are left alone — there a
frozen core also fixes orbitals of the reference — and so is a job the engine
refuses with a frozen core.

**The job is the job naming the chosen set** — and that core, where it was
frozen. `method.basis` becomes the chosen name, `method.frozen_core` the
count, and nothing else changes, so the run id, the energy and the stored
payload are those of that explicit job, to the bit; `qemicore plan` plans
the same job. The result adds `basis_selection`:

| Member | Meaning |
|---|---|
| `requested` | `auto` |
| `chosen` | the set or ladder the job ran in |
| `class` | `reference` or `correlated` |
| `rationale` | why the chosen treatment stands where it does |
| `candidates` | each treatment considered up to the chosen one: `basis`, `functions`, `chosen`, and the `reason` it was taken or passed over |
| `residual` | for a single set on an energy job: `lower` (the next smaller set of the family: def2-QZVP → def2-TZVP → def2-SVP, cc-pVTZ → cc-pVDZ), `energy_lower`, `increment` = E(chosen) − E(lower), `estimate` = \|increment\|, `confidence` = `heuristic` |
| `frozen_core` | orbitals of the conventional core that `"auto"` froze; absent when the job named its core treatment, has no core, or is of another method |
| `residual_note` | where the basis-set error is stated when `residual` is absent (a ladder states its own, among the result's error terms), or why it was not estimated |

The last increment costs one more run of the job in the smaller set. It is an
estimate of what the chosen set still misses, and a heuristic: both
convergence laws leave less than the last step, but one increment has no
second to check it against.

#### Climbing to a tolerance (`method.basis_auto.tolerance`)

*Added 2026-11-22.*

```json
{"mol": {"geom": "H 0 0 0\nH 0 0 0.741"},
 "method": {"method": "MP2", "basis": "auto", "basis_auto": {"tolerance": "5 mHa"}}}
```

With a tolerance — a number and a unit: `mHa`, `Ha`, `kcal/mol`, `kJ/mol`,
`eV` — the fixed list above is not used. The job is run in successively larger
treatments and stops at the first whose **estimated** basis-set error of the
energy is within the tolerance. Energy jobs only.

| Class | Sequence climbed, smallest first | Estimate at each step |
|---|---|---|
| `correlated` | cc-pVDZ (run for its energies, never the job's), `cc-pV[DT]Z`, `cc-pV[TQ]Z`, `cc-pV[Q5]Z` | from the rung energies, below |
| `correlated`, ladders not admitted | cc-pVDZ, cc-pVTZ, cc-pVQZ, cc-pV5Z; where those are not admitted, the def2 sets | \|E(set) − E(set before)\|; none at the first set |
| `reference` | def2-SVP, def2-TZVP, def2-QZVP | the same increment |

The first sequence whose smallest treatment runs is the one climbed. A step is
taken only if the job naming it plans and fits the memory ceiling; the size
limits of the fixed list do not apply — a tolerance is a request for accuracy,
and the cost is what it takes. Each step is the explicit job in that
treatment, so the last step's result is the job's: same run id, same energy.
Each ladder runs its lower rung again; nothing is carried from one step to
the next.

**The estimate of a ladder** (`qemicore_basis::auto::select::ladder_estimate`)
is made from the energies of its two rungs, Hartree–Fock and correlation
apart:

```text
|E_HF(upper) − E_HF(lower)|  +  share · |E_corr(upper) − E_corr(lower)|
```

`share` depends on the upper rung and on how the correlation energy of the job
converges through these valence sets (`select::Convergence`), which the climb
reads from the job — its frozen core against the conventional core of its
atoms, and whether an atom is past neon:

| Convergence | When | `cc-pV[DT]Z` | `cc-pV[TQ]Z` | `cc-pV[Q5]Z` |
|---|---|---|---|---|
| regular | core frozen, no atom past neon | 1 | 0.267 | 0.131 |
| slow | core frozen with an atom past neon; or the core of first-row atoms correlated | no estimate | 1 | 1 |
| not estimated | the core of an atom past neon correlated | — | — | — |

0.267 is the spread of the two-point limit between the exponents 3 and 4 of
`X⁻ᵖ`, `x³/(y³−x³) − x⁴/(y⁴−x⁴)`: what the extrapolated energy moves by if
the leading term is not the assumed one. 0.131 is the same spread over
3 ± 0.25, which holds every effective exponent measured in the regular case
from quadruple, quintuple and sextuple zeta (2.80–3.20, nine molecules).
Where convergence is slow the measured exponent is 1.2–1.8 — the plain
cc-pVXZ sets have no tight `d` functions for the second row and no core
functions for anyone — and the whole last step is counted. An all-electron
job on an atom past neon gets no estimate, and so never `met = true`:
freeze the core — which `"auto"` does unless the job says
`method.frozen_core = "none"` (above).

The rung energies are not in a ladder's result; they are recovered exactly
from the results the climb has — the cc-pVDZ job's correlation energy, then
each ladder's extrapolated one solved for its upper rung — which is what the
cc-pVDZ job is run for. The result's own basis term in `unc` is unchanged: the
two-point extrapolation's whole correction.

*Held against larger sets* (`tests/fixtures/basis-estimator`, asserted by
`basis_auto_jobs`; RHF and MP2 in cc-pVDZ to cc-pV5Z with PySCF 2.13 for H₂,
He, BH, Ne, HF, H₂O, NH₃, N₂, CO, F₂, HCl and Ar, frozen-core CCSD(T) for
three, cc-pV6Z with ORCA 6.1.1 for all but NH₃; the reference is the largest
recorded rung's Hartree–Fock energy with its geometric tail and the
two-point correlation limit of the two largest):

| Convergence | Cases | Estimate at or above the error | By |
|---|---|---|---|
| regular | 35 | 35 | `[DT]` 3.3–9.6, `[TQ]` 2.4–4.4, `[Q5]` 2.9 or more (errors 0.004–0.86 mEh) |
| slow | 15 | 15 | 2.2–3.9 in the ten cases with a sextuple-zeta reference |
| not estimated | — | — | all-electron HCl and Ar are 200 mEh from the reference at `[TQ]`; a whole step states 55 |

What the wider set showed. The shares of the regular case are wrong where
convergence is slow: argon's frozen-core `cc-pV[Q5]Z` is 4.7 mEh from the
reference where they state 4.1, and all-electron Ne and HF are covered only
through the Hartree–Fock part. In the slow case the reference itself assumes
`X⁻³`, so the true error is larger than recorded and the margin smaller than
the table's. For `cc-pV[DT]Z` the extrapolation's own correction — the
result's `unc` term — does not cover all-electron MP2 (CO: 37 mEh stated, 67
missed). The Hartree–Fock increment covers the error at quadruple and
quintuple zeta in every case, by 1.3 (helium) to 10; a geometric tail fitted
to three rungs falls short in every case at quadruple zeta and in 3 of 11 at
quintuple, and is not used. The three-rung residual of a `[DTQ]` ladder
overstates the `[TQ]` error by 4–12 for MP2.

`basis_selection.climb` reports `tolerance` (Hartree), `met`, the `estimate`
at the treatment the job ran in, the `estimator`, and `steps` (`basis`,
`energy`, `estimate`). **`met = false` is a result, not a refusal**: the climb
ended at the largest treatment the job admits and the machine holds with the
estimate still above the tolerance, and the result is that treatment's. What can be met is decided by the largest set the job can run in (water, CLI,
2026-11-22; estimates in mEh; the time is of the whole climb):

| Job | Steps (estimate) | Smallest tolerance met | Time |
|---|---|---|---|
| `RHF` | def2-SVP (—), def2-TZVP (98.0), def2-QZVP (7.7) | 7.7 | 0.7 s |
| `HF` + `functional: B3LYP` | def2-SVP (—), def2-TZVP (104.9), def2-QZVP (9.9) | 9.9 | 0.8 s |
| `MP2` (core frozen by `"auto"`) | cc-pVDZ (—), `cc-pV[DT]Z` (90.3), `cc-pV[TQ]Z` (13.4), `cc-pV[Q5]Z` (3.4) | 3.4 | 1.9 s, 954 MiB |
| `MP2`, `frozen_core: "none"` | cc-pVDZ (—), `cc-pV[DT]Z` (—), `cc-pV[TQ]Z` (45.9), `cc-pV[Q5]Z` (17.7) | 17.7 | 1.9 s, 961 MiB |
| `CCSD(T)` (core frozen by `"auto"`) | cc-pVDZ (—), `cc-pV[DT]Z` (91.2), `cc-pV[TQ]Z` (13.0); `cc-pV[Q5]Z` refused | 13.0 | 4.5 s, 5493 MiB |
| HCl, `MP2` (five core orbitals frozen by `"auto"`) | cc-pVDZ (—), `cc-pV[DT]Z` (—), `cc-pV[TQ]Z` (24.3), `cc-pV[Q5]Z` (9.4) | 9.4 | 1.4 s |
| HCl, `MP2`, `frozen_core: "none"` | four steps, no estimate at any | none | 1.4 s |
| `CASSCF` (4e,4o) | cc-pVDZ (—), cc-pVTZ (27.0) at tolerance 30 mHa | — | 2.5 s |

**Where water stands** (MP2, core frozen, `cc-pV[Q5]Z`): 3.4 mEh stated, of
which 2.3 are the Hartree–Fock increment from quadruple to quintuple zeta and
1.1 the correlation share, against errors of about 0.4 and 0.4 by the cc-pV6Z
reference. The Hartree–Fock part is now what keeps a millihartree tolerance
at `met = false`; its increment is the only Hartree–Fock estimate that
covered every case, and helium leaves it a margin of 1.3. The history of
this number on 2026-11-22: 19.4 (three-rung residual), 13.4 (rung energies,
`cc-pV[TQ]Z`), 5.3 (cc-pV5Z vendored), 3.4 (the regular share). The
all-electron number went the other way, 7.7 → 17.7, because the wider
reference showed 7.7 was not covered by its correlation part.

Above 120 basis functions the job's default Fock build is fitted and its MP2
uses cc-pV5Z-RIFIT; the dense job's total differs by 0.10 mEh on water (the
universal JK-fitting set was made for sets up to quadruple zeta) — name
`engine.fock = "dense"` where that matters. Coupled cluster stops at
`cc-pV[TQ]Z` on water: its dense form refuses more than 200 correlated
orbitals, and cc-pV5Z has 201 functions here.

The estimates are heuristics. An increment bounds the remaining error only if
the sequence converges monotonically at least geometrically; a ladder's
estimate is supported by twelve small molecules, not derived as a bound.

`qemicore plan` on a job with a tolerance plans the largest treatment the
climb may reach — what the machine must hold — whose run id is the job's only
if the climb goes that far.

Refused as `INVALID_INPUT`: under `method.basis_auto.tolerance`, a tolerance
without a unit or on a job that is not an energy job; under
`method.basis_auto`, the block on a job that names its basis set.

**What it chooses on water** (CLI, release build, 2026-11-22, wall time of
the whole job including the smaller set of the increment):

| Job | Chosen | Passed over | Stated residual | Time |
|---|---|---|---|---|
| `RHF` | def2-QZVP (117 functions) | — | 7.7 mEh (increment from def2-TZVP) | 0.7 s |
| `HF` + `functional: B3LYP` | def2-QZVP | — | 9.9 mEh (from def2-TZVP) | 0.8 s |
| `MP2` (one core orbital frozen) | `cc-pV[TQ]Z` (115) | — | the ladder's own | 0.6 s |
| `CCSD(T)` (one core orbital frozen) | `cc-pV[TQ]Z` | — | the ladder's own | 4.2 s |
| `MP2`, `task.prop = gradient` (core frozen) | cc-pVTZ (58) | both ladders: not an energy job | not estimated | 1.1 s |
| `CASSCF` (4e,4o) | cc-pVTZ | both ladders: no multireference extrapolation | 27.0 mEh (from cc-pVDZ) | 2.5 s |

**Refused**, as `INVALID_INPUT` under `method.basis`: `"auto"` with
`method.basis_adapt` (it re-contracts a named set), with
`method.basis_definition`, with `task.target` or `task.budget` (the accuracy
contract chooses method and basis together), and on a periodic job. A job
refused in every basis set keeps its own refusal, unchanged. When every
treatment is passed over for memory alone the refusal is `UNSUPPORTED` and
lists them.

**Limits.** The policy does not read `task.target`; anions and response properties get no diffuse functions
(name an `aug-` set); a ladder is taken only where ladders are wired (HF, MP2,
CCSD and CCSD(T) energies), so every other correlated job runs in one set. An
omitted `method.basis` is still `STO-3G`, not `auto`.

### A basis set adapted to the molecule (`method.basis_adapt`)

*Added 2026-11-21. Library: `qemicore_basis::auto::adapt` (the parametrisation),
`qemicore_scf::basis_adapt` (the minimisation; card:
`crates/qemicore-scf/src/basis_adapt.card.json`), `qemicore_workflow::basis_adapt`
(the job).*

A published contraction was optimised for free atoms. `method.basis_adapt`
optimises it again for the job's molecule: the primitives and the number of
functions stay those of `method.basis`, and the contraction coefficients are
moved to minimise the molecule's closed-shell Hartree–Fock energy. The job then
runs in the adapted set.

```json
{"mol": {"geom": "O 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467"},
 "method": {"method": "RHF", "basis": "STO-3G", "basis_adapt": {}}}
```

| Member | Default | Meaning |
|---|---|---|
| `basis_adapt.tolerance` | `1e-6` | energy gain of a step, in Hartree, below which it counts as small; three in a row end the minimisation (accepted: `1e-10` to `1e-2`) |
| `basis_adapt.max_iterations` | `100` | most accepted steps (1 to 1000) |
| `basis_adapt.exponents` | `false` | also adapt the exponents of the primitives (below) |
| `basis_adapt.max_exponent_iterations` | `100` | most accepted moves of the exponents (1 to 1000); read only with `exponents` |
| `basis_adapt.objective` | `hartree_fock` | what the set is adapted to: `hartree_fock`, or `mp2` (below) |
| `basis_adapt.shared_with` | none | other molecules to adapt one set for together with the job's (below) |

The result carries `basis_adaptation`: the published set, the adapted set's
name and its full `.qbas` text, each block's primitives and functions and
whether it was adapted, and three Hartree–Fock energies — in the published
contraction, in the adapted set, and in the primitives. They are ordered
`primitive ≤ adapted ≤ published` by construction: the minimisation starts at
the published contraction and accepts only lower energies, and the adapted
functions lie in the span of the primitives. The primitive energy is therefore
a true lower bound on what re-contracting these primitives can reach at this
level; it is not the complete-basis limit.

**The adapted set is a basis set like any other, named by its content.** Its
name is `adapted-` and the first sixteen hex digits of its content hash. A
later job reaches it by giving the text and that name:

```json
"method": {"method": "MP2", "basis": "adapted-<16 hex>", "basis_definition": "<the .qbas text>"}
```

`basis_definition` is verified exactly as a vendored file is, and
`method.basis` must be the name the text determines, so a name never stands for
two sets. A job with `basis_adapt` is that minimisation followed by this second
form of the same job: the two have one run id and the same energy to the bit.
Every atom of an element shares its functions, so the set is also valid on a
displaced geometry or a fragment of the molecule.

**The adapted set is the more accurate set for the total energy, by the
variational principle.** Hartree–Fock is variational: of two basis sets, the
one that gives the lower energy is closer to the Hartree–Fock limit. The
adapted set is at or below the published contraction for every molecule, by
construction and in every case measured (13 of 13 molecules in each of five
sets). Against the best variational energy available here — density-fitted
RHF/cc-pVQZ at the same geometries — the mean distance of the total energy,
per molecule
(`crates/qemicore-scf/examples/basis_adapt_reactions.rs`, 2026-11-21):

| Basis | published | adapted |
|---|---|---|
| STO-3G | 1180.9 mEh | 1042.4 |
| 3-21G | 530.5 | 524.4 |
| 6-31G | 85.7 | 81.6 |
| def2-SVP | 108.7 | 58.7 |
| cc-pVDZ | 34.3 | 31.3 |

That is the measure of a basis set's accuracy for a variational energy, and
on it adaptation is an improvement without exception. What is left is the
part no re-contraction can remove: the functions the set does not have.

**What was measured** (RHF, release build, 2026-11-21,
`crates/qemicore-scf/examples/basis_adapt_probe.rs`), as energy lowered and its
share of the distance from the published contraction to the primitives:

| | STO-3G | 3-21G | 6-31G | cc-pVDZ | def2-SVP |
|---|---|---|---|---|---|
| H₂O | 178.4 mEh (90%) | 5.2 (92%) | 4.3 (83%) | 3.4 (94%) | 45.2 (99%) |
| NH₃ | 86.7 (77%) | 4.5 (85%) | 3.6 (78%) | 4.3 (97%) | 33.4 (99%) |
| HF | 305.1 (97%) | 5.4 (96%) | 4.5 (90%) | 2.2 (94%) | 57.9 (99.5%) |
| CO | 175.0 (70%) | 7.3 (90%) | 5.9 (75%) | 1.6 (77%) | 68.4 (98%) |

A minimal basis gains the most in absolute terms; def2-SVP gains tens of
millihartree because its core contraction is far from its primitives; the
others gain a few millihartree, most of what there is to gain. The cost was 5
to 13 steps and 7 to 15 SCF calculations (under 0.3 s on these molecules),
and every run met the energy criterion.

The minimisation is conjugate gradients preconditioned by an approximate
Newton step: the curvature along a change of a block's functions is estimated
from the Fock matrix the gradient already needed, as the Fock energy of the
direction minus that of the function it mixes into. Before that estimate was
added (each block preconditioned by its overlap alone) the same runs took 16
to 100 steps and 35 to 185 SCF calculations, seven stopped at the step limit,
and they ended higher — water in cc-pVDZ recovered 16% instead of 94%.

**The exponents too (`basis_adapt.exponents = true`).** *Added 2026-11-21.*
The exponents of the primitives are moved down the same energy, the
coefficients re-optimised after every move, so the set keeps its number of
primitives and of functions and changes everything else:

```json
"method": {"method": "RHF", "basis": "STO-3G", "basis_adapt": {"exponents": true}}
```

The objective is the energy already minimised over the coefficients, as a
function of the logarithms of the exponents. Because the coefficients are
variationally optimal, its gradient is the derivative at fixed coefficients,
taken by central differences of the energy expression at the converged
density held fixed, tr[D h] + ½ tr[D G(D)] − tr[W S] — one Fock build a
point, no SCF, the points of a gradient run in parallel — and the moves are
BFGS steps. Two exponents of a block are kept
at least a factor of 1.05 apart (or as close as the published set has them),
a trial set carries the functions over to the new primitives by projection,
and every block's exponents move, including the uncontracted polarisation
shells whose coefficients have nothing to adapt.

Energy lowered *beyond* the coefficient-only result (RHF, same example and
date):

| | STO-3G | 3-21G | 6-31G | cc-pVDZ | def2-SVP |
|---|---|---|---|---|---|
| H₂O | 685.1 mEh | 244.5 | 12.0 | 3.8 | 8.3 |
| NH₃ | 529.3 | 215.4 | 8.7 | 3.5 | 7.0 |
| HF | 895.6 | 311.2 | 15.6 | 2.8 | 9.1 |
| CO | 1010.5 | 389.1 | 18.4 | 4.0 | 10.4 |

Water in STO-3G — seven functions — reaches −75.8262 Eh, against −74.9627 in
the published set and −75.5854 in the published 3-21G with thirteen
functions: by the variational measure a minimal basis adapted this way is
more accurate than the next larger published one. The small sets gain most
because their exponents were fitted to atoms with few primitives; a
correlation-consistent set gains a few millihartree.

It costs more than the coefficients alone: 28 to 100 moves, 148 to 582 SCF
calculations and 1248 to 5600 single Fock builds, 0.8 to 19 s on these
molecules (14 threads); one of the twenty runs reached the 100-move limit.
(Differencing converged energies instead, as the first version did, took
1600 to 6200 SCF calculations and 3 to 76 s for the same energies to
0.25 mEh.) The result reports `exponents_adapted`,
`exponent_steps` and `energy_coefficients` (the coefficient-only energy), and
`energy_primitive` is then the energy in the primitives of the *moved*
exponents — still a lower bound on the adapted energy, no longer the bound of
the published primitives. After the adaptation the `s` and `p` blocks of a
Pople set no longer share exponents.

Over the thirteen molecules of the reaction measurement below, the mean
distance above RHF/cc-pVQZ per molecule (2026-11-22), the variational
measure of accuracy:

| Basis | published | adapted coefficients | adapted coefficients and exponents |
|---|---|---|---|
| STO-3G | 1180.9 mEh | 1042.4 | 245.3 |
| 3-21G | 530.5 | 524.4 | 209.0 |
| 6-31G | 85.7 | 81.6 | 69.2 |
| def2-SVP | 108.7 | 58.7 | 48.1 |
| cc-pVDZ | 34.3 | 31.3 | 26.9 |

The three energies are in that order for all 13 molecules in all five sets.

`basis_adapt.tolerance` is the speed control. Most moves buy the last few
millihartree, and the gains do not fall steadily, so a looser tolerance can
stop early. Over the twenty runs above (2026-11-22):

| `tolerance` | moves, all runs | time | largest energy given up |
|---|---|---|---|
| `1e-6` (default) | 1381 | 105 s | — |
| `1e-5` | 848 | 57 s | 2.1 mEh |
| `1e-4` | 462 | 28 s | 27 mEh |

**A set for the correlation energy (`basis_adapt.objective = "mp2"`).**
*Added 2026-11-22.* The contraction that is best for the Hartree–Fock energy
is not the best for a correlated method — in 5 of the 25 cases below it
*raises* the MP2 total energy above the published set's. With this objective
the set is contracted to the molecule's MP2 natural functions
(`qemicore_corr::basis_natural`), the atomic-natural-orbital contraction of
Almlöf and Taylor with the molecule in place of the atom:

```json
"method": {"method": "MP2", "basis": "6-31G", "basis_adapt": {"objective": "mp2"}}
```

RHF and all-electron MP2 are run in the primitives; in every block the MP2
density carried by the atom's own functions, averaged over the atoms of the
element and over `m`, is diagonalised in the block's metric, and the
functions of largest occupation are kept, as many as the published block
has. Nothing is minimised, so the result is checked by the number it is for:
MP2 is run in the published, the Hartree–Fock-adapted and the natural
contraction, and the one lowest in MP2 total energy is kept
(`basis_adaptation.correlated.kept`). The primitives, the exponents and the
number of functions are the published ones.

MP2 total energy relative to the published contraction, mEh
(`crates/qemicore-corr/examples/basis_natural_probe.rs`), as
Hartree–Fock-adapted / MP2-natural / primitives:

| | 3-21G | 6-31G | def2-SVP | cc-pVDZ |
|---|---|---|---|---|
| H₂O | −0.6 / −7.2 / −34.9 | +9.1 / −7.2 / −54.4 | −40.1 / −45.4 / −96.2 | −0.8 / −6.4 / −57.4 |
| NH₃ | +0.5 / −5.9 / −32.7 | +6.8 / −5.3 / −48.7 | −30.4 / −33.3 / −79.8 | −3.2 / −6.3 / −52.1 |
| HF | −2.4 / −8.9 / −36.5 | +19.2 / −11.6 / −58.9 | −50.0 / −60.5 / −113.8 | +2.5 / −8.3 / −62.5 |
| CO | −6.1 / −11.0 / −60.9 | −5.2 / −13.3 / −94.8 | −65.8 / −69.2 / −157.4 | −1.0 / −7.3 / −94.4 |
| N₂ | −9.4 / −11.9 / −63.7 | −7.7 / −11.2 / −92.7 | −65.2 / −66.2 / −154.4 | −3.3 / −5.7 / −92.4 |

The natural contraction is below the published one in all 25 cases (STO-3G
included) and below the Hartree–Fock-adapted one in 22; in STO-3G, one
function a block, there is nothing for correlation to shape and the
Hartree–Fock-adapted set is kept for three molecules. Most of the distance
to the primitives remains: the functions are too few, not badly contracted.
The 25 cases took 3.8 s.

Limits: closed shells; the density is MP2's whatever method the job runs;
all electrons are correlated in it whatever the job freezes; the primitive
basis may have at most 120 functions (its four-index integrals are held), so
small molecules in double-zeta sets; `exponents` is refused with this
objective. MP2 is not variational: the primitives' energy is reported as
what a contraction approaches, not as a bound, and "lower is better" rests
on the candidates spanning subspaces of one primitive basis. Reaction
energies in these sets are not measured; the caution below about differences
applies.

**One set for several molecules (`basis_adapt.shared_with`).** *Added
2026-11-22.* A set adapted for each molecule separately loses the
cancellation of basis-set error between the species of a reaction (measured
below). `shared_with` lists the other species; one set is adapted to the
*sum* of the Hartree–Fock energies of all of them:

```json
"mol": {"geom": "O 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467"},
"method": {"method": "RHF", "basis": "def2-SVP",
           "basis_adapt": {"shared_with": [{"geom": "H 0 0 0\nH 0 0 0.741"},
                                           {"geom": "O 0 0 0\nO 0 0 1.208"}]}}
```

The species are adapted as one molecule in which each is moved rigidly to
sit 1000 Bohr from its neighbours — there the energy is the sum of the
separate ones (to 1e-10 Eh in the runs below) — so every block is shared by
all atoms of its element in all species. The job then runs on its own
molecule in that set. `basis_adaptation.shared` lists every species' energy
in the published and in the shared set, the job's molecule first, so a
Hartree–Fock reaction energy can be read from one result; a job on another
species (a correlated one, say) names the set by `method.basis` and gives
`method.basis_definition`, both from this result. The sum is what is
lowered: one species alone may be above its published energy. Closed-shell
species; the Hartree–Fock objective (with or without `exponents`); the cost
is that of adapting a molecule with all the atoms.

Mean absolute error of ten reaction energies, kcal/mol
(`crates/qemicore-scf/examples/basis_adapt_shared.rs`, same reactions and
reference as the table further down):

| Basis | published | separate sets, coefficients | **shared, coefficients** | separate, with exponents | **shared, with exponents** |
|---|---|---|---|---|---|
| STO-3G | 12.7 | 16.0 | **12.5** | 35.4 | **25.6** |
| 3-21G | 3.4 | 3.6 | **3.6** | 16.7 | **4.4** |
| 6-31G | 8.5 | 8.6 | **8.4** | 9.3 | **8.3** |
| def2-SVP | 2.5 | 1.0 | **1.1** | 2.6 | **1.7** |
| cc-pVDZ | 1.4 | 1.4 | **1.4** | 1.2 | **1.4** |

Sharing removes most of what separately adapted exponents cost (3-21G 16.7
→ 4.4) and the STO-3G regression of separately adapted coefficients (16.0 →
12.5). It does not make reaction energies better than the published sets
except in def2-SVP, and STO-3G with shared exponents is still twice as far
off as published. With exponents 16 of the 50 shared adaptations stopped at
the move limit, and the ten reactions in five sets took 92 minutes (1.5
minutes for coefficients alone).

**Against basis-set extrapolation.** *Measured 2026-11-22.* An adapted set
keeps the number of functions; most basis-set error is functions that are
missing. MP2 single points through `qemicore run` on H₂O, NH₃, HF, CO and
N₂, means over the five, error against the `cc-pV[TQ]Z` ladder, wall time
(best of three) and peak resident memory:

| | total-energy error | correlation error | time | peak memory |
|---|---|---|---|---|
| cc-pVDZ | 195.0 mEh | 156.9 | 0.03 s | 18 MiB |
| cc-pVDZ, adapted (Hartree–Fock) | 193.8 | 158.3 | 0.23 | 53 |
| cc-pVDZ, adapted with exponents | 187.8 | 155.8 | 5.82 | 86 |
| cc-pVDZ, MP2 objective | 188.2 | 151.5 | 0.28 | 100 |
| cc-pVTZ | 86.5 | 78.7 | 0.09 | 63 |
| cc-pVTZ, adapted (Hartree–Fock) | 84.6 | 77.2 | 1.61 | 184 |
| cc-pVTZ, MP2 objective | 76.5 | 68.9 | 1.92 | 557 |
| `cc-pV[DT]Z` ladder | 53.5 | 45.8 | 0.10 | 66 |
| cc-pVQZ | 33.2 | 33.2 | 0.48 | 300 |

Where the next larger set exists and can be afforded, the ladder is more
accurate, faster and smaller in memory than any adaptation of the smaller
set; an adaptation is for where it does not or cannot. (The reference is
itself an extrapolation whose Hartree–Fock part is the cc-pVQZ energy.)

**What it is not.**

* The Hartree–Fock objective is the closed-shell Hartree–Fock energy and
  nothing else. A functional or a correlated method runs in the adapted set,
  but the set is not optimal for it; for the correlation energy use the MP2
  objective above.
* The variational principle bounds a total energy, not a difference of two.
  Each molecule gets its own set, so the cancellation of basis-set error
  between two species of a reaction is no longer that of one published set,
  and a reaction energy can move away from its limit while both totals move
  towards theirs.
  **Measured on reaction energies, the effect depends on the set**
  (2026-11-21, `crates/qemicore-scf/examples/basis_adapt_reactions.rs`: ten
  closed-shell hydrogenation and exchange reactions over thirteen molecules
  of H, C, N, O, RHF, every species adapted separately at the defaults and
  every adaptation converged, errors against density-fitted RHF/cc-pVQZ at
  the same geometries):

  | Basis | mean abs. error, published | adapted | largest, published | adapted |
  |---|---|---|---|---|
  | STO-3G | 12.7 kcal/mol | 16.0 | 34.0 | 30.3 |
  | 3-21G | 3.4 | 3.6 | 10.8 | 10.5 |
  | 6-31G | 8.5 | 8.6 | 22.7 | 23.4 |
  | def2-SVP | 2.5 | 1.0 | 4.2 | 2.4 |
  | cc-pVDZ | 1.4 | 1.4 | 2.9 | 3.0 |

  Better in def2-SVP, unchanged in 3-21G, 6-31G and cc-pVDZ, worse in STO-3G.
  Adapting removes contraction error; where that error was the larger part
  of a reaction energy's error (def2-SVP) the difference improves, where the
  missing functions dominate (the Pople sets, cc-pVDZ) nothing changes, and
  in a minimal basis the published contraction's errors cancelled better
  than the adapted ones do. A first measurement, with a slower optimiser
  that left 2 to 12 of the 13 adaptations at the step limit, had cc-pVDZ
  worse (2.3): unequal convergence between the species of a reaction costs
  more than adaptation gains, so an adaptation that reports
  `converged = false` should not be used in a difference.
  **Adapted exponents make reaction energies worse in the small sets**
  (2026-11-22, same example, `exponents = true`; 10 of the 65 adaptations
  at the move limit, none in cc-pVDZ). Mean absolute error, kcal/mol:

  | Basis | published | adapted coefficients | adapted coefficients and exponents | largest, in that order |
  |---|---|---|---|---|
  | STO-3G | 12.7 | 16.0 | 35.4 | 34.0 / 30.3 / 80.1 |
  | 3-21G | 3.4 | 3.6 | 16.7 | 10.8 / 10.5 / 38.9 |
  | 6-31G | 8.5 | 8.6 | 9.3 | 22.7 / 23.4 / 25.2 |
  | def2-SVP | 2.5 | 1.0 | 2.6 | 4.2 / 2.4 / 5.3 |
  | cc-pVDZ | 1.4 | 1.4 | 1.2 | 2.9 / 3.0 / 3.7 |

  Every total energy is lower, by up to 2 Eh a molecule in STO-3G, and the
  reaction energies in STO-3G and 3-21G are several times worse: with few
  functions, how much the moved exponents recover differs from molecule to
  molecule by far more than a reaction energy, and hydrogen-rich products
  gain most (the errors are all of one sign). In cc-pVDZ the mean improves
  slightly and the largest error grows. Use adapted exponents for a total
  energy or a property of one molecule; for an energy difference keep one
  set for all species.
* The set is adapted at the job's geometry and stays fixed if the job moves
  the nuclei.
* Blocks that are already uncontracted, and Cartesian blocks above `p`, are
  carried over as published (`blocks[].adapted = false`).

Refused, each by name: an open-shell molecule (`INVALID_INPUT`: the objective
is closed-shell); a basis ladder, `task.target` or `task.budget` (the engine
chooses those sets); a periodic cell; `basis_definition` together with
`basis_adapt`; a set with nothing to re-contract on the molecule
(`UNSUPPORTED`); a `basis_definition` that fails verification or a
`method.basis` that is not its name; a derived name without its text. ECP,
X2C and the other routes that admit a positive list of members refuse both
members as they refuse any member not on their list.

A one-shot construction was tried first and removed: taking each element's
natural functions from its block of the primitive-basis density raised the
energy by 50 to 260 mEh on the molecules above, because one atom's block of a
molecular density carries its neighbours' density.

## Validity domain

* Elements: **H–Rn** (Z = 1–86) in the element table. Basis coverage is narrower
  and per set (the table under "The vendored basis library"): the all-electron
  sets stop at Kr, and Rb–La and Hf–Rn are reached only through the def2 ECP
  pairs. The `sto3g_inline` cross-check table still stops at neon, which is why
  it is a cross-check and not a fallback.
* Basis sets: **the twenty sets of the registry table** — STO-3G, 3-21G, 6-31G,
  6-31G\*, 6-31G\*\*, 6-311G\*\*, 6-311++G\*\*, cc-pVDZ, cc-pVTZ, cc-pVQZ,
  aug-cc-pVDZ, aug-cc-pVTZ, def2-SVP, def2-TZVP, def2-TZVPP, def2-QZVP and four
  auxiliary fitting sets. Everything else is refused by name.
* Point groups: **the full Schoenflies classification**, at a default tolerance
  of 1e-6 bohr, reported with its rotational symmetry number. Character tables
  and operation lists exist only for D2h and its seven subgroups, which the
  result reports alongside as the abelian subgroup.
* Structure formats: XYZ, Z-matrix, PDB, SDF/molfile V2000 or bounded V3000,
  MOL2 — readers; XYZ and Z-matrix — writers. Molecular readers are reachable
  through `mol.format`; V3000 preserves explicit bounded connectivity and labels.
* Angular functions: **Cartesian and spherical**, decided per basis set by the
  file's `harmonic` key. Not representable: mixed 6d/5f within one set.
* Consumers: `symmetry::detect` feeds the workflow's symmetry report, orbital
  labels and rotational symmetry number, and `validate::check` feeds job
  warnings; neither constrains the SCF or changes the geometry. The `loader`
  path is the *only* path by which a basis set reaches the engine.

---
