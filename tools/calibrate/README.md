# calibrate

All calculations and fitting use native Qemicore code and local, committed
data; no Python, PySCF, Psi4, or runtime downloads are required. Options are
validated before any calculation or write. `--dry-run` supports the default
ladder and `--set dft-ladder`; other sets refuse it. `--limit` applies to
`--set w4-11` and `--set dft-ladder` and never writes a fitted calibration.
`ingest-set` reads one more file, a benchmark set the user supplies, and
vendors nothing. `--set w4-11-classes` runs no calculation at all: it refits
residuals already vendored. `--set w4-11-reference-classes` runs every W4-11
species again to label those same residuals and changes none of them; with
`--check` it runs nothing. `--check` applies to those two sets alone, and
`--limit` also to the second.

Measures the accuracy contract's ladder against its own top rung and writes
`data/benchmarks/ladder-reactions.json`, the calibration that
`qemicore-workflow::contract` vendors; and measures that top rung
against W4-11, writing `w4-11-calibration.json` and
`w4-11-hydrogenation-calibration.json` beside it.

```sh
cargo run --release -p calibrate            # the ladder; see the runtime note below
cargo run --release -p calibrate -- --dry-run   # balance + basis preflight only
cargo run --release -p calibrate -- --set w4-11             # the top rung against W4-11
cargo run --release -p calibrate -- --set w4-11 --limit 3   # a smoke run: three species, nothing fitted
cargo run --offline -p calibrate -- --set w4-11-classes     # held-out models per spin class; no species is run
cargo run --offline -p calibrate -- --set w4-11-rows [--check]   # the closed shells again, per row class; no species is run
cargo run --offline --release -p calibrate -- --set w4-11-reference-classes   # held-out models per reference class; reruns the set
cargo run --release -p calibrate -- --set w4-11-composite   # the coupled-cluster composite on the closed-shell species
cargo run --offline -p calibrate -- --set w4-11-composite-rows [--check]   # its held-out models by row class; no species is run
calibrate ingest-set my-benchmark.json new-calibration.json # a benchmark/0.1 file you hold; nothing vendored
```

## What it does

Thirty-two closed-shell main-group species (H–Ar) at fixed geometries, combined
into twenty-one balanced reactions. Every species is run at every rung of the
ladder, each reaction energy is formed at each rung, and the residual against the
top rung (`MP2/cc-pV[DT]Z`) is what gets fitted: one empirical median-centered
error model per rung, at 90% nominal coverage, in `qemicore-uq`. The same
observations fit the median and scores; this is not an independent
split-conformal calibration or a certificate of predictive coverage.

The output records the engine version that produced it; a workflow test refuses
a calibration from a different version, so re-run this whenever the ladder or
a method changes.

## Runtime, and why the molecules are small

Every species keeps its cc-pVTZ dense integral tensor under a gigabyte (the
tool's `MEMORY_LIMIT`; `--dry-run` prints the largest). That is not a
scientific choice. This engine holds the full `n⁴` tensor in memory, and the
first two attempts at this calibration — with SiF4 (4.5 GB) and then with
BF3/PF3/CH3OH/C2H4 (1.4–1.9 GB) — stalled for hours on a laptop whose memory
was otherwise spoken for, page-faulting the tensor in one page at a time.
Under a gigabyte the whole run takes on the order of ten minutes of compute.
On a closed laptop, cap the threads (`RAYON_NUM_THREADS=6`): fourteen cores in a
dark wake trip macOS's thermal-emergency sleep within minutes, and the run
then advances only a few minutes per wake.
The set grows when the engine stops holding `n⁴` integrals, not before.

## W4-11

The set itself is **not in the repository**: the GMTKN55 pages it comes from
state no licence, so it is fetched instead of redistributed.

```sh
python3 tools/calibrate/fetch-w4-11.py     # writes data/benchmarks/w4-11.json (gitignored)
```

The script downloads the geometry archive, the reference table and the
charge/multiplicity list from the GMTKN55 site, builds the `benchmark/0.1`
document and refuses to write it unless its SHA-256 is the recorded one — the
file the vendored calibrations were measured from. The calibrations derived
from the set (`w4-11-calibration.json` and the files built on it) are this
engine's own output and stay vendored; they identify the set by the BLAKE3 hash
of its bytes. The engine never reads the set. Tests that do return early, with
a note on stderr, where the file is absent.

`--set w4-11` reads `data/benchmarks/w4-11.json` (140 total atomization
energies over 152 species at the W4 level; Karton, Daon, Martin and Ruscic
2011) and runs every species at
the contract's top rung, `MP2/cc-pV[DT]Z`, density-fitted, open shells
unrestricted, under a 4 GiB memory limit. Totals are cached in
`target/w4-11-energies.json` keyed by engine version and level, so an
interrupted run resumes and a refit is instant. About six minutes on the
laptop with `RAYON_NUM_THREADS=6`.

Two empirical models come out, both at 90% nominal coverage. The atomization energies
themselves are the worst-case relative energy (every bond broken) and go to
`w4-11-calibration.json`. From the same totals the tool derives hydrogenation
energies — every neutral polyatomic species closed to its elements' hydrides,
`X + n H2 -> hydrides`, the reference exact because the atoms cancel in a
balanced reaction — and fits those to `w4-11-hydrogenation-calibration.json`.
Heavy atoms and (for closed shells) electron pairs are conserved there, as
they are in the relative energies a user asks about, so that is the figure the
contract composes as the top rung's own error; the atomization interval is
reported beside it. Beryllium species are left out of the derived set because
W4-11 has no beryllium hydride.

## Reference-class models

```sh
RAYON_NUM_THREADS=6 cargo run --offline --release -p calibrate -- --set w4-11-reference-classes
cargo run --offline --release -p calibrate -- --set w4-11-reference-classes --limit 3   # a smoke run: three species, nothing fitted
cargo run --offline -p calibrate -- --set w4-11-reference-classes --check              # no species is run; writes nothing
```

Every species of `w4-11.json` is run again by the request `--set w4-11`
measured it with (`MP2/cc-pV[DT]Z`, density-fitted, all electrons correlated),
and three diagnostics are read off each result: the lowest orbital-Hessian
eigenvalue the stability analysis returned (`diag.stability`), `<S²>` against
its pure-state value, and the smallest MP2 denominator. They are those of the
cc-pVTZ calculation alone: the cc-pVDZ leg of the extrapolated energy is run
without stability analysis and reports no diagnostics. Results are cached in
`target/w4-11-reference-diagnostics.json` as they land, so an interrupted run
resumes; the cache is keyed by engine version and level and by nothing else.
The 152 species took twenty-one and twenty-two minutes at six workers, twice,
on a laptop other jobs were loading (twelve, on a quieter one, before the
stability solve followed four roots: it now spends about twice the
Hessian-vector products).

Before the first species of a full run the command reads both calibration
files, holds them to the set's observations and creates and removes a file
beside the output, so a missing or foreign calibration or an unwritable
directory is refused at once and not after the run. `--limit` reads the set
alone.

A species is **flagged** when the engine's own `SCF_UNSTABLE`,
`SPIN_CONTAMINATION` or `MP2_SMALL_GAP` predicate holds, under the engine's own
thresholds (`1e-6` Ha, `0.1`, `0.1` Ha); **clean** when none does and stability
was analysed and converged; **undiagnosed** otherwise, which is never counted
as clean. MP2 with no pair of electrons to correlate marks its result
(`correlation.no_pairs`): the rule reads the marker as no gap, whatever
denominator the result stores, and the engine's `MP2_SMALL_GAP` warning is not
raised on it (it was, until 2026-10-12, both on the zero a result stores when
every occupied orbital is frozen and on the self-pair denominator a
one-electron result stores, which for H2+ at 12 Å is `0.088` Ha). One W4-11
species is so marked, the hydrogen atom; its label is clean either way and it
keys nothing. An observation's class is that of the species it is about; atoms,
H2 and the hydrides are recorded and key nothing. The command then fits the
vendored residuals as held-out models for clean substrates, for the rest and
pooled, with the partition and estimator of the spin-class models below, and
writes `data/benchmarks/w4-11-reference-classes.json`
(`reference-class-calibration/1`, rule `native-reference-flags/1`).

It will not write when the residuals recomputed from this run's totals differ
from the vendored ones by more than `1e-7` Ha (the labels would describe a
measurement the engine no longer reproduces), or when no species had its
stability analysed. `w4-11-calibration.json` and
`w4-11-hydrogenation-calibration.json` are never rewritten by it. `--check`
replays the vendored file from those two calibrations, re-derives it from the
diagnostics and totals it records, repeats the drift comparison and compares
bytes.

What was measured on 2026-10-12, at nominal 90%: 100 species clean, 52 flagged
(42 unstable, 9 spin-contaminated, 1 both, none by the MP2 denominator) and
none undiagnosed; every recomputed residual equal to the vendored one.
Hydrogenation half-widths `8.7` kcal/mol over 80 clean substrates, `25.1` over
46 not-clean and `12.1` pooled; atomization `14.9` (93), `23.9` (47) and `19.8`
(140). The validation parts hold 16, 9 and 22 hydrogenation energies, of which
15, 9 and 20 fall inside, and 19, 10 and 24 atomization energies, of which 17,
10 and 22 do.

Those are the numbers of the second and of the third measurement of the day.
The first used a stability solve that followed one root, left oxirane and
propane undiagnosed (their solves did not converge) and so had 98 clean
species, 78 and 48 hydrogenation substrates (`8.4` and `30.3` kcal/mol) and 91
and 49 atomization ones (`14.2` and `24.4`). Two labels moved the not-clean
hydrogenation half-width by five kcal/mol: the populations are that small.

The third measurement followed two further changes to what a record holds. A
rotation class of at most 48 parameters is now diagonalized whole and not
searched, which in this set is H2 (27 rotations a class in cc-pVTZ) and the
hydrogen atom (13 and 14); and a result with no pair of electrons to correlate
is marked. Against the second measurement, record by record over the 152
species: the eigenvalue of `h2` moved by `1.7e-13` Ha (`0.5336357913965` to
`0.5336357913963`), the denominator of `h` (`1.70` Ha, the self-pair term of
its one electron) became "no pairs", and no other record changed in any bit.
No label and no model changed; the identity hashes did, since the evidence
they cover did.

The species were run by an optimised build (release profile, link-time
optimisation off), and the vendored bytes were then derived from that run's
cached records by an unoptimised build, which runs no species. The tool's
tests run H2, H, BH and OH again unoptimised, H and OH at one, two and eight
workers, and hold each total and diagnostic to its vendored record bit for
bit; the other 148 records are not run again by any test.

What clean means. **No flag was found**, not that the reference is a minimum.
The recorded eigenvalue is the lowest the engine's Davidson solves returned:
an upper bound on the lowest. "Converged" says the four roots each solve
followed were resolved, not that no lower root exists. The first measurement
of 2026-10-12 showed what that is worth: its solve followed one root from six
coordinates and recorded `cch` at `+0.055` Ha, converged, in the spin-flip
class, where an unrestricted determinant with unpaired spin has an exact zero
spin-rotation mode (at HF/cc-pVDZ that solve returned `-6.0e-11` Ha over exact
integrals and `+0.058` Ha density-fitted). The solve was replaced — sixteen
softest rotations with their shell completed, the spin-rotation generator for
spin-flip rotations, four roots followed
(`crates/qemicore-scf/src/stability.rs`) — and the set measured again:

| species | first measurement | vendored | label |
|---|---|---|---|
| `cch` | `+0.055` Ha | `+2.0e-13` Ha | flagged both times, by its spin contamination |
| `alf3` | `0.745` | `0.722` | clean |
| `cl2o` | `0.109` | `0.090` | clean |
| `hocl` | `0.162` | `0.154` | clean |
| `sif4` | `0.920` | `0.907` | clean |
| `oxirane` | `0.382`, unconverged | `0.382`, converged | undiagnosed → clean |
| `propane` | `0.551`, unconverged | `0.551`, converged | undiagnosed → clean |

No other eigenvalue moved by more than `1e-6` Ha, no other label moved, and
every total and `<S²>` is the first measurement's bit for bit, as is every
denominator but the hydrogen atom's.
Of the 46 open-shell species 11 record an eigenvalue below the threshold and
35 one within `2.1e-9` Ha of zero, 26 of them clean: a zero mode at the noise
of the converged density, which says nothing about the distance to an
instability. The present solve is still a search and not a proof for every
species but H2 and the hydrogen atom, whose classes are small enough to be
diagonalized (a result says which in `diag.stability.search.exhaustive`; the
bundle does not record it), and the other clean labels rest on it: if it
changes, the labelling run must be repeated;
labels may move, and every model identity will. The cache under `target/` is
keyed by engine version and level alone, so it must be removed first, or the
records of the old solve are what the command will write.

What this is not. The rule was chosen after the pooled residuals had been
inspected and their largest outliers seen to be mostly spin-contaminated
radicals: no threshold was fitted to a residual, but the choice is not blind
and the validation counts are not independent of it. A flag is a warning
predicate, not a multireference diagnostic. The class is known only after a
calculation has run, so it cannot select a level beforehand, and a
density-functional job is always undiagnosed because the engine declines
stability analysis there. **Nothing in the engine reads this file**: the
accuracy contract keeps the spin-class models.

## Spin-class models

```sh
cargo run --offline -p calibrate -- --set w4-11-classes           # writes data/benchmarks/w4-11-spin-classes.json
cargo run --offline -p calibrate -- --set w4-11-classes --check   # re-derives and compares; writes nothing
```

No SCF runs and no residual changes. The command reads `w4-11.json` and the
two calibrations `--set w4-11` wrote, and refits the same residuals as
**held-out** models for three populations of each quantity: closed-shell,
open-shell and pooled. This is the file the accuracy contract takes the
reference rung's own error from, by a job's `mol.mult`; the rungs below the
reference keep their same-sample bands against it.

* **The label.** An observation is closed-shell exactly when the species it is
  about has multiplicity 1 in the set, open-shell otherwise
  (`substrate-multiplicity/1`). The species is not read off the observation's
  name: the tool regenerates both calibrations' observation names from the set
  with the code that wrote them, each with its species in hand, and refuses
  unless they are the vendored names, in order.
* **The partition.** Within a population the distinct substrate formulas,
  sorted bytewise, are dealt in turn one to training, three to calibration and
  one to validation (`formula-round-robin-1-3-1/1`). It is a function of the
  formulas alone. Isomers share a formula and therefore a part.
* **The fit.** The bias is the median of the training residuals. The
  half-width is the group-level split-conformal order statistic: one largest
  score per calibration formula, at the exact rank `ceil(c (G + 1))` over `G`
  formula groups. The validation observations fit nothing and are reported as
  counted.
* **A population too small for the coverage** gets no model. It is written as
  `"status": "unsupported"` with its counts and the estimator's own refusal;
  a consumer then uses the pooled model and records that it did, or refuses
  when the pooled population has none either. At 0.9 that takes ten calibration
  formula groups, which every W4-11 population has.

What the file holds is labels, partitions and summaries: each observation's
species, multiplicity and formula, each population's plan, and each model's
median, half-width and validation assessment. It holds no residual (they stay
in the two calibration files, which every reader replays, and whose content
hashes it records) and no geometry (`w4-11.json` is identified by the BLAKE3
hash of its bytes). The engine's reader compares that hash with the one the
geometry envelope records and refuses a bundle at another coverage than the
ladder bands; it does not have the set, so holding the recorded multiplicities
and formulas to `w4-11.json` is done here, by `--check` and the tool's tests.

What was measured, at nominal 90%, in kcal/mol (median of the training part,
half-width from the calibration groups, untouched validation observations
inside):

| quantity | population | observations | median | half-width | validation |
|---|---|---|---|---|---|
| hydrogenation | closed-shell | 91 | -1.65 | 9.61 | 16/16 |
| hydrogenation | open-shell | 35 | -10.77 | 27.49 | 6/6 |
| hydrogenation | pooled | 126 | -4.04 | 12.08 | 20/22 |
| atomization | closed-shell | 105 | +7.30 | 20.04 | 21/21 |
| atomization | open-shell | 35 | -0.31 | 18.99 | 6/6 |
| atomization | pooled | 140 | +3.39 | 19.83 | 22/24 |

Read these with their limits. The atomization figure is reported beside the
hydrogenation one and is not a worst case: it is the wider of the two for
closed-shell and pooled substrates and the narrower for open-shell ones.
Hydrogenating a radical takes half-integral H2, so electron pairs are not
conserved in the open-shell hydrogenation energies and their figure includes a
pair-changing error. The validation parts are small (six open-shell
observations) and their counts are measurements on W4-11, not coverage of
anything else. The key was chosen after the pooled spread was seen to differ
by class, so the choice is not blind, although the key itself is a property
of a specification and no result can move a job between classes. The same
H2 and hydride totals enter most hydrogenation energies, a dependence that
formula groups do not remove. A singlet with strong static correlation is
closed-shell under this rule. And `coverage_verified` is false in the file
and in every job that uses it.


## Row-class models of the reference rung

```sh
cargo run --offline -p calibrate -- --set w4-11-rows           # writes data/benchmarks/w4-11-row-classes.json
cargo run --offline -p calibrate -- --set w4-11-rows --check   # re-derives and compares; writes nothing
```

No SCF runs and no residual changes. The command reads `w4-11.json` and the
hydrogenation calibration, and refits the closed-shell residuals per row
class of the substrate (`qemicore_uq::calibration::closed_row`, rule
`closed-shell-substrate-heaviest-row/1`), by the partition above. A substrate
has a label only when its multiplicity is 1: first-row when every element is
hydrogen to neon, second-row when its heaviest is sodium to argon. The 35
open-shell substrates are recorded with no label and fit nothing: the
level's error on them is set by spin contamination in either row (the 26
first-row ones alone give `±29.1` about `−11.8`), and the nine second-row
ones are too few to fit. As measured:

| Class | Members | Bias | Half-width at nominal 90% | Held out, inside |
|---|---|---|---|---|
| closed-shell first-row | 65 | `−2.64` kcal/mol | `7.65` (41 observations in 31 formula groups) | 11 of 11 |
| closed-shell second-row | 26 | `−1.31` | `22.07` (15 in 15; the largest score, P₄'s) | 5 of 5 |
| closed-shell pooled | 91 | `−1.65` | `9.61` (56 in 47) | 16 of 16 |

The pooled row is the spin-class file's closed-shell model again and is not
what a job with a row class reads. The accuracy contract takes the reference
rung's own error for a closed-shell job from the first two rows, by the
job's elements. The key was chosen after the residuals were seen, and the
file's note says so. `--check`, the tool's own test and
`tests/tests/contract_spin_class.rs` are the drift guards.

## The coupled-cluster composite

`--set w4-11-composite` measures the accuracy contract's top rung for
closed-shell jobs: `CCSD(T)/cc-pVDZ` with the MP2 focal-point correction to
the cc-pV[TQ]Z limit, conventional frozen core, density-fitted. Every
species is run as the job the contract's rung writes
(`qemicore_workflow::contract::COMPOSITE`, `Rung::apply_to`), so the
residuals are of the calculation a `task.target` job runs.

Only closed-shell species are run: the 91 derived hydrogenation energies
whose substrate has multiplicity one, with H₂ and the hydrides, 102 species
in all. No atom is run and there is no atomization model. It writes
`data/benchmarks/w4-11-composite-hydrogenation-calibration.json`, whose
model key is the coupled-cluster part's (`CCSD(T)/cc-pVDZ`) and whose note
says it is the composite and not that plain level. The totals are cached in
`target/w4-11-composite-energies.json` as they land, per engine version;
`--limit N` is a smoke run that fits nothing. The cc-pVQZ second-order
calculation of the largest species sets the memory ceiling, 8 GiB. On a
14-core laptop the run took about half an hour.

`--set w4-11-composite-rows [--check]` runs nothing. It derives
`data/benchmarks/w4-11-composite-row-classes.json` from that file and the
set: one held-out model per row class of the substrate's elements and one
pooled (`qemicore_uq::calibration::row`, rule `substrate-heaviest-row/1`),
by the partition of the spin-class models above. A substrate is first-row
when every element is hydrogen to neon and second-row when its heaviest is
sodium to argon; the label is recomputed from the recorded formula whenever
the bundle is read. As measured:

| Class | Members | Bias | Half-width at nominal 90% | Held out, inside |
|---|---|---|---|---|
| first-row | 65 | `−0.06` kcal/mol | `2.48` (41 observations in 31 formula groups) | 10 of 11 (BN is not) |
| second-row | 26 | `−0.50` | `9.87` (15 in 15; the largest score, SO₃'s) | 5 of 5 |
| pooled | 91 | `−0.06` | `3.48` (56 in 47) | 13 of 16 (BN, S₂O, SiF₄) |

The key was chosen after the pooled residuals were seen, and the file's
note says so. `--check` re-derives the bundle and compares it with the
vendored file byte for byte, as does the tool's own test. An earlier bundle
keyed by spin class alone (`w4-11-composite-spin-classes.json`, 2026-11-27)
was the pooled row above and is no longer written or read.

## Geometry envelopes

```sh
cargo run --offline -p calibrate -- geometry-envelope           # writes data/benchmarks/geometry-envelopes.json
cargo run --offline -p calibrate -- geometry-envelope --check   # re-derives and compares; writes nothing
```

No SCF runs. For each of two populations the tool takes every member's minimum
spanning tree under the ratio "separation over the sum of the two Cordero 2008
covalent radii" and records the smallest and the largest edge over the
population, the species and element pair that set each end, and the element
pairs seen. The measurement is the workflow's own
(`qemicore_workflow::contract::envelope::measure`), so a population and the job
screened against it are measured by one piece of code.

* **W4-11**: the 140 molecules of `w4-11.json` (its 12 atoms have no bonded
  distance). Only the derived numbers are written; the set is identified by the
  BLAKE3 hash of its bytes and its geometries are not copied.
* **full CI**: the systems inside the MP2 fit, from `fci.rs`. Their geometries
  are this repository's own and are written into the file. The fitted pairs are
  held, name for name, to the `reactions` of the vendored
  `fci-mp2-calibration.json`, which is read and never rewritten; if they differ
  the tool refuses. Square H4, measured and left out of the fit, is left out
  here. Names are the whole tie: the fit records no geometry, so after editing
  a geometry in `fci.rs` run `--set fci` first and this command second. The
  tool cannot tell if that order was skipped, and the file's `source` says so.
  Five of the seven fitted systems have two or more atoms (four diatomics and
  H3+), so the range is narrow and each end is a single fitted bond.

The workflow uses the envelope as a necessary-condition screen: a job with a
spanning-tree edge outside the range is `out_of_domain` for the term fitted on
that population. A job inside has passed nothing but that; the file's `note`
says so, and no status is raised, no width moved and no coverage certified.

## A benchmark set you hold

```sh
calibrate ingest-set my-benchmark.json new-calibration.json [--coverage 0.9] [--checkpoint path]
```

`ingest-set` does to a file you name what `--set w4-11` does to the vendored
one: every species runs at the contract's top rung, `MP2/cc-pV[DT]Z`,
density-fitted, open shells unrestricted, under the same 4 GiB limit, and the
residual of each reaction energy against the file's reference value is fitted
into one empirical model. The job and the reaction sum are the W4-11 path's
own code. Nothing is downloaded and nothing is vendored: this is the route for
a set you are entitled to hold and this repository is not entitled to ship,
which is where the rest of GMTKN55 stands
([manifest](../../data/benchmarks/manifest.toml)), for the subsets that are
hydrogen to argon and whose reactions conserve the charge (see the refusals
below). It runs anywhere, without the checkout.

The file is `benchmark/0.1`, the schema of `data/benchmarks/w4-11.json`:

```json
{
  "schema": "benchmark/0.1",
  "name": "my-set",
  "quantity": "reaction energy",
  "units": "kcal/mol",
  "species": [
    {"name": "h2", "charge": 0, "multiplicity": 1, "xyz": "H 0 0 0\nH 0 0 0.741\n"},
    {"name": "h", "charge": 0, "multiplicity": 2, "xyz": "H 0 0 0\n"}
  ],
  "reactions": [
    {"index": 1, "systems": ["h2", "h"], "stoichiometry": [-1, 2], "reference_kcal_mol": 0.0}
  ]
}
```

Products are positive and reactants negative; geometries are XYZ in Angstrom,
with or without the two header lines; `units` must be `"kcal/mol"` and nothing
is converted. The comment line of a counted block is free text with one
exception: the job is sent without a format, as the W4-11 jobs were, and the
engine then tells formats apart by their text, so a comment beginning `ATOM`,
`HETATM`, `MODEL` or `HEADER`, or holding `M  END`, `$$$$` or `@<TRIPOS>`, is
refused by species name as not XYZ alone. A species may add `atoms`, which
must then be its atom count, and the file may add `upstream`, `retrieved`,
`citation` (a list of strings) and `license_note`, which are copied into the
output unread. Any other field is
refused, at every level: a field this tool would ignore is a field its author
believed it honoured. Converting GMTKN55's own file layout to this schema is
not part of the tool. The `0.0` above is a placeholder, not a value, and a set
of one reaction supports a coverage of at most 0.5.
[`tests/fixtures/benchmark-set-minimal.json`](../../tests/fixtures/benchmark-set-minimal.json)
is a complete example whose geometries and reference values are invented.

**What can be known without a calculation is refused before the first species
runs:**

* a file over 8 MiB, more than 4096 species or 8192 reactions, a reaction of
  more than 32 species, a coefficient of zero or over 1024 in magnitude, a
  geometry over 16 kB, a species name that is empty, over 256 bytes, or holds
  whitespace or control characters (the set's name and quantity may hold
  inner spaces);
* a species named twice, a species in no reaction, a reaction naming a species
  the file does not define or naming one twice, a repeated reaction index;
* **a reaction that does not conserve every element and the charge.** The
  refusal names the reaction and what is left over, e.g. `H:-2`. Elements are
  compared by atomic number. Spin is not checked: an atomization energy does
  not conserve it. This is a limit as well as a check: sets whose reactions
  change the total charge (ionization potentials, electron affinities) cannot
  be expressed, there being no species to carry the electron, and are refused,
  e.g. as `charge:+1`. A proton affinity can be: the bare proton is a species
  of charge +1 and multiplicity 1, and its total is exactly zero;
* a geometry that does not parse or is not XYZ alone, two atoms in one place,
  a charge and multiplicity the electron count cannot have, an element cc-pVDZ
  and cc-pVTZ as vendored do not cover (they stop at argon, so species beyond
  argon are refused), every offending species and basis listed together;
* a coverage the number of reactions cannot support (0.9 needs nine), and a job
  that does not plan or does not fit the memory limit;
* an output path that already exists, as a file, a directory or a symlink; an
  output whose directory does not exist (none is created) or takes no new
  file; a set, an output and a checkpoint that are not three different files,
  compared as the file system resolves them, so `out.json` and `./out.json`
  are one; a checkpoint that cannot be written where it is named, or that is
  not this run's (below).

**What only the calculation can show is found at that species' turn.** A
geometry that parses and does not converge (two atoms a millionth of an
Angstrom apart, for one) fails when its job runs, after the species before it
in the file have run. The checkpoint keeps their totals for a rerun of the
same file by the same build, which is what an interrupted run needs. It is not
what a corrected file gets: an edited file is another set by its hash, and its
run starts again.

**Nothing is dropped.** A species that fails, does not converge or returns a
non-finite energy stops the run with its name, and no calibration is written;
a fit over the species that happened to work would be biased toward them.
Warnings a job raises about the calculation itself are recorded beside its
total and printed. The two every job at this rung carries about its own error
budget, `CALIBRATION_UNVERIFIED` and `CALIBRATION_OUT_OF_DOMAIN`, are not: a
total measured for a calibration does not use that budget.

**The run resumes.** Totals are written as they land to a checkpoint, by
default `<benchmark.json>.ingest-checkpoint.json` beside the set, replaced
atomically after every species. It is keyed by the BLAKE3 hash of the
executable and of the set file's bytes, so a second run, or a refit at another
`--coverage`, runs nothing, while a rebuilt tool or a set changed by one byte
starts again. A checkpoint whose totals do not match its digest, one holding
a total from another job or for a species the set does not have, or a file at
that path that is not a checkpoint, is refused and left as it was. Name another
place with `--checkpoint` when the set's directory is not writable: the
checkpoint is written once before the first species, so a place that cannot
take it is refused then and no total is lost to it. A run with nothing left to
measure, a refit at another coverage, does not write it.

**The output** is a `calibration/0.1` document: `reference` is the set's name,
the model's `quantity` is the set's, each observation is named
`<set name> #<index> <systems>`, and the residuals are `computed − reference`
in Hartree. Beside it an `ingest` block records the set's name and BLAKE3 hash,
the level, the executable's hash, and each species' charge, multiplicity, run
id, total and warnings, with `coverage_verified: false`. `calibrate split` and
`verify-split` read the file unchanged (they ignore the `ingest` block and
carry the calibration proper into the artifact), up to a limit of split's own
that is tighter than this command's: one MiB for the names of the source and
the plan together. A plan has to name every reaction in a partition and in its
group map, so each observation name counts three times, and a set whose
reaction names come to more than a third of a MiB (at 8,192 reactions, 42
bytes each) is written here and refused there. `ingest-set` says so on stderr
when it checks such a set. The same bytes come out at any worker count.

What it is not:

* **Not consumed by the engine.** The accuracy contract reads the calibrations
  embedded in the build and never this file. `task.split_calibration` does not
  take it either, even after `calibrate split`: that control binds same-basis
  total energies and these are reaction-energy residuals at an extrapolated
  basis.
* **Not a held-out fit.** The interval is the same-sample empirical one
  described above. For a held-out one, declare a split and run `calibrate split`.
* **Not a check of the numbers.** The reference values are the file's
  declarations. This tool checks that the reactions balance, not that an
  energy belongs to its reaction, and the set's name and provenance are labels.
* **Not free of the set's terms.** The residuals and totals in the output
  determine the reference values. Treat the output, and anything split from
  it, under whatever terms cover the set.
* **Not every kind of set.** Reactions that change the total charge
  (ionization potentials, electron affinities) cannot be expressed and are
  refused, as are species beyond argon. Of GMTKN55 that leaves the subsets
  that are hydrogen to argon and charge-conserving.
* **Not checked against a real external set here.** The tests run synthetic
  files of a few hydrogen and helium species end to end and parse and balance
  the vendored W4-11 file without running it. What ties this path to the
  vendored W4-11 calibration is in the suite: the job is the request W4-11 was
  measured with, to the content hash, for all 152 species, and the reaction
  sum is the same function. The residuals themselves are not compared there,
  because the totals they come from are a local cache this repository does not
  ship. A comparison on that cache, made by hand during development (the 140
  residuals, the median and the half-width came out bit-equal to
  `w4-11-calibration.json`), is not a test and cannot be repeated from the
  tree. A full re-measurement of W4-11 through `ingest-set` is the six-minute
  run above and has not been made.

## Native DFT ladder

`cargo run --offline --release -p calibrate -- --set dft-ladder` measures
SVWN, PBE, BLYP, PBE0 and B3LYP at 6-31G* plus actual MP2/cc-pV[DT]Z
reference jobs: 192 converged calculations on the same 32 species and 21
balanced reactions. `--dry-run` validates every planned job without SCF;
`--limit N` runs only N species per level and never fits, even with a full cache.

The generated `data/benchmarks/dft-ladder-reactions.json` embeds canonical
requests, request hashes, energies, convergence diagnostics and timings.
Checkpoints under `target/dft-ladder/` are keyed by the running executable's
BLAKE3 hash and validate their complete record digest before reuse. A rebuild
uses a new checkpoint. Complete fits are written atomically; missing, stale,
nonfinite or unconverged observations are refused. The tool admits 512 MiB for
bounded records/serialization within its 4 GiB ceiling; numerical jobs use the rest.

Timing is separate from uncertainty: dense SCF `3.3e-9*n^4` plus a measured
functional-specific coefficient times `atoms*n^2`, using the observed upper
envelope of the 32 default-grid jobs. This is a reference-machine heuristic,
not a bound or a factor-three accuracy claim. Scientific identity excludes
timings. Workflow timing refuses unmeasured grids, bases, custom XC and
open-shell DFT. Measured DFT error bands need not improve on MP2; production
selection compares predicted costs among levels meeting the numerical target.
Shared fixed geometries and same-sample fits do not establish new-job coverage.

## Explicit held-out calibration artifacts

Existing measurements can be fitted with an explicitly declared three-way split:

```sh
calibrate split source-calibration.json split-plan.json new-artifact.json
calibrate verify-split new-artifact.json
```

These commands run anywhere, without the checkout, chemistry executables or
network access. They do not run new SCF calculations or replace the embedded
production models. The output path must not already exist (including symlinks).
Inputs and artifact output are capped at 32 MiB each; unsupported sizes and
memory requirements are refused. A write failure can leave a partial new file;
`verify-split` will refuse it, and no existing file is overwritten.

The source is a native `calibration/0.1` JSON document. All defined `Calibration`
fields and residuals are preserved; extra fields used by other tools are not
part of this normalized artifact. Engine/reference labels are declarations,
not authentication of how the observations were measured. The plan uses this shape
(the example observation names must be replaced by the complete source names):

```json
{
  "schema": "split-calibration-plan/1",
  "dataset": "my-native-residuals",
  "system_class": "my-predeclared-population",
  "units": "hartree",
  "coverage": 0.5,
  "training": ["t0", "t1"],
  "calibration": ["c0", "c1", "c2"],
  "validation": ["v0", "v1"],
  "groups": {
    "t0": "training-family", "t1": "training-family",
    "c0": "family-c0", "c1": "family-c1", "c2": "family-c2",
    "v0": "family-v0", "v1": "family-v1"
  }
}
```

All three partitions must be nonempty, disjoint and collectively exhaustive.
Every observation needs a group, and a declared related-observation group may
not cross partitions. Choose these assignments without inspecting calibration
or validation outcomes. Group checks cannot detect undeclared relationships or
establish exchangeability. Without a `unit` field the quantile is taken over
observations and the groups only guard the partitions; the optional group unit
is described below.

Every source model is validated against its original residuals and then refitted:
training sets the bias, calibration sets the width, and validation is assessed
without affecting either. The artifact preserves the complete source/plan,
native model/request hashes and each validation score and coverage outcome.
Loading replays all evidence, including uncovered observations and full input
identity; changed summaries, groups, data or claimed coverage are refused.
`observed_fraction` is descriptive and `coverage_verified` is always false.
There is no automatic chemistry classifier, coverage certificate, adaptive split
search or production-model promotion. The existing empirical command modes and
job applicability remain unchanged.

### One score per declared group

Adding `"unit": "group"` to the plan changes what a calibration score stands
for. Each declared calibration group contributes one score, the largest absolute
centered residual among its members, and the half-width is the exact-binary
`ceil(c(G+1))`-th smallest of the `G` group scores. An interval that covers a
group's score covers every member of that group, so under exchangeability of
**groups** all members of a new group are covered together with at least the
nominal marginal probability, however its members depend on each other.

```json
{
  "schema": "split-calibration-plan/1",
  "dataset": "my-native-residuals",
  "system_class": "my-predeclared-population",
  "units": "hartree",
  "coverage": 0.5,
  "training": ["t0", "t1"],
  "calibration": ["c0", "c1", "c2", "c3", "c4"],
  "validation": ["v0", "v1", "v2"],
  "groups": {
    "t0": "training-family", "t1": "training-family",
    "c0": "family-a", "c1": "family-a", "c2": "family-b",
    "c3": "family-c", "c4": "family-c",
    "v0": "family-v", "v1": "family-v", "v2": "family-w"
  },
  "unit": "group"
}
```

Here three calibration groups set the rank (`ceil(0.5 * 4) = 2` of 3), not five
observations. What this does and does not buy:

* The sample is the number of calibration groups. A coverage that `G`
  observations would support is refused when they form fewer groups: 0.9 needs
  ten groups, however many observations they hold. Nothing is merged, dropped
  or clipped to make a rank exist.
* It is silent about dependence that crosses groups. A species entering many
  reactions, near-duplicate geometries under different labels and choices made
  after looking at calibration outcomes are untouched, and group labels remain
  declarations that nothing here checks.
* Labels are compared byte for byte. `C2H4O` and `c2h4o` are two groups, and a
  mistyped label is a separate group that raises `G`. Only the commonest slip
  is caught: under this unit a label with leading or trailing whitespace, or
  one over 1024 bytes, is refused in every partition.
* The half-width is not ordered against the observation-level one. Groups
  weigh equally whatever their size, so it can come out larger or smaller; with
  one observation per group it is the observation-level number exactly.
* On the vendored W4-11 residuals grouped by substrate formula it changes
  almost nothing: 105 of 121 atomization groups and 91 of 107 hydrogenation
  groups are single observations (the rest are sets of two to four isomers),
  and the dependence that matters there, the H2 and hydride energies shared
  across hydrogenation reactions, crosses those groups.

The artifact records the `native-group-split-conformal/1` estimator and, for
each model, a `groups` report beside the per-observation one: the number of
calibration groups, every validation group with its member count, largest
score and whether **all** its members are covered, and the wholly covered
count and fraction. The per-observation `validation`, `covered_count` and
`observed_fraction` keep their meaning. Both views are descriptive and
`coverage_verified` stays false. Replay recomputes them and refuses a changed
unit, group map or group report; an observation-level artifact cannot be
relabelled as group-level or the reverse. The observation unit is the default
and is declared only by leaving `unit` out. It is never written, so plans and
artifacts made before this field existed keep their bytes and hashes. Writing
`"unit": "observation"`, any other value, or a `"groups": null` report is
refused, as those keys were before the field existed: one fit has one spelling,
which matters because a job that embeds an artifact takes its identity from the
object it is given.

### Querying a verified artifact

```sh
calibrate estimate-split new-artifact.json request.json new-estimate.json
```

The command first replays the entire artifact, then answers an exact request:

```json
{
  "method": "MP2",
  "basis": "cc-pVDZ",
  "quantity": "reaction energy",
  "system_class": "my-predeclared-population",
  "units": "hartree",
  "coverage": 0.5
}
```

Replace these values with the artifact's recorded domain. Only method case is
canonicalized: basis, quantity, class, units and the exact recorded coverage
must match. A different coverage requires a new explicitly assessed artifact;
it is never silently refitted. Unknown fields and unavailable models refuse
without creating output. Both inputs are bounded to 32 MiB, and output must be
a new path, under the same no-overwrite rules as artifact creation.

The `split-calibration-estimate/1` report carries the source-plan hash, recorded
native estimator identity, raw residual prediction and descriptive validation
report. Prediction `sample_count` counts calibration observations, not training
or validation observations; for a `group`-unit artifact it counts calibration
groups. Units remain those explicitly requested; no energy
scale or bias correction is inferred. `coverage_verified` stays false even
when every validation observation is covered. This is not a job result and
does not replace an embedded production model.

Native callers use `Artifact::estimate(&Request)` to get the existing checked
`RecordedEstimate`, including its benchmark-only `energy_term` conversion.
Dimensionless estimates require an explicit nonnegative Hartree scale for that
conversion. Query scratch uses the artifact's retained funding and cancellation
token; concurrent queries/serialization may refuse memory admission. Returned
small records are caller-owned. No external chemistry runtime is involved.

### Measuring an artifact with the native engine

```sh
calibrate measure-split molecular-request.json new-measurements.json
```

The versioned request is illustrated by
[`native-split-measurement.json`](../../tests/fixtures/native-split-measurement.json).
It contains a native basis, explicit method names, molecular observations with
unique identities and charge/multiplicity, and a complete split `plan` as above.
The plan may declare `"unit": "group"`; its rank is then checked over calibration
groups, on placeholder residuals, before any calculation runs. The example's
three calibration observations share one group, which supports 0.5 (rank 1 of 1)
and is refused at 0.75, a coverage the same three scored one by one would support.
XYZ coordinates are in Angstrom. Methods are RHF/UHF/ROHF, RMP2 for closed shells,
UMP2 for open shells, or RKS-/UKS- plus SVWN, PW92, PBE, PBE0, B3LYP or BLYP.
These are the existing native functional conventions, not interchangeable
external implementations: B3LYP uses VWN5 and its artifact key says so; the
fixed named BLYP mixture has the existing native `RKS-CUSTOM`/`UKS-CUSTOM` key.
No arbitrary composed functional is accepted. Records retain the exact
canonical job and resolved key, including dense Fock construction, 1e-10 SCF
convergence and disabled stability following.

Every observation is measured against native full CI in its **same finite
basis and N_alpha/N_beta sector**, using all electrons and orbitals. The
reference does not fix total S², remove basis incompleteness, add relativity,
or establish agreement with experiment. Rank-reduced bases are refused.
Numerical eigen-residuals must be at most 1e-8 Ha and norm errors at most 1e-10;
these diagnostics are recorded, not promoted to rigorous error bounds.
Failed/nonfinite calculations abort the request rather than dropping samples.

The output is one `native-split-measurements/1` bundle: original request and
hash, canonical jobs/run identities and energy residuals, full-CI Hamiltonian
identities and diagnostics, a measurement hash, and the replayable `artifact`.
The artifact source note binds both hashes. The measurement hash binds records,
not an authenticated executable or independent physical truth. Repeating the
command reproduces the measurements; `verify-split` on the extracted artifact
replays its statistical fit, not the molecular calculations. The bundle's
`artifact` value can be supplied as `task.split_calibration.artifact` below.

Partitions/groups are declared **before** measurement. Exact canonical geometry
reuse is rejected, but rotated/near duplicates and undeclared dependence cannot
be inferred reliably. The example uses original H2, HeH+ and H3+ geometries,
keeping each molecular family in one partition. It is a numerical demonstration,
not an exchangeable sample, validated population or physical accuracy benchmark.
Validation observations never fit the interval; coverage remains unverified.

The corresponding [measured bundle](../../data/benchmarks/native-split-demonstration.json)
records 21 HF/PBE/MP2 energies and seven full-CI references. Its stored evidence
is replayed, its energy values are checked against fresh native calculations,
and separate standalone tests require byte-identical bundles at 1/2/8 workers.
The [manifest](../../data/benchmarks/manifest.toml) records its original-data
provenance and licensing; it is not an embedded default production calibration.

The bounded tool accepts at most 256 observations, 16 methods, 32 atoms/spatial
orbitals and the native 4096-determinant ceiling, subject to its 1 GiB budget.
Input/output have 32 MiB limits; text/parse/record storage and complete reference
work are admitted before use, and ordinary plans are checked before execution.
Output must be a new path, including refusal of existing files and symlinks.
No workspace lookup, external chemistry package, script or download is needed.
The code and original demonstration reuse existing Apache-2.0 implementations
and vendored basis notices; no new third-party methodology or material is added.

### Explicit production energy-job consumption

An ordinary energy job can explicitly supply the complete artifact object as
`task.split_calibration.artifact`. It is embedded in the job, not named by an
external path, and its complete content participates in job identity. The
workflow replays every model and validation assessment before use, including
on cache lookup. The default embedded models are unchanged without this control.

This route requires Hartree residuals with quantity **`same-basis total energy`**
and the current declared engine version. Model keys distinguish `RHF`, `UHF`,
`ROHF`, `RKS-<functional>`, `UKS-<functional>`, `RMP2` and `UMP2`, with the exact
resolved basis after `/`. Functional aliases use the native functional name.
For example, closed-shell HF/STO-3G requires `RHF/STO-3G`; restricted PBE requires
`RKS-PBE/STO-3G`. These describe errors relative to a declared same-basis
reference, not reaction-energy or complete-basis errors. Existing reaction
calibration files cannot be repurposed by relabeling their quantities.

Only pinned, ordinary all-electron, single-basis, full-space energy jobs are
supported. Automatic target/budget selection, custom XC mixtures, explicit
frozen-core/FNO controls, counterpoise, extrapolation, retained providers,
periodic/ECP/X2C jobs and other requested observables refuse this control.
The supplied term replaces only the method-energy term. Every other error term
and omission is preserved; the computed energy is not bias-corrected.

The plan and result retain the estimator record plus
`calibration.split_artifact` (full source-plan hash and training/calibration/
validation/covered counts). Transfer is always `heuristic` / `unverified`, with
job coverage cleared. A `group`-unit artifact is consumed the same way: the
estimator record names the group-level implementation and `sample_count` is
the number of calibration groups, while the `split_artifact` counts remain
observation counts. Class/engine/reference labels remain assertions; native
replay authenticates numerical consistency, not the provenance or accuracy of
the observations or membership of a new molecule in that distribution.

Inline input has a conservative escaped-JSON bound of 32 MiB, maximum depth 32
and at most 1,048,576 nodes. Actual replay/storage admission can refuse smaller
inputs under a given memory ceiling. Prepared output remains funded through
execution; returned job/plan documents and caller-supplied input are caller-owned.
The synthetic fixture in `tests/fixtures/split-calibration-synthetic.json` tests
software wiring only and must not be used as a chemical error model.

## What it is not

* **The ladder file is not a calibration against truth.** Its reference is the
  best level this engine has, not CCSD(T) or experiment; every lower rung's
  reported error is its calibrated interval *plus* that reference's own figure
  (`contract::effective_error`), and that figure is the W4-11 hydrogenation
  interval above — a literature heuristic before W4-11 was vendored.
* **Not GMTKN55 as a whole.** Vendoring the other subsets waits on the
  redistribution question recorded in `data/benchmarks/manifest.toml`; W4-11 is
  the one whose terms it could settle, and the ladder set sidesteps the
  question by containing nothing external. A subset you hold yourself can be
  measured with `ingest-set` above once it is written as `benchmark/0.1`, if
  it is hydrogen to argon and its reactions conserve the charge; the result is
  a local tool artifact and changes nothing the engine consumes.
* **Not Python.** An earlier version of this file said the fitting stack would
  live outside the Rust core. It does not: empirical interval fitting is native,
  and the engine that consumes the calibration should be the engine that
  can reproduce it. The departure is deliberate.
