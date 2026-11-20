# The accuracy contract

This chapter covers `task.target` and `task.budget`, by which a job asks the
engine to choose its level of theory; the learned Δ-rungs a job may name
beside a target (`task.learned`); fixed-geometry counterpoise
(`task.counterpoise`); and the error budget every result carries, with what
each of its terms was measured against. The code is in `qemicore-uq` and
`qemicore-workflow`, and the measurements are made by `tools/calibrate`.
Read "Targets and budgets" first; the error budget section says how far each
reported width can be trusted. The cards and gates behind these numbers are in
[Validation](22-validation.md).

**Contents**

- [Targets and budgets](#targets-and-budgets)
  - [The cost model and the ladder](#the-cost-model-and-the-ladder)
  - [Selection and escalation](#selection-and-escalation)
  - [The spin class of the reference rung](#the-spin-class-of-the-reference-rung)
  - [What the verdict means, and what enters the run id](#what-the-verdict-means-and-what-enters-the-run-id)
- [Learned Δ-rungs in the contract](#learned-δ-rungs-in-the-contract)
  - [What is refused beside a rung](#what-is-refused-beside-a-rung)
  - [Tests and the committed model](#tests-and-the-committed-model)
- [Fixed-geometry counterpoise](#fixed-geometry-counterpoise)
- [The error budget, and what is measured](#the-error-budget-and-what-is-measured)
  - [Calibration records on transferred terms](#calibration-records-on-transferred-terms)
  - [The geometry envelope](#the-geometry-envelope)
  - [The coverage gate](#the-coverage-gate)
- [Recorded error estimators](#recorded-error-estimators)
- [The calibrate tool](#the-calibrate-tool)

## Targets and budgets

`task.target` — `"25 kcal/mol"`, or kJ/mol, eV, mHa, Ha — asks the engine to
choose the level, and it reports which and why. `task.budget` — `"60 s"`,
`"10 min"`, `"2 h"` — caps that choice by predicted wall time. A target with a
pinned method, or a budget without a target, is a contradiction and is refused
as one.

### The cost model and the ladder

The prediction is a **stated cost model**: one single-point energy at
`3.3e-9·n⁴` s dense or `6e-7·n³` s fitted, ×1.5 for MP2, the two rungs of an
extrapolation added. The constants are this repository's own timings. They are
constants rather than a measurement of the machine at hand on purpose — the
model is a property of the problem, so a budget selects the same level
everywhere and no run id depends on where it was made. `qemicore plan` reports
it where supported as `cost.seconds` with `confidence = "heuristic"`.

The ladder also includes native SVWN, PBE, BLYP, PBE0 and B3LYP at 6-31G*,
each measured on 21 balanced reactions over 32 closed-shell species against
actual MP2/cc-pV[DT]Z jobs. The embedded DFT artifact retains all 192 canonical
jobs, convergence records and energies. Its separate fixed-default-grid timing
model adds a functional-specific observed upper-envelope coefficient times
`atoms*n²` to dense SCF's `3.3e-9*n⁴`. These reference-machine timings are
heuristics, not future bounds or a factor-three guarantee. Unmeasured DFT
bases, grids, custom XC, open shells and non-dense Fock settings have no fitted
timing. Selection minimizes predicted cost among qualifying levels; measured
errors are not assumed to follow the static tie-break order. An explicit
`engine.grid` excludes wavefunction candidates; only the compiled default grid
has a DFT timing fit for automatic selection. Otherwise pin the functional.
On this benchmark
the DFT bands do not improve on MP2/DZ. Adding DFT does not make chemical
accuracy reachable or certify job coverage.

### Selection and escalation

Selection initially uses the benchmark-derived width alone. Once a run exists the
executor adds the terms only a run can produce — every term but the method and
basis heuristics, which the calibration already covers — and when the sum
exceeds the target it **escalates**: the cheapest strictly more accurate rung that meets the target within
the budget, run again, as many times as the ladder allows. The delivered result
names each level abandoned in `plan.contract.escalated_from`, with the first
run's id in the rationale. When nothing above can run, the result comes back
marked `met = false` with a `TARGET_MISSED` warning, because a number with an
stated heuristic interval is worth more than a refusal after the work is done.

### The spin class of the reference rung

**The reference rung's own error depends on the job's spin class.** Every
rung's claim is its band against the top rung plus the top rung's own error
against W4-11, and that second figure is a held-out model chosen by `mol.mult`
alone: closed-shell when it is 1, open-shell otherwise. The class is read from
the specification before a level is chosen, so nothing a run produces can move
a job to the narrower figure; and it is a label, not a diagnostic — a singlet
whose reference is not dominant is closed-shell here, and the recorded reason
says the label establishes nothing about that. The measured figures are in
[The error budget, and what is measured](#the-error-budget-and-what-is-measured): about 11 kcal/mol for a closed-shell job and about 38 for an open-shell
one, where one pooled same-sample figure of about 16 served both before. So the
wavefunction rungs' claims for a closed-shell job are now about 41, 36, 29, 16
and 11 kcal/mol from RHF/6-31G to the extrapolated limit, where they were 45,
41, 33, 20 and 16. An open-shell job can be given only the three MP2 rungs:
the RHF and DFT rungs are restricted closed-shell and are not eligible for it.
Their claims are about 22.5 kcal/mol wider than they were, about 56, 43 and 38,
so an open-shell target below about 38.3 kcal/mol is refused. 1 kcal/mol is
refused for both classes. The sum is taken in every class, so
in none does a rung claim to beat the level it was measured against. The bands
of the rungs below the top are unchanged same-sample fits over closed-shell
reactions, and the rationale says so beside each. Because those reactions are
all closed-shell, an open-shell job that lands below the top has no band of
its own class: the closed-shell band is transferred at its measured width, the
term is `out_of_domain` with that reason, the rationale reads "job
applicability is out of domain", and the result carries
`CALIBRATION_OUT_OF_DOMAIN`. The planning verdict is not changed by that
status: `plan.contract.met` still compares the transferred band plus the
open-shell reference figure with the target, so the hydroxyl radical at 60
kcal/mol reports `met = true` at `MP2/cc-pVDZ` (a claim of about 55.9) on a
band it marks out of domain.

A class with too few calibration groups for the coverage has no model: the
pooled model is used and the term records that and why, and when the pooled
population has none either the request is refused. Both W4-11 classes are
supported at 90%. The reference term carries `calibration.split_artifact` (the
artifact's identity and its training, calibration and validation counts),
`calibration.estimator` (`native-group-split-conformal/1` and the class) and a
`spin-class model` reason. Its status is still `unverified` or
`out_of_domain`, its basis `heuristic`, its coverage null. No pinned job's
identity changes, and a contracted job still shares its run id and energy with
the same level pinned: the class decides which level a target selects and what
the contract block reports, never what a level computes. The same request text
can therefore resolve to another level than it did before these models, and so
to another run id: a closed-shell job asking for 30 kcal/mol now lands on
`MP2/cc-pVDZ` where it landed on `MP2/cc-pVTZ`, and an open-shell target
between the old and the new thresholds moves up the ladder or is refused. A
cached contract written before these models is recomputed under the same run
id, and a stored reference term that is the old pooled same-sample band is
stale by the estimator guard alone.

The engine replays the bundle from the vendored residuals on first use. It
refuses a changed residual, a moved observation, a missing class, a label that
is not its recorded multiplicity's, a bundle that claims verified coverage, a
bundle derived from another `w4-11.json` than the geometry envelope's (by the
BLAKE3 hash both record) and a bundle at another nominal coverage than the
ladder bands its figures are added to. It does not hold the recorded
multiplicities and formulas to the set itself, whose geometries are not
compiled into the engine: `calibrate --set w4-11-classes --check`, the tool's
byte-equality test and `tests/tests/contract_spin_class.rs` do.
[`doc/examples/contract-spin-class.json`](../examples/contract-spin-class.json) is
the hydroxyl radical asking for 60 kcal/mol: `qemicore plan --request` on it reports
`MP2/cc-pVDZ` with the open-shell model on `plan.contract.reference`, where
the same target for a closed-shell molecule buys `RHF/6-31G`.

### What the verdict means, and what enters the run id

`plan.contract.met` is this **numerical planning verdict**, not a certificate of
accuracy or statistical coverage. `coverage_verified` is separately false:
single-molecule requests do not define a reaction or establish that it belongs
to the measured reaction-energy distribution. The contract's emitted level and
reference terms therefore have heuristic confidence and no job-level coverage.

The target and budget are **provenance, not identity**: both are cleared from the
canonical spec once the level is chosen, so two targets landing on one level
share a run id.

Sharing an energy identity does not make request-specific reports interchangeable.
The cache recomputes when pinned/automatic status, target, budget or contract
metadata differ; missed or escalated contracts also go through the normal
executor again. This preserves the caller's rationale, applicability warnings
and target verdict instead of returning a previous caller's contract.

## Learned Δ-rungs in the contract

A job may name a learned Δ-correction beside its target:
`task.learned.rung` is the inline `learned-rung/1` object that
`qemicore_uq::learned::train::run` returns and `LearnedRung::to_json` writes.
A job *file* may name it by path instead, `task.learned.model_file`: the
file's reader (`JobSpec::from_container`, which `qemicore run` and `plan`
use) reads it relative to the job file, unless absolute, and puts its content
in `rung` before anything else sees the job, so the run id is the model's
content either way and a changed file is a changed job when the rung is
chosen (a dropped rung keeps the plain job's id, as inline). Both together,
an empty path, a missing or non-object file, a file over 96 MiB, and a
`model_file` in a job that arrived without a file (the served interface, a
library caller) are refused. The rung joins two ladder levels, spelled as calibration keys
(`RHF/cc-pVDZ` corrected towards `MP2/cc-pVDZ`, say), and must have been
written by this engine version with the descriptor the job reads the input
geometry as (below). The route loads it (schema, content hash, replayed
calibration, and the force calibration and exchangeability reference when the
rung stores them), and the contract consults it before anything runs. The
rung is **chosen** when five things hold together: the geometry is inside the
envelope its held-out records define and has no element the training records
lacked; the descriptor-space exchangeability test does not reject it (a
full-conformal nearest-held-out-neighbour p-value at or below the level, `1 −
keep`, means the query is farther from every held-out record than they are
from each other, so the interval would describe other configurations); its
split-conformal half-width is no larger than
the target minus the high level's expected error for the job's spin class;
the low level can run within the budget; and the low level is cheaper than the
ladder's own choice, or the ladder has nothing that meets the target within the
budget. A chosen rung runs the low level and adds the correction. The interval
becomes the budget's method term, `calibrated` with status `unverified`. The
low level's own method and basis terms are removed. `unc.omitted` lists the
high level's own error, so the absolute budget has no total instead of looking
tighter than the high level's own budget. `plan.contract` carries the high
level's terms, the low level's predicted time and `met`. The run id is the low
level's canonical document with the rung in it, and a `LEARNED_RUNG_CHOSEN`
warning sets the status to `warn`.

**The never-worse rule.** In every other case — out of distribution
(`plan.contract.learned.statistic` above `threshold`), an unseen element, more
atoms than the descriptor has entries, not exchangeable (`not_exchangeable`),
a half-width over the allowance, a high
level that misses the target by itself, a low level that is unavailable, over
budget or not cheaper — the job is the plain target job: same level, same
energy bit for bit, same run id and error budget. Only the record and an
informational `LEARNED_RUNG_NOT_CHOSEN` warning are added. A chosen rung whose
run then reports its own error terms past the target is replaced by the ladder
(`missed_after_run`). When the ladder cannot meet the target and the rung is
dropped, the job gets the ladder's refusal with the rung's record appended.
The canonical document of a chosen rung (the low level pinned, the rung, no
target) is a **pinned rung**. Resubmitted, it gives the same result, and a
geometry outside the envelope, or not exchangeable, is refused because a
pinned rung has no ladder to climb. Every record carries
`plan.contract.learned.exchangeability`: the envelope's conformal p-value and
the level it drops at, and, when the rung stores its held-out descriptors
(every rung `train::run` writes now does), the nearest-neighbour p-value, its
level and the distance to the nearest held-out descriptor. Passing is not
exchangeability shown; it is a query the tests could not tell apart.

**Gradients and optimisations.** `task.prop = "gradient"` and `"optimize"`
beside a rung run the same consultation at the input geometry. Chosen, the
total gradient is the low level's plus the nuclear gradient of the
correction (`LearnedRung::force`, the chain rule through the descriptor's
Jacobian), added term by term, and the energy is the low level's plus the
correction. An optimisation walks that corrected surface: the rung is
consulted again at every geometry the optimiser evaluates, and the energy,
gradient and optimisation block describe the corrected surface at the
geometry reached (`plan.contract.learned` stays the consultation at the input
geometry; the energy's correction and its budget term are those at the
geometry reached). The learned part of the gradient is recorded beside it,
`gradient.learned`, with its own interval: `calibrated` with the radius of a
ball on the Euclidean norm of the gradient error, measured split-conformally
on held-out gradients (`coverage`, `held_out`), or `uncalibrated` with the
reason when the held-out records carried no gradients. It is a force record,
never an energy term: the energy interval bounds the correction's value, not
its slope, and is not transferred. Not chosen, the job is the plain target
job, as for an energy: the ladder's level runs its own gradient or
optimisation, or refuses it as it would without the rung (a numerical MP2 gradient
is not offered on a contract-chosen level, so a dropped RHF→MP2 rung leaves
that refusal). An
optimisation that reaches a geometry the rung's ruling does not use stops
there and the plain target job runs instead, recorded under that outcome; a
pinned rung is refused. Frequencies stay refused by name: the rung has no
second derivative.

```json
{ "mol": { "geom": "H 0 0 0\nH 0 0 0.80" },
  "task": { "prop": "optimize", "target": "33 kcal/mol",
            "learned": { "model_file": "learned-rung-h2-rhf-mp2-ccpvdz.json" } } }
```

**The descriptor.** `task.learned.descriptor` names how the geometry is read.
Absent, it is the reference `coulomb-eigenvalues/1` spectrum, as before the
field existed, and those jobs keep their run ids (the field is written into
the canonical document only when given). `pair-power-means:<composition>`
reads it as the pair power means of inverse distances by element pair,
smooth and invariant to rigid motion and to exchanging like atoms, with a
Jacobian at symmetric geometries and enough numbers to describe a molecule
beyond four atoms. The composition is written as the rung's descriptor
contract writes it, atomic number `x` count in ascending atomic number, and
must be the rung's and the molecule's: a rung trained on another descriptor,
a composition out of order (refused with its canonical spelling), and a
molecule of another stoichiometry are refused under the field, and a
pair-power-means rung in a job that does not name it is refused with the
value to write.

```json
{ "mol": { "geom": "O 0 0 0\nH 0.953 0 0\nH -0.2323 0.9181 0" },
  "task": { "prop": "gradient", "target": "40 kcal/mol",
            "learned": { "model_file": "water-rung.json",
                         "descriptor": "pair-power-means:1x2,8x1" } } }
```

### What is refused beside a rung

Refused beside a rung: any property but the energy, the gradient and an
optimisation (frequencies by name), every other task
control, method controls beside a target, and other routes (cells, embedding,
fragmentation, reactions, answers), graph steps, and a dispersion
correction. The ordinary executor — `qemicore run` and `plan` — dispatches to
this route before any other door, and the resolver refuses `task.learned`
everywhere else, so no other route accepts and ignores it. The library entry
points are `qemicore_workflow::learned_rung::{execute, consult_job}`.

### Tests and the committed model

`tests/tests/learned_rung_jobs.rs` trains one rung on engine energies:
RHF/cc-pVDZ and MP2/cc-pVDZ for H₂ at 48 bond lengths between 0.60 and 0.95 Å,
24 for training and 24 held out, at nominal 0.90. It then tests the rung on 40
further engine geometries. All 40 were kept and 38 covered (0.95, noisy at this
size). The mean error is 1.9e-8 Ha (worst 3.5e-7) against a mean half-width of
1.3e-7 Ha, on a correction of about 0.027 Ha. At a target that the ladder
alone answers with MP2/cc-pVDZ, the job at 0.80 Å chooses the rung, and its
interval covers the computed MP2 energy. At 1.6 Å the rung is dropped as out
of distribution, and the job matches the plain MP2/cc-pVDZ job bit for bit.
These are marginal coverages on one family: nothing establishes that a job is
exchangeable with the records.

Beside the committed H₂ rung, the gradient job at 0.80 Å equals RHF/cc-pVDZ's
gradient plus `LearnedRung::force` bit for bit, its interval `uncalibrated`
(the records carry no gradients), and the optimisation equals the library
optimiser walking RHF/cc-pVDZ's surface plus the correction bit for bit. It
converges in 3 cycles at 0.754382 Å, against 0.754466 Å for the vertex of a
parabola through three engine MP2/cc-pVDZ energies there and 0.747930 Å for
RHF/cc-pVDZ's. A second family, 32 waters (bonds 0.92 to 0.98 Å, angles 100°
to 110°) from RHF/6-31G to RHF/cc-pVDZ on `pair-power-means:1x2,8x1`, carries
analytic gradients at both levels; 19 are held out and the force radius is
2.8e-3 Ha/bohr at nominal 0.90. At a geometry that is not a record, the
corrected gradient misses RHF/cc-pVDZ's by 2.8e-6 Ha/bohr against 2.4e-2 for
RHF/6-31G alone, both routes equal the composition bit for bit, and the
optimisation lands where RHF/cc-pVDZ's largest gradient component is 2.5e-5
Ha/bohr.

A committed model: `tests/fixtures/learned-rung-h2-rhf-mp2-ccpvdz.json`
(18 KB) is written by the training path from engine energies, and its hash
equals a fresh retrain on the machine that wrote it (other platforms are held
to `1e-9` Ha in prediction). The file route equals the inline route in run
id, energy bits, `unc` and plan. The fixture names its engine version and
must be rewritten after a version bump.

```json
{ "mol": { "geom": "H 0 0 0\nH 0 0 0.80" },
  "task": { "prop": "energy", "target": "33 kcal/mol",
            "learned": { "model_file": "learned-rung-h2-rhf-mp2-ccpvdz.json" } } }
```

## Fixed-geometry counterpoise

Set `task.counterpoise.fragments` to an explicit complete, disjoint atom
partition. Each fragment requires zero-based atom indices, charge and spin
multiplicity; charges must sum to the complex charge and every fragment must
contain electrons. For example, a two-atom helium complex can use:

```toml
[[task.counterpoise.fragments]]
atoms = [0]
charge = 0
multiplicity = 1
[[task.counterpoise.fragments]]
atoms = [1]
charge = 0
multiplicity = 1
```

The native Boys–Bernardi calculation converges each fragment in its own basis
and in the full complex basis. The latter retains other centers' basis functions
but removes their nuclei and electrons. All fragment coordinates remain at their
positions in the complex. The root `counterpoise` block reports raw interaction
`Ecomplex - sum(Eown)`, corrected interaction `Ecomplex - sum(Eghost)`, correction
`sum(Eown) - sum(Eghost)`, and corrected total `Ecomplex + correction`, all in
Hartree. The ordinary complex energy and uncertainty are unchanged. This is not
a binding energy relative to relaxed fragments or a remaining CBS-error bound.

Supported here: pinned single-basis HF/KS energy jobs with dense/direct Fock,
and dense all-electron MP2. Limits are 32 atoms, 96 full-basis functions and
524288 unpruned KS points. Density fitting, frozen core, FNO, CBS ladders,
target/time-budget selection, periodic/X2C jobs and counterpoise derivatives are
not supported. Fragment calculations use core guesses and the resolved parent
SCF controls. Open HF/MP2 fragments use UHF; explicit UHF parents remain
unrestricted and ROHF parents use ROHF. States are supplied, not searched.
The native MP2 solver requires virtual orbitals in each reference channel;
minimal-basis fragments without them produce an explicit unavailable correction.

KS ghost calculations retain the full complex grid, while own-basis calculations
use the fragment grid. Raw grid electron counts, residuals, cycles, unrestricted
spin expectations and MP2 denominators are retained; no ground-state/root or
physical-accuracy certificate is implied. Refine the grid when assessing small
KS differences. The correction is never clamped to be positive.

Memory is admitted before fragment work. An unavailable fragment produces a
typed unavailable block and warning, retaining the complex energy without a
partial correction; cancellation propagates. The planner includes fragment
memory and explicitly leaves timing unestimated. Cache guards validate partition,
basis, method version, reference diagnostics and energy identities. All data and
solvers are native and embedded; no external chemistry runtime is required.
The derivation and exact limitations are in the counterpoise method card.

## The error budget, and what is measured

Every term carries a `ConfidenceBasis` — `Bound`, `Calibrated` or `Heuristic` —
and the budget may claim no more than its weakest term. Three of them are now
measured rather than asserted:

* **The ladder below its top**, against the engine's own best level:
  `tools/calibrate` runs 32 closed-shell species at every rung and fits one
  empirical median-centered interval per rung over 21 reaction energies at
  90% nominal coverage, without a predictive-coverage certificate.
  What it taught: RHF/cc-pVDZ is no better than RHF/6-31G on reaction energies,
  because the error is the missing correlation and not the basis.
* **The top rung**, against **W4-11** (`--set w4-11`), vendored with its
  citation: 140 atomization energies over 152 species, and 126 hydrogenation
  energies derived from them. The contract composes a hydrogenation figure,
  because heavy atoms are conserved there as they are in the relative energies
  a user asks about, and reports the atomization figure beside it (wider for
  closed-shell and pooled substrates, narrower for open-shell ones, so not a
  worst case). Electron pairs are conserved only for closed-shell substrates;
  hydrogenating a radical takes half-integral H2, so the open-shell figure
  includes a pair-changing error and is conservative for spin-conserving
  open-shell relative energies. The composed figure is now **held out and
  keyed by spin class** (`--set w4-11-classes`, `data/benchmarks/w4-11-spin-classes.json`):
  the same residuals refitted separately for closed-shell substrates
  (multiplicity 1), open-shell substrates and all of them pooled, each with its
  bias from one part of the population, its half-width from a second and a
  third part only assessed. At 90% nominal the hydrogenation intervals are
  `−8.0/+11.3` kcal/mol closed-shell (91 energies), `−16.7/+38.3` open-shell
  (35) and `−8.0/+16.1` pooled (126); the atomization ones are `−27.3/+12.7`
  (105), `−18.7/+19.3` (35) and `−23.2/+16.4` (140). The validation parts are
  small — 16, 6 and 22 hydrogenation energies, of which 16, 6 and 20 fall
  inside — and are counts on W4-11, not coverage of anything else. The files'
  own pooled same-sample summaries (`−7.9/+15.7` and `−22.7/+10.6`) are
  unchanged and are no longer what the contract reads. [Targets and budgets](#targets-and-budgets) says how a job
  gets its class.
* **The same residuals keyed by what each run reports about its reference**
  (`--set w4-11-reference-classes`, `data/benchmarks/w4-11-reference-classes.json`):
  a measured bundle that **no part of the engine reads**. Every W4-11 species
  was run again by the measuring request and labelled by the engine's own
  warning predicates under the engine's own thresholds: flagged when
  `SCF_UNSTABLE` (lowest orbital-Hessian eigenvalue below `−1e-6` Ha),
  `SPIN_CONTAMINATION` (`<S²>` more than `0.1` above its pure-state value) or
  `MP2_SMALL_GAP` (smallest denominator below `0.1` Ha) would be raised; clean
  when none would and the stability analysis ran and converged; undiagnosed
  otherwise, which is counted with the flagged and never with the clean. The
  diagnostics are those of the cc-pVTZ calculation alone (the cc-pVDZ leg of
  the extrapolation is run without stability analysis and reports none), and
  all electrons are correlated. A result that had no pair of electrons to
  correlate says so (`correlation.no_pairs`: every occupied orbital frozen, or
  one active electron) and is read as no gap, whatever denominator it stores,
  and the `MP2_SMALL_GAP` warning is not raised on it either (it was, until
  2026-10-12, on the stored zero of the first case and on the self-pair
  denominator of the second, `0.088` Ha for H₂⁺ at 12 Å); one W4-11 species
  is so marked, the hydrogen atom.
  **Clean means no flag was found, not that the reference is a minimum:** the
  eigenvalue is the lowest the Davidson solves returned, an upper bound
  ([Davidson's method for the lowest eigenvalue](12-stability.md#davidsons-method-for-the-lowest-eigenvalue)). The file first
  vendored on 2026-10-12 was measured with a solve that followed one root and
  recorded one (`cch`, `+0.055` Ha, converged) in a class where an exact zero
  mode exists. The solve was replaced and the set measured again the same
  day: `cch` is recorded at `+2.0e-13` Ha (flagged as before, by its spin
  contamination); the eigenvalues of `alf3`, `cl2o`, `hocl` and `sif4` came
  down by `0.007` to `0.023` Ha, none across the threshold; and two labels
  moved, `oxirane` and `propane`, undiagnosed before because their solves had
  not converged and clean now. Every total, `<S²>` and denominator is
  unchanged bit for bit, but for the hydrogen atom's denominator, now recorded
  as no pairs. A third measurement the same day, after classes of at most 48
  rotations came to be diagonalized whole and the no-pairs marker was added,
  changed two records and nothing else: the eigenvalue of `h2` by `1.7e-13`
  Ha and that denominator. The present solve is a search and not a proof for
  every species but H₂ and the hydrogen atom, the clean labels of the rest
  rest on it, and for 26 clean open-shell species the recorded
  value is a zero mode at noise level (within `2.1e-9` Ha), which says nothing
  about distance from an instability.
  Of the
  152 species 100 are clean and 52 flagged (42 unstable, 9 contaminated, 1
  both, none by the denominator), none undiagnosed; the run reproduced every
  vendored residual exactly. Fitted with the partition and estimator of the
  spin-class models, the 90% nominal hydrogenation half-widths are `8.7`
  kcal/mol over 80 clean substrates, `25.1` over 46 not-clean and `12.1`
  pooled, and the atomization ones `14.9` (93), `23.9` (47) and `19.8` (140).
  Validation parts: 15 of 16, 9 of 9 and 20 of 22 hydrogenation energies
  inside; 17 of 19, 10 of 10 and 22 of 24 atomization energies, the clean
  atomization count being just below the nominal level. (With the two species
  undiagnosed the first measurement had `8.4` over 78, `30.3` over 48, `14.2`
  over 91 and `24.4` over 49: the populations are small enough for two labels
  to move a half-width by five kcal/mol.) The rule was chosen after the pooled residuals had been
  inspected and their largest outliers seen to be mostly spin-contaminated
  radicals, so those counts are not independent of the choice; a flag is a
  warning predicate, not a multireference diagnostic; and because the class is
  known only once a calculation has run it cannot choose a level beforehand,
  which is why the contract keeps the spin-class models. A job with a
  functional is always undiagnosed: stability analysis is declined there.
* **MP2's method term**, against **full CI** (`--set fci`): the miss as a
  multiple of the correlation energy MP2 itself finds, over eleven
  single-reference systems within twelve qubits. Median `+0.42`, half-width
  `0.71` at 90%, so the truth lies up to `1.13 × |E_corr|` below the reported
  value and barely above it at all. Square H4 is measured and left out at
  `+6.10`: where two determinants are degenerate, perturbation theory around one
  of them has nothing to perturb. A job whose reference is not dominant is
  outside that distribution. Native screening now flags compositions, charges,
  spin states and basis pairs absent from the fitted families, jobs beyond
  twelve spin orbitals, and bonded distances outside the fitted molecules' range
  (the geometry envelope below). Passing this screen does not validate a new
  geometry or establish single-reference dominance; a general diagnostic remains
  open.

### Calibration records on transferred terms

Each transferred term has a `calibration` record: embedded dataset, model and
reference, fitted quantity, sample count, nominal benchmark coverage, status and
reasons. `out_of_domain` means a measured-envelope restriction was violated;
`unverified` means transfer is not established even without a known violation.
Neither carries a job-level coverage claim: `coverage` is null and `basis` is
`heuristic`. The numerical widths are unchanged and must not be treated as
certified errors. `benchmark_only` is reserved for raw model statistics before
job assessment. Older documents without metadata remain readable.

### The geometry envelope

**The geometry envelope** is the one screen that looks at the geometry. For each
pair of atoms take the separation over the sum of their two Cordero 2008
covalent radii; a molecule's minimum spanning tree under that ratio is its
single-linkage skeleton, whose smallest edge is the closest contact and whose
largest is the link at which the molecule becomes one piece. A population's
envelope is the smallest and the largest such edge over all of its molecules,
and a job is outside when any edge of its own tree is outside that closed range
(compared with a relative slack of `1e-9` for round-off, so that a benchmark
molecule is inside its own envelope however it is oriented). Two envelopes are
derived, by `calibrate geometry-envelope`, into
`data/benchmarks/geometry-envelopes.json`, from geometries the repository
already holds and with no SCF:

* **W4-11**, from the 140 molecules of `w4-11.json`: `0.775` (N–N in N2) to
  `1.327` (O–F in FO2), over 395 edges and 40 element pairs. Applied to every
  accuracy-contract term measured against W4-11 — the reference term at every
  rung, DFT rungs included, and the top rung's own level term — from the input
  geometry, when the level is resolved and before any SCF. The input geometry
  is the only one a contract screens: for a job that then moves the atoms
  (`prop=optimize`, a saddle search, a reaction path, dynamics) this is the
  starting structure, not the relaxed one the energy is reported at. H2
  started at 1.2 Å is `out_of_domain` although it relaxes to a bond inside the
  range, and a start inside that relaxes outside stays `unverified`; the
  recorded reason says which structure was compared, and
  `contract_screens_final_structure` is `false` in the capabilities document.
* **Full CI**, from the five fitted molecules with two or more atoms (four
  diatomics and H3+) inside the MP2 fit, whose geometries are written into the
  file: `1.006` (H–Li in LiH) to `1.403` (H–H in H3+). Applied to MP2's method
  term wherever the full-CI statistic is transferred — the ordinary
  executor's energy jobs — in the plan and in the result, at the geometry the
  energy is reported at. MP2 run through `engine.interaction` carries no
  full-CI term, in its plan or its result, and is therefore not screened.
  With five molecules the range is narrow and its ends are single fitted
  bonds: LiH shorter than the fitted 1.6 Å (its experimental 1.5957 Å
  included), or H2 longer than 0.870 Å, is `out_of_domain`, and for molecules
  outside the fitted families the comparison is of unseen element pairs
  against the pooled range, which the reason states — an ordinary O–H bond, at
  a ratio of about 0.99, is reported as below the measured range.

Outside is `out_of_domain`, and the reason names the atom pair, its separation,
its ratio, the range and how far past its end the ratio is, to six decimals:
at plan time H2 at 2.5 Å becomes `out_of_domain`, and square H4 at 1.23 Å,
already out of domain by composition, has the pair named as well. Inside
changes nothing. It is a necessary condition on bonded distances only, it says
nothing about angles, rings, electronic character or single-reference
dominance, the status is never raised (a term already `out_of_domain` stays
so), the width is never moved and `coverage_verified` stays false; the
recorded reason says so in the sentence that reports the pass. A single atom,
an element with no tabulated radius (iron) and a job above 4096 atoms are
recorded as *not screened*, never
as passed, as is a contract level term measured against the ladder's own
MP2/cc-pV[DT]Z reference, for which no envelope is derived. Each such record
states its own cause. An element pair
that no population molecule bonds is screened by the pooled range and named in
the reason. The range is the population's own, so it is as loose as its most
unusual member: W4-11's upper end is FO2's, with Be2, FOOF and F2 the next
three below it, which is reported rather than trimmed. The envelope is a derived artifact — two ratios,
the pairs, the hash of the file it was derived from — and the W4-11 geometries
are not compiled into the engine; `calibrate geometry-envelope --check`
re-derives it and compares.

Plans expose the MP2 screen before execution; results and Markdown explain the
same limits. The agent's plan/run/query/explain surfaces preserve this metadata,
and `capabilities.calibration` advertises the policy and warning codes
`CALIBRATION_UNVERIFIED` / `CALIBRATION_OUT_OF_DOMAIN`. Stored historical results
remain historical records; cache reuse recomputes old calibrated claims lacking
a job assessment, and MP2 or W4-11 terms lacking the geometry envelope's record
under this build's rule, radius table and quoted range, or whose record says
out of domain while the status says otherwise, rather than serving them as
fresh answers. The guard reads the record and does not screen the geometry
again: a stored record that reports a pass is taken at its word. The job's identity does not change:
the screen adds no request field, and a recomputed document replaces the old one
under the same run id. No external engine, network or new runtime dataset is
needed.

### The coverage gate

`tests/tests/budget_coverage.rs` is the gate that holds a term to what it
measures. For every system small enough to diagonalise it prints the residual
against full CI beside the interval, checks the side of an asymmetric interval
that applies, and checks any claimed coverage against the observed rate. The
benchmark-derived width covers eight of eight where the original heuristic
covered six, with Be/STO-3G landing exactly on the edge.

## Recorded error estimators

The embedded reaction-energy ladder and MP2/full-CI uncertainty transfers use
`qemicore_uq::ErrorEstimator`, with `EmpiricalEstimator` as the native default.
No new job option, external runtime or downloaded model is required. The public
Rust dispatch is `qemicore_uq::estimator::estimate(ctx, provider, request)`;
custom implementations are explicit Rust objects and are never loaded
automatically.

A request names method, basis, quantity, declared system class, residual units
and nominal coverage. Method case is canonicalized; the remaining labels must
match the selected model exactly. Native construction checks the calibration's
schema and expected engine version, model key, finite sample, unique observation
identities and exact agreement of saved median/width with the residual sample.
At a different coverage it recomputes the empirical quantile and refuses a
sample too small to support that rank.

`ResidualUnits::Hartree` models do not accept an energy scale.
`ResidualUnits::Dimensionless` models require an explicit nonnegative `Energy`
scale when calling the recorded estimate's `energy_term` method. Thus the
MP2/full-CI ratio cannot accidentally enter a Hartree budget unscaled. No bias
correction is applied to the computed energy.

Each benchmark-derived term carries `calibration.estimator`: implementation
version, model and request hashes, declared class, residual units, requested
coverage and any Hartree scale. The dispatcher captures these records after
checking the provider's result. Reports render them, and cache guards recompute
the expected embedded identities and widths; old or inconsistent estimator
records trigger a fresh calculation.

These remain benchmark statistics, not certified job coverage. In particular,
the inherited empirical band fits its median and score quantile on the same
observations; this adapter does not create a held-out calibration split or prove
exchangeability. Class labels are declarations, not a geometry/single-reference
classifier. Existing applicability screening still reports `unverified` or
`out_of_domain`, clears job coverage and transfers widths as heuristics. The
one per-class fit is the reference rung's held-out spin-class model ([Targets and budgets](#targets-and-budgets)),
keyed by the multiplicity in the specification and by no chemical diagnostic;
no learned-model guarantee is claimed. The native DFT
reaction fits described above use the same recorded estimator boundary.

Validation and inference have admitted, MiB-rounded scratch limits. Dispatch
reserves separate provider and record regions, preventing a provider from
borrowing record capacity. The current embedded models fit a tested 3 MiB peak;
MP2/contract planning includes that allowance. Caller-retained model data remain
additional. Use context-aware APIs for cancellation and typed failures; the
legacy `mp2_method_term` convenience wrapper returns `None` on unavailability.
The method card records the exact scope and limits.

## The calibrate tool

`tools/calibrate` produces the measurements the sections above quote. Its own
guide is `tools/calibrate/README.md`.

The offline oracle runner does not exist as code (the README-only
`tools/golden-gen` placeholder was removed). `tools/calibrate` does: it measures the accuracy contract's ladder
against its own top rung and writes `data/benchmarks/ladder-reactions.json`,
and `--set w4-11` measures the top rung against the vendored
W4-11 set (`data/benchmarks/w4-11.json`) on atomization and derived
hydrogenation energies. `--set w4-11-classes` runs nothing: it refits those
vendored residuals as held-out closed-shell, open-shell and pooled models
(`data/benchmarks/w4-11-spin-classes.json`), which the contract adopts by a
job's multiplicity ([Targets and budgets](#targets-and-budgets)); `--check` re-derives the file and compares.
`--set w4-11-reference-classes` runs every W4-11 species again to read
`diag.stability`, the spin contamination and the smallest MP2 denominator off
each result, holds the recomputed residuals to the vendored ones within
`1e-7` Ha, and refits them as held-out clean, not-clean and pooled models
(`data/benchmarks/w4-11-reference-classes.json`); with `--check` it runs
nothing. No part of the engine reads that file.

Its local-only `split`, `verify-split` and `estimate-split` commands build,
replay and query explicit held-out calibration artifacts without running
chemistry or locating the checkout. `estimate-split artifact.json request.json
new-estimate.json` requires the exact stored domain and coverage, writes a
recorded residual prediction with descriptive validation, and never certifies
job coverage or replaces embedded models. See
[the calibrate tool guide](../../tools/calibrate/README.md#querying-a-verified-artifact)
for request/output fields, bounds and no-overwrite rules.

Explicit pinned ordinary energy jobs can instead embed a complete artifact in
`task.split_calibration.artifact`; this replaces only their method-energy term
after native replay, with heuristic/unverified transfer and no job coverage.
It requires exact reference-flavour/basis binding and Hartree **same-basis
total energy** residuals, not reaction-energy errors. Other terms/omissions
and computed energies are unchanged. Plans, results, reports and cache checks
retain artifact identity and descriptive validation counts. See
[production consumption](../../tools/calibrate/README.md#explicit-production-energy-job-consumption)
for supported job conventions and refusal boundaries.

`calibrate measure-split request.json new-measurements.json` obtains actual
native HF/KS/MP2 residuals against same-basis full CI and builds the declared
split artifact. Its bundle retains canonical jobs, reference diagnostics and
measurement hashes. The [native measurement guide](../../tools/calibrate/README.md#measuring-an-artifact-with-the-native-engine)
documents the request, finite-sector/budget limits and original demonstration.
This route needs no external chemistry runtime and does not certify coverage.

`calibrate ingest-set benchmark.json new-calibration.json` measures a
benchmark set the user holds as a local `benchmark/0.1` file, the schema of
the vendored W4-11 set: every species at the contract's top rung,
`MP2/cc-pV[DT]Z` density-fitted, each reaction-energy residual against the
file's reference value, one same-sample empirical model in a `calibration/0.1`
document. Nothing is downloaded or vendored, which is the route for the
GMTKN55 subsets that are H-Ar and charge-conserving and whose redistribution
terms keep them out of this repository; reactions that change the total
charge (ionization potentials, electron affinities) and species beyond argon
are refused.

Before any species runs it refuses an oversized file, a duplicate or unused
species, a geometry that is not XYZ alone or has two atoms in one place, a
reaction naming an unknown species or not conserving every element
and the charge, an element cc-pVDZ/cc-pVTZ do not cover, a coverage the
reaction count cannot support, an existing output path, an output directory
that is missing or takes no new file and a checkpoint that cannot be
written. What only a calculation shows is found at that species' turn: a
failed or unconverged species stops the run and none is dropped. A checkpoint
keyed by the executable's and the set file's BLAKE3 hashes resumes an
interrupted run of the same file; an edited file starts again.

The output records the set's name and hash and feeds `calibrate split` and
`verify-split` unchanged, up to split's own limit of one MiB of observation
names across the source and the plan. It is a tool artifact: the accuracy contract reads
only the embedded calibrations, `task.split_calibration` does not take
reaction-energy residuals, the reference values are the file's unverified
declarations, and the output stays under the set's terms. See
[the local-set guide](../../tools/calibrate/README.md#a-benchmark-set-you-hold).
