# Validation

This chapter records what the engine's numbers have been checked against:
published values, fixtures from other codes, identities that need no
reference, and the entries deliberately left unvalidated. It then describes
the method cards (`*.card.json` beside each method module) and the gate that
holds them to the source (`tools/card-check`, `tools/manual-gen`, the CI
workflows), and ends with the known inconsistencies and open items. The tests
named here live in `tests/tests/`; the reference data in
`data/golden/provenance.toml`. The error models built on benchmark sets are
in [The accuracy contract](21-accuracy-contract.md).

**Contents**

- [Reference values and the tolerance policy](#reference-values-and-the-tolerance-policy)
- [Validated against a published number](#validated-against-a-published-number)
- [Validated by identity or symmetry only (reference-free)](#validated-by-identity-or-symmetry-only-reference-free)
- [Recorded as unvalidated](#recorded-as-unvalidated)
- [Convergence reliability](#convergence-reliability)
- [Architectural gates](#architectural-gates)
- [Method cards and the CI gate](#method-cards-and-the-ci-gate)
  - [What a card is](#what-a-card-is)
  - [How methods are discovered](#how-methods-are-discovered)
  - [The gate: what fails the build](#the-gate-what-fails-the-build)
  - [The cards in the tree](#the-cards-in-the-tree)
  - [What a card looks like in practice](#what-a-card-looks-like-in-practice)
  - [What is generated from the cards](#what-is-generated-from-the-cards)
  - [CI workflows](#ci-workflows)
- [Known inconsistencies, conflicts and open items](#known-inconsistencies-conflicts-and-open-items)
  - [Known inconsistencies in the shipped build](#known-inconsistencies-in-the-shipped-build)
  - [Doc-versus-code disagreements, and how each was settled](#doc-versus-code-disagreements-and-how-each-was-settled)
  - [The first audit, and what happened to its findings](#the-first-audit-and-what-happened-to-its-findings)
  - [Opening the basis gate, and the two things it turned up](#opening-the-basis-gate-and-the-two-things-it-turned-up)
  - [Known limitations and open items](#known-limitations-and-open-items)

## Reference values and the tolerance policy

Reference values are generated **offline** and checked in as data
(`data/golden/provenance.toml`). PySCF and Psi4 are validation oracles and legally safe
porting references only: never a runtime or build dependency, never imported by any
Qemicore code path, never run in CI.

**The tolerance policy was fixed before the first comparison**, and
the file says why: choosing a tolerance after seeing the output turns validation into a
rubber stamp.

- **1e-6 Ha** against a published reference quoted to seven figures — three orders of
  magnitude below chemical accuracy (1.6e-3 Ha), loose enough to absorb the reference's
  own rounding.
- **1e-4 Ha** for the polyatomic and atomic cases, because published values there are
  quoted to four decimals and are geometry-sensitive: the reference's own precision
  binds, not Qemicore's.

## Validated against a published number

| id | System | Method | Reference | Qemicore | Tolerance | Source |
|---|---|---|---:|---:|---:|---|
| `h2-sto3g-rhf-r1.4` | H₂, R = 1.4 bohr | RHF | −1.1167143 | −1.1167143251 | 1e-6 | Szabo & Ostlund worked example |
| `h2-sto3g-rhf-experimental` | H₂, R = 0.7414 Å | RHF | −1.116684 | −1.1166843871 | 1e-6 | Qemica test-suite anchor |
| `h2-sto3g-orbital-energies` | H₂, R = 1.4 bohr | RHF | HOMO −0.578, LUMO 0.670 | −0.577975 / 0.669699 | 2e-3 | Szabo & Ostlund |
| `h2-sto3g-equilibrium` | H₂ | RHF | 0.712 Å | 0.7122 Å | 2e-3 Å | STO-3G literature (ternary search) |
| `ne-sto3g-rhf` | Ne atom | RHF | −126.6045 | −126.6045250 | 1e-4 | — |
| `ch4-sto3g-rhf` | CH₄, R(C–H)=1.086 Å | RHF | −39.7268 | −39.7268336 | 1e-4 | — |
| `hf-sto3g-rhf` | HF, R = 0.917 Å | RHF | −98.5708 | −98.5707800 | 1e-4 | — |
| `h2o-sto3g-rhf-optimized` | H₂O at its STO-3G optimum | RHF | −74.9659 | −74.9659011 | 1e-4 | — |
| `b-sto3g-rohf` | B, mult 2 | ROHF | −24.1490 | −24.148989 | 1e-4 | — |
| `c-sto3g-rohf` | C, mult 3 | ROHF | −37.1984 | −37.198393 | 1e-4 | — |
| `n-sto3g-rohf` | N, mult 4 | ROHF | −53.7190 | −53.719010 | 1e-4 | — |
| `o-sto3g-rohf` | O, mult 3 | ROHF | −73.8042 | −73.804150 | 1e-4 | — |
| `f-sto3g-rohf` | F, mult 2 | ROHF | −97.9865 | −97.986505 | 1e-4 | — |
| `h-sto3g-one-electron` | H atom | UHF ≡ ROHF | −0.4665818 | −0.4665818 | 1e-6 | one electron: HF exact in the basis; UHF and ROHF must also agree to 1e-12 |

Test files: `tests/tests/golden.rs` (H₂ cases), `tests/tests/golden_polyatomic.rs`
(Ne, CH₄, HF, H₂O, Ne₂), `tests/tests/golden_open_shell.rs` (the ROHF atoms, the H atom,
and the RHF ≡ UHF ≡ ROHF coincidence on Be, H₂ and H₂O to `1e-9`).

Two remarks the provenance file makes and that a reviewer should carry away:

- **The atoms carry the most weight.** An atom has no geometry, so a mismatch cannot be
  explained away by a bond length.
- **The water entry is an optimized-geometry energy.** −74.9659 is the STO-3G energy at
  R = 0.9896 Å, angle 100.0°, *not* at the experimental geometry (−74.9631). An early
  version compared an experimental-geometry water energy against −74.9659 and read the
  0.0028 Ha gap as an integral bug. Comparing the two "costs an afternoon and looks
  exactly like an integral bug", which is why the distinction is recorded.
  `golden_polyatomic.rs` locates the optimum by a coarse-then-fine search (the dense
  version cost 29 s of CI time to evaluate 900 points, nearly all far from the minimum)
  and checks R ≈ 0.99 Å and angle ≈ 100° as well as the energy, reproducing it to `1e-6`.

Beyond STO-3G, water is checked against **regression fixtures from four other
codes** — geometry and energy taken from the same file, so nothing about what was
computed is ambiguous:

| Fixture | Basis | Reference | Δ |
|---|---|---|---:|
| psi4 `tests/fci-h2o` | 6-31G | `-75.9853236724` | `7.1e-9` |
| NWChem `QA/tests/h2o` | 6-31G\* | `-76.0105386159` | `-7.2e-9` |
| psi4 `tests/cisd-sp` | 6-31G\*\* | `-76.0172965553` | `-1.8e-9` |
| pyscf `scf/test/test_h2o.py` | 6-31G | `-75.9839484981` | `7.0e-9` |

For scale, psi4's own `fci-h2o` and `fci-h2o-2` — same geometry, same code —
differ from each other by `7e-9`, so this is the level at which the comparison
stops being about integrals and becomes about where each code stopped iterating.
The NWChem row is the load-bearing one: it is the only external reference here
that exercises d functions, and therefore the only check that `6-31G*` is applied
with the Cartesian 6d convention it is defined with.

Two of those geometries are given in Bohr and reach the engine with no unit
conversion, which is not incidental. This comparison began with an apparent
`+2.3e-5` Ha disagreement against an independent PySCF run — growing with basis
size, always variationally above, a convincing shape for a convergence or
screening bug. It was the geometry: `r(OH) = 0.9572 Å, 104.52°` in the comparison
against `0.95778 Å, 104.48°` in the run being compared, which at this molecule's
`dE/dr = +0.0122 Ha/Å` and `dE/dθ = -3.8e-4 Ha/deg` is worth `+2.2e-5` Ha. At
these tolerances **the geometry is the reference**, and a geometry quoted to four
figures cannot support a comparison at eight.

The third row of the periodic table is checked against **NIST CCCBDB** Release 22
at its printed `1e-6`: Na, Mg, Al, Si, P, S, Cl and Ar, each in its ground-state
multiplicity. Atoms, so geometry-free. Two traps are recorded in
`golden_third_row.rs` because either would have baked in a wrong reference —
CCCBDB carries two Hartree-Fock rows of which only one is ROHF (sulfur differs by
0.0975 Ha between them), and a truncated copy of STO-3G moves magnesium by
`6.4e-7`.

## Validated by identity or symmetry only (reference-free)

These are stronger than any published number, because they admit no geometry or
precision argument. From the `[[invariant]]` entries of `provenance.toml`:

| id | Expectation |
|---|---|
| `ne2-dissociation` | E(Ne₂ at 20 and 40 bohr) = 2·E(Ne) to 1e-9 (holds to 1e-13) |
| `rhf-uhf-rohf-coincide-on-closed-shells` | all three agree to 1e-9 on any closed shell |
| `rohf-energy-is-convention-independent` | Roothaan and Davidson diagonal-block conventions agree to 1e-8, while orbital energies are checked to *differ* |
| `spin-density-integrates-to-unpaired-count` | $\mathrm{Tr}[(P^\alpha - P^\beta)S]$ equals the unpaired-electron count |
| `uhf-matches-rohf-on-first-row-atoms` | agreement to 1e-8 on B, C, N, O, F with exact $\langle S^2\rangle$ |
| `level-shift-preserves-the-converged-answer` | shifts of 0.2–5 reach the same energy and the same occupied orbital energies |
| `stretched-h2-is-unstable-to-spin-symmetry-breaking` | RHF/STO-3G H₂ stable at 0.74 Å, triplet-unstable by 3.0 Å |
| `stability-analysis-does-not-perturb-the-energy` | `Off`, `Check`, `Follow` agree **bitwise** on a stable system |
| `spin-flip-spectrum-is-the-union-of-the-triplet-spectra` | spectrum(SpinFlip) = spectrum(triplet-real) ∪ spectrum(triplet-imaginary) |
| `spin-polarized-solutions-have-a-spin-flip-goldstone-mode` | O₂ triplet and CN doublet show a spin-flip eigenvalue below 1e-6 in magnitude |
| `coulomb-annihilates-an-antisymmetric-density` | $J(P) = 0$ exactly for antisymmetric $P$ |
| `davidson-matches-the-dense-spectrum-of-molecular-hessians` | the Davidson lowest eigenvalue equals the dense one |
| `rohf-gradient-vanishes-under-projection` | projected gradient below 1e-6 at convergence while the unprojected UHF gradient is not |
| `pbe-exchange-reduces-to-slater-and-respects-lieb-oxford` | equals Slater at zero gradient, never exceeds $(1+\kappa)$ times it |
| `pbe-correlation-reduces-to-pw92-and-quenches-at-large-gradient` | equals PW92 at zero gradient, quenched for a rapidly varying density |
| `b3lyp-is-its-documented-mixture` | B3LYP = 0.8·Slater + 0.72·(B88 correction) + 0.19·VWN5 + 0.81·LYP, 0.20 exact exchange |
| `composed-functionals-reproduce-the-named-ones` | a user-written `xc` block reproduces B3LYP, PBE and PBE0 to machine precision |
| `second-order-scf-converges-cn-and-no` | UHF/STO-3G converges CN and NO, which DIIS alone cannot |
| `second-order-scf-converges-rohf-on-cn` | ROHF/STO-3G reaches −90.99740315 by both DIIS and the Newton path |

Several of these exist because a defect was found, and the note is more valuable than
the assertion. The ones a reviewer should read in full — each described where its
machinery lives:

- **`davidson-matches-the-dense-spectrum-of-molecular-hessians`** — the symmetry-block
  trap: Davidson reported **+1.08e-1** for an O₂ spin-flip Hessian whose true lowest is
  **−7.19e-3**, *with `converged = true`*. That is "stable" reported about an unstable
  solution. [Davidson's method for the lowest eigenvalue](12-stability.md#davidsons-method-for-the-lowest-eigenvalue)
- **`coulomb-annihilates-an-antisymmetric-density`** — the symmetric-density trap in
  `build_jk`/`build_g`. [The symmetric-density trap](09-integrals.md#the-symmetric-density-trap)
- **`spin-flip-spectrum-is-the-union-of-the-triplet-spectra`** — the natural guess is
  wrong and passes a lowest-eigenvalue comparison, which is why the whole spectrum is
  compared. [The four rotation classes](12-stability.md#the-four-rotation-classes)
- **`uhf-matches-rohf-on-first-row-atoms`** — held only after the SAD guess landed. With
  GWH, UHF converged *cleanly* to a solution ~0.5 Ha above ROHF on B, C and N.
  [`Sad` — superposition of atomic densities (the default)](11-scf.md#sad--superposition-of-atomic-densities-the-default)
- **`pbe-exchange-…`** — pins the factor of four on $\sigma$ through the spin-scaling
  relation. [PBE exchange](13-dft.md#pbe-exchange)
- **`second-order-scf-converges-rohf-on-cn`** is marked *superseded in part*: when
  written, DIIS alone reported `SCF_NO_CONV` and only Newton converged; fixing the DIIS
  conditioning collapse ([DIIS (`src/diis.rs`)](11-scf.md#diis-srcdiisrs)) let plain DIIS reach the same
  solution in 21 iterations, so the claim is now agreement between two paths rather than
  rescue by one.

Measured numbers embedded in those notes, reproduced because they are the most useful
sentences in the file:

| Measurement | Value |
|---|---|
| CN (UHF/STO-3G) via Newton steps | −91.02139027 in 19 iterations, residual 3e-12 |
| NO (UHF/STO-3G) via Newton steps | −127.53144020 in 25 iterations |
| DIIS alone on CN and NO | exhausts 60 iterations, residual pinned near 1e-2, oscillating not descending |
| CN (ROHF/STO-3G) | −90.99740315; lowest real eigenvalue +1.53e-1, complex +1.63e-1, spin-flip −1.22e-1 |
| Level-shift cost on stretched N₂ | 6 → 22 → 52 → 108 iterations for shifts 0, 0.5, 2, 5 |
| Stability `Check` overhead | +2% at 28 basis functions, +4% at 84 |
| Spin-flip Goldstone mode | −7.98e-10 (O₂), 9.84e-13 (CN); water at equilibrium sits above 0.1 |
| Following stretched-H₂ spin instability | −0.65604825 → −0.93328466, $\langle S^2\rangle$ = 1.00 |
| Composed vs named B3LYP through the CLI | agree to 1e-10 on water/STO-3G (−75.27530364) |
| Integral generation share of a single point | 82% at 56 basis functions |
| MD engine speed-up from three changes | 3.1 s → 0.25 s at 56 basis functions (~12×) |

## Recorded as unvalidated

Four entries. These are computed, recorded so the numbers exist, and deliberately **not
asserted** in the test suite — "a golden test against a value this project cannot stand
behind is worse than no test."

| id | Value | Why unvalidated |
|---|---|---|
| `co-sto3g-rhf` | −111.2245587 (recalled reference −111.2250) | agreement only to ~1e-3; reference not independently confirmable |
| `n2-sto3g-rhf` | −107.4959750 (recalled −107.4996) | same; also requires the GWH or SAD guess — the core guess converges to −106.767, the wrong branch |
| `dft-total-energies-water-sto3g` | SVWN −74.73210411, PBE −75.22565052, PBE0 −75.24577234, HF −74.96306313 | no published STO-3G values located for the three functionals |
| `b3lyp-uses-vwn5` | B3LYP local correlation = VWN5 | ambiguous in practice — Gaussian uses VWN parametrization III (an RPA fit), many codes use VWN5; the two disagree by a few kcal/mol on reaction energies |

CO and N₂ were tried first as two-centre p–p anchors; rather than encode an
unconfirmable number, the exact separated-Ne₂ identity does that work instead
([Verification](09-integrals.md#verification)).

For the DFT energies, what *is* asserted is the **ordering**, which needs no reference
([Recorded energies: water / STO-3G](13-dft.md#recorded-energies-water--sto-3g)). For B3LYP, the implementation names the
functional **B3LYP-VWN5** rather than B3LYP, so a comparison against a published number
cannot silently be a comparison against the other variant.

A fifth number, the SVWN energy of the four-unit CH₂ chain (−152.87778281 Ha), is also
recorded rather than validated, corroborated only internally by reaching it from both
the SAD and core guesses. A second, higher solution at −152.81529284 Ha exists and is
still reachable from a GWH guess or with a level shift — an instance of the general
warning that a converged SCF energy identifies a stationary point and not necessarily
*the* ground state.

## Convergence reliability

`tests/tests/scf_robustness.rs` implements the seeds of a
*convergence-reliability* metric: the fraction of hard cases that reach the **correct**
solution, not merely *a* converged one. The distinction is not academic — SCF is a
fixed-point iteration with several fixed points, and convergence checks confirm
stationarity and say nothing about which stationary point was found.

Documented failures, all measured, and all described in full at the sections named:

- N₂ at 1.098 Å with the **core guess** converges cleanly (residual 3e-10, no warning) to
  −106.767 Ha, 0.73 Ha above the GWH solution
  ([Initial guesses (`src/guess/`)](11-scf.md#initial-guesses-srcguess)).
- The RHF card (`validity.failure_modes`) records the consequence: −106.767 Ha at one
  bond length and −107.420 Ha at a slightly shorter one, "producing a non-monotonic
  potential curve with no warning at any geometry". The smoothness test checks second
  differences stay below 0.05 Ha across nine points.
- UHF on B, C, N used to converge cleanly ~0.5 Ha above ROHF, with a
  $\langle S^2\rangle$ of 3.000 against an exact 2.0 on carbon. The **SAD** guess fixed
  it: UHF now reaches ROHF's energy exactly on all five first-row atoms, in two
  iterations rather than seven
  ([`Sad` — superposition of atomic densities (the default)](11-scf.md#sad--superposition-of-atomic-densities-the-default)).
- Stretched N₂ (2.5 Å) is documented as where reliability degrades rather than asserted
  to succeed: the test accepts either convergence or a structured `SCF_NO_CONV`, and
  forbids only "a number without saying it failed".
- OH at equilibrium takes **62 iterations** as UHF, because the UHF and ROHF solutions
  are very close there and there is little gradient to pull the SCF along. (CH takes
  51.)
- CN and NO as UHF are the cases DIIS cannot converge at all
  ([Why the Newton step exists at all](12-stability.md#why-the-newton-step-exists-at-all)).
- Spin contamination is required to appear where it is real (OH at 2.5 Å, above 0.5) and
  not where it is not (OH at 0.97 Å, below 0.05)
  ([Spin contamination](11-scf.md#spin-contamination)).

## Architectural gates

`tests/tests/layering.rs` encodes the crate layering as a **strict total order** over
crate ranks, with every internal dependency required to point strictly downward
([Architecture and the layering rule](01-orientation.md#architecture-and-the-layering-rule)). The same file asserts that
`qemicore-ai` is a dependency of no domain crate (only the facade and the CLI
may name it) and that only `-sys` crates may opt out of
`unsafe_code = "forbid"`.

`tests/tests/determinism.rs` is the bitwise reduction gate
([How the CI gate tests it](05-foundation.md#how-the-ci-gate-tests-it)).

`tools/card-check` is the method-documentation gate
([Method cards and the CI gate](#method-cards-and-the-ci-gate)).

## Method cards and the CI gate

`tools/card-check` (`src/lib.rs`, 2861 lines, behind a 27-line `main.rs`) is the method-documentation gate,
and its governing principle is: *method documentation is
generated from the implementation, never maintained beside it.* Hand-written method docs
drift; a documented default that silently changed two releases ago destroys exactly the
credibility the document was written to establish.

### What a card is

JSON at `<module>.card.json`, next to `<module>.rs`. Colocation is the point: a card in a
separate `docs/` tree drifts from its implementation, whereas here moving or deleting a
method moves or deletes its card, and a `git mv` without the card is a build failure.
(JSON is used rather than TOML because `serde_json` is already a workspace dependency
and no TOML parser is, and every added dependency has to be argued for. The field set
would be identical either way.)

The schema id is `qemicore.method-card/1`, bumped whenever a required field is added so
half-migrated cards fail loudly instead of parsing as "complete". Every struct is
`#[serde(deny_unknown_fields)]`, so a misspelled field is a failure rather than a
silently ignored section.

Required sections:

| Section | Contents |
|---|---|
| `identity` | name, aliases, `module_path`, `entry_points`, `version_introduced`, `phase` (0–3) |
| `theory` | `algorithm` (the specific variant), `equations` (LaTeX, each with a `cites` key), `equation_source` |
| `citations` | `key`, `reference`, `covers` — what claim or implementation choice each reference backs |
| `parameters` | per threshold/cutoff/default: `name`, `summary`, `default`, `units`, `allowed_range`, `effect`, and a `code` reference `{file, literal}` |
| `conventions` | `units`, `signs`, `orbital_phase_and_ordering`, `normalization`, `frozen_core` |
| `error_term` | `budget_terms`, `estimation` |
| `validity` | `domain`, `limitations`, `failure_modes` |
| `scaling` | `formal_time`, `formal_memory`, `measured` |
| `validation` | `tests`, `benchmark_sets`, `deviations` |
| `reference_deviations` | where behaviour differs from PySCF/ORCA/Gaussian, and why |

Four fields — `scaling.measured`, `validation.benchmark_sets`, `validation.deviations`,
`reference_deviations` — are typed `Stated<T>`, which accepts either an answer or
`{"not_yet": "…"}`. The design note is worth quoting: "we have not measured this" is
*content*, and it is what a reviewer needs; allowing the field to be omitted instead
would make an unmeasured card indistinguishable from a card whose author forgot the
field.

### How methods are discovered

By walking the workspace members read out of the root `Cargo.toml`, never from a list
inside `card-check` — a list would have to be edited by the same person who forgot to
write the card. A `.rs` file under a member's `src/` is a **method module** when, **at
column zero**, it implements one of `METHOD_TRAITS` (`Functional`, `FockContribution`,
`IntegralEngine`, `BlockEncoding`, `QecScheme`, `ErrorEstimator`), or defines one of
`METHOD_FUNCTIONS` (`run`, `run_with` and the other entry-point names listed in
`tools/card-check/src/lib.rs`), or sits at a module path named in
`MODULE_METHOD_FUNCTIONS` and defines one of the functions registered for that path.
The third route exists for a method whose entry point is an ordinary English word:
`fit` is a method in `qemicore_ints::df` and nowhere else, so registering the bare name
would demand a card from every unrelated module that fits something. Pivoted Cholesky
(`qemicore_ints::cholesky`), density fitting (`qemicore_ints::df`) and the fitted
Coulomb/exchange builds (`qemicore_ints::rij`) are discovered this way.

Column zero is the whole discrimination: `contribution.rs` implements `FockContribution`
for a throwaway `Null` type *inside a test function*, and a test fixture is not a method.
Indentation is the available signal and it is the correct one — a real method is never
declared inside a function body.

The header states the trade honestly: a method family arriving with a new trait (Phase
1's coupled cluster, say) is not detected until its trait is added to `METHOD_TRAITS`, so
**that list is what review has to watch**. The alternative — an opt-in marker per module
— puts the burden on the author who already forgot the card, and so gates nothing.

### The gate: what fails the build

Three classes of check, all blocking (the tool exits with `QError::exit_code`, i.e. `2`
for `INVALID_INPUT`, and prints every problem at once):

1. **Coverage, both directions.** A method module without a card fails. A card without a
   method — the module was renamed or no longer exposes an entry point — also fails: "a
   card describing nothing is how a manual acquires a section for a method that no longer
   exists."
2. **Completeness.** Every required field present and carrying an answer. Prose fields
   must reach `MIN_PROSE_CHARS = 24` — roughly four words, "short enough that no honest
   sentence trips it, long enough that a placeholder does". A `not_yet` reading `"TODO"`
   fails. An empty `parameters` list fails, because every method here has at least one
   threshold and a card claiming none is a card nobody filled in. `phase > 3` fails.
3. **The four drift checks** (`check_against_code`):
   - `identity.module_path` is **recomputed** from the file's location
     (`crates/qemicore-ints/src/backend/native/rys.rs` →
     `qemicore_ints::backend::native::rys`) and compared.
   - `identity.entry_points` must **equal** the set discovered in the source — a fifth
     functional added to `pbe.rs` fails the build until the card describes it, and a
     listed entry point the source no longer defines fails too.
   - Every `parameters[].default` must appear **inside** the `parameters[].code.literal`
     snippet, **and** that snippet must appear verbatim in the file it names. This is the
     check the gate exists for: a card claiming the SCF convergence default is
     `1e-8` fails the moment `crates/qemicore-scf/src/driver.rs` says anything else,
     because the value is read from the code rather than restated beside it.
   - Every equation's `cites` must resolve to a `key` this card defines, and duplicate
     citation keys fail.

The snippet check is textual, with a known cost that is accepted deliberately:
**reformatting the line breaks the binding and fails the gate**. That is the intended
direction of failure — a false alarm costs a one-line card edit, while the alternative
(parsing Rust to evaluate a constant) is a compiler this repository does not need.

`card-check`'s own test module runs the gate against the real workspace
(`the_workspace_passes_the_gate`, asserting at least 9 method modules) and exercises
every failure path against a scratch workspace, including a live instance of the drift
check — `the_rhf_card_tracks_the_scf_convergence_default` — with a negative control
asserting that `convergence: 1e-7,` is *not* in `driver.rs`, so the assertions cannot
pass for anything.

### The cards in the tree

451 today, every one under `crates/`. The first ten written were:

```
crates/qemicore-scf/src/rhf.card.json
crates/qemicore-scf/src/uhf.card.json
crates/qemicore-scf/src/rohf.card.json
crates/qemicore-ints/src/backend/native/mcmurchie_davidson.card.json
crates/qemicore-ints/src/backend/native/s_only.card.json
crates/qemicore-dft/src/contribution.card.json
crates/qemicore-dft/src/functional/lda.card.json
crates/qemicore-dft/src/functional/pbe.card.json
crates/qemicore-dft/src/functional/b3lyp.card.json
crates/qemicore-dft/src/functional/mixture.card.json
```

**The cards plus the gate are the machine-readable path that is intended to
replace this manual.** They already carry the parameters, conventions, validity domains,
error-budget terms, scaling statements and reference deviations that
[The foundation layer](05-foundation.md) through [Density-functional theory](13-dft.md) restate by hand.

### What a card looks like in practice

From `rhf.card.json`, the parameter block that the gate binds to `driver.rs`:

| Parameter | Default | Units | Code reference |
|---|---|---|---|
| `convergence` | `1e-8` | Frobenius norm of $FPS-SPF$ | `driver.rs`: `convergence: 1e-8,` |
| `max_iterations` | `60` | iterations | `driver.rs`: `max_iterations: 60,` |
| `linear_dependency_threshold` | `1e-7` | overlap eigenvalue | `driver.rs`: `linear_dependency_threshold: 1e-7,` |
| `diis_space` | `8` | vectors | `driver.rs`: `diis_space: 8,` |
| `guess` | `Sad` | enum | `guess/mod.rs`: `#[default]\n    Sad,` |
| `level_shift` | `0.0` | Hartree | `driver.rs`: `level_shift: 0.0,` |
| `second_order.stall_iterations` | `8` | iterations | `soscf.rs`: `stall_iterations: 8,` |
| `second_order.max_micro` | `20` | microiterations | `soscf.rs`: `max_micro: 20,` |
| `second_order.initial_trust` | `0.4` | radians | `soscf.rs`: `initial_trust: 0.4,` |
| `stability.threshold` | `1e-6` | Hartree/rad² | `stability.rs`: `pub const DEFAULT_THRESHOLD: f64 = 1e-6;` |
| `stability.follow_step` | `0.2` | radians | `stability.rs`: `follow_step: 0.2,` |
| `screening.threshold` | `1e-12` | Hartree | `ints/src/engine.rs`: `Self { threshold: 1e-12 }` |

The card has since gained `fock`, `second_order.projection_window` and three
`soft_modes` parameters. Every one of these but `screening.threshold` is
settable through the job's `engine` block and is covered by the run id
([Reproducibility: what the run id covers](03-running.md#reproducibility-what-the-run-id-covers)); a job that sets none
gets all of them at their defaults.

### What is generated from the cards

`tools/manual-gen` renders `doc/method-reference.md` from the cards: identity,
algorithm, equations, conventions, parameters with their gate-checked defaults,
bound claims, validity, cost, validation status and references, for every module
`card-check` discovers. The `manual` workflow runs `cargo run -p manual-gen --
--check`, which fails when a card has changed and the committed reference has
not been regenerated.

Until this was written the workflow ran the stub, which printed one line and
exited 0 — so CI reported a passing documentation build for a program that did
nothing. The intended end state is a theory
manual, a user manual, a validation report and result-to-manual traceability, all
generated from the cards plus live CI results, rendered to HTML and PDF and versioned
with the release. **This document is a hand-written interim artifact standing in for
that generator, and it is exactly the thing that must not exist in the long
run.** The cards are already the machine-readable source; the renderer is not written.

The consequences are visible inside the cards themselves. Most `validation.deviations`
fields (267 of the 451) are a `not_yet` saying so — the RHF card's reads: "No live CI feed exists yet … the
actual deviations are not recorded anywhere a reader could inspect."

### CI workflows

| Workflow | Runs |
|---|---|
| `ci.yml` | A lint job: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets` and `cargo doc --workspace --no-deps` with warnings denied, on Ubuntu. A test job: the `layering` test and the unit tests of the crates below the numerical kernels — `cargo test --workspace` does not fit a hosted runner (about twelve hours optimised) and stays a gate run locally before a release. `cargo check --workspace --all-targets` on macOS **and Windows** (all three are release targets, because Qemica spawns the engine as a subprocess). A job that checks `--no-default-features` and `--all-features`, enforcing the rule that features may change *performance*, never *numbers*. A job that builds and tests the Python bindings. `RUSTFLAGS: -D warnings`. |
| `determinism.yml` | The bitwise gate, twice: normally and under CPU contention. |
| `golden.yml` | Nine golden test binaries by name, in release (`golden`, `golden_open_shell`, `golden_polyatomic`, `golden_third_row`, `golden_pople`, `golden_spherical`, `golden_mp2`, `golden_cbs`, `basis_sets`), then the `#[ignore]`d expensive anchors, plus a step that counts what actually ran and fails below 33 — a gate that once went green on zero tests now cannot do so silently. |
| `manual.yml` | `card-check`, then `manual-gen -- --check`, `qemicore codes --check doc/error-codes.json` and `py-models-gen -- --check`. |
| `agent.yml` | The served-interface tests (`agent_conformance`, `guardrails`, `agent_surface`, `serve`), `qemicore manual --check doc/qemicore-manual.json`, and the `surface-bench` baseline. |
| `replay.yml` | The archived time-capsule sample replays bitwise (`time_capsule`), on macOS and Ubuntu, with a step refusing a vacuous run. |
| `release.yml` | Builds, checks and packages the binary for the three platforms with an SBOM; no release has been cut with it yet. |
| `license-audit.yml` | `cargo-deny check licenses bans sources advisories`. The allowlist *is* the policy: GPL in any form and any proprietary component on a required path are refusals, not warnings. |

> **The `golden` workflow used to run nothing.** Its original filter —
> `-- --ignored golden` — intersected "only `#[ignore]`d tests" with "names containing
> golden", and both sets were empty, so the release-mode numerical gate was green from
> its first run while executing zero tests. It now names the golden test binaries
> explicitly (three and 13 assertions when it was fixed, nine binaries today), and a
> second step counts what passed and fails below a floor (ten then, 33 today),
> so a filter regression back to green-by-vacancy is itself a failure. Kept here because
> it is the instructive kind of CI bug: nothing was red, and only reading the run log
> would ever have shown it.

## Known inconsistencies, conflicts and open items

### Known inconsistencies in the shipped build

Recorded here because an auditor will otherwise find them the hard way. Each is a
statement the code makes about itself that the code does not honour.

1. **`report.md` points at a command that does not exist.**
   `report/markdown.rs::render_failure` writes ``Replay: `qemicore rerun <id>` `` into
   every failure report. No `rerun` command exists: it falls through to the
   unknown-command branch and exits 2 (`qemicore record` and `replay` are the
   replay route). For most failures the id is the literal `unknown` anyway.
2. ~~**A `fail` result file cannot be read back by Qemicore's own parser.**~~
   Closed: NaN energies still serialize to `null`, and `Energies` reads `null`
   back as NaN (`nan_on_null` in `schema/result.rs`, with a test that a failure
   document parses). [Failure results](03-running.md#failure-results)
3. **`qemicore help` under-reports the short aliases** — `-r`/`-o` are accepted
   but not listed. (`--stability` and `--grid` are now documented, along with
   which flags enter the run id; the original form of this item covered those
   too.)
4. **The unsupported-functional hint is incomplete.** It lists the named
   functionals (*"available: SVWN, PBE, PBE0, B3LYP, B3LYP-G, BLYP, SCAN, …"*),
   but the match arms also accept `PW92`, `LDA` and `LSDA`.
5. ~~**`stability.rs`'s module header contradicts its own contents**~~ — it
   claimed real rotations only, while `Classes::default()` enables complex and
   spin-flip and the CLI has remedy text for both. Closed: the header was
   rewritten (C8 below).
   [Stability settings and thresholds](12-stability.md#stability-settings-and-thresholds)
6. **`plan.level` loses the SCF flavour on a DFT run.** With a functional present the
   level string is `"{functional}/{basis}"`, so an RKS and a UKS calculation of the same
   molecule at the same functional record an identical level of theory. Without a
   functional it is `"RHF/STO-3G"` and the flavour is visible.
7. ~~**`Ctx::with_memory_limit` mints a fresh `CancelToken`.**~~ Closed by the
   audit pass: the token sits behind its own `Arc` and is carried through, with
   both directions asserted by test.
8. ~~**The RHF card's orbital-phase claim is wrong about the code**~~ — `fix_phase` does
   canonicalize. Closed: the card was corrected (C7 below).
   [`diagonalize` and `diagonalize_shifted`](11-scf.md#diagonalize-and-diagonalize_shifted)
9. ~~**`validate.rs`'s module doc says the CLI calls it. It does not.**~~
   Closed: the checks run on every job from `qemicore-workflow`'s `execute.rs`,
   and the module doc names that caller.
   [Advisory geometry checks](06-molecules-and-basis.md#advisory-geometry-checks)
10. ~~**`ordering.rs`'s claim that only s functions are used is out of
    date.**~~ Closed: the module note now states the Cartesian-everywhere reality
    and names the spherical-harmonics gap explicitly, keeping the original as an
    example of prose outliving code.
11. **The old `contraction.rs` placeholder has been replaced.** General-`l`
    normalization remains in `shell.rs`; `contraction.rs` now implements explicit
    primitive expansion and AO mappings. [AO ordering](06-molecules-and-basis.md#ao-ordering)
12. **`workspace.rs`'s claim that "large arrays are allocated through here" describes
    intent, not state.** [`workspace.rs` — the budgeted allocation guard](05-foundation.md#workspacers--the-budgeted-allocation-guard)
13. **The engine/determinism strings in `about` and `run_info` are literals, not derived
    values.** [The command surface](03-running.md#the-command-surface)
14. ~~**The `golden` CI workflow's filter selects no tests.**~~ Closed: the workflow names the golden test binaries and refuses a vacuous run.
    [CI workflows](#ci-workflows)
15. **The report's headline uncertainty is printed as `±{:.3} kcal/mol`**, so the default
    numeric term (1e-8 Ha ≈ 6.3e-6 kcal/mol) renders as `**±0.000 kcal/mol**`.
    [The Markdown report](03-running.md#the-markdown-report)
16. ~~**`JobSpec::params` is hashed but never read**, so it perturbs identity without
    perturbing numbers.~~ Closed: a non-empty `params` is refused, because the
    identity defect was the smaller half — the request was being discarded.
    [Reproducibility: what the run id covers](03-running.md#reproducibility-what-the-run-id-covers)
17. **The Boys upward-recursion safety margin is a coupling between constants in two
    files, and nothing enforces it.** [The ladder: direction of recursion](09-integrals.md#the-ladder-direction-of-recursion)
18. ~~**`eri_dense`'s Schwarz-bound pass cannot be cancelled.**~~ Closed by the
    audit pass — parallel over pairs, deterministic writeback, cancellation
    checked. [Cancellation granularity](09-integrals.md#cancellation-granularity)
19. ~~**The banned determinism constructs are not lint-enforced.**~~ Closed
    earlier on this branch: `clippy.toml` denies the work-stealing rayon
    reductions via `disallowed-methods`, verified by writing the violation and
    watching it fail to compile. [How the CI gate tests it](05-foundation.md#how-the-ci-gate-tests-it)

### Doc-versus-code disagreements, and how each was settled

Every item below is a place where a *source* comment, doc string or card disagreed with
the code beside it. **All nine are now settled and the source is fixed**; the table is
kept because the failures are instructive — each one passed every gate the project had at
the time. Prose is not checked by the compiler.

**Since then the gate has been extended to check it.** A card now carries a `claims`
section binding prose to predicates over the source — `present`, `absent`, and `within`
(a literal inside a named function body) — and the build fails when one stops holding,
naming the sentence to rewrite. Fifteen claims were bound across the ten cards of the
time (1,891 across 451 cards today); four of
the nine disagreements below would have been caught by it. See [The gate: what fails the build](#the-gate-what-fails-the-build).

The limit is worth stating: the predicates are textual, so they establish that a pattern
is present or absent, not that a claim is true. They catch exactly one failure mode — the
code moved and the prose did not — which is the mode all nine belonged to.

The pattern is worth naming: every one of these was a true statement that stopped being
true when the code moved underneath it. That is the argument for generating
method documentation rather than maintaining it, and it is why this manual carries the
warning it does.

| # | Disagreement | Where | Status |
|---|---|---|---|
| C1 | **`Reservation` usage.** `mcmurchie_davidson.rs:653-655` and `s_only.rs:226-228` claim "`rhf::run` holds the matching `Reservation` for the span the array is actually live." | [`workspace.rs` — the budgeted allocation guard](05-foundation.md#workspacers--the-budgeted-allocation-guard), [Memory limits](03-running.md#memory-limits) | **Settled: the comments are wrong.** `Reservation` has no caller anywhere outside its own two unit tests; `rhf.rs` contains none. Both ERI call sites use the non-reserving `Matrix::zeros_budgeted` / `ctx.memory().check`. Fix the two comments. |
| C2 | **`sqrt_inv_sym` naming.** The function was named and documented as *symmetric/Löwdin* orthogonalization; what it forms is $U d^{-1/2}$, which is *canonical*. The RHF card went further and claimed the symmetric form had been chosen *over* the canonical one — the exact reverse. | [`linalg.rs` — eigensolver, orthogonalizer, matrix exponential](05-foundation.md#linalgrs--eigensolver-orthogonalizer-matrix-exponential), [Orthogonalization and the linear-dependency cut](11-scf.md#orthogonalization-and-the-linear-dependency-cut) | **Fixed** in `linalg.rs`, `driver.rs` and `rhf.card.json`. No computed quantity changed. The distinction is real rather than pedantic: dropping linear dependencies makes $X$ rectangular ($n_{bf} \times m$, $m < n_{bf}$), which Löwdin's square form cannot represent — so canonical is not merely what the code does, it is what the code *must* do. |
| C3 | **d-function integral coverage.** | [Validity domain](09-integrals.md#validity-domain), [Per-component normalization — the d-function factor](13-dft.md#per-component-normalization--the-d-function-factor) | **Settled.** No test inside `qemicore-ints` goes above $l = 1$. Exactly one test in the workspace exercises `MdEngine` at $l = 2$ — `basis_eval.rs::the_numerical_overlap_matches_the_analytic_one_for_d_functions`, **overlap only**, worst deviation 2.4e-7. Kinetic, nuclear attraction and every ERI at $l \ge 2$ were untested when this was settled; total energies at $l \ge 2$ have since been checked against other codes (the NWChem `6-31G*` water fixture, and a psi4 BH/cc-pVQZ fixture with spherical d, f and g in `golden_spherical.rs`). |
| C4 | **`qemicore-tensor` feature count.** | [Backends and unimplemented modules in `qemicore-tensor`](05-foundation.md#backends-and-unimplemented-modules-in-qemicore-tensor) | **Settled.** The `[features]` table has four keys — `default = ["faer"]`, `faer`, `openblas`, `cuda` — of which three are backends. |
| C5 | **Stretched-water stability fixture geometry.** `stability.rs`'s module note gives O–H = 2.5 Å; the regression test uses `water(2.7)`, i.e. O–H ≈ 2.586 Å. | [What convergence does not tell you](12-stability.md#what-convergence-does-not-tell-you) | **Settled: neither.** Measured against the release binary at this commit, 2.500 Å gives −74.27263565 in 10 iterations and 2.586 Å gives −74.28090605 in 25. The quoted −74.27479266 in 7 iterations predates the SAD guess and is historical. |
| C6 | **`ContentHash::short()` width.** The doc comment said "the first 16 hex characters in reports"; the code returns 8, and every observed `run.id` is 8. | [`hash.rs` — content hashing](05-foundation.md#hashrs--content-hashing) | **Fixed:** the doc comment now says 8 and links `short()`. The code was right. |
| C7 | **RHF card orbital-phase claim vs `fix_phase`.** The card said phases are "deliberately not canonicalized" and that any phase-dependent property is therefore wrong. | [`diagonalize` and `diagonalize_shifted`](11-scf.md#diagonalize-and-diagonalize_shifted) | **Fixed.** `eigh` applies `fix_phase` to every eigenvector and gives degenerate subspaces a deterministic basis, so the real guarantee is *stronger* than the card claimed — the card was discouraging a use that is actually supported. |
| C8 | **`stability.rs` module header vs `Classes::default()`.** The header declared "real orbital rotations only" and that complex and GHF instabilities were out of scope; three of the four classes had been added since it was written. | [Stability settings and thresholds](12-stability.md#stability-settings-and-thresholds) | **Fixed.** The header now names all four classes, states that only a real instability can be *followed*, and records what genuinely remains uncovered (two-component and relativistic instabilities, and any DFT solution). Its stale eight-figure stretched-water energy was removed rather than updated, pointing at the test that pins the current values instead — a hardcoded number in prose is how the drift starts. |
| C9 | **Two different "practical ceilings" for the dense ERI array.** Both figures are arithmetically correct ($100^4\times8 = 800$ MB; $4\ \text{GiB}/8 \approx 152^4$) but were quoted with the same words — "the practical size limit". | [What is deliberately left unoptimised](09-integrals.md#what-is-deliberately-left-unoptimised), [Validity domain and known limits](11-scf.md#validity-domain-and-known-limits), [Memory limits](03-running.md#memory-limits) | **Fixed** by naming what each one bounds. **~150 basis functions** is the *hard* ceiling at the 4 GiB default: above it the allocation is refused with `MEMORY_EXCEEDED`. **~100 functions (800 MB)** is where the $O(n^4)$ *build time* stops being pleasant. A 140-function job fits the budget and will still be slow, and both sites now say so. |

### The first audit, and what happened to its findings

An eight-reviewer audit of the whole workspace (2026-08-13, commit `c207e2f`)
produced 72 findings; every critical/high claim was then handed to an independent
verifier instructed to refute it. The full report with per-finding evidence lives
outside the tree; the disposition, because a ledger nobody can audit is prose:

| Tier | Count | Outcome |
|---|---|---|
| Confirmed (critical/high) | 7 | all fixed, each with a regression test and a negative control |
| Medium | 19 | 17 fixed; 1 refuted on measurement (the DIIS pivot floor — [Doc-versus-code disagreements, and how each was settled](#doc-versus-code-disagreements-and-how-each-was-settled)'s lesson applied in reverse: the bordered matrix makes the absolute floor scale-correct); 1 duplicate of a confirmed finding |
| Low | 43 | ~36 fixed; 2 refuted (Jacobi "silent" non-convergence errors loudly; repeated CLI flags are documented last-wins); 1 deferred with a **pinned test** (the i64/u64 hash collision, unreachable by any valid document pair, scheduled for the next `HASH_VERSION` bump — the pin inverts when it is fixed properly); 2 recorded as designed (the PBE gradient-cutoff band; aufbau HOMO/LUMO relabeling of deliberately non-aufbau solutions) |

Three disciplines from the fix pass worth keeping:

- **Bitwise means proved, not argued.** Every performance fix in a numeric kernel
  (the paired ERI sweep, the J-only sweep, the xc loop interchange, parallel
  basis evaluation) was A/B'd against the pre-change binary across nine
  method/system jobs — HF through B3LYP, closed and open shell — and every
  energy agreed to the bit. The two deliberate behaviour changes (the projection
  fencepost, the follow restart) were shown to re-route no pinned system.
- **A refutation is a deliverable.** Four findings died under verification and
  their post-mortems are written where the next auditor will look first, because
  the plausible-but-wrong claim recurs and the trace is what stops it.
- **The gates audited the auditors.** card-check's claim predicates fired twice
  on this branch's own refactors, and the existing indented-impls test caught a
  regression in the discovery rewrite within minutes of it being introduced.

### Opening the basis gate, and the two things it turned up

The correlated-method work — MP2, active spaces, CBS extrapolation, the
basis-incompleteness term of the error budget — is meaningless in a minimal basis
on ten elements, so its first step was widening that. Elements now
run H–Ar, and four Cartesian Pople sets are vendored from the Basis Set Exchange
through `tools/basis-vendor`, hash-verified on every load.

Two findings came out of it, and both are the same shape: **a rounding nobody
would notice, sitting just at the edge of a plausible tolerance.**

**The inline table was rounded.** `data/basis/manifest.toml` had written down what
a real BSE retrieval would mean before anyone attempted one — *"Re-vendoring
STO-3G from BSE should reproduce the same numbers; if it does not, the discrepancy
is the finding"* — and it did not. The original inline literals are a rounded copy
of the published data, unevenly, from nine significant figures down to six, worst
relative deviation `4.6e-7`. Golden energies moved by `1e-10` to `1.4e-6` Ha when
the vendored data replaced them: every one inside an existing tolerance, not one
large enough for a test to have complained.

**And so was PySCF's.** Cross-checking the new third-row atoms turned up the same
defect independently in another code: its bundled STO-3G stores magnesium's
outermost exponent to five significant figures where BSE gives ten, moving that
atom by `6.4e-7` Ha. Two mature codebases, the same silent rounding of the same
table, both landing right where a reasonable tolerance would hide them.

Three things were done differently as a result:

- **The two-source check survived, at a stated precision.** The inline table is
  kept — not as a fallback, which would answer with the rounded numbers exactly
  when the vendored file went missing, but as the second independent
  transcription that makes the cross-check mean something. A file verified only
  against its own hash is self-consistent by construction.
- **A near-miss got its own test.** The known difference is pinned separately
  from the tolerance, so re-transcribing the inline table at full precision fails
  loudly with instructions rather than quietly making the tolerance vacuous.
- **An instruction was reversed rather than amended.** The manifest used to tell
  converter authors that Cartesian-versus-spherical "belongs to the integral
  layer, do not try to encode it here". That is wrong in the dangerous direction:
  only the source knows which convention a set's coefficients were fitted for, and
  anyone who had followed it would have vendored cc-pVDZ, watched it load and
  converge, and got an energy *below* every published reference with nothing to
  say why. The `.qbas` format now records it and the library refuses what it
  cannot honour.

A fourth thing is worth recording because it was a false alarm and the trace is
the deliverable. Comparing water against an independent PySCF run showed the code
`+2.3e-5` Ha high — growing with basis size, always variationally above, a
convincing shape for a convergence or screening bug. It was the geometry:
`0.9572 Å, 104.52°` in the comparison against `0.95778 Å, 104.48°` in the run
being compared, worth `+2.2e-5` Ha at this molecule's gradients. Half a
milliangstrom. The lesson is now load-bearing in `golden_pople.rs`: two of its
four fixtures give Cartesians in Bohr precisely so that no unit conversion and no
four-figure internal coordinate stands between the reference and the engine.

### Known limitations and open items

> This list was written for the first build and is kept as that record;
> most of its scope items have since been lifted. What runs today, and what
> is refused, is [What the engine computes](02-capabilities.md), [What is not implemented](01-orientation.md#what-is-not-implemented),
> the later chapters of [this manual](../qemicore-manual.md) and `qemicore capabilities`.

**Scope of what can be computed**

The original scope list that stood here (single-point energies only, Hartree–Fock
and a handful of functionals, four Pople sets, no correlated methods, no quantum stack)
is superseded: what is absent today is in [Orientation](01-orientation.md), and
what runs is in [Capabilities](02-capabilities.md). One of its items is kept:

- Cartesian and spherical angular functions, decided by the basis file's
  `harmonic` key, which is inside its content hash. Mixed 6d/5f within one set is
  real in the wild and not representable here.

**Scope of what has been validated**

- Most golden numbers are single atoms or 2–5 atom molecules. Every basis set is
  covered by at least one external reference, and every element from H to Ar has a
  literature or cross-code anchor.
- One benchmark set is vendored: W4-11 (`data/benchmarks/w4-11.json`), against
  which the accuracy contract's top rung is calibrated
  ([The accuracy contract](21-accuracy-contract.md)). GMTKN55, MOR41 and ROST61
  are not vendored;
  `data/benchmarks/manifest.toml` records the redistribution rule, and
  `calibrate ingest-set` measures a set its holder supplies as a local file.
- ~~No systematic comparison against PySCF, ORCA or Gaussian has been run.~~
  Partly closed: water is now checked against committed regression fixtures from
  **psi4, NWChem and pyscf**, agreeing to `7e-9` Ha
  ([Validated against a published number](#validated-against-a-published-number)). That is four codes on one
  molecule, not a systematic sweep, but it is no longer nothing — and it settled a
  question the STO-3G comparisons could not, namely whether the Cartesian `6d`
  convention is being applied as `6-31G*` defines it. Two settings are
  known in advance to be places where codes differ: the default initial guess (SAD here,
  and the guess selects which SCF solution is found) and the linear-dependency threshold
  (1e-7 here), which changes the dimension of the variational space. Later
  capabilities are validated against PySCF fixtures recorded once and committed;
  no test runs Python.
- Cost is measured by `tools/perf-bench`.
- CO, N₂, the three DFT water total energies and the SVWN chain energy are recorded as
  **unvalidated**; B3LYP is B3LYP-VWN5 and says so.
- ~~**No DFT energy has been compared with any other code**, and open-shell DFT has no
  end-to-end test.~~ Closed: Kohn–Sham energies are compared with committed PySCF
  fixtures (for example `tests/tests/def2_ecp_ks_jobs.rs`, `b97_family_jobs.rs`),
  and `tests/tests/dft_open_shell.rs` is the open-shell test.
- $l \ge 2$ integral recurrences were nearly unverified in the first build (one overlap test
  at $l = 2$, to 2.4e-7); total energies with d, f and g functions are now checked
  against other codes (see C3 above).
- ~~The determinism gate tests the reduction primitive, not a full SCF under two
  thread counts.~~ Closed: `tests/determinism.rs` now runs a full PBE/STO-3G
  calculation bitwise across 1/2/3/8 threads.

**Operational gaps**

- ~~**The run id does not cover the SCF settings.**~~ Closed: every `ScfSettings`
  field, the DFT grid and the second-order and stability sub-blocks are settable
  through `engine` and are resolved and hashed. `--memory-gib` is excluded on
  purpose, as a resource constraint rather than a description of the calculation.
  `Screening::threshold` remains fixed — it is not carried on `ScfSettings`
  ([Reproducibility: what the run id covers](03-running.md#reproducibility-what-the-run-id-covers)).
- ~~A failure result file cannot be parsed by `CalcResult::from_json`.~~ Closed
  (item 2 above).
- `qemicore rerun` is printed but does not exist. Replay records are written by
  `qemicore record`, and adaptive decisions are recorded in the result's
  `decisions`; a unified provenance log is not written.
- Progress is emitted only from the SCF loop and never carries `fraction`; the integral
  phase, which dominates the wall time, is silent.
- ~~`--stability` is missing from `qemicore help`.~~ Closed: it is listed.
- ~~The `golden` CI workflow's filter selects no tests.~~ Closed; the workflow now counts what ran and fails below a floor of assertions (33 today).
- ~~Python bindings (`bindings/qemicore-py`) are a stub.~~ Closed:
  a PyO3 module with a generated typed layer ([The Python package and its typed models](03-running.md#the-python-package-and-its-typed-models)),
  still excluded from the default workspace build. No offline oracle runner exists (`tools/golden-gen` was a README-only
  placeholder and is gone); `tools/calibrate` is real and
  writes the vendored calibration the accuracy contract reads.
- **`tools/manual-gen` generates the per-method reference (`doc/method-reference.md`,
  gated in CI) but not the user manual or the validation report —
  which is why you are reading this file.** Those two need the job schema and a
  benchmark feed respectively. The job schema is now machine-readable
  (`qemicore manual --json`, held to `doc/qemicore-manual.json` in CI); the
  benchmark feed is not, and generating the validation report from what exists
  would mean inventing the content.
