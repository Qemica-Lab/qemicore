# The foundation layer

This chapter describes the two bottom crates of the workspace,
`qemicore-common` and `qemicore-tensor`, and the determinism contract they
exist to keep. It is reference material for someone reading or extending the
code; nothing here is a job key. To run a calculation start with
[Running calculations](03-running.md); the integrals built on these crates are
in [Gaussian integrals](09-integrals.md).

`qemicore-common` and `qemicore-tensor` are the two bottom crates of the
workspace. `qemicore-common` contains no chemistry and no numerics — it holds the
execution context, the error taxonomy, the content-hash construction, the
serialized job/result schemas, the unit newtypes and the Markdown report
renderer. `qemicore-tensor` holds dense matrices, the deterministic reduction
primitives, the symmetric eigensolvers, and the budgeted-allocation guard. Nothing else
in the workspace is permitted to touch BLAS or CUDA
(`crates/qemicore-tensor/src/lib.rs`). The layering that puts `tensor` above
`common` rather than beside it is [Architecture and the layering rule](01-orientation.md#architecture-and-the-layering-rule).

**Contents**

- [`qemicore-common`](#qemicore-common)
  - [`ctx.rs` — the execution context](#ctxrs--the-execution-context)
  - [`error.rs` — the error taxonomy](#errorrs--the-error-taxonomy)
  - [`hash.rs` — content hashing](#hashrs--content-hashing)
  - [`units.rs` — atomic units internally](#unitsrs--atomic-units-internally)
  - [`schema/` — the serialized contract](#schema--the-serialized-contract)
  - [`report/markdown.rs` — the human artifact](#reportmarkdownrs--the-human-artifact)
  - [Unimplemented modules in `qemicore-common`](#unimplemented-modules-in-qemicore-common)
- [`qemicore-tensor`](#qemicore-tensor)
  - [`dense.rs` — the column-major `Matrix`](#densers--the-column-major-matrix)
  - [`reduce.rs` — the deterministic reduction](#reducers--the-deterministic-reduction)
  - [`linalg.rs` — eigensolver, orthogonalizer, matrix exponential](#linalgrs--eigensolver-orthogonalizer-matrix-exponential)
  - [`workspace.rs` — the budgeted allocation guard](#workspacers--the-budgeted-allocation-guard)
  - [Backends and unimplemented modules in `qemicore-tensor`](#backends-and-unimplemented-modules-in-qemicore-tensor)
- [The determinism contract](#the-determinism-contract)
  - [What is guaranteed](#what-is-guaranteed)
  - [The banned constructs](#the-banned-constructs)
  - [What is *not* guaranteed](#what-is-not-guaranteed)
  - [How the CI gate tests it](#how-the-ci-gate-tests-it)
- [Limitations of the foundation layer](#limitations-of-the-foundation-layer)

## `qemicore-common`

### `ctx.rs` — the execution context

`Ctx` is passed by reference into every long-running entry point. The module doc is
explicit that this exists from commit 1 *because the signature is what is expensive
to add later*: retrofitting `ctx: &Ctx` onto two hundred call sites is a change
nobody schedules, so the features get bolted on as process globals instead, and a
global provenance log is incompatible with running two molecules concurrently in
one process.

`Ctx` is a three-field handle — `Arc<CtxInner>`, `Arc<dyn ProgressSink>`, and
`Arc<str>` scope — so cloning is cheap and clones share cancellation and budget
state.

**Defaults from `Ctx::new()`:**

| field | default | set by |
|---|---|---|
| memory budget | `MemoryBudget::unlimited()` = `u64::MAX` bytes | `Ctx::with_memory_limit` |
| progress sink | `NullProgress` (discards everything) | `Ctx::with_progress` |
| seed | `0` | `Ctx::with_seed` |
| determinism tier | `DeterminismTier::Strong` | *no builder exists* |
| scope | `"root"` | `Ctx::child` |

The CLI overrides the budget; see [Memory limits](03-running.md#memory-limits) for the operational
side.

**Scopes.** `ctx.child("scf").child("diis")` produces the scope path `root/scf/diis`,
which is the `stage` field carried by `QError::Cancelled` and
`QError::ScfNoConvergence`. Errors therefore carry their location without any call
site restating it.

**Cancellation.** `CancelToken` is a single `AtomicBool` read and written with
`Ordering::Relaxed`. `cancel()` is idempotent and callable from any thread;
`ctx.check_cancelled()` returns `QError::Cancelled { stage }`. Cancellation is
*cooperative*, not pre-emptive, and the doc gives the determinism reason: "killing
work mid-reduction would leave partial accumulations whose visibility depends on
timing." Clones and children share one token, and
`cancellation_propagates_to_children` pins that.

**Memory budget.** `MemoryBudget::THRESHOLD = 1 << 20` (1 MiB) — allocations at or
above this must be accounted; smaller ones are ignored because tracking every small
vector costs more than it reveals. Two primitives, and the difference between them
is a bug the project already paid for:

- `check(bytes)` — asks whether the allocation *would* fit. Does not reserve. This
  is the correct primitive when the allocation is handed back to the caller,
  because the callee cannot know when it dies.
- `reserve(bytes)` / `release(bytes)` — a matched pair, for memory whose lifetime
  is a scope you control.

The doc comment on `check` records the failure that produced the split: an earlier
version reserved in the returning position, nothing ever released, and the counter
only climbed — "a numerical gradient, which runs `6N` SCF calculations in sequence,
would exhaust any finite budget after a handful of displacements despite never
holding more than one ERI array at a time."

`reserve` is a compare-exchange loop: of two threads racing at the ceiling exactly
one wins, and the counter can neither pass the limit nor wrap. (An earlier version
added first and rolled back — `fetch_add`, then `fetch_sub` — which both
double-refused at the ceiling and, for an overflowing request, let `used` wrap for
the window between the add and the rollback, during which a concurrent `check`
read a tiny total and over-admitted. The audit caught the wrap.) The unit test
`budget_rejects_over_limit_and_restores_on_failure` asserts that a failed
reservation leaves `used()` unchanged.

**Determinism tiers.** `DeterminismTier` has three variants:

| tier | meaning |
|---|---|
| `Strong` | resource-independent results; the default and the promise |
| `Recorded` | discrete, logged, bit-replayable choices (memory class fixes blocking) |
| `FastMath` | reduction ordering relaxed; opt-in, flagged in provenance, never default |

**As of this revision only `Strong` is reachable.** There is no builder that sets
`tier`, so `Ctx::tier()` always returns `Strong`; `Recorded` and `FastMath` are
declared but never constructed. The seed is set: `Ctx::with_seed` puts it on the
handle — beside the scope, not in the shared state, so the seeded handle draws
on the same memory budget and answers to the same cancellation token — and
`qemicore_workflow::execute` runs every job under `ctx.clone().with_seed(
spec.rng_seed)`: the document's seed, zero included, whatever the caller's
context carried, since the run id is taken over the document. `Ctx::seed()` is
read as the default seed of the stochastic paths — molecular dynamics in
`qemicore-opt`, the samplers of `qemicore-sim` and `qemicore-dist`, the DMRG
start in `qemicore-stateprep` and `qemicore-wannier` — each when its own
options name no seed; a deterministic job computes the same numbers whatever
the seed. The periodic, ECP, X2C and retained-interaction routes refuse a
non-zero `rng_seed` as before. The handle's size is pinned by a unit
test (40 bytes on a 64-bit target): `qemicore-resource` prices memory admission
from structs that hold a `Ctx`.

One mechanical point that follows from the implementation: `with_memory_limit`
rebuilds `CtxInner` with a new, independent budget but carries the
`CancelToken` forward, so a clone handed to a watcher thread before the call
still cancels the run after it. (An earlier version minted a **fresh** token
there, and a watcher holding an earlier clone could cancel a run that no longer
listened; the token now sits behind its own `Arc` for that reason.) The budget
is not carried: clones taken before the call keep accounting against the old
one, so the CLI still sets the limit during construction
(`Ctx::new().with_progress(...).with_memory_limit(...)`, then
`cancel::watch(&ctx, ...)`) — see [Memory limits](03-running.md#memory-limits). A workspace that
must be charged to its parent's budget is taken with `Ctx::reserve_memory`
(`ctx/budget.rs`) instead, which reserves the quota from the parent and
releases it when the last clone of the child is dropped.

**Progress.** `Progress { stage, iteration: Option<u64>, value: Option<f64>,
fraction: Option<f64> }`, emitted through a `ProgressSink` whose implementations
"must not block". The type is documented as explicitly ephemeral and
non-authoritative. The CLI renders these as JSONL ([The JSONL progress stream](03-running.md#the-jsonl-progress-stream));
tests use `NullProgress`.

### `error.rs` — the error taxonomy

The full code table, exit codes, structured fields and stability policy are
[The published error codes](03-running.md#the-published-error-codes), because they are a user-facing contract
rather than an implementation detail. The exit codes let a pipeline branch on
failure *class* without parsing anything; `tests/tests/cancellation.rs` asserts the
CLI exits `130` for SIGINT, SIGTERM *and* the portable `--cancel-file` path, and
that a result file with `status: "fail"`, `error.code: "CANCELLED"` is still
written in each case.

### `hash.rs` — content hashing

The content hash is the identity behind the result store, campaign deduplication,
the replay handle and the reproducibility claim. The module doc states the
asymmetry that drives every design choice here: "If it is unstable the cache
silently misses; if it is stable but wrong, the cache silently *hits* wrongly —
which is worse."

The construction is BLAKE3, versioned by the constant
`HASH_VERSION = "qemicore-blake3-v1"`. `content_hash(value, schema_version)` seeds
the hasher with

```
HASH_VERSION ‖ 0x00 ‖ schema_version ‖ 0x00 ‖ walk(serde_json::to_value(value))
```

so identical content under two schema versions cannot collide (test:
`schema_version_participates`).

The walk is over the `serde_json::Value` tree, **not** over serialized bytes, and
each node is prefixed with a one-byte type tag:

| node | emitted |
|---|---|
| `null` | `b"n"` |
| `bool` | `b"t"` / `b"f"` |
| number | `b"#"` then `i64`/`u64` little-endian if exact, else `canonical_f64` |
| string | `b"s"`, length as `u64` LE, then UTF-8 bytes |
| array | `b"["`, length as `u64` LE, then elements in order |
| object | `b"{"`, length as `u64` LE, then **keys sorted** (`sort_unstable`), each as length + bytes + value |

`canonical_f64(v)` returns `v.to_le_bytes()` after two normalizations: any NaN
collapses to the single canonical `f64::NAN` (payload bits are not meaningful), and
any value comparing equal to `0.0` collapses to `+0.0` (so `-0.0` and `0.0` are the
same geometry and the same identity).

Six traps and their closures, from the module's own table:

| trap | closure |
|---|---|
| `HashMap` iteration order | hashed structs use `BTreeMap` only |
| `f64` text formatting varies | hash the IEEE-754 bit pattern, never a string |
| `-0.0 != 0.0` bitwise but equal numerically | normalized to `+0.0` |
| NaN payload bits vary | normalized to one canonical NaN |
| struct field reordering | object keys sorted at hash time regardless of declaration order |
| schema drift | schema version hashed with the content |

Type collisions are closed separately by the tag bytes:
`different_types_do_not_collide` asserts distinct hashes across
`null, false, 0, "", [], {}, "0", [0]` — the tags exist precisely so a cache hit
cannot return a result computed for structurally different input.

**The bug that is worth reading the file for.** An earlier version hashed
`serde_json`'s serialized *bytes*. `canonical_f64` was written, unit-tested and
never called, so `-0.0` hashed differently from `0.0` while the isolated helper
tests all passed. The fix was to walk the tree; the durable part of the fix is the
pair of tests `negative_zero_normalizes_end_to_end` and
`nan_payloads_normalize_end_to_end`, which exercise the property *through*
`content_hash` rather than through the helper. The doc comment states the lesson:
"A helper that is unit-tested but unwired is worse than none — it reads as a closed
trap." (The NaN test also records an incidental fact worth knowing: `serde_json`
renders any non-finite float as `null`, so distinct NaNs normalize to each other
before `canonical_f64` ever sees them. That same behaviour is what breaks
round-tripping a failure result — [Failure results](03-running.md#failure-results).)

`ContentHash` renders as 64 hex characters via `to_hex()`; `short()` returns the
**first 8** characters and is the run id used in reports.

(The doc comment on `ContentHash` once said "the first 16 hex characters in
reports"; it now says 8, as the code returns and as every `run.id` in this
manual shows.)

### `units.rs` — atomic units internally

The rule is stated as non-negotiable: atomic units everywhere internally, newtypes
only at the API and I/O boundary. Full dimensional typing (`uom`,
`Tensor<Hartree>`) is rejected as viral and costly in hot loops; bare `f64` with no
convention is rejected as the class of bug that yields plausible wrong answers.

The four basic conversion constants, exactly as they appear in `units.rs` (the
file also carries the Boltzmann constant, SI, time, multipole, mass and
spectroscopic conversions, and the speed of light in atomic units):

| constant | value |
|---|---|
| `HARTREE_PER_KCAL_MOL` | `1.0 / 627.509_474_063_1` |
| `HARTREE_PER_KJ_MOL` | `1.0 / 2_625.499_639_479_3` |
| `HARTREE_PER_EV` | `1.0 / 27.211_386_245_988` |
| `BOHR_PER_ANGSTROM` | `1.0 / 0.529_177_210_903` |

Four newtypes: `Energy` (stored in Hartree) with constructors `hartree`,
`kcal_per_mol`, `kj_per_mol`, `electronvolt` and accessors `as_hartree`,
`as_kcal_per_mol`; `Length` (stored in Bohr) with `bohr` / `angstrom`; `Charge`
(elementary charges) and `Angle` (stored in radians, with `degrees`). All are
`#[serde(transparent)]`, so they serialize as bare numbers. Conversion is always multiply-on-the-way-in,
divide-on-the-way-out by the same constant, which makes the round trip exact to
within one rounding.

Scope caveat: the stated rule that "no public constructor accepts a bare `f64` for
a physical quantity" holds for these newtypes and for `qemicore-mol`'s
`Point::bohr`, but **not** for the serialized schema types —
`Energies { total, scf, nuclear, correlation }` and `ErrorTerm { minus, plus }` are
public bare-`f64` fields documented as Hartree / atomic units. That is a deliberate
consequence of them being a JSON wire format, but a reader should not expect the
type system to catch a unit error in a result struct.

### `schema/` — the serialized contract

Schema version strings live in `schema/version.rs` and are hashed into every
identity: `JOB_SCHEMA = "job/0.1"`, `RESULT_SCHEMA = "result/0.1"`, beside
`PLAN_SCHEMA = "plan/0.1"` and `CODES_SCHEMA = "codes/0.1"`. `0.x` makes
**no** compatibility promise; `1.0` begins an additive-only guarantee. The
stability policy is that readers ignore unknown fields.

The field-by-field surface of `JobSpec` and `CalcResult` is
[The input format](03-running.md#the-input-format) and [The output format (`result.json`)](03-running.md#the-output-format-resultjson). What
belongs here is the type design behind them.

`CalcResult` separates run-varying metadata from numbers. Its core blocks are
below; the struct also carries an optional block for each route and property
that publishes one, described in the chapters for those routes:

- `run: RunInfo { id, version, engine, wall_seconds, determinism }` — everything
  that varies between runs of identical input.
- `energy: Energies { total, scf, nuclear, correlation? }` — Hartree.
- `diag: Diagnostics { converged, iterations, residual, homo?, lumo?, s_squared?,
  s_squared_exact?, stability? }`. The pair before last reports $\langle S^2\rangle$ of the converged
  determinant alongside $S(S+1)$ for the requested multiplicity, "so the
  *contamination* is visible without the reader having to know the multiplicity".
  `stability: StabilityDiagnostics { converged, lowest_eigenvalue?, lowest_class,
  threshold, follows, search? }` is what stability analysis computed, absent when it did
  not run; it is a record of numbers, not a verdict. `search: StabilitySearch { starts,
  supplied_starts, roots, roots_converged, products, restarts, exhaustive }` is what
  the solves searched, summed over the analysed classes; `exhaustive` alone says the
  eigenvalue is the lowest there is.
- `plan: PlanInfo { level, rationale }`.
- `unc: Budget` — the error budget.
- `status: {ok, warn, fail}`, `warnings: Vec<Warning>`, `error: Option<QError>`.

**`ErrorTerm` and the error budget** (`schema/error_term.rs`) are the typed
uncertainty every approximation is supposed to emit. Two design choices are called
out as deliberate.

*Asymmetric intervals from the start*: `ErrorTerm` carries separate non-negative
`minus` and `plus` magnitudes, because basis-set incompleteness error is one-signed
in practice and forcing it into a symmetric $\pm$ discards information the accuracy
contract could use.

*Composition is a recorded policy, not a hard-coded rule.* Adding in quadrature
assumes independence, which is **false** for basis and method error — they are
correlated and quadrature will under-report. Linear addition is defensible but
over-conservative. Reaction-level estimation needs explicit cancellation between
species, which neither expresses. So the rule is stored as a `Combination` value:

| `Combination` | $\Delta_\pm$ | note |
|---|---|---|
| `Linear` (**default**) | $\sum_i t_i^\pm$ | conservative, assumes worst-case correlation |
| `Quadrature` | $\sqrt{\sum_i (t_i^\pm)^2}$ | valid only for genuinely uncorrelated terms |
| `WorstCase` | $\max_i t_i^\pm$ | for diagnosis, not for reporting |

The default is `Linear` for a stated reason: "reporting tight intervals and later
widening them is a credibility problem, and the reverse is not." `Quadrature`
and `WorstCase` are implemented in `qemicore-uq`'s propagation
(`propagate.rs`), for sources the caller knows to be uncorrelated; `Linear`
remains the default.

`TermKind` enumerates which approximation a term accounts for: `Basis`, `Method`,
`ActiveSpace`, `Embedding`, `Factorization`, `QpePrecision`, `LogicalError`,
`Numeric`, and for periodic and downfolded calculations `PlaneWaveCutoff`,
`KPoint`, `Pseudopotential`, `Supercell` and `Downfolding`. Each is owned by
the crate that makes the approximation.

`ConfidenceBasis` is `Bound` (rigorous), `Calibrated` (against benchmark data with
stated coverage) or `Heuristic`, rendered in reports as `bnd` / `est` / `heur`. A
composed budget inherits the **weakest** basis of its terms via `Budget::basis()`,
because "an interval built from one rigorous bound and five heuristics is not a
bound", and reporting it as one is the failure the design sets out to prevent.
`Budget::dominant()` returns the largest term by
`magnitude() = max(minus, plus)`, compared with `total_cmp` so the ordering is
total.

The budget arithmetic uses plain ordered iterator sums rather than
`qemicore_tensor::reduce`, which is unavoidable — `common` sits below `tensor` —
and harmless, because the terms are a short `Vec` summed in declaration order and
so already index-ordered.

### `report/markdown.rs` — the human artifact

Described in full at [The Markdown report](03-running.md#the-markdown-report), since it is a user-facing
output format. The structural point that belongs here: the renderer depends on
nothing but the `schema` types, which is what makes it *provably a view*.

### Unimplemented modules in `qemicore-common`

These files exist to hold module paths and are **one-line TODOs today**. They do
nothing:

| path | contents |
|---|---|
| `report/plain.rs` | `//! TODO(phase-0)` |
| `report/tsv.rs` | `//! TODO(phase-0)` |
| `report/campaign.rs` | `//! TODO(phase-0)` |
| `report/crossover.rs` | `//! TODO(phase-0)` |
| `provenance/replay.rs` | `//! TODO(phase-0)` |

The rest of the two directories is implemented. `report/jsonl.rs` holds the
JSONL progress wire format ([The JSONL progress stream](03-running.md#the-jsonl-progress-stream)).
`provenance/citation.rs` is the citation registry and the methods paragraph
built from it, over tables that `manual-gen` generates from the method cards.
`provenance/record.rs` is the decision record described next.

`provenance/mod.rs` states the design: recording happens at the **trait-call
boundary**, not inside each implementation, so that
every adaptive decision (`ActiveSpaceSelector`, `InitialGuessProvider`,
`WorkflowPlanner`, `ErrorEstimator`) is logged by virtue of being invoked through a
recording wrapper — making "was this decision logged?" a property of the type
system rather than of code review. The stated rationale for not doing it by hand:
"Manual logging produces incomplete provenance, which is worse than none because it
still looks authoritative." `provenance/record.rs` implements that record for
the four adaptive steps a model may implement — `InitialGuessProvider`,
`ActiveSpaceSelector`, `OverlapEstimator` and `WorkflowPlanner` — through one
`decide` function that applies the never-worse rule: the deterministic default
runs alone when the provider is the default, a provider's proposal is judged
against it, and the record keeps a summary of each decision and the outcome.
The native `ErrorEstimator` boundary records
its implementation, model/request hashes, declared domain, units and rationale
with each benchmark-derived term (see "Recorded native error estimators").
Other provenance remains in `RunInfo`, `PlanInfo` and the job content hash;
`provenance/replay.rs` is still a stub.

## `qemicore-tensor`

### `dense.rs` — the column-major `Matrix`

`Matrix<T: Scalar = f64>` stores `rows`, `cols` and a flat `Vec<T>` in
**column-major** order: element $(i,j)$ lives at `data[i + j * rows]`. The
convention is fixed here and nowhere else, because "mixed row/column-major
conventions are a permanent tax of transposes and the most common source of
silently wrong numbers in a new quantum chemistry code". Column-major specifically
because the 2-D paths that will eventually reach BLAS/LAPACK expect it.
`column(j)` therefore returns a contiguous `&[T]` slice with no copy — which is
what makes `matmul` able to route through the deterministic dot product.

`get`/`set` assert bounds and panic on violation; shape mismatches in `matmul`,
`axpy` and `from_col_major` return `QError::Numeric` instead
(`shape_mismatch_is_an_error_not_a_panic`).

`matmul` gathers row $i$ of the left operand into a scratch `Vec` once, then
computes each output element as `reduce::dot_real(&row, rhs.column(j))`. The doc
explains the choice: a hand-rolled triple loop would be deterministic too, but
routing through `reduce` "keeps the rule mechanical rather than a thing each kernel
remembers". Products that need throughput go through `gemm.rs` instead, whose
per-element chain is fixed by index in the same way. `norm()` is the Frobenius
norm via `reduce::dot_real(&data, &data).sqrt()`.
`max_abs()` is a plain fold, and `is_symmetric(tol)` compares
$|a_{ij}-a_{ji}| \le \text{tol}$ over the strict lower triangle — note this is an
**absolute** tolerance, so it is scale-dependent.

`Matrix::zeros_budgeted(ctx, rows, cols)` computes `rows * cols * size_of::<T>()`
and calls `ctx.memory().check(bytes)` only when that reaches
`MemoryBudget::THRESHOLD` (1 MiB). It *checks* rather than reserves, for the reason
given in [`ctx.rs` — the execution context](#ctxrs--the-execution-context): the matrix is returned to the
caller, so this function cannot know when it dies.

`Scalar` is implemented in `scalar.rs` for `f64` and `f32`; the complex scalar
is `complex::ComplexOf` (`complex::Complex` is its `f64` instance), with
conjugation. Storage, indexing, `identity` and `transpose` are generic over
`Scalar` (`transpose` does not conjugate). The real arithmetic — `matmul`,
`axpy`, `norm_squared`, `norm` — is generic over `dual::Real`, which covers
`f64` and the dual and nested-dual numbers used for derivatives; `max_abs` and
`is_symmetric` are in `impl Matrix<f64>`. Complex matrix arithmetic is not
supplied by `Matrix`: `hermitian.rs` supplies validation, products, adjoints
and congruences. **Eigensolvers and conditioning guards remain `f64`-only.**

### `reduce.rs` — the deterministic reduction

This is the heart of the determinism contract, and the module doc is blunt about
why it could not be added later: "the patterns that break it all produce
*plausible* numbers, so the failure is silent until a determinism gate exists — by
which time the pattern is spread across every kernel."

**The constant.** `pub const TILE: usize = 1024`, elements per tile. It is
deliberately *not* tunable at runtime: making it depend on thread count or cache
size would make results resource-dependent. "Changing this constant changes the
last bits of every result, so it is part of the reproducibility identity and a
change to it is a major schema event."

**The algorithm.** For a slice of length $n$:

- If $n \le \texttt{TILE}$, return `sum_serial` — a strict left fold from `0.0`,
  index-ordered.
- Otherwise partition into $\lceil n/\texttt{TILE}\rceil$ chunks via
  `par_chunks(TILE)`, sum each with `sum_serial`, and `collect()` into an
  **index-ordered** `Vec<f64>` of partials.
- Combine the partials with `tree_fold`, a pairwise binary tree defined recursively
  as `tree_fold(v[..n/2]) + tree_fold(v[n/2..])`, with base cases `0.0` for the
  empty slice and `v[0]` for a singleton.

The crucial property: **the tile count is a pure function of the input length**,
never of thread count or available resources. Threads may execute tiles in any
order and the result is identical, because the arithmetic order is fixed by index
rather than by completion. The binary tree is used rather than a left fold over the
partials both for numerical quality and "to keep the shape independent of length
parity".

`dot(a, b)` is tiled identically — `a.par_chunks(TILE).zip(b.par_chunks(TILE))`,
each pair reduced by an index-ordered `dot_serial`, then `tree_fold`. It panics on
a length mismatch.

`SlotAccumulator` is the sanctioned replacement for atomic-add scatter reductions
(Fock builds, gradient assembly). Contributions land in a slot chosen by *index*,
never by arrival; `merge` combines two equal-length accumulators elementwise by
index; `total()` runs the deterministic `sum` over the slots.
`slot_accumulator_is_order_independent` adds the same 64 values forward and
backward and asserts bitwise-equal totals.

Tests in the module: `sum_is_independent_of_thread_count` and
`dot_is_independent_of_thread_count` build explicit rayon pools at 1, 2, 3, 8, 16
(and 4, 9) threads over data engineered so that order matters — `1e16` every 997th
element, `1.0` elsewhere — and compare `to_bits()`. `tile_boundaries_are_handled`
sweeps $n \in \{0, 1, \texttt{TILE}-1, \texttt{TILE}, \texttt{TILE}+1,
3\texttt{TILE}+7\}$ against an *independent reimplementation* of the tiling
contract, so the test does not merely restate the implementation.

### `linalg.rs` — eigensolver, orthogonalizer, matrix exponential

**Two solvers, one contract.** `eigh` dispatches on the dimension alone. Up to
`JACOBI_MAX_DIM = 32` it is a **cyclic Jacobi** solver, which sweeps index pairs
in a fixed order; above that it is Householder tridiagonalisation with
implicit-shift QL (the EISPACK `tred2`/`tql2` pair). Both run single-threaded in
a fixed operation order, so the arithmetic sequence depends only on the input
matrix — "not on thread count, not on a library's blocking heuristics, not on
which LAPACK the machine shipped" — and neither takes an external dependency.
Jacobi is kept for small matrices because it is at least as accurate there and
every golden value in the workspace was recorded through it; QL takes over
because Jacobi costs roughly $24n^3$ over its sweeps against QL's $4n^3$. The
source records the measurement behind the switch (release build): Jacobi took
18 ms at $n = 90$, 140 ms at 200 and 1.15 s at 400, serial, once per SCF
iteration. The dispatch is a pure function of the dimension, so which solver
ran is as reproducible as the result. The rotation, sweep and cancellation
description below is the Jacobi path.

Parameters:

| constant | value | role |
|---|---:|---|
| `JACOBI_TOL` | `1e-14` | convergence threshold on the largest off-diagonal magnitude; also the per-pair skip threshold |
| `JACOBI_MAX_SWEEPS` | `100` | sweep limit; exceeding it returns `QError::Numeric` |
| `JACOBI_MAX_DIM` | `32` | largest dimension solved by Jacobi; above it the tridiagonal QL path runs |
| `QL_MAX_ITERATIONS` | `60` | implicit-shift QL iterations allowed per eigenvalue |
| symmetry check tolerance | `1e-9` | `a.is_symmetric(1e-9)` on entry, else `QError::Numeric` |

The Jacobi and symmetry thresholds are **absolute**, not scaled by the matrix norm. For matrices with
entries of order unity — overlap, Fock in an orthonormalized basis — this is what
you want; for a badly scaled input it is not, and a reader auditing an unusual case
should know that.

The rotation is the standard stable form. For each pair $(p,q)$ with
$|a_{pq}| > \texttt{JACOBI\_TOL}$:

$$\theta = \frac{a_{qq}-a_{pp}}{2a_{pq}}, \qquad
t = \frac{\operatorname{sign}(\theta)}{|\theta| + \sqrt{1+\theta^2}}, \qquad
c = \frac{1}{\sqrt{1+t^2}}, \qquad s = tc$$

with the sign branch written out explicitly (`theta >= 0.0` takes
$1/(\theta+\sqrt{1+\theta^2})$, otherwise $-1/(-\theta+\sqrt{1+\theta^2})$) — this
is the formulation that avoids cancellation for small $\theta$. The rotation is
then applied to columns $p,q$ of $M$, to rows $p,q$ of $M$, and to columns $p,q$ of
the accumulated eigenvector matrix $V$, each as an explicit `for k in 0..n` loop.
The traversal is `for p in 0..n { for q in (p+1)..n { ... } }` — "this is what
makes the arithmetic sequence a pure function of the input."

**Cancellation** is checked once per sweep, not per rotation. The doc gives the
reasoning: a sweep is $O(n^3)$ and the solver runs up to 100 of them, so an
unchecked loop would be the longest uninterruptible region in the SCF, comparable
to the Fock build next to it. Per-sweep granularity is claimed to bound the
response to a few milliseconds at a hundred basis functions. The test
`sweeps_check_cancellation` builds a $24\times24$ dense strongly-coupled matrix,
cancels, asserts `CANCELLED`, then solves the same matrix with a live context to
prove the guard is not simply refusing every input.

**The phase convention.** Bitwise determinism guarantees the *same* answer each
run; it does not supply a *canonical* one. Eigenvector signs are arbitrary and a
degenerate subspace has no preferred basis — yet orbital localization, active-space
selection, property phases and molden export are all sensitive to both. Without a
convention, "results stay bit-stable right up until a threshold nudges a
near-degeneracy across a boundary, and then move for reasons nobody can trace." So:

- Non-finite input is **refused by name** before anything runs. This is not
  pedantry: `is_symmetric` compares only the sub-diagonal, so a NaN diagonal
  passed it, and the convergence test's `max` ignores NaN operands — the
  combination declared victory on the first sweep and returned NaN eigenvalues
  as `Ok`, phase-fixed and sorted (audit finding; `expm_skew` had the same hole
  through a `>` comparison that is false for NaN).
- Eigenpairs are sorted **ascending** by eigenvalue using `total_cmp` (a total
  order over floats — which, with the gate above, no longer needs to handle a
  non-finite eigenvalue in practice), with the original **column index as the
  tie-break**.
- `fix_phase` is then applied to every column: find the largest-magnitude
  component, ties broken toward the **lowest index** (the comparison is a strict
  `>`), and negate the whole column if that component is negative.

`fix_phase` is `pub` and applied in exactly one place, so localization,
active-space selection and molden export all see the same choice.
`phase_convention_makes_the_result_canonical` runs `eigh` on the $3\times3$
identity — fully degenerate, therefore the hardest case — and asserts every
column's pivot component is positive.

Note the limit of the convention: it canonicalizes *signs*, not the *rotation*
within a degenerate subspace. Two mathematically valid eigenbases of a degenerate
block are not reconciled by `fix_phase`; what makes the choice reproducible is that
the Jacobi arithmetic itself is a pure function of the input.

**`sqrt_inv_sym(ctx, s, threshold)`** builds the orthogonalizing transform. It runs
`eigh`, keeps the eigenvalues with $\lambda_i > \texttt{threshold}$ (strict `>`),
and returns the $n \times k$ matrix

$$X_{:,c} = U_{:,i_c}\,\lambda_{i_c}^{-1/2}$$

If every eigenvalue is at or below the threshold it returns `QError::Numeric`
naming $n$ and the threshold. Eigenvalues below the threshold are treated as
**linear dependencies and dropped**, which changes the dimension of the orthonormal
basis — so `threshold` is documented as a recorded parameter, not an implementation
detail. The function itself has no default: the caller supplies it (the module's
own test uses `1e-10`; the SCF driver passes
`ScfSettings::linear_dependency_threshold`, default `1e-7`).

The property tested is $X^\top S X = I$ to $10^{-10}$ on a $2\times2$ overlap
matrix with off-diagonal `0.5`.

> **NOTE — the name is historical.** $U d^{-1/2}$ is **canonical**
> orthogonalization, not symmetric/Löwdin orthogonalization,
> which would be $U d^{-1/2} U^\top$. Both satisfy $X^\top S X = I$ and both are
> valid SCF transforms, and the code does what a code should do when dropping
> linear dependencies — the canonical form is the one that can be rectangular.
> The function was labelled "symmetric" for some time while computing the
> canonical form; its doc string in `linalg.rs` and the SCF driver's comments
> (`driver.rs`, `Prepared::x` and the comment above the `sqrt_inv_sym` call) now
> say canonical ([Orthogonalization and the linear-dependency cut](11-scf.md#orthogonalization-and-the-linear-dependency-cut)).
> Only the function name `sqrt_inv_sym` still carries the old label. No computed
> quantity changed.

**`expm_skew(k)`** computes $\exp(K)$ for real skew-symmetric $K$, producing an
orthogonal matrix. It is generic over `dual::Real`: dual and nested-dual
coefficients differentiate the same fixed numerical map, up to the second
derivative order its certificate (`EXPM_SKEW_CERTIFICATE`) covers, and a
scalar nested deeper is refused. This is how an orbital rotation becomes a set of
orbitals: $C\exp(K)$ is orthonormal for any skew-symmetric $K$, so a Newton step of
any size gives valid orbitals with no re-orthogonalization and no drift in
$C^\top S C$. The doc records the rejected alternative: truncating at $I+K$ "loses
orthonormality at second order in the step, and the error accumulates across
iterations precisely when the steps are large, which is when a second-order method
is being used at all."

| constant | value | role |
|---|---:|---|
| `EXPM_TERMS` | `18` | Taylor terms summed, **fixed** |
| `EXPM_SCALE_TARGET` | `0.5` | Frobenius norm the argument is scaled below |
| squaring cap | `64` | loop guard on the doubling counter |
| skew-symmetry tolerance | `1e-10 * max(‖K‖_max, 1.0)` | else `QError::Numeric` naming $(i,j)$ |

The procedure:

1. Reject non-square input, then verify $|k_{ij}+k_{ji}| \le 10^{-10}\max(\|K\|_{\max},1)$
   for all $i,j$. Skew symmetry is the precondition for orthogonality, so it is
   checked rather than assumed — "a caller that passes a general matrix would
   otherwise get plausible non-orthogonal orbitals back."
2. Count squarings by **repeated halving of the norm**
   (`while norm > 0.5 && squarings < 64 { norm *= 0.5; squarings += 1 }`) rather
   than by a float-to-int cast. The doc says why: "the cast would silently saturate
   for a pathological norm, and this cannot." Then $A = 2^{-\texttt{squarings}}K$.
3. Sum $\exp(A) \approx \sum_{m=0}^{18} A^m/m!$ by the recurrence
   $T_{m+1} = T_m A / (m{+}1)$ starting from $T_0 = I$, "so no factorial is ever
   formed and no term overflows".
4. Square the result `squarings` times.

With the argument scaled below `0.5` the doc states that 18 terms puts the
truncation term below one ulp, so the result is exact to machine precision "without
an adaptive term count", which would make the arithmetic depend on the input in a
way the design rules out. The number of operations depends on $\|K\|$ alone, so two
runs on the same input do the same arithmetic in the same order.

**Measured accuracy, from the tests in `linalg.rs`:**

| test | measurement |
|---|---|
| `the_exponential_of_a_skew_matrix_is_orthogonal` | $\|U^\top U - I\|_{\max} < 10^{-14}$ at $n=6$ |
| `a_two_by_two_rotation_matches_its_closed_form` | agrees with $(\cos\theta, \pm\sin\theta)$ to $<10^{-15}$ at $\theta = 0.7341$ |
| `large_rotations_stay_orthogonal` | $\|U^\top U - I\|_{\max} < 10^{-12}$ for $\|K\|$ of order $1$, $10$ and $100$ |
| `eigenvectors_are_orthonormal` | $V^\top V = I$ to $10^{-10}$ on a $3\times3$ |
| `two_by_two_matches_the_analytic_result` | eigenvalues of $[[2,1],[1,2]]$ to $10^{-12}$; $AV = V\Lambda$ to $10^{-10}$ |

### `workspace.rs` — the budgeted allocation guard

`Reservation<'a>` is a RAII guard: `Reservation::new(ctx, bytes)` charges the
context's `MemoryBudget` when `bytes >= MemoryBudget::THRESHOLD` (1 MiB) and
releases it on `Drop`, so an early `?` cannot leak budget. Below the threshold it
stores `bytes: 0` and charges nothing. Its two tests assert exactly that: a
`4 * THRESHOLD` reservation shows in `used()` inside its scope and `0` after, and a
128-byte reservation never registers.

The module is honest about its scope: "The discipline is the deliverable, not the
sophistication: this is a thin reservation guard today."

At first `Reservation` had no caller outside its own two unit tests, and two
comments in `qemicore-ints` claimed one that did not exist. Both are history:
the guard is now used in most crates of the workspace (`qemicore-scf`,
`qemicore-corr`, `qemicore-opt`, `qemicore-workflow` and others hold
`Reservation`s for their scratch and their retained outputs), and the stale
comments are gone. The dense ERI array
is still admitted by the non-reserving `ctx.memory().check(bytes)`, for the
reason given above.

A second fact a reader should carry away regardless: the claim in the module doc
that "large arrays are allocated through here, not through scattered
`Vec::with_capacity`" describes the intent, not a guarantee. `Matrix::zeros`
(unbudgeted) is used throughout `linalg.rs` and `dense.rs` for intermediates
including `matmul`'s output and the eigensolvers' working copies. Budget
accounting covers the arrays a module chose to reserve or check, not every
large allocation, and it bounds accounted reservations, not process RSS.

### Backends and unimplemented modules in `qemicore-tensor`

The crate's `Cargo.toml` declares the following features:

| feature | default | comment in the manifest |
|---|---|---|
| `faer` | **yes** | pure-Rust backend; the determinism reference |
| `openblas` | no | opt-in: faster, widens the determinism envelope, recorded in provenance |
| `cuda` | no | optional accelerator; pure-Rust path remains source of truth |

(The `[features]` table has four keys, not three: the fourth is
`default = ["faer"]`, which selects `faer` and is not a backend of its own.)

The design argument in `lib.rs` is worth reading in full, because it is the reason
the determinism claim is credible at all: with bitwise determinism kept, defaulting
to a *system* BLAS "would make the guarantee depend on whichever OpenBLAS the
user's distribution shipped — same input, same version, different machine,
different last bits. A pure-Rust backend is pinned in `Cargo.lock`, so the
reproducibility envelope travels with the code."

**However**: `faer` is a bare feature flag with no corresponding dependency. The
only declared dependencies of `qemicore-tensor` are `qemicore-common` and `rayon`.
There is no BLAS of any kind in the build, and every kernel in this crate is a
hand-written Rust loop, including the blocked matrix product in `gemm.rs`. The intent of the flag is sound and the current build
genuinely does not depend on a system BLAS — but no `faer` code is linked and
`openblas`/`cuda` select nothing.

The backend and remaining modules are one-line files:

| path | contents |
|---|---|
| `backend/cpu.rs` | `//! faer / rayon / SIMD. The determinism reference.` — no code |
| `backend/cuda.rs` | one-line doc; compiled only under `--features cuda` — no code |
| `layout.rs` | `//! TODO(phase-0)` — explicit strides for rank $\ge 3$ tensors are not implemented |
| `sparse.rs` | `//! TODO(phase-0)` — no sparse type exists |
| `contract.rs` | `//! TODO(phase-0)` — no general tensor contraction exists |

So despite the crate's name and description, there is no tensor type of rank
above 2, no sparse storage and no general contraction engine. What the crate
does hold beyond the modules described above is dense work on matrices and
flat arrays: `gemm.rs` (the deterministic blocked matrix product), `complex.rs`
and `hermitian.rs` (complex scalars and Hermitian matrices, with a Hermitian
eigensolver), `dual.rs` (dual and nested-dual numbers and the derivative-order
certificates), `spectral.rs` (`invariant_split`, the one spectral operation
that carries a derivative), `fft.rs`, `quadrature.rs`, `special.rs`, and the
shared operator interfaces in `basis.rs`, `operator.rs` and `mean_field.rs`.
This chapter does not describe them further.

## The determinism contract

This is a headline claim of the project, so it is worth stating precisely what is
promised, what enforces it, and what is out of scope.

### What is guaranteed

For a fixed binary on a fixed target, **the same input produces bitwise-identical
`f64` output regardless of how many threads execute it**. `reduce::sum` and
`reduce::dot` are bit-for-bit invariant under thread count, and everything built on
them inherits that. The guarantee is *resource independence*, which is the `Strong`
tier of `DeterminismTier`.

It is layered:

- **Reductions** partition by index, never by scheduler
  ([`reduce.rs` — the deterministic reduction](#reducers--the-deterministic-reduction)).
- **Scatter accumulation** goes to index-keyed slots (`SlotAccumulator`), never to
  atomics.
- **Parallelism** is expressed as `par_iter().map(...).collect::<Vec<_>>()` into an
  index-ordered container, followed by a serial index-ordered combination. That is
  the pattern `qemicore-ints`' Fock builders use
  ([Row kernels, memory layout, and cancellation](09-integrals.md#row-kernels-memory-layout-and-cancellation)), and it is
  deterministic because `collect` restores index order regardless of completion
  order.
- **Eigendecomposition** uses single-threaded solvers in a fixed operation order
  (cyclic Jacobi, or tridiagonal QL above 32 dimensions, chosen by size alone)
  rather than a library whose blocking is a runtime heuristic.
- **The matrix exponential** uses a fixed term count and a fixed scaling rule, so
  the operation count depends on $\|K\|$ alone.
- **Canonicalization** — ascending sort with `total_cmp` and index tie-break, plus
  `fix_phase` — makes the answer not merely stable but *the same canonical answer*,
  which is what downstream sign-sensitive consumers need.
- **No system BLAS.** The reproducibility envelope travels in `Cargo.lock` rather
  than in the user's distribution.

### The banned constructs

From the table in `reduce.rs`:

| pattern | why it breaks the contract |
|---|---|
| `par_iter().sum()` / `par_iter().reduce()` | split tree varies with thread count and load |
| atomic float accumulation (CPU or GPU) | order depends on scheduling |
| multithreaded BLAS under the task layer | GEMM blocking order varies |
| fast-math / reassociation | reorders by definition |
| GPU `atomicAdd`; heuristic cuBLAS algorithm choice | non-deterministic selection |

The replacement in every case is the tiled, index-keyed path in `reduce.rs`.

### What is *not* guaranteed

- **Cross-target reproducibility.** Nothing here promises the same bits on a
  different architecture, compiler version, or optimization level. `TILE` fixes the
  *order*; it does not fix what an FMA contraction or an x87 extended-precision
  register might do.
- **Stability across a `TILE` change.** Changing `TILE = 1024` changes the last
  bits of every result. It is part of the reproducibility identity.
- **Stability across an algorithm change.** The promise is bitwise reproducibility
  for a *fixed version* across thread counts and machines — not across a change of
  summation form. Two mathematically equal contraction orders legitimately land one
  ulp apart ([A rounding subtlety that is not a bug](09-integrals.md#a-rounding-subtlety-that-is-not-a-bug)).
- **`Recorded` and `FastMath` tiers.** Declared in the enum, never constructed,
  never consumed. There is nothing today that relaxes ordering, and equally nothing
  that records a blocking decision for replay.
- **Stochastic methods beyond their seed.** `Ctx::seed()` returns the job's
  `rng_seed` and is the default seed of the stochastic paths (molecular
  dynamics, the simulators' samplers, the DMRG start). This chapter's
  thread-count gates run deterministic calculations; what each stochastic
  method promises for a fixed seed is stated with that method.
- **Input identity beyond the `JobSpec`.** The run id covers every settable
  numerical control: the `ScfSettings` fields, the second-order and stability
  sub-blocks, and the DFT grid, all through `engine`. `--memory-gib` is
  deliberately excluded as a resource constraint and recorded under `run` instead
  ([Reproducibility: what the run id covers](03-running.md#reproducibility-what-the-run-id-covers)).

### How the CI gate tests it

`tests/tests/determinism.rs` is the workspace-level gate. It exists from commit 1
rather than arriving after the kernels, because "retrofitting determinism into
existing kernels is a rewrite, not a fix — and every pattern that breaks it
produces plausible numbers, so without this gate the failure is silent."

Its first two tests exercise the primitive:

1. `reductions_are_bitwise_stable_across_thread_counts` — builds 500 009 elements
   of order-sensitive data (`1e17` at every index divisible by 1009, `1.0`
   elsewhere, so that a different summation order genuinely loses the small values),
   computes a reference sum in a 1-thread rayon pool, then repeats in
   explicitly-built pools of **2, 5, 8, 13 and 32 threads** and compares
   `f64::to_bits()`. The assertion message names the contract directly.
2. `tiling_not_scheduling_determines_the_result` — sums
   $4\times\texttt{TILE}+13$ elements and compares bits against a serial reference
   written from the tile size alone (each tile summed left to right, the five
   partials joined by the same halving tree), guarding the claim that the tile size
   rather than the schedule fixes the arithmetic order. If it ever fails, the
   determinism scope statement is wrong, not the test.

Three more run whole calculations at 1 thread and again at 2, 3, 8 and 13,
and compare the total energy bitwise:
`a_density_functional_calculation_is_bitwise_stable_across_thread_counts`
(PBE/STO-3G water; it also requires the same iteration count and compares the
converged density),
`a_density_fitted_calculation_is_bitwise_stable_across_thread_counts`
(DF-RHF/cc-pVDZ water) and
`an_integral_direct_calculation_is_bitwise_stable_across_thread_counts`
(direct RHF/6-31G water).

The `determinism` workflow re-runs the suite under deliberate CPU contention (four
`yes > /dev/null` loops, `RAYON_NUM_THREADS=3`), because a reduction that depends on
work-stealing order only shows it on a loaded machine. The per-crate tests in
`reduce.rs` cover the same ground at 1/2/3/8/16 threads for `sum`, 4/9 threads for
`dot`, plus the tile-boundary sweep and the `SlotAccumulator` order test.

**Two limits on the gate, both visible in the source:**

*The end-to-end gate covers three pipelines, not every one.* The whole-run
tests above are a Kohn–Sham, a density-fitted and an integral-direct
closed-shell single point. Individual kernels carry their own thread-count
tests — `two_electron.rs`'s
`parallel_build_is_bitwise_stable_across_thread_counts` at 1/2/4/8 threads, and
RHF's total energy at 1/2/4/8 threads — and the bitwise comparisons elsewhere
in the suite (`tests/tests/second_order.rs`, `tests/tests/stability.rs`)
compare feature toggles within one thread pool. A route with no thread-count
test of its own is deterministic *by construction and by review*.

*The lint bans the rayon reductions and nothing else.* For months the workspace
`Cargo.toml` carried a "Determinism gate" comment with no rule under it but
`float_arithmetic = "allow"`. The ban now exists: `clippy.toml` lists
`rayon::iter::ParallelIterator::{sum, product, reduce, reduce_with, try_reduce,
try_reduce_with}` under `disallowed-methods`, and `[workspace.lints.clippy]`
sets `disallowed_methods = "deny"`, so a `par_iter().sum()` added tomorrow
fails the lint. The rule cannot see the element type, so an order-independent
integer reduction is annotated at the call site with an `expect` and a reason.
The other banned constructs in the table above — atomic float accumulation,
fast-math, a threaded BLAS — are not expressible as a lint and rest on
`reduce.rs`'s documented rule, the absence of a BLAS, review, and the
thread-count tests.

## Limitations of the foundation layer

| area | current state |
|---|---|
| Scalar types | `f64`, `f32` and complex storage; real arithmetic generic over `dual::Real`; **eigensolvers and conditioning guards `f64`-only** |
| Tensor rank | dense rank-2 only. `layout.rs`, `sparse.rs`, `contract.rs` are one-line TODOs |
| Eigensolver | cyclic Jacobi up to $n = 32$, tridiagonal QL above; both serial, $O(n^3)$, no blocked or parallel solver |
| Thresholds | `JACOBI_TOL` and the symmetry check are absolute, not norm-scaled |
| Backends | `faer` / `openblas` / `cuda` are empty feature flags; `backend/cpu.rs` and `backend/cuda.rs` contain no code |
| Memory accounting | covers what a module reserves (`Reservation`, `Ctx::reserve_memory`) or checks; `Matrix::zeros` intermediates unaccounted; not a bound on process RSS |
| Determinism tiers | only `Strong` reachable; `Recorded` and `FastMath` are unconstructed variants |
| RNG seed | `JobSpec.rng_seed` is hashed and is what `Ctx::seed()` returns inside a job; read only as the default seed of the stochastic paths; refused non-zero on the periodic, ECP, X2C and retained-interaction routes |
| Error budget | `Combination::Linear` is the default; `Quadrature` and `WorstCase` only where a caller of `qemicore-uq` declares sources uncorrelated |
| Provenance | `record.rs` (decision records) and `citation.rs` are implemented; `provenance/replay.rs` is a one-line TODO; the failure report prints `qemicore rerun`, which is not a command (the CLI's is `qemicore replay`) |
| Report formats | `report/markdown.rs` and the JSONL progress format exist; `plain`, `tsv`, `campaign`, `crossover` are stubs |
| Schema stability | `job/0.1` and `result/0.1` carry **no** compatibility promise until 1.0 |
