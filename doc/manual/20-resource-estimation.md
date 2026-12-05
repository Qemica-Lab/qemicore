# Fault-tolerant resource estimation

A resource job (`task.prop = "resource"`) takes a molecule through SCF to a
second-quantized Hamiltonian and reports what a fault-tolerant phase-estimation
run on it would cost: the one-norm `λ`, the qubitization query count, Toffoli
and logical-qubit counts for the single-factorization (SF),
double-factorization (DF) and tensor-hypercontraction (THC) block encodings,
magic-state factory scenarios, and a prospective quantum-energy budget that
names what it omits. The keys live under `task.encoding`, `task.active_space`,
`task.sparsity`, `task.spectral` and `task.symmetry_shift`, with
`engine.cholesky_threshold` selecting the factorized path; the library is the
`qemicore_resource` crate.

The chapter is in two halves. The first is the job surface: the estimate and
its keys, the budgets, the three representations, allocation searches and
factory scenarios. Read "The resource estimate and the Toffoli count" first.
The second half is the machinery behind it: the "enclosed" variants, which
replace point estimates with outward-rounded bounds on a declared finite
model, and the Rust APIs, their records and replay. Supplied and retained
interactions (`engine.interaction`) are introduced in
[Shared interaction](19-shared-interaction.md); the uncertainty contract of
the classical energy is in [Accuracy contract](21-accuracy-contract.md).

**Contents**

- [The resource estimate and the Toffoli count](#the-resource-estimate-and-the-toffoli-count)
  - [What a resource job computes](#what-a-resource-job-computes)
  - [The Toffoli count over a factorization](#the-toffoli-count-over-a-factorization)
  - [Factorized jobs without the four-index array](#factorized-jobs-without-the-four-index-array)
  - [An active-space example, and what is not costed](#an-active-space-example-and-what-is-not-costed)
  - [Register widths](#register-widths)
  - [Logical counts](#logical-counts)
  - [The particle-number symmetry shift (`task.symmetry_shift`)](#the-particle-number-symmetry-shift-tasksymmetry_shift)
  - [Coefficient sparsity profiles](#coefficient-sparsity-profiles)
  - [Spectral sector diagnostics](#spectral-sector-diagnostics)
  - [Multi-root spectral diagnostics](#multi-root-spectral-diagnostics)
- [Error budgets](#error-budgets)
  - [The resource budget](#the-resource-budget)
  - [Basis-incompleteness term from a basis ladder](#basis-incompleteness-term-from-a-basis-ladder)
  - [Encoding-specific quantum-energy budgets](#encoding-specific-quantum-energy-budgets)
  - [Scalar energy restoration for SF and DF](#scalar-energy-restoration-for-sf-and-df)
- [Single and double factorization: finite-register precision](#single-and-double-factorization-finite-register-precision)
  - [SF coefficient precision](#sf-coefficient-precision)
  - [DF coefficient precision](#df-coefficient-precision)
  - [DF orbital-angle precision](#df-orbital-angle-precision)
  - [Finite uniform preparation](#finite-uniform-preparation)
- [Tensor hypercontraction](#tensor-hypercontraction)
  - [THC resource jobs](#thc-resource-jobs)
  - [Automatic THC rank selection against a replacement allowance](#automatic-thc-rank-selection-against-a-replacement-allowance)
  - [THC coefficient precision](#thc-coefficient-precision)
  - [THC orbital-rotation precision](#thc-orbital-rotation-precision)
  - [THC flagged-preparation width](#thc-flagged-preparation-width)
  - [Rank selection for a retained THC interaction](#rank-selection-for-a-retained-thc-interaction)
- [Allocation against an algorithmic allowance](#allocation-against-an-algorithmic-allowance)
  - [SF rank, width and QPE allocation](#sf-rank-width-and-qpe-allocation)
  - [SF allocation with preparation windows](#sf-allocation-with-preparation-windows)
  - [DF threshold and width allocation](#df-threshold-and-width-allocation)
  - [DF allocation with a rotation-width window](#df-allocation-with-a-rotation-width-window)
  - [DF allocation with preparation windows](#df-allocation-with-preparation-windows)
  - [THC allocation](#thc-allocation)
  - [Cross-representation allocation](#cross-representation-allocation)
- [Magic-state factories](#magic-state-factories)
  - [The serial factory scenario](#the-serial-factory-scenario)
  - [Parallel factories](#parallel-factories)
  - [Factory space/time optimization](#factory-spacetime-optimization)
  - [Heterogeneous factory optimization](#heterogeneous-factory-optimization)
- [Enclosed active-space resource jobs](#enclosed-active-space-resource-jobs)
  - [Requesting the enclosed diagnostic](#requesting-the-enclosed-diagnostic)
  - [Explicitly Hermitian operator construction](#explicitly-hermitian-operator-construction)
  - [Cholesky jobs: the factor-input enclosure](#cholesky-jobs-the-factor-input-enclosure)
  - [Retained-provider jobs](#retained-provider-jobs)
  - [Enclosed SF rows](#enclosed-sf-rows)
  - [Enclosed finite-angle DF rows](#enclosed-finite-angle-df-rows)
  - [Enclosed finite-angle THC rows](#enclosed-finite-angle-thc-rows)
  - [Enclosed uniform preparation](#enclosed-uniform-preparation)
- [Enclosed allocation](#enclosed-allocation)
  - [Enclosed SF prefix and coefficient allocation](#enclosed-sf-prefix-and-coefficient-allocation)
  - [Enclosed DF allocation](#enclosed-df-allocation)
  - [Enclosed THC allocation](#enclosed-thc-allocation)
  - [Enclosed cross-representation allocation](#enclosed-cross-representation-allocation)
- [Rust API: Hamiltonians, factorized operators and spectral sectors](#rust-api-hamiltonians-factorized-operators-and-spectral-sectors)
  - [Streamed coefficient norm](#streamed-coefficient-norm)
  - [Reusable double-factorized operators](#reusable-double-factorized-operators)
  - [Double-factorized operators as a mean-field provider](#double-factorized-operators-as-a-mean-field-provider)
  - [Orbital transport of retained spectral factors](#orbital-transport-of-retained-spectral-factors)
  - [Hamiltonian view and second-factorization error](#hamiltonian-view-and-second-factorization-error)
  - [Dense spectral sector ground state](#dense-spectral-sector-ground-state)
  - [Matrix-free spectral sectors](#matrix-free-spectral-sectors)
- [Rust API: tensor hypercontraction](#rust-api-tensor-hypercontraction)
  - [THC fitting](#thc-fitting)
  - [Orbital-frame transport of a retained fit](#orbital-frame-transport-of-a-retained-fit)
  - [Costing a transported fit](#costing-a-transported-fit)
  - [THC logical costs and scalar restoration](#thc-logical-costs-and-scalar-restoration)
  - [THC flagged-preparation analysis](#thc-flagged-preparation-analysis)
- [Rust API: finite-register models and allocation](#rust-api-finite-register-models-and-allocation)
  - [Finite-register alias preparation](#finite-register-alias-preparation)
  - [DF coefficient analysis](#df-coefficient-analysis)
  - [DF orbital-angle analysis](#df-orbital-angle-analysis)
  - [Uniform-preparation allocation for SF and DF](#uniform-preparation-allocation-for-sf-and-df)
  - [Joint DF rotation-width search](#joint-df-rotation-width-search)
  - [THC width allocation on a retained fit](#thc-width-allocation-on-a-retained-fit)
  - [THC rank-and-width search](#thc-rank-and-width-search)
  - [THC allocation records and replay](#thc-allocation-records-and-replay)
  - [Cross-representation allocation API](#cross-representation-allocation-api)
  - [Joint allocation records and replay](#joint-allocation-records-and-replay)
- [Rust API: factories](#rust-api-factories)
  - [Factory space/time optimization API](#factory-spacetime-optimization-api)
  - [Factory optimization records and replay](#factory-optimization-records-and-replay)
  - [Explicit heterogeneous factory scenarios](#explicit-heterogeneous-factory-scenarios)
  - [Heterogeneous factory optimization API](#heterogeneous-factory-optimization-api)
  - [Heterogeneous optimization records and replay](#heterogeneous-optimization-records-and-replay)
- [Rust API: active-space enclosures](#rust-api-active-space-enclosures)
  - [Supplied finite-matrix active-subspace bound](#supplied-finite-matrix-active-subspace-bound)
  - [Supplied-integral determinant active-space bound](#supplied-integral-determinant-active-space-bound)
  - [Enclosed orbital-transform active-space bound](#enclosed-orbital-transform-active-space-bound)
  - [Comparison with an actual active Hamiltonian](#comparison-with-an-actual-active-hamiltonian)
  - [Enclosed factor-input comparison](#enclosed-factor-input-comparison)
  - [AO-factorization residual enclosure](#ao-factorization-residual-enclosure)
  - [Provider-neutral source-to-active enclosure](#provider-neutral-source-to-active-enclosure)
- [Rust API: finite-operator enclosures](#rust-api-finite-operator-enclosures)
  - [Finite-table SF operator enclosure](#finite-table-sf-operator-enclosure)
  - [Integer-turn orbital and projector enclosures](#integer-turn-orbital-and-projector-enclosures)
  - [Finite-table and finite-angle DF operator enclosure](#finite-table-and-finite-angle-df-operator-enclosure)
  - [Finite-table and finite-angle THC operator enclosure](#finite-table-and-finite-angle-thc-operator-enclosure)
  - [Enclosed flagged THC preparation](#enclosed-flagged-thc-preparation)
  - [Enclosed flagged uniform preparation](#enclosed-flagged-uniform-preparation)
  - [Enclosed DF family allocation API](#enclosed-df-family-allocation-api)
  - [Enclosed THC width allocation API](#enclosed-thc-width-allocation-api)
  - [Enclosed THC rank and width families](#enclosed-thc-rank-and-width-families)

## The resource estimate and the Toffoli count

### What a resource job computes

`task.prop = "resource"` runs the resource-estimation path end to end: molecule → SCF →
the full MO Hamiltonian → **λ**, the one-norm of its coefficients → the
qubitization query count `π·λ/(2ε)` → surface-code distance, physical data
qubits and wall time, with an error budget that names what it omits.
`task.precision` is `ε`, 1.6 mHa by default, and is part of a resource job's
identity because it sets the answer. That much was there before; what it
lacked was the number every published table reports.

### The Toffoli count over a factorization

**The Toffoli count is a property of a circuit over a factorization**, so it
appears when the job carries one: with `engine.cholesky_threshold` set, the
`resource.encodings` block costs two published block encodings over the
Cholesky vectors taken to the orbital basis. The **single factorization** of
Berry et al. (2019) uses the vectors as they are; the **double factorization**
of von Burg et al. (2021) diagonalises each and keeps the eigenvectors that
pass Lee et al.'s Eq. (C41) at the same threshold — one tolerance for one
Hamiltonian, both levels. Each entry reports the encoding's own one-norm,
which is not the plain `λ` above: writing the two-body term as a sum of
squares moves part of it into a corrected one-body operator,
`T′ = h − ½Σ_r(pr|rq) + Σ_r(pq|rr)`, and `λ_SF` and `λ_DF` are built on that.
On water in 6-31G the three are `872`, `187` and `62` Ha, in that order, and
the Toffoli counts at a QPE precision of 1.6 mHa are `4.5×10⁸` and `2.3×10⁸` on `464`
and `583` logical qubits.

**Every constant was transcribed, not recalled.** The step costs are Eqs.
(B16) and (C39) of Lee et al. (2021), the qubit counts (B17) and (C40), taken
term by term from the authors' own implementation in OpenFermion and held to
the four FeMoCo estimates of that paper's Table III to the exact Toffoli —
`9.5×10¹⁰` on `3,320` qubits for the Reiher Hamiltonian by SF, `1.0×10¹⁰` on
`3,725` by DF, and the Li pair — plus sixty-four further cases generated from
the reference arithmetic. The default bit widths are the papers' (`ℵ = 10`,
`β = 16`); job overrides are described below and every model string prints the
resolved values. Two departures from the reference are
deliberate and documented in `qemicore_resource::encoding`: a rotation that
overshoots is excluded from the precision search instead of winning it with a
negative cost, and a QROM with fewer entries than output bits is costed at
`k = 0` instead of exiting; neither changes a published value, and both are
what let a two-orbital molecule be costed at all.

### Factorized jobs without the four-index array

**Without the array.** A resource job whose Fock build is `direct` or `df` and
that carries `engine.cholesky_threshold` never holds `n⁴`: the factorization is
integral-direct, `λ` is streamed from the reconstructed integrals a row at a
time, the corrected one-body operator and both encodings are built from the
vectors, and the factorization term becomes a bound from the
decomposition's remaining diagonal, carried into the orbital basis by
Cauchy–Schwarz on the positive semi-definite residual — looser than the
measured term, and the model string says which it is. That bound holds in
exact arithmetic under the positive-semidefinite premise, which the
decomposition does not verify; it is not an enclosure of the stored f64 factors.

**What it costs** (2026-12-03, caffeine in def2-SVP, 260 orbitals, Cholesky
threshold `1e-6`, 12 threads). Three stages of such a job walk every
Cholesky vector for every element they form: the residual column of the
integral-direct decomposition (`qemicore_ints::cholesky::decompose_direct`,
`L²n²/2` products), the coefficient norm `λ` over the reconstructed
supermatrix (`hamiltonian::lambda_from_vectors`, `n⁴L`) and, with an active
space, the MP2 correlation outside it
(`active::factorized::correlation_outside`, `o²v²L`). Until that day each
ran on one thread and read the vectors with a stride, an element at a time:
the estimate over every orbital had not finished after 1 h 41 min, and the
one for 12 electrons in 12 orbitals not after 11. They now take a stretch of
a column, a block of rows of the supermatrix or one occupied partner a
thread, and walk a stretch of each vector contiguously inside it. Every
element is still the sum over the vectors in their order and every total is
still added in index order, so the vectors, `λ` and the outside correlation
are **the same bits** as the serial loops gave, at every thread count
(`the_shared_residual_column_is_the_serial_one_to_the_bit`,
`the_waves_are_the_one_row_sweep_to_the_bit_at_any_width_and_thread_count`,
`the_blocked_outside_correlation_is_the_element_sweep_to_the_bit`). The
active-space job takes 159 s and holds 2.6 GB; the job over every orbital
takes 544 s and holds 2.6 GB. `λ` holds a wave of up to 128 rows of the supermatrix
(`LAMBDA_WAVE_ROWS`; 69 MB here, one row being what it must have) and the
outside correlation a wave of 16 blocks of `v²` numbers (`OUTSIDE_WAVE`);
both take the wave only when the memory ceiling has room for it and give the
same bits without. The amplitudes of a natural or entropy selection are
still formed an element at a time.

This also applies to **window, AVAS, natural-orbital and entropy active spaces**.
Core folding and the outside-MP2 diagnostic contract the factors directly;
the projected active factors are recompressed at the same threshold, so the
encoding rank belongs to the active space rather than to the AO basis. The
factorization bound adds the AO residual contribution (including the frozen-core
constant and induced one-body error) and the active recompression contribution.
It is conditional on the chosen space: it does not bound changes in orbital
selection. The outside-correlation term uses a canonical window with the same
electron/orbital counts, including for natural, entropy and AVAS selections.
It is an MP2 heuristic, not the discarded correlation of the rotated space or
a rigorous/calibrated active-space error bound. Cached root and encoding budgets
with obsolete diagnostic claims are recomputed rather than relabelled; this
metadata check does not authenticate the underlying scientific values.
Natural/entropy selection still stores `o²v²` MP2
amplitudes and can fail memory admission even though no AO `n⁴` array is built.

### An active-space example, and what is not costed

For example, this resource task uses the native factorized path for a
four-electron, four-orbital window (supply the molecule and RHF method as usual):

```json
{
  "task": {"prop": "resource", "active_space": {"electrons": 4, "orbitals": 4}},
  "engine": {"fock": "direct", "cholesky_threshold": 1e-8}
}
```

Not costed by resource jobs: routed/optimized factory layouts and
an open-shell reference, which is refused. Native serial factory scenarios
are separate from legacy data-only physical counts. Inside an active space
the encodings are costed over the active
factorization at the job's threshold. The dense path projects exact integrals;
the direct/fitted path projects AO factors and accounts for both truncations.

### Register widths

**Configurable register widths (2026-09-11).** A factorized resource request
may include:

```json
{
  "task": {
    "prop": "resource",
    "precision": 0.0016,
    "encoding": {"coefficient_bits": 12, "rotation_bits": 20}
  },
  "engine": {"cholesky_threshold": 1e-8}
}
```

Supply the molecule and method as usual. The equivalent TOML block is
`[task.encoding]`. `coefficient_bits` is `ℵ`, the keep-probability register for
both SF and DF (supported job range 1–64, default 10). `rotation_bits` is `β`,
the DF Givens-angle width (3–64, default 16); it has no effect on SF. Neither is
the first-register preparation width `b_r`. Without the opt-in preparation block
below, its legacy search and fixed second-register convention remain unchanged.

An empty or omitted encoding block uses the defaults; a partial block fills
the missing width. The block requires `task.prop = "resource"` and a positive
finite `engine.cholesky_threshold`, including when empty. Invalid widths,
unknown keys and inapplicable requests are refused before calculation. Dense,
direct, fitted and active-space resource paths use the same resolved controls.
No external program, service or data download is used.

Both widths are written to the canonical factorized resource spec shown by
`qemicore plan` and used for content hashing. Omitted and explicit defaults are
one job; changing either width changes the cache key. This deliberately changes
the identities of older factorized resource jobs whose widths were implicit,
so their cached reports cannot conceal the new precision omissions. Other job
identities and the default numerical cost formulas are unchanged.

Each `resource.encodings` entry carries `coefficient_bits`, DF-only
`rotation_bits`, and `preparation_rotation_bits` (`b_r`) as typed fields. Older
results without these fields remain readable, with unknown widths rather than
invented defaults. Model strings and Markdown reports retain the same information;
`qemicore capabilities` publishes defaults, ranges and applicability.

These are **precision controls, not a complete accuracy certificate**. Changing
a width changes circuit counts, not the classical energy, original factorization,
cost normalization, requested QPE precision or its query count. SF and DF
coefficient bits also change their explicit nested coefficient replacement
bounds. Uniform preparation and DF orbital-angle replacement have separate
opt-in bounds described below; they are omitted when those controls are absent.
THC finite-coefficient/rotation errors, gate synthesis and complete numerical
enclosures remain unbounded. More bits do not by themselves certify chemical
accuracy; bounded SF/DF allocation is described below. Native factory scenarios
are available below; routing costs remain open.

### Logical counts

**Optional logical counts (2026-10-10).** For a factorized
`task.prop = "resource"` job with `engine.cholesky_threshold`, request exact
logical counts for every final encoding row:

```toml
[task.encoding]
logical_counts = true
```

The control is a boolean. Omission, `null` and `false` are the same job on
every resource route, including the paired ECP and X2C routes that refuse
`true`: its canonical identity, run id and result are unchanged and its
canonical document does not mention the control. `true` enters the identity. A
job with no factorized rows refuses the `task.encoding` block itself, whatever
it holds. A complete input is in `doc/examples/water-logical-counts.toml`.

`resource.encodings[].logical_counts` is computed last, from each row's final
`toffolis` and `logical_qubits` (after any SF/DF allocation, THC rank selection
or explicit uniform preparation) and the resource-level `system_qubits`. It
changes no estimate, budget or factory scenario. Nothing is compiled; every
figure is integer arithmetic on counts:

- `system_qubits`, `ancilla_qubits`, `logical_qubits`: the ancilla split,
  `ancilla_qubits = logical_qubits - system_qubits`, one system qubit per spin
  orbital.
- `toffolis` and `t_count = 4 x toffolis`: the four-T Toffoli gadget the
  factory scenarios already use for their T states.
- `t_depth_serial = toffolis`: the T-depth if every Toffoli runs after the
  previous one and each gadget applies its T gates in one layer. It is an upper
  figure for schedules of that gadget and **not a compiled or minimal
  T-depth**. The single T layer is a declared assumption.
- `width_layer_count = ceil(toffolis / floor(logical_qubits / 3))`: the fewest
  layers of register-disjoint Toffolis the register width allows. It is a
  **width count, not a T-depth lower bound**: commuting gates that share a
  qubit can share a T layer given fan-out ancillas. At the published FeMoCo
  single factorization it is about 1100 times smaller than the serial figure.
- `azure`: the same row for the Azure Quantum Resource Estimator's
  known-estimates input. `azure.counts` holds exactly `numQubits`
  (`logical_qubits`), `cczCount` (`toffolis`) and `tCount`, `rotationCount`,
  `rotationDepth`, `ccixCount`, all zero because the transcribed costings
  charge every rotation in Toffolis. `measurementCount` is **absent, not
  zero**, and is named in `azure.omitted`: those costings do not count
  measurements. `azure.key_names` records the release the names are pinned to,
  `qsharp.estimator.LogicalCounts` of the qsharp Python package 1.0 (January
  2024); the names were not checked against that release or a running
  estimator, and a later release may differ.
- `azure.layout_qubits = 2Q + ceil(sqrt(8Q)) + 1` with `Q = numQubits`
  (Beverland et al., arXiv:2211.07629v1, Eq. (D1)); `azure.t_states = 4 x
  cczCount` (Eq. (D4) with no rotations or T gates);
  `azure.logical_time_steps_lower = 3 x cczCount`, a **lower bound** on
  Eq. (D3)'s minimum logical time steps because its measurement term is not
  counted.

No Azure Quantum Resource Estimator run was made or compared, and its physical
qubits, factories, runtime and rQOPS are not produced. `model` repeats these
conventions and omissions in every result. Arithmetic is checked `u64`: a count
that leaves the range is a `NUMERIC` refusal, never a saturated value. The
refusal is of the whole job and is raised after the rows are costed. The serial
factory scenario refuses most rows at the same `4 x toffolis` product whether or
not the counts are requested; a THC-allocation row, whose factory record
becomes `unavailable` there instead, completes without the control and is
refused with it. Remove the control to keep such a row.

Ordinary and retained-interaction resource jobs accept the control, for SF, DF
and THC rows, including enclosed active-space jobs
(`task.active_space.diagnostic = "enclosed"`) on both the Cholesky and the
retained-provider route: the block is computed from the enclosed rows after
their finite-register certificates are bound and changes none of them. Paired
ECP and X2C resource jobs, enclosed or not, refuse `logical_counts = true` at
`task.encoding.logical_counts`; neither route accepts and ignores it, and on
both an explicit `false` is the omission. Cache reuse recomputes the block from
the stored row and compares it exactly; a missing, altered or unrequested block
forces a refresh. This does not re-derive the row's own Toffoli and qubit
counts: use `--verify-cache` for full native recomputation.

### The particle-number symmetry shift (`task.symmetry_shift`)

*Added 2026-11-17. Library: `qemicore_resource::symmetry_shift`; job layer:
`crates/qemicore-workflow/src/resource_symmetry_shift.rs`; tests:
`tests/tests/symmetry_shift_jobs.rs`.*

A phase-estimation run acts on a state of one electron number $N$, so an
operator that vanishes on that sector can be subtracted from the Hamiltonian
before it is costed. `task.symmetry_shift = "particle_number"` (default
`"off"`, written back only when it names the shift) does two things on a
resource estimate:

- **The headline estimate.** The integrals are shifted,
  $H_S = H - a_1\hat N - a_2\hat N^2$, i.e.
  $h_{pq} \to h_{pq} - (a_1+a_2)\delta_{pq}$,
  $(pq|rs) \to (pq|rs) - 2a_2\delta_{pq}\delta_{rs}$, with $(a_1, a_2)$ the
  exact minimiser (weighted medians) of the monomial norm that `resource.lambda`
  is. `lambda`, the query count and the physical estimate are those of the
  shifted coefficients.
- **The factorized rows** (`engine.cholesky_threshold`). Single and double
  factorization are each shifted factor by factor, $W_l = \tilde W_l + \alpha_l 1$,
  for the row's own norm, and costed as the ordinary pair $(\tilde h, \tilde W)$
  they then are. The constant $\kappa$ the shift leaves is folded into the core
  energy the row's `energy_offset` restores.

$N$ is the electron count of the space the Hamiltonian spans: the active
space's, or the molecule's. `resource.symmetry_shift` reports `kind`,
`electrons`, `norm`, `linear_ha` ($a_1$), `quadratic_ha` ($a_2$),
`energy_offset_ha` ($a_1N + a_2N^2$: add it to an eigenvalue of the shifted
Hamiltonian in the sector to recover the unshifted one), `lambda_before`,
`lambda_after`, and per encoding row `lambda_before`, `lambda_after`,
`factors_shifted`, `one_body_shift_ha`, `energy_offset_ha`, `sweeps` and
`converged`. `converged` says the coordinate descent stopped, not that it
reached the minimum; the row norms are the *untruncated* ones, and the
truncation of the second factorization applied afterwards is not covered by the
non-increase statement. The job's classical energy and its exported
Hamiltonian are unshifted.

| Refused (all `UNSUPPORTED`, naming `task.symmetry_shift` and the member) | Why |
|---|---|
| `task.encoding.thc` and its members | no shift is offered for the tensor-hypercontraction normalization |
| `[cell]`, `model`, `engine.interaction` | Bloch, lattice-model and supplied-interaction Hamiltonians were not measured |
| `task.encoding.sf_allocation`, `df_allocation`, `joint_allocation`, `uniform_preparation`, `parallel_factory`, `factory_optimization`, `heterogeneous_optimization` | each reads the operators a shift would replace |
| `task.sparsity`, `task.spectral`, `task.force_cost`, `task.fcidump`, `task.operators`, the enclosed active-space construction and the `nevpt2`/`enclosed` diagnostics, `resource.refine`, `resource.layout` | likewise |
| `engine.fock` other than dense, ECP, X2C, fragmentation, environments, ladders, the contract, open shells | the shift of the integrals needs the dense array of a pinned closed-shell job |

**Measured (library):** the Pauli one-norm of water falls from `71.86` to
`45.64` (published `46.0`); the double-factorization norm of water from `53.7`
to `27.4` (published `32.7`, **by a different method**: the published figure
shifts the tensor and factorizes again) and of LiH from `9.34` to `4.84`
(published `4.76`). Through a job on water in STO-3G (`symmetry_shift_jobs`):
the monomial `lambda` falls from `312.35` to `170.35` Ha, the
single-factorization row from `73.46` to `40.22` and the double-factorization
row from `50.25` to `27.52`. **Compressed double factorization and
symmetry-shifted (BLISS) tensor hypercontraction are not implemented.**

### Coefficient sparsity profiles

**Optional native coefficient sparsity profiles.** A pinned closed-shell molecular
resource job can add the following table (or its equivalent JSON object):

```toml
[task]
prop = "resource"
[task.sparsity]
thresholds_ha = [0.0, 1e-8, 1e-6, 1e-4, 1e-2]
max_entries = 100000000
```

`resource.sparsity` reports ordered normal-ordered spatial coefficients `h[p,q]`
and chemists' integrals `(pq|rs)` for the actual full or selected active-space
Hamiltonian. Dense inputs and reconstructed resource factors are distinguished
in `source`; the latter are not a claim about unapproximated integrals. Active
`h` includes the folded-core mean field; nuclear and core scalar constants are
excluded. This is not a profile of encoding-corrected `T′`, Pauli strings,
symmetry-unique integrals or compiled sparse-oracle entries.

Each channel includes all ordered entries (including symmetry duplicates),
nonzero counts, maximum magnitude, total absolute sum, and kept/discarded counts
and absolute sums at each threshold. Exact signed zeros are excluded from
nonzero counts; equality with a threshold is retained. Channel sums are
unweighted spatial sums. `discarded_monomial_l1_ha` is twice each discarded
one- and two-body sum, a numerical fermionic-monomial triangle expression,
not an outward-rounded bound or physical energy certificate.

No coefficient is pruned: energies, existing resource norms, SF/DF/THC cost
formulas and error budgets are unchanged. Thresholds are sorted, signed zero
is normalized, and duplicate, negative or nonfinite thresholds are refused.
An empty sparsity table selects `[0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2]`;
one through 64 distinct thresholds are supported. Omit the table to disable
analysis without changing legacy job identity or result serialization.

The positive `max_entries` ceiling limits `n²+n⁴`, not reconstruction FLOPs,
SCF work or wall time. Explicit active dimensions use their selected size;
dynamic selection is conservatively admitted at the full orbital dimension.
The native kernel streams one `n²` row, charges scratch and retained profile
storage to `Ctx`, and checks cancellation. Borrowed inputs, provider scratch
and later caller-owned documents are additional. Cached results undergo
freshness and admission checks; `--verify-cache` recomputes numerical evidence.
No calibrated profile timing is claimed, so cost planning reports `NotYet`;
target/budget contracts, open-shell, periodic and X2C jobs are unsupported.
The scalar-generic Rust API is `qemicore_resource::sparsity`; derivatives follow
selected branches, with zero and threshold crossings nondifferentiable.
No external chemistry runtime, service or downloaded data is needed.

**Retained-interaction profile adapter.** The same
`task.sparsity` controls now apply to `engine.interaction` full/active resource
jobs. Profiles use the retained normal-ordered h and transported
factors, not original source integrals or SF/DF allocation replacements. They
coexist with allocation, factory and spectral controls without changing those
results. The 64-threshold bound is checked before cloning retained requests;
entry and memory limits are admitted before cache lookup. All 33 integration,
31 focused unit, six standalone CLI and seven legacy-profile tests pass, along
with strict lint, documentation, workspace and metadata checks. These results
predate subsequent retained-reference property integration.

### Spectral sector diagnostics

**Opt-in native spectral resource diagnostics (2026-09-15).** A pinned
closed-shell molecular resource job can also request the native sector search:

```json
{
  "mol": {"geom": "H 0 0 0\nH 0 0 0.74"},
  "method": {"method": "RHF", "basis": "STO-3G"},
  "engine": {"fock": "direct", "cholesky_threshold": 1e-12},
  "task": {"prop": "resource", "spectral": {}}
}
```

The equivalent TOML block is `[task.spectral]`. Optional controls are `roots`,
`residual_tolerance_ha`, `max_iterations` and `max_subspace`, with the native
defaults and limits above. An empty block requests the diagnostic; omitting the
block leaves the existing calculation unchanged. Defaults are materialized in
the canonical request before hashing, and changing a control changes identity.
Requests require `engine.cholesky_threshold`, molecular multiplicity one, and
an explicitly pinned method: `target`/`budget` contracts are refused because
there is no calibrated spectral timing or accuracy model. Periodic and X2C
jobs do not accept this option.

Dense, direct and fitted resource paths use their actual MO factors. An active
space uses the folded one-body operator, active alpha/beta electron counts and
core constant; nuclear and core constants are restored exactly once. The
fixed occupations select `M_S`, not a spin-adapted `S²` eigenspace; no spin-purity
claim is made for the retained Ritz vector. The
reported Hamiltonian holds the normal-ordered one-body `h` fixed while the
actual factors are spectrally truncated at `engine.cholesky_threshold`. This
is **not the fixed-T-prime SF/DF encoded operator** used for prospective circuit
costs, and no equality between their energies is implied.

`resource.spectral` retains settings, factor/sector dimensions, electronic and
restored total energies, measured residual, stop reason and iteration/action/
restart counts. The Markdown report includes the same diagnostic and its
limitations. It does not overwrite SCF `energy`, classical uncertainty or
quantum encoding budgets, and does not serialize determinant/coefficient arrays.
A finite unconverged result is retained with `SPECTRAL_RESIDUAL_NOT_REACHED`
and advisory remediation; SCF convergence is reported separately. Even a
converged residual does not establish a global lowest root or certify basis,
factorization, active-space, roundoff or physical errors.

Planning uses the same native sector limits and solver workspace formula plus
conservative factorization/intermediate storage. Data-dependent active selection
budgets the maximum admitted native sector until its dimension is known; this
can refuse a tight memory limit even if the eventual sector would be small.
Spectral job timing is explicitly `NotYet`, not an invented prediction. Memory
admission also precedes cache lookup. Cached diagnostics with missing or stale
settings, conventions, sector counts, inconsistent energies or missing
nonconvergence warnings are recomputed. Cancellation returns no successful
spectral result. This path uses only the native binary and vendored basis data.

### Multi-root spectral diagnostics

**Native multi-root spectral diagnostics.** Add `roots = 2` (or another count
through 64) to `[task.spectral]` to search for several orthogonal states.
The count cannot exceed the sector dimension. `max_subspace` must leave at
least one expansion direction beyond the requested roots unless it spans the
entire sector; its existing ceiling is 256. Omitted roots and explicit `1`
canonicalize to the existing single-root identity and use the unchanged
single-root iteration. Multi-root requests use a separate numerical identity.

The block method projects the existing matrix-free action onto a fully
reorthogonalized trial space, retains all requested Ritz vectors at restart,
and independently measures every electronic residual. Default starting column
`j` is `cos(pi (i+1/2) j / D)`; supplied starts are available through
Rust and must be finite independent columns. Residual directions use two-pass
modified Gram–Schmidt; a bounded coordinate completion handles dependence.
Converged roots remain in the trial space and are remeasured rather than frozen.
This is not a preconditioned LOBPCG or Jacobi–Davidson implementation.

`resource.spectral.roots.states` contains ascending electronic/total energies
and per-root residuals. The block also reports the measured maximum entry of
`XᵀX-I` and coordinate-completion count. Primary spectral energy/residual fields
still describe the first state; the shared stopping reason describes all states.
Any unconverged state causes `SPECTRAL_RESIDUAL_NOT_REACHED`. Root indices are
energy order within the searched subspace, not spin or spectroscopic labels;
a converged block can still miss a lower invariant eigenspace. No global-root,
physical-energy, floating-point-enclosure or root-derivative certificate is made.
SCF energies, quantum cost formulas and existing budgets are unchanged.

Rust callers use `SpectralSector::lowest_ritz_pairs` or
`qemicore_resource::hamiltonian::sector::block::solve_roots` with the existing
`SectorSolverOptions`. Returned phase-fixed coefficients stay charged to `Ctx`
until the block is dropped. Shape-only `block::work_plan` and
`block::maximum_work_plan` match iteration admission. Scratch is
`O(D m + D roots + m² + n²)`; supplied factors/sector storage are additional.
No determinant-space matrix or four-index integral tensor is formed. Memory,
cancellation, finite arithmetic and root orthogonality are checked. Neither
solver selection nor production-scale convergence timing is claimed.

## Error budgets

A resource result carries a shared `resource.budget` and one budget per
encoding row. Both are prospective quantum-energy budgets, separate from the
classical result's `unc`.

### The resource budget

`resource.budget` exposes the prospective quantum-energy terms, confidence
labels and combination policy in JSON and Markdown. It is separate from
`CalcResult.unc`, which describes the classical energy actually computed.
`resource.budget_omits` continues to name missing contributions, and on
all-electron and retained-interaction jobs `resource.budget.omitted` now
repeats that list (after any scope statement an enclosed diagnostic put there
first, which the list names as well, so with that diagnostic those statements
appear twice, as in each encoding's budget); ECP and X2C jobs carry their
route's scope statement there instead.
Because some contribution is always unestimated — the logical error at
least — the budget has no total and no overall confidence label:
`Budget::total` is `(NaN, NaN)`, and `Budget::basis` and `Budget::dominant`
are `None`, as for every `resource.encodings[].budget`. Earlier builds left the
resource-level `omitted` empty on all-electron jobs, so a total could be read
from a partial budget; cached results of that shape are recomputed, not served.
`precision_is_dominant` compares the estimated terms only: `false` means an
estimated term already exceeds the precision, `true` says nothing about a
contribution the budget omits. It is always `false`, and not a comparison,
with `task.active_space.diagnostic = "enclosed"` and on ECP, X2C and
retained-interaction jobs, which make no dominance claim.

An active space normally contributes one `active_space` term. The exception is
an open-shell `ECP-ROHF` or `X2C-ROHF` window, for which no diagnostic is
defined: `resource.active_space.correlation_outside` is `null`, its sibling
`correlation_outside_omitted` holds the reason, and `resource.budget.omitted`,
`resource.budget_omits` and every `resource.encodings[].budget.omitted` name
`active-space truncation — not estimated: ...` once where the term would
stand. The budget does not say that every orbital is active, and it carries no
zero-width term: the contribution is unknown. The one case in which it is
known is a window of every orbital and every electron, where those lists name
`active-space truncation — nothing is truncated: ...` instead; that too is a
named reason and not a term, because nothing was computed, and it does not
carry the full-space wording's promise that a chosen space would be estimated.
`resource.active_space.spin_electrons`
gives the active `[alpha, beta]` counts there, and is absent for a
closed-shell selection, where each is `electrons / 2`.

### Basis-incompleteness term from a basis ladder

A resource job that names a correlation-consistent ladder with method MP2
composes the ladder's basis-incompleteness term into this budget and into
every encoding's budget:

```json
{
  "method": {"method": "MP2", "basis": "cc-pV[DT]Z"},
  "task": {"prop": "resource"}
}
```

The Hamiltonian is built in the largest rung (`cc-pVTZ` here); the smaller
rungs run only for their energies. The classical energy is extrapolated, the
Hamiltonian is not, so its term is the whole remaining basis error of that
rung: the last Hartree–Fock increment, plus the distance of the largest rung's
MP2 correlation energy from its `X⁻³` limit, plus that extrapolation's own
residual (with two rungs the whole correction again; with three the
disagreement of the two adjacent pairs). It is one-sided — `plus` is zero,
because a finite-basis ground state lies above the complete-basis one — and
`Heuristic`: Hartree–Fock and second-order increments standing in for the
basis dependence of the exact-in-basis energy, neither a bound nor calibrated.
`resource.basis` records the largest rung, the rung count and the three
components, so the term can be re-derived from the result. `λ`, the query
count, the registers and the single-factorization, double-factorization and
tensor-hypercontraction allowance searches are those of the same job in the
largest rung alone; only the budget changes. (`joint_allocation` is refused
with any ladder, as with cc-pVTZ alone: its 64 MiB payload envelope is sized
by the basis the Hamiltonian is built in.) The term is listed beside the
precision, factorization and active-space terms (with the default `mp2`
diagnostic, and with `nevpt2` where the largest rung is within its 32-orbital
limit); listed, not summed, since the budget states no total. Every rung runs
with the job's own Fock build, so a density-fitted job's term is built from
fitted increments and differs slightly from the dense job's. For helium in
`cc-pV[DT]Z`
the term is 12.1 mHa against a cc-pVTZ full-CI energy 3.5 mHa above the
non-relativistic limit (2.2 mHa above the cc-pVQZ full CI); one atom, measured
in `tests/tests/resource_basis_budget.rs`, and not a coverage claim.

The classical `unc` of the same job describes the extrapolated energy it
reports. Its basis term is the extrapolation's residual alone, and its MP2
method term is the full-CI-derived multiple of the extrapolated correlation
energy in `energy.correlation`. Earlier builds scaled that term by the largest
rung's correlation energy, which is narrower (35.7 against 38.2 mHa for H2 in
`cc-pV[DT]Z`) and could not be re-derived from the result; no MP2-ladder
result, energy or resource, was then served from a store as current. Such
results are now served, and ones stored by an earlier build are recomputed
once.

No term is composed, and `budget_omits` says why, for a job in one basis set,
for a Hartree–Fock ladder (its increment does not describe the correlation
energy's slower convergence), with `task.active_space.diagnostic = "enclosed"`
(whose eight-orbital limit is below every ladder's largest rung in any case),
and on the ECP, X2C and retained-interaction routes, which build one basis.

### Encoding-specific quantum-energy budgets

**Encoding-specific quantum-energy budgets (2026-09-12).** Ordinary factorized
resource jobs now return `resource.encodings[].budget` for both SF and DF.
These are prospective quantum-energy budgets, not the classical result's `unc`
and not interchangeable with the shared `resource.budget`. The latter retains
the pre-encoding factorization/QPE/active-space accounting for compatibility.
No new input knob is required: SF and DF still use the existing Cholesky
threshold, register widths, QPE precision and corrected one-body operator `T′`.
Energies, identities and cost formulas are unchanged.

The distinction matters because the cost path keeps `T′` fixed while truncating
two-body factors. The corrected-operator and omitted-scalar conventions follow
[Lee et al., Appendix B, Eqs. (B3)–(B7)](https://arxiv.org/abs/2011.03494);
the error bounds below are Qemicore's explicit operator-difference accounting.
For represented factors `V`, define
`A(V) = −K_V(I)/2 + J_V(I)`. The normal-ordered operator implied by the encoding
is `h_enc = T′ − A(V)`, which need not equal the target `h`.
`budget::encoding_errors(&ctx, &h, &T_prime, &vectors, threshold)` computes:

- SF: `2 Σ_pq |T′ − [h + A(W)]|_pq`, a spin-summed one-body shift bound;
- DF: the reconstructed-factor replacement bound above, plus
  `2 Σ_pq |T′ − [h + A(V)]|_pq` for its own one-body shift.

The workflow adds each encoding's contributions to the prior factorization,
QPE and, when selected, active-space terms. Dense, direct and fitted paths all
use the operators they actually cost. The direct active-space path retains its
AO/core-folding and active-recompression bounds; the additional spectral and
one-body terms apply after that projection, with its nuclear/core constants fixed.
The MP2 outside-space diagnostic remains heuristic and conditional on the chosen
space. No error bound for a changing active-space selection is inferred.

Analysis retains one factor's eigensystem at a time and a lightweight eigenvalue
summary, not all orbital rotations or an `n⁴` tensor. Work is deterministic,
memory-admitted and cancellable. The bounds use ordinary f64, not outward-rounded
arithmetic; their source strings state that limitation. Each encoding budget's
`omitted` list includes finite coefficient/rotation precision, floating-point
enclosure and the inherited missing contributions. Its overall total is therefore
unavailable; Markdown explicitly says **not estimated**, while listing the known
terms. A smaller QPE precision alone does not certify total quantum-energy accuracy.

Older result payloads without encoding budgets remain readable, but those cached
resource answers are recomputed before being returned as current results.
The new budgets describe normal-ordered Hamiltonians with fixed nuclear/core
constants. The ideal amplified-operator scalar offset is now exported below;
circuit compilation remains unimplemented.
Automatic threshold allocation, finite-register error bounds and general
spectral SCF/correlated-solver dispatch remain open.

### Scalar energy restoration for SF and DF

**SF/DF scalar energy restoration (2026-09-12).** Native
`encoding::energy_offsets` takes the fixed corrected operator, original factors,
their corresponding retained spectral summary and typed nuclear/core energies.
It returns SF and DF offsets; ordinary resource jobs serialize each as
`resource.encodings[].energy_offset`. Old documents remain readable, but cached
encodings lacking this field are refreshed. Classical energies, cost formulas,
register widths and job identities do not change.

For `O(M) = sum_(pq,spin) M_pq a†_p a_q`, define `C(M)=O(M)-tr(M) I`.
Completing the square gives the normal-ordered Hamiltonian as
`C(T′) + sum_l C(W_l)^2/2 + [tr(T′)-sum_l tr(W_l)^2/2] I`, before nuclei/core.
The costed amplification replaces each square by a weighted `2 A_l²-I`, where
`A_l=C(W_l)/s_l`; its omitted identity is another `+sum_l s_l²/4 = +λ₂`.
SF uses entrywise factor norms and DF retained-eigenvalue norms. These identities
follow from [Lee et al., Appendix B, (B3)–(B6) and the following amplification
paragraph, with Appendix C's rotated equivalent](https://arxiv.org/abs/2011.03494).

Thus add `one_body_trace + factor_centering + amplification + nuclear_repulsion
+ core_energy`, also reported as `total`, to the **unnormalized ideal encoded
eigenvalue**. Equivalently `E_total = λ e_block + energy_offset.total`.
Every offset field is Hartree. Do not add it to an already restored classical
total energy. DF traces are computed from retained eigenvalues; truncation can
change its offset independently of SF even though T′ is fixed. Empty retained
factors contribute zero and do not require normalization or division.

The `amplified-sf-df/1` convention is explicit in JSON and Markdown. The routine
uses constant-sized scratch, checks cancellation and refuses nonfinite inputs,
inconsistent summary counts or arithmetic overflow. The caller must supply the
corresponding summary; the routine does not repeat its eigendecomposition.
This is an ideal real-arithmetic identity evaluated in f64, not an outward-rounded
enclosure, compiled circuit, phase-unwrapping algorithm or finite-register accuracy
certificate. It restores the *represented* Hamiltonian, not errors from the basis,
factorization, active space, synthesis or QPE; those remain in the separate budget.

## Single and double factorization: finite-register precision

The SF and DF rows carry bounds for replacing ideal coefficients, orbital
angles and uniform superpositions by finite registers. The widths are the
`task.encoding` keys of "Register widths" above.

### SF coefficient precision

**Nested SF coefficient precision (2026-09-15).** Factorized resource jobs now
include `resource.encodings[0].coefficient_precision` and one additional Numeric
Bound term in the SF-specific budget. No new job key or dependency is required.
The existing `coefficient_bits` applies to both root and conditional pair alias
tables; full and active dense/direct/fitted resource paths share this model.

The root table selects the one-body branch or an individual factor. Conditional
tables use q-major triangular pairs: diagonal mass `|M_pp|`, off-diagonal mass
`|M_pq+M_qp|`, with ideal spin and pair-swap averaging. Quantization therefore
preserves Hermiticity. The amplified form follows
[Lee et al. (2021), Appendix B](https://arxiv.org/html/2011.03494v3#A2).
Writing `C(M) = sum_(pq,spin) M_pq a†_p a_q - tr(M) I`, the actual operator is
`lambda [q0 C(B0) + sum_l ql (2 C(Bl)^2 - I)]`, where q comes from exact integer
alias outcome counts and B from the corresponding finite conditional tables.

The native error model compares that operator to the ideal one. It adds root
coefficient changes and conditional matrix changes; squaring contributes the
bound `2 eta (r+t)`, where eta is the entrywise normalized-matrix difference and
r/t are the original/finite entrywise norms. The **original ideal scalar
restoration stays fixed**, including nuclei, core and amplification identity.
The changed finite amplification identity is part of the error rather than
being silently removed by recentering. Cost normalization, rank, logical counts
at a given width and classical results are unchanged.

The JSON block records each root label's original/finite weight, matrix norms,
L1 error and contributions, plus the summed bound in Hartree. Markdown reports
the decomposition and notes when it exceeds QPE precision. This is separate
from the classical `unc` and shared resource budget. Missing, stale or internally
inconsistent cached coefficient reports are recomputed; `--verify-cache` performs
the stronger independent replay. Old result documents remain readable, and
omitted versus explicit default-width job identities remain identical.

The Rust APIs are `encoding::sf_precision::prepare_branch` (actual table and
normalized matrix) and `analyze` (root table and streamed branch diagnostics).
Peak admission is O(n²+L), excluding input factors; conditional tables are not
all retained. Cancellation returns no partial analysis. Input symmetry uses the
existing `1e-9` tolerance and its Hermitian part; this is not an eigenvalue claim
for arbitrary non-Hermitian inputs. Normalization and bound arithmetic are
ordinary f64, not outward-rounded enclosures. The later sections describe the
DF and THC coefficient models and workflow integration. THC rotation/preparation,
SELECT/reflection synthesis and complete circuit-error allocation remain open.

### DF coefficient precision

**DF job budgets (2026-09-20; scoped verification complete).** Factorized resource jobs
now attach `resource.encodings[].df_coefficient_precision` to the DF row using
the spectra retained for its cost. The existing `task.encoding.coefficient_bits`
controls both root and conditional tables; `rotation_bits` still affects costs
but does not acquire a rotation-error certificate. Metadata reports each
conditional eigenvalue count (one-body first, including zero-count factor
diagnostic labels), the compact root-to-original-label map, normalized spectral
errors, root/conditional contributions and the
fixed-rotation/offset convention. One Numeric Bound term enters the DF-specific
budget; classical `unc`, the shared resource budget, ideal offsets and QPE
targets retain their conventions. The overall uncertainty remains unestimated
because other errors are omitted. Missing or inconsistent cached DF precision
metadata triggers recomputation; `--verify-cache` independently replays even
internally consistent records. Old documents deserialize without the additive
field. Reports and capabilities expose the model and exclusions. Workflow and
standalone verification pass; no complete circuit or chemical-accuracy
certification is implied.
Each encoding's coefficient warning compares its bound to its own QPE precision.
An SF allocation can therefore remove the SF warning while DF still warns
against its own precision; DF uses the parent request unless a DF allocation
selects a candidate. Neither warning is a verdict about the other encoding.

### DF orbital-angle precision

**Opt-in DF orbital-angle job budgets.**
Set `task.encoding.df_rotation_precision = true` alongside the existing
`rotation_bits` and `coefficient_bits` controls on a factorized resource job.
False and omitted canonicalize identically and retain the default coefficient-only
budget. The true request adds `resource.encodings[].df_rotation_precision` only
to a DF row. Its rotation-only bound enters one separate Numeric term; the existing
coefficient term remains unchanged, and `combined_bound` is diagnostic rather
than a third budget term. Reports retain the finite-angle convention and omitted
errors. Cached results missing or inconsistent with the requested model refresh;
`--verify-cache` independently recomputes even locally consistent metadata.

When DF allocation selects a candidate, this analysis uses that candidate's
threshold and coefficient width, not the baseline spectrum. It does not change
the selected cost, QPE remainder, scalar offset or allocation history. The existing
allocator's searched allowance excludes rotation error: enabling this diagnostic
does not turn its selected candidate into a complete error-allocation solution.
An absent DF row stays absent without fabricated rotation metadata. Classical
energy/uncertainty, shared resource precision and other encodings are unchanged.

### Finite uniform preparation

**Explicit finite uniform preparation (2026-09-21; scoped verification complete).**
For matching SF/DF preparation error accounting and native logical costs, add:

```toml
[task.encoding.uniform_preparation]
root_bits = 12
conditional_bits = 12
```

Both widths are required and lie in 3–64. They are distinct from alias
`coefficient_bits` and orbital `rotation_bits`. Absence of the block preserves
the legacy cost transcription; the opt-in variant costs the actual triangular
SF pair count (including odd spatial dimensions) and the declared angle widths.
`resource.encodings[].uniform_preparation` reports padded registers, direct
failure probabilities, finite root probabilities and the uniform-only bound.
That bound is added once beside coefficient and optional DF orbital-angle terms;
classical energies, ideal scalar restoration and `task.precision` are unchanged.
The latter is a QPE allowance, not a total algorithmic accuracy target.

SF uses two padded orbital registers. A valid fraction below one quarter cannot
be prepared with certainty by one amplification round, even at 64 angle bits;
the resulting failure is retained, not postselected away. DF uses the actual
compact nonempty-factor rows and retained spectral lengths. Logical, physical
and factory scenarios use the matching native cost variant. Cache guards replay
preparation and cost arithmetic; only full cache audit recomputes the chemistry.

The top-level fixed-width block rejects `sf_allocation` and `df_allocation` in
the same request. For preparation-aware allocation, use the nested SF/DF search
windows described below instead; both job paths include preparation error.
THC is unaffected. Catalyst initialization,
gate synthesis, routing, physical faults and outward-rounded arithmetic remain
outside this bound. DF orbital errors remain omitted unless
`df_rotation_precision = true`. This is not a compiled-circuit or complete
quantum-energy certificate and requires no external chemistry runtime.

## Tensor hypercontraction

A THC row is added to a factorized resource job on request. The fitting
library and its cost formulas are under "Rust API: tensor hypercontraction"
below.

### THC resource jobs

Add `"encoding": {"thc": {"rank": 3}}` to a resource task, with
`engine.cholesky_threshold` present. This complete H₂ request runs through the
standalone CLI without external chemistry engines or data downloads:

```json
{
  "mol": {"geom": "H 0 0 0\nH 0 0 0.74"},
  "method": {"method": "RHF", "basis": "STO-3G"},
  "engine": {"cholesky_threshold": 0.01},
  "task": {"prop": "resource", "precision": 0.001,
           "encoding": {"thc": {"rank": 3}}}
}
```

Rank is an explicit leaf count, or search ceiling when an allowance is supplied,
and must lie between `n` and `n(n+1)/2`, where `n` is the
actual full or selected active spatial dimension. Dense, direct and fitted
resource paths share the same native THC implementation. The optional controls
inside `thc` are `objective` (`"factors"`, the default, or `"integrals"`),
`max_iterations` (default 500, range 0–10000),
`residual_target` (default 1e-8, finite in [0,1)), `gradient_tolerance`
(default 1e-8, positive finite), and `metric_cutoff` (default 1e-10,
range 1e-14–1e-2). Resolved defaults enter the job identity; absent THC leaves
existing identities and SF/DF output unchanged. Shared coefficient and rotation
register widths also apply to THC.

For example, `"thc": {"rank": 3, "objective": "integrals"}` selects the
full-integral objective. Explicit `"factors"` has the same canonical identity
as an omitted objective; `"integrals"` has a distinct identity and algorithm
version. Integral-objective plans add a conservative fit-workspace component
using the AO pair-count upper bound on the number of factors. This is not a
whole-pipeline peak-RSS guarantee. Their timing estimate is explicitly unavailable
because the SCF timing model does not cover the integral-fit iterations.

The appended THC `resource.encodings` record retains `thc_fit`: versioned algorithm,
resolved controls, stopping reason, accepted loss history, residual, gradient,
metric ratio and replacement bound. A non-target stop emits
`THC_RESIDUAL_NOT_REACHED`; its costs still describe the actual fit. Reports
include these diagnostics, a separate encoding budget, scalar restoration and
serial factory scenario. Cache records missing requested THC diagnostics are
recomputed. Integral fits additionally report `factor_relative_residual`, keeping
the two residual meanings separate. Requested objective, resolved controls and
algorithm version must match cached diagnostics; incomplete records are refreshed.
This does not change the classical energy or SCF/correlated solver.

THC budgets retain prior Cholesky, active-space and QPE terms and add the fit
replacement bound at **fixed normal-ordered h**. Unlike SF/DF's fixed-T-prime
convention, fitted J/K corrections are used and no extra one-body substitution
term or amplification identity is added. Basis, finite-register and roundoff
omissions still prevent an overall quantum-energy accuracy claim.

### Automatic THC rank selection against a replacement allowance

Add `"replacement_target_ha": 1e-8` inside `task.encoding.thc` to search ranks
automatically. For example:

```json
"encoding": {
  "thc": {"rank": 3, "objective": "integrals", "replacement_target_ha": 1e-8}
}
```

Here `rank` is the inclusive ceiling. Every integer rank from the actual full
or active spatial dimension `n` through that ceiling is fitted independently
from deterministic `pair_leaves`, with the same local-fit controls. The first
fit whose fixed-normal-ordered-h replacement bound is at most the allowance
is selected. A loose allowance can select a rank below the ceiling; costs,
normalization, scalar restoration and budget terms all use that actual fit.

If none passes, the fit with the smallest measured bound is retained (ties
favor the earlier rank), `thc_fit.rank_search.met` is false, and
`THC_RANK_TARGET_NOT_REACHED` is reported. Every tested rank, local stop,
accepted-step count, objective/factor residual and replacement bound appears
in the JSON decision history; the report includes a candidate table. Rank
selection and local optimizer stopping are distinct: a local residual target
can be missed while a loose replacement allowance is met, or vice versa.
Fit errors and cancellation abort, including cancellation from candidate
progress callbacks; they never yield a partial passing search result.

The positive finite allowance is in Hartree and participates in job identity.
Omission preserves existing fixed-rank identities and output. Cached searches
must carry a current, internally consistent candidate history and selected rank;
missing or tampered decisions are recomputed. Search planning admits the maximum
fit workspace, concurrent current/best storage, generated initial leaves and
candidate history before starting. Timing remains unavailable rather than
reusing the single-SCF timing estimate for multiple nonlinear fits.

The standalone Rust API is `thc::rank::select(ctx, vectors, Controls { min_rank,
max_rank, replacement_target: Energy::hartree(...), fit: Settings { ... } })`.
It permits any valid positive minimum; resource jobs require at least `n` leaves
for their circuit model. `rank::workspace_bytes` exposes conservative admission,
excluding caller-owned original factors. Large retained storage remains charged
until `Selection` is dropped, following the existing small-allocation threshold.

This is an allocation for **THC replacement only**, evaluated by the existing
triangle/Weyl formula in ordinary f64. Prior Cholesky/DF, active-space, basis,
QPE, finite-register and physical-model errors are not absorbed into it; the
existing budget keeps its omissions. Search establishes the first passing
candidate under this deterministic local-fitting policy, not a globally minimal
rank, optimal logical cost, chemical accuracy or an outward-rounded enclosure.

### THC coefficient precision

`encoding::thc::precision::{analyze, analyze_transformed}` takes the same inputs
as the corresponding ideal logical analysis. It adds a finite alias sampler
over all corrected one-body eigenvalues and unordered THC core pairs. The
sampler retains zero labels and exact integer outcome counts. Off-diagonal
pairs use equally weighted operator orders, preserving Hermiticity for
nonorthogonal leaves; diagonal pairs are counted once with half the core weight.

The returned `bound` is the sum of absolute signed coefficient changes at the
unchanged ideal lambda and electronic offset. It bounds replacement of the
declared ideal-orbital Hermitian operator, not total quantum-energy error.
The result includes labels, ideal/encoded weights, per-label differences,
sampler rows/counts, one-body and normalized-leaf witnesses, and unchanged
logical costs. Nuclear/core constants remain separate. The physical spatial
basis must be orthonormal; transporting factors alone does not prove that.

`workspace_bytes(n, rank)` quotes a conservative full peak envelope, charged
to the parent until the output drops. Source arrays are additional. The API
checks cancellation and memory and constructs no four-index ERI tensor.
Ordinary full/active THC resource rows and retained transformed THC rows now
carry `thc_coefficient_precision` and one separate Numeric budget term. The
existing `task.encoding.coefficient_bits` controls both the sampler and cost;
no new input flag is required. Primary classical energies/uncertainty, ideal
cost normalization, QPE allowance and scalar restoration retain their conventions.
Exact keep thresholds, outcome counts and denominators are decimal strings,
including widths whose integers exceed u64. Every branch and normalized orbital
witness is retained, with a versioned binding to ideal costs and offsets.

Cache reuse requires current diagnostics, the requested width, witness binding,
native alias-table reconstruction and exact coefficient/budget consistency.
Missing or changed diagnostics refresh. These checks are not authentication or
an independent chemistry proof; `--verify-cache` recomputes the whole typed
scientific result. Memory planning covers native and wire work; ordinary THC
cache reads use a shape-derived byte cap and a conservative decoded envelope.
The integration is verified across ordinary full/active backends, both fit
objectives/rank search, retained open-shell rows and automatic THC winners.
Exact-plan admission also covers cache audits: only the live cached-result
reservation credits the already planned cache portion, never native work or
unrelated reservations. Combined spectral/sparsity diagnostics retain this rule.
Rotation, uniform/spin/pair-order preparation, synthesis, QPE, fitting and prior
errors remain separate; eigensolver and floating-point errors are not enclosed.

### THC orbital-rotation precision

`encoding::thc::rotation::{analyze, analyze_transformed}` takes the same fitted
or transported inputs, QPE precision and `PrecisionSettings`. It composes the
finite coefficient sampler with the existing independent orbital Givens model
at `rotation_bits`, retaining each angle's ideal/finite value and signed integer
turn numerator, normalized input and reconstructed orbital. Rounded orbitals
need not form an orthogonal basis; they are separate controlled preparations.
No basis repair or post hoc normalization is performed.

For each orbital, projector error `d` implies centered spin-summed occupation
error at most `2d`. Squared/symmetrized pair errors add both occupation bounds,
capped at two. Each contribution uses the absolute **finite** coefficient.
The returned `rotation_bound` is separate; `bound` adds it to the owned
`coefficients.bound` once. Original lambda, costs and electronic/nuclear/core
restoration conventions stay fixed. In particular, no scalar correction is
recomputed from rounded leaves. Source scalar offsets are in `coefficients`.

`workspace_bytes(n, rank)` includes both coefficient and retained rotation
envelopes, all charged until output drop; caller-owned sources are additional.
Native code constructs no four-index tensor or Fock-space matrix. Cancellation
is checked at coefficient, orbital, pair and publication boundaries.

The Rust API alone does not change job behavior. Set
`task.encoding.thc_rotation_precision = true` to enable it for actual ordinary
or retained THC resource rows (including selected automatic providers). Omission
and false retain coefficient-only accounting and canonicalize identically.
`rotation_bits` supplies the existing angle width, not an automatic search.
This control does not create a THC row when none is otherwise available.

Results retain `thc_coefficient_precision` and additionally publish
`thc_rotation_precision`: all ideal/rounded orbital columns and angles, exact
signed decimal turn numerators, finite-weighted per-label contributions and
separate coefficient, rotation and combined bounds. Only the rotation bound is
added as a new Numeric term. Classical results, other encoding rows, ideal
lambda/costs and all scalar restoration parts stay unchanged at fixed widths.
Markdown and capabilities disclose the same scope. Cache reads verify the
coefficient witness and replay native Givens preparation from its columns,
checking each angle, vector, contribution and budget term. A content binding is
consistency evidence, not authentication; full audits still recompute chemistry.
Planning covers native work and expanded bounded wire/cache decoding.

Uniform, spin and pair-order preparation, synthesis, QPE, fitting/upstream
errors, joint allocation and floating-point/eigensolver enclosure are not
included in this combined bound. No external runtime or data is required.

### THC flagged-preparation width

Set `task.encoding.thc_preparation_bits` to a width from 3 through 64. This applies
only to actual THC resource rows, including retained and automatic providers,
and does not create a missing THC row. Omission preserves existing behavior.
The control implicitly enables `thc_rotation_precision`; explicitly setting
that flag to false is a conflict. Implicit and explicit true canonicalize to
the same request. SF/DF uniform-preparation and allocation controls stay separate.

The result's `resource.encodings[].thc_preparation` contains both padded-label
dimensions, valid-label count, exact unsigned decimal angle numerator, ideal
and finite angles, good/bad amplitudes, raw success/failure/norm diagnostics,
reachability, finite and success-weighted coefficients, failure identity,
separate bounds and their combined sum. One preparation-only Numeric term is
added beside the coefficient and rotation terms; their combined bounds are
not added again. The final logical cost and serial/parallel physical scenarios
use this explicit preparation width. Classical outputs, other encodings,
fitting, ideal lambda/QPE steps and original scalar restoration stay unchanged.
Cost-dependent witness bindings may change even when the coefficient data do not.

Cache reads require the requested width and preceding coefficient/rotation
evidence, replay native flagged preparation, compare every diagnostic float bit
and label, and recalculate explicit logical costs and the separate budget term.
Hashes alone are insufficient; full audits still recompute chemistry. Native
work and expanded wire/decoder storage are admitted before computation/lookup.
Reports disclose low-density failure floors and residuals; increasing QPE steps
cannot reduce these preparation errors. This does not certify gate synthesis,
catalyst creation, physical accuracy, floating-point enclosure or joint allocation.

### Rank selection for a retained THC interaction

The complete standalone request is
[`examples/shared-interaction-rank.toml`](../examples/shared-interaction-rank.toml).
It requires no external chemistry engine or downloaded runtime data; the CLI
regression test uses this file for its JSON/TOML variants.

For an existing `engine.interaction` THC job, add a positive finite
`replacement_target_ha` (Hartree). For example:

```json
"interaction": {
  "kind": "thc", "cholesky_threshold": 1e-12,
  "rank": 3, "max_iterations": 0, "replacement_target_ha": 1e-8
}
```

With this option, `rank` is an inclusive ceiling, not the selected rank. The
native search starts at the full AO dimension, fits in a checked full canonical
overlap frame, and retains the first candidate meeting the allowance. If none
passes, it retains the smallest measured expression and emits
`THC_RANK_TARGET_NOT_REACHED`. Rank-deficient overlap is refused, not silently
projected. Omission/null preserves the existing explicit AO fit.

The same selected interaction is transported back for SCF, MP2 and full-reference
properties, and into full/active resource frames without refitting. Resource
rows cost the actual selected rank. `factorization.interaction.selection`
records the canonical/inverse hashes, identity residuals, candidate history and
met/unmet outcome. Fit diagnostics belong to that orthonormal fitting frame;
source Cholesky diagnostics remain AO quantities. The allowance is a native f64
fixed-normal-ordered-h replacement expression, not an outward certificate,
local-SCF-root or correlated-energy bound. It is separate from quantum precision,
source/basis/correlation errors and the incomplete total physical-error budget.
Automatic family choice and joint complete-error allocation remain open.
All 108 supporting, retained-workflow, focused-unit and standalone CLI cases pass,
including nonlinear/default controls, cache tampering/full audits, admission,
cancellation and 1/2/8-thread identity. Strict lint, documentation and workspace
checks also pass.

## Allocation against an algorithmic allowance

An allocation search takes one allowance in Hartree for the modeled
algorithmic errors of an encoding, evaluates every candidate of a declared
family and selects the cheapest feasible one. SF, DF and THC each have a
search; the last section compares them.

### SF rank, width and QPE allocation

**Joint SF rank/width/QPE allocation (2026-09-16).** Factorized resource jobs can
opt into a native search over supplied factor prefixes and shared root/conditional
coefficient widths:

```toml
[task.encoding.sf_allocation]
algorithm_target_ha = 0.01
min_rank = 1
min_bits = 1
max_bits = 64
```

The target must be positive and finite. Rank and width windows are inclusive;
the shown window defaults are canonical. Optional `max_rank` is a ceiling,
clipped to the actual full or active-space factor count; omission searches all
supplied prefixes. Factors are neither reordered nor refitted. The example
target is not a promise that any candidate will be feasible.

For each prefix, the allocator adds inherited **bounded factorization** terms,
the discarded suffix bound `2 sum_discarded ||W||_1^2`, the one-body bound
`2 ||S(T-prime) - [S(h) + A(S(retained W))]||_1`, and the nested coefficient
replacement bound above. Here `S(M)=(M+M^T)/2`, the norm is entrywise L1, and
`A` is the normal-ordering correction used to form T-prime. This matches the
Hermitian projection used by SF preparation. Nuclear/core constants stay fixed;
each candidate has its own ideal amplified-operator scalar restoration.

Only a positive remainder of the algorithmic allowance is assigned to QPE.
The selected candidate minimizes `(Toffolis, logical qubits, steps, rank, bits)`
over the entire requested family. Exhausted allowances and unrepresentable
logical counts are recorded without being selected. Complete candidate history
is retained in `resource.encodings[0].allocation`, with the selected index or
null. A selected SF row uses its chosen rank, bits, lambda, QPE steps, logical
and physical costs, factory scenario, offset and budget. The parent resource
precision/lambda/budget, classical result and other encodings stay reference
calculations. If the search is unmet, the original SF row is retained and
`SF_ALLOCATION_UNMET` is emitted; no successful allocation is claimed.

This is an **algorithmic allowance, not a complete energy certificate**.
Active-space heuristics and other inherited non-factorization terms remain in
the reported budget but outside this allowance. Uniform-state preparation,
SELECT/reflection synthesis, physical errors, complete DF/THC allocation and outward
rounding remain open. Optimality applies only to the supplied prefix/width
family, not to arbitrary factorizations or circuits.

The Rust entry point is `encoding::allocation::select`. Analyses are streamed,
with O(n²+L+K) extra storage excluding input factors for K candidates; native
history and report copies are separately admitted. Cancellation returns no
partial optimum. Planning includes this memory and marks allocation timing
`not_yet`. Missing or inconsistent cached allocation records are refreshed;
structural/arithmetic checks do not replace physical `--verify-cache` replay.

### SF allocation with preparation windows

**Preparation-aware SF allowance search (scoped verification complete).** Add explicit
windows inside the SF allocation block, rather than the top-level fixed-width
preparation block:

```toml
[task.encoding.sf_allocation]
algorithm_target_ha = 1.0
min_bits = 8
max_bits = 10

[task.encoding.sf_allocation.uniform_preparation]
min_root_bits = 6
max_root_bits = 8
min_conditional_bits = 6
max_conditional_bits = 8
```

All four preparation endpoints are required, inclusive, and lie in 3–64.
The full declared rank/coefficient/root/conditional family is evaluated.
Uniform preparation is added after coefficient error and before assigning the
positive QPE remainder. The selected SF row uses those actual widths, errors,
costs, factories and prefix-specific ideal scalar restoration; its allocation
history records the windows and each candidate's uniform-only bound. Reports
show the selected preparation bits. An exhausted search keeps the unallocated
reference, with `SF_ALLOCATION_UNMET`, not a false success.

DF/THC settings, classical energies and resource-level `task.precision` remain
unchanged. This nested block cannot be combined with the top-level fixed
`task.encoding.uniform_preparation` block. Absence of the nested block preserves
the earlier coefficient-only search and canonical identity. The target is an
allowance for the named modeled errors—not complete chemical/circuit accuracy;
active-space/physical errors, catalyst initialization, synthesis, routing and
numerical enclosures remain outside it. Candidate cache checks validate stored
arithmetic and selection; `--verify-cache` additionally recomputes the chemistry.

The search cannot remove error already inherited from the supplied AO/core/active
factorization. If `allocation.fixed_bound` already exceeds `algorithm_target_ha`,
no coefficient or preparation width can make that family feasible. Reduce the
upstream approximation (for example, tighten `engine.cholesky_threshold`) and
rerun before interpreting a larger bit width as better total accuracy. Dense
and direct paths may report different conservative bounds even when their
energies agree; an exhausted declared family is reported rather than hidden.
The same inherited-floor rule applies to the DF search below.

### DF threshold and width allocation

**Native DF allocation (2026-09-20; scoped verification complete).** The Rust
`encoding::df_allocation` API accepts strictly increasing nonnegative C41
thresholds, an inclusive 1–64-bit coefficient window, fixed 3–64-bit rotation
width, total modeled allowance and an inherited bound. It evaluates all pairs
using actual retained spectra, reconstructed-factor and fixed-T-prime errors,
then assigns the positive remainder to QPE and minimizes logical Toffolis.
Empty retained factor sets, exhausted allowance and unrepresentable counts stay
in the history as distinct unsuccessful outcomes. A selected candidate requires
its own ideal scalar offset, not the reference candidate's restoration. Shape
planning and retained-history memory admission are explicit. The opt-in job path
passes numerical, standalone CLI and strict verification within this scope:

```toml
[task.encoding.df_allocation]
algorithm_target_ha = 0.01
thresholds_ha = [0.0, 0.0001, 0.001, 0.01]
min_bits = 1
max_bits = 64
```

The explicit thresholds are never sorted or silently repaired. The allowance
does not promise a feasible candidate. The inherited bounded factorization,
actual spectral replacement, fixed-T-prime shift and coefficient bounds are
charged before QPE; physical and active-space heuristics remain in the budget
but outside this allowance. `resource.df_allocation` retains all candidates,
including unsupported empty factor sets and searches with no selected row.
Selection minimizes `(Toffolis, logical qubits, steps, retained factors,
retained eigenvalues, threshold index, coefficient bits)` over the whole family.
The selected DF row uses its own cost, QPE remainder, factory and scalar offset.
It can create a DF row when the reference truncation retained none. An unmet
search retains the reference row or its absence and emits `DF_ALLOCATION_UNMET`.
The classical result, parent resource budget/precision and SF/THC controls are
unchanged. Schema fields are additive; missing or inconsistent cached histories
refresh, and `--verify-cache` independently checks internally consistent records.
No calibrated timing estimate is available for the search.

Rotation/synthesis, uniform-state, physical and roundoff errors are
not certified, so a feasible candidate is not a complete accuracy certificate.

### DF allocation with a rotation-width window

**Joint rotation-width job allocation.**
Add either `min_rotation_bits` or `max_rotation_bits` inside
`task.encoding.df_allocation` to enable the joint threshold/coefficient/angle
search. The omitted endpoint defaults to 3 or 64, respectively. Both absent
preserve the legacy coefficient-only allocation and canonical identity. A
rotation window automatically enables `df_rotation_precision`; explicitly
setting that flag false is contradictory and refused.

```toml
[task.encoding.df_allocation]
algorithm_target_ha = 0.01
thresholds_ha = [0.0, 0.0001, 0.001]
min_bits = 4
max_bits = 20
min_rotation_bits = 8
max_rotation_bits = 24
```

This allowance is illustrative and need not be feasible for a given molecule.
`resource.df_allocation` retains the angle window, actual angle width and
rotation-only bound for every candidate, including unsuccessful ones (an empty
retained factor set has no fabricated error bound). The selected DF row uses
its own angle/coefficient widths, QPE remainder, factory, ideal scalar offset
and reconstructed rotation metadata. Coefficient and rotation terms each enter
its budget once. Its reported rotation bound must agree bitwise with the search.
The enclosing `task.encoding.rotation_bits` remains the reference width for an
unmet search, and other encodings keep their own settings. Histories, selected
widths, sums, costs and metadata are checked before cache reuse; independent
`--verify-cache` replay remains necessary for physical recomputation. Job
verification is not a circuit certificate.

### DF allocation with preparation windows

**Preparation-aware DF allowance search (scoped verification complete).** The independent
DF search also accepts explicit nested preparation windows:

```toml
[task.encoding.df_allocation]
algorithm_target_ha = 1.0
thresholds_ha = [0.0, 0.01]
min_bits = 8
max_bits = 9
min_rotation_bits = 8
max_rotation_bits = 9

[task.encoding.df_allocation.uniform_preparation]
min_root_bits = 6
max_root_bits = 7
min_conditional_bits = 6
max_conditional_bits = 7
```

All four preparation endpoints are required and ordered within 3–64. This
search includes orbital error: omitted orbital endpoints default to 3–64,
and explicitly disabling `df_rotation_precision` is refused. Declare bounded
orbital windows to control exhaustive search work. Every threshold/coefficient/
orbital/root/conditional combination remains in `resource.df_allocation`;
an empty factorization retains the widths with an unavailable, not zero,
preparation bound. The selected DF row uses its own QPE allowance, coefficient,
orbital and preparation widths, matching costs and separate budget terms.
Orbital diagnostics are attached before preparation accounting, so neither
term is counted twice. Native counts and bounds must match the selected row.

An unmet search preserves the reference DF row or its absence and emits
`DF_ALLOCATION_UNMET`; it does not claim the allowance was achieved. SF/THC
rows and classical results remain unchanged. Independent SF and DF nested
searches may coexist, but the top-level fixed preparation block remains
incompatible with allocation. Missing nested windows preserve older identities
and behavior. This is a modeled algorithmic allowance, not a complete physical
or circuit certificate: active-space error, catalyst initialization, synthesis,
routing, physical faults and outward-rounded numerical certification remain
outside it. Ordinary cache checks validate history arithmetic and selection;
full `--verify-cache` replay checks the underlying calculation.

### THC allocation

`task.encoding.thc_allocation` supplies a positive `algorithm_target_ha` and
three required inclusive two-element arrays: `coefficient_bits` (1..64),
`rotation_bits` (3..64), and `preparation_bits` (3..64). An optional
`rank_window = [min, max]` independently fits every rank in that interval using
the ordinary `task.encoding.thc` fit settings. The actual spatial dimension
must satisfy n <= min <= max <= n(n+1)/2. With no rank window, allocation searches
widths on the existing fixed or replacement-rank-selected THC fit.

For example, the encoding portion of a factored H2 resource job can be:

```toml
[task.encoding.thc]
rank = 2
max_iterations = 0

[task.encoding.thc_allocation]
algorithm_target_ha = 0.02
coefficient_bits = [12, 14]
rotation_bits = [12, 14]
preparation_bits = [12, 14]
rank_window = [2, 3]
```

The target covers bounded inherited factorization, each actual fit replacement,
finite coefficients, orbital angles, flagged preparation and remaining QPE.
It is **not** a complete chemical-accuracy target. Active-selection, source
model, physical, synthesis/catalyst and roundoff omissions remain separate.
Every declared candidate is evaluated; total Toffolis, qubits, steps, rank and
widths determine the deterministic minimum. The selected row uses that fit,
its original lambda/scalars and its actual QPE allowance. Serial and parallel
factory estimates use the same selected counts. Other encodings and the
resource-level QPE stay reference estimates.
If a valid logical allocation overflows native factory arithmetic, that serial
or parallel factory scenario is explicitly unavailable. The logical allocation
and its requested precision are retained; unavailable physical counts do not
constitute a hardware estimate. Non-numeric errors still propagate.

Retained and automatic providers apply width allocation only to actual THC
rows, using their transported factors without refitting the SCF Hamiltonian.
A rank window is refused on retained providers and when ordinary THC's older
`replacement_target_ha` rank policy is supplied. Explicit false
`thc_rotation_precision` and a competing fixed `thc_preparation_bits` are refused.
Omission of the allocation block preserves previous behavior and identity.

Results retain the complete tagged fixed/family decision under
`resource.encodings[].thc_allocation`. If no candidate has feasible,
representable costs, the row keeps an unallocated reference estimate (using the
minimum requested preparation width) and emits `THC_ALLOCATION_TARGET_NOT_REACHED`.
The failed history is not discarded or presented as target success.

Allocation cache hits require full native job recomputation and exact typed
scientific-field comparison, including signed zero; no cache speedup is
promised. Computation precedes bounded lookup, so cached decoding never competes
with a second full-job admission. The plan includes both decoded result owners
and bounded comparison buffers. Audited mismatches preserve stored evidence.
The conservative history-plus-THC-witness payload ceiling is 64 MiB; narrow
explicit windows if planning refuses that bound. Native Rust allocation APIs
retain their own independently checked memory limits.

### Cross-representation allocation

Set `task.encoding.joint_allocation = true` alongside one or more explicit
`sf_allocation`, `df_allocation` and `thc_allocation` blocks. All enabled blocks
must have the same positive `algorithm_target_ha` (bit-identical values).
SF and DF require `uniform_preparation` search windows; DF includes orbital
rotation accounting. Existing per-family validation and canonical controls
still apply. Omission or `false` preserves the legacy canonical identity.

`resource.joint_allocation` selects the minimum total Toffolis, then logical
qubits, steps and SF/DF/THC order across every feasible candidate. It references
complete histories in the SF row's `allocation`, resource `df_allocation` and
THC row's `thc_allocation`, without copying them or repeating their searches.
Each family entry records its selected candidate, optional THC rank-history
index and matched logical counts. An exhausted union has no winner and emits
`JOINT_ALLOCATION_TARGET_NOT_REACHED`; unallocated reference rows cannot win.
Markdown reports show the decision and each family's costs.

Ordinary and active-space jobs use shared Hermitian reference matrices. THC
may search widths of one fit or the explicitly requested independent rank
family. Retained/automatic SCF providers permit width allocation only and are
never refitted. A requested THC allocation without an actual supported THC
row is refused, including when an automatic provider selects a non-THC model;
the declared union is never silently narrowed. Classical results and the
resource-level reference precision are not replaced by the joint decision.

Whole-job planning includes source copies, complete histories, output and
bounded replay storage before computation. Cache reuse recomputes the entire
native job and compares all scientific fields exactly, including floating-point
bits; audited mismatches preserve stored evidence. This is verification, not
cache acceleration. The conservative joint payload envelope is capped at
64 MiB; narrow explicit windows if planning refuses it. No external chemistry
runtime, imported dataset or additional dependency is required. Source/model,
active-space, physical, gate-synthesis/catalyst and roundoff omissions remain:
this is not complete physical-accuracy certification.

Use `qemicore plan` to inspect admission before running. Combined searches can
exceed the CLI's default 4 GiB ceiling even for small systems because decoded
cache owners and complete histories are quoted conservatively. An explicit
`--memory-gib` ceiling changes admission, not job identity or scientific controls.

## Magic-state factories

Every factorized row carries a serial factory scenario; the parallel,
optimized and heterogeneous scenarios are requested per job. All are
heuristic models, not hardware certificates.

### The serial factory scenario

**Native magic-state factory scenario (2026-09-12).** Every factorized molecular
resource encoding now carries `resource.encodings[].factory`, separately from
its legacy data-only `physical_qubits`, `code_distance` and `seconds` fields.
The new record is either `status = "estimated"` with `resources` and `model`,
or `status = "unavailable"` with a reason and the attempted model. Older payloads
without this field remain readable; old cached reports are recomputed before
being returned as current results. No input setting, classical energy, quantum
energy budget, logical count or job identity changes.

The native Rust entry points are `factory::fifteen_to_one(&ctx, input_error)`
and `factory::estimate(&ctx, code, device, logical_qubits, toffolis, settings)`.
The former computes ideal acceptance and conditional output error for independent
Z errors by summing all syndrome/parity classes in a fixed-order dynamic program.
It does not replace the full expression with its small-error `35p³` limit.
The latter searches concatenation levels and odd distances under an explicitly
**heuristic serial schedule**, using one reusable factory block.

The protocol uses 11 tiles for 11 distance-scaled time steps; the noise law is
per tile per code cycle, and each tile costs `2d²` physical qubits including
measurement qubits. These conventions are from
[Litinski, §3.3 and Eq. (10)](https://arxiv.org/abs/1808.02892).
The state demand is four T states and one additional ancilla per Toffoli using
the measurement-assisted construction of [Jones](https://arxiv.org/abs/1212.5069).
No circuit is compiled, and the assumed Toffoli consumption time is not T-depth.

The following schedule is Qemicore's model, not the paper's optimized layout:

- One 11-tile block is reused at every level; preparation and computation do
  not overlap. Reserve 15 intermediate-storage tiles for each non-leaf level,
  plus four ready-to-consume T-state tiles and the extra Toffoli ancilla.
- A rejected parent batch discards all 15 prepared children. Expected steps
  obey `t_l = (15 t_(l−1) + 11)/a_l`, starting from zero; expected raw inputs
  obey `r_l = 15 r_(l−1)/a_l`, starting from one.
- Total expected cycles are `d × (N_T t_L + N_Toffoli × toffoli_steps)`.
  All reserved tiles, including idle data and stored states, are charged for
  this full duration. This is not a high-probability deadline.
- Modeled failure is `N_T p_out + N_tiles × expected_cycles × p_L`. This is a
  dimensionless heuristic probability, never a Hartree energy-error term.

Workflow defaults are injection error `1e-3`, physical gate error `1e-3`, cycle
time `1e-6` seconds, failure target `0.01`, at most three levels and odd distances
3–255, and one assumed `d`-cycle consumption step per Toffoli. The surface-code
law uses prefactor `0.1` and threshold `1e-2`. All assumptions and search limits
travel in the model string. The Rust API permits explicit alternatives within
its validated domain; the serial scenario has no corresponding job-input
controls (the parallel, optimized and heterogeneous scenarios take theirs per job).

Results separate data, factory and storage qubits, total footprint, expected
preparation and total time, expected raw-state consumption, level-by-level
acceptance/errors and the two modeled failure contributions. A bounded search
that cannot meet its model target reports **unavailable**, not a numeric machine.
The first feasible level and smallest odd distance are selected; there is no
space-time optimization across layouts.

Raw injection has zero additional latency/footprint in this scenario. Routing,
injection infrastructure, decoder/feedforward latency, leakage/correlated noise,
fault-conditioned changes in rejection probability and rejection-tail deadlines
are omitted. Ordinary f64 arithmetic is not outward-rounded. Consequently neither
the physical footprint/runtime nor the failure target is a hardware certificate.
Multi-factory layouts, heterogeneous distances and alternative distillation or
cultivation protocols remain open. The default runtime needs no external program,
service, chemistry backend or data download.

### Parallel factories

**Optional parallel factories (2026-09-21).**
For a factorized `task.prop = "resource"` job with
`engine.cholesky_threshold`, request an additional scenario:

```toml
[task.encoding.parallel_factory]
factories = 3
```

`factories` is required and must be 1–4. Optional controls default to native
values: `injection_error = 0.001`, `target_failure = 0.01`, `max_levels = 3`,
`max_distance = 255`, `toffoli_steps = 1`, `error_rate = 0.001`,
`cycle_seconds = 0.000001`, `threshold = 0.01`, `prefactor = 0.1`.
Resolved controls enter canonical identity; omitted/null parallel requests
preserve the serial-only identity. Distances must be odd in 3–255, levels 1–8,
consumption steps positive, injection probability in [0, 0.5], failure target
in (0, 1), physical error in [0, 1], threshold/prefactor in (0, 1], and cycle
duration positive. Floating controls must be finite. At/above-threshold devices
give an unavailable scenario, not a fabricated machine.

`resource.encodings[].parallel_factory` contains `controls` and an `estimate`
tagged `estimated` or `unavailable`. Estimates use each encoding's final logical
counts, including selected SF/DF allocation and THC ranks, and do not replace
the existing serial scenario or alter energies, logical counts or error budgets.
Independent factories prepare fixed round-robin assignments of four fresh
states per Toffoli; each Toffoli waits at a barrier before consuming them.
Recursive retries contribute to both means and variances. Lower/upper bounds
describe **expected** times, not minimum/maximum realizations, confidence
intervals or deadlines. The physical search charges all idle data/factory/
storage tiles over the upper expected duration. Routing, preparation/consumption
overlap, automatic factory-count optimization and hardware certification are
not included. All controls and preparation profiles are retained for inspection.

Cache reuse recomputes this small model from the requested controls and recorded
logical counts, comparing every typed value; missing or inconsistent metadata
forces refresh. This does not verify the upstream Hamiltonian or logical counts:
use `--verify-cache` for full native recomputation. The ordinary serial scenario
and its defaults remain unchanged. No Python, external engine or service is
required.

### Factory space/time optimization

Resource jobs with a native factorized encoding can request an additional
physical scenario in `task.encoding.factory_optimization`:

```json
{
  "factories": [1, 4],
  "levels": [1, 3],
  "distances": [3, 31],
  "objective": "qubits",
  "max_qubits": 1000000,
  "model": { "error_rate": 0.001, "cycle_seconds": 0.000001 }
}
```

All three inclusive windows and `objective` are required. Factory counts are
1–4, levels 1–8, and common-distance endpoints odd numbers in 3–255. The upper
level/distance endpoints also define native model ceilings. Objectives are
`qubits` and `expected_seconds`. Optional `max_qubits` and
`max_expected_seconds` caps are inclusive; the latter caps an upper model
expectation, **not a deadline**. Zero caps are valid and may exhaust the family.
Optional `model` fields are `injection_error`, `target_failure`, `toffoli_steps`,
`error_rate`, `cycle_seconds`, `threshold` and `prefactor`. Omitted values use
existing native defaults, all materialized in canonical job identity. Unknown
fields and invalid windows/noise controls are refused.

Each final SF/DF/THC row receives `factory_optimization`, containing complete
controls, candidates, profiles, selected index and canonical Pareto frontier.
This runs after logical allocation, using that row's actual counts; it never
changes the logical allocation winner, quantum-energy budgets, classical
results or legacy serial/fixed-count parallel estimates. Retained/automatic
providers are not refitted. Retained report bindings cover the finalized physical
histories. An exhausted family has no selected machine; numeric errors abort
the optimization rather than silently excluding unexamined candidates.

The workflow admits its complete plan before execution and funds histories
through publication. Returned result storage, serialization and caller copies
follow the usual workflow ownership contract. Cache reuse recomputes the complete
native job before bounded lookup and exact scientific-field comparison; it is
not a speedup claim. Audited mismatches preserve stored evidence. Combined
histories and witnesses have a conservative 64 MiB serialized envelope; narrow
search windows if planning refuses it. Markdown summarizes the selected machine
or exhaustion, while structured results retain every outcome. This is the
existing heuristic independent-retry barrier family, not heterogeneous distances,
pipelines, routing or hardware/energy certification.

### Heterogeneous factory optimization

For factorized `task.prop = "resource"` jobs, request an additional scenario:

```toml
[task.encoding.heterogeneous_optimization]
factories = [1, 3]
levels = [1, 2]
distances = [3, 5]
data_distances = [3, 7]
max_candidates = 4096
objective = "qubits"
```

The five family/objective fields are required; `max_candidates` defaults to
4096. The small illustrative windows above may exhaust under the default noise
model; a feasible result is not guaranteed. Optional inclusive `max_qubits` and
`max_expected_seconds` caps use exact
qubits and upper expected seconds, not deadlines. Optional `model` fields are
`injection_error`, `target_failure`, `toffoli_steps`, `error_rate`,
`cycle_seconds`, `threshold` and `prefactor`, using the existing native defaults.
Canonical requests materialize every default before computing identity. The
model distance ceiling is the larger lane/data upper endpoint. Unknown controls,
invalid windows and oversized complete families are refused, never truncated.

Each final SF/DF/THC row receives
`resource.encodings[].heterogeneous_optimization`, including failed-target
costs and every requested lane layout. The Markdown report shows the selected
data distance and lane assignments, or explicit family exhaustion. The scenario
uses the actual final workload after any supported logical allocation; it does
not change that allocation winner or the classical calculation. Ordinary
dense/direct/fitted, active-space and retained/automatic-provider paths share
the same native estimator; retained factors are not refitted. It can coexist
with `task.encoding.factory_optimization` and the existing serial/parallel
scenarios, each retaining its separate assumptions and full result.

Existing reference gates still apply. The ordinary spatial-orbital resource
path refuses UHF/ROHF quantum estimates; adding a physical scenario does not
invent an unrestricted circuit. Retained-provider resource frames keep their
existing supported open-shell scope and conventions.

Planning covers native histories, wire copies and bounded cache decoding/audit
storage for all final encoding rows and both requested optimizers. The existing
64 MiB complete-result envelope can refuse a family that fits the native 4096
layout limit; narrow the declared family rather than accepting a partial result.
Cache lookup is bounded and occurs only after fresh native execution. Exact
typed scientific comparison is mandatory before reuse; optional cache audits
preserve mismatched stored evidence. Final retained report bindings include the
physical histories. These checks do not authenticate cache sources or establish
physical transfer, code conversion, routing, pipeline or hardware accuracy.

## Enclosed active-space resource jobs

With `task.active_space.diagnostic = "enclosed"` a resource job replaces the
heuristic active-space term, and on request the per-row precision terms, by
outward-rounded bounds on a declared finite model. This section is the job
surface; the native APIs it binds are under "Rust API: active-space
enclosures" and "Rust API: finite-operator enclosures".

### Requesting the enclosed diagnostic

Set `task.active_space.diagnostic = "enclosed"` for a pinned closed-shell
HF/RHF/MP2 `resource` job. For example, H2/STO-3G with dense Fock and
`active_space = { electrons = 2, orbitals = 1, diagnostic = "enclosed" }`
compares the one-orbital active operator against the full two-orbital sector.
Dense or integral-direct Fock is supported without Cholesky. Cholesky jobs
and retained providers require the explicit Hermitian construction described
below; target/time contracts remain refused.

`resource.active_space.bound` identifies the actual selected full frame by
its core/active indices, full particle sector and dimensions. It reports the
first selected determinant's enclosed trial upper energy, excluded-block lower
bound, coupling norm bound, restriction loss L, actual rounded/core-folded
operator mismatch delta, and correction `[-(L+delta), delta]` about the actual
active operator's **lowest eigenvalue**. The electronic core scalar is compared
once; nuclear constants cancel. Neither the trial nor SCF energy is claimed
to be that eigenvalue. The budget uses one finite-model `Bound` term, not the
MP2 proxy in addition. Classical energies and their uncertainty are unchanged.

This path interprets the actual AO arrays and selected coefficients as exact
real inputs to an orthonormal Fock model. Earlier integral generation, physical
orthonormality, discarded basis directions, omitted sectors, basis incompleteness
and total chemical accuracy are not certified. Native limits are 32 AO functions,
eight full selected-frame orbitals and 4096 full-sector determinants. Exact h/ERI
symmetry is mandatory in both source and actual active arrays: **roundoff-only
asymmetry also refuses**, without repair or heuristic fallback. Existing selection
rules can therefore produce unsupported actual arrays; successful selection alone
does not guarantee an enclosure. No eigensolver supplies an assumed ground root.

Plans include native workspace, all admissible post-pruning selections and full
cache-replay storage. Timing is `NotYet`. Before looking up a cached result the
complete native job is recomputed; all scientific fields must match. Scalar
metadata or a matching bound/budget pair alone cannot authenticate evidence.
Omission and explicit `diagnostic="mp2"` preserve legacy identity and behavior.
No external program, dataset, new dependency or script is required.

### Explicitly Hermitian operator construction

To construct an explicitly Hermitian resource operator instead of using the
ordinary rounded projection, also set
`task.active_space.construction = "enclosed-hermitian"`. This option is accepted
only with `diagnostic="enclosed"`. For example:

```toml
[task.active_space]
electrons = 2
orbitals = 2
diagnostic = "enclosed"
construction = "enclosed-hermitian"
```

The constructor encloses the full selected-frame transform and frozen-core
folding, then chooses `(lo/2 + hi/2).clamp(lo, hi)` once per one-body pair and
ERI symmetry orbit. Copying that point to the symmetry images defines a new,
exactly Hermitian finite resource model; it does **not** average or repair
already supplied asymmetric active integrals. The source AO arrays must still
be exactly symmetric. Classical SCF operators, energies and uncertainty are
untouched. Resource norms use the constructed coefficients, and the actual-
operator comparison includes their rounding/folding mismatch on both sides.
The additive `bound.operator_construction` field and budget source name the
versioned convention. Omission or explicit `construction="legacy"` retains
the old operator and canonical identity, including strict symmetry refusals.
Invalid combinations refuse rather than ignoring a construction request.

The native constructor is
`active_subspace::determinants::transformed::projection::run(ctx, source, space)`.
It returns caller-owned active one-/two-body arrays and an electronic core scalar;
`workspace_bytes` admits complete construction scratch before allocation. Output
arrays are under 34 KiB. The constructor alone emits no bound; callers must
compare the actual operator separately. Limits and physical omissions above
still apply. No source-symmetry tolerance or new external dependency is introduced.

### Cholesky jobs: the factor-input enclosure

For public resource jobs, combine `engine.cholesky_threshold` with
`task.active_space.diagnostic="enclosed"` and
`task.active_space.construction="enclosed-hermitian"`. Dense, direct, fitted
(`fock="df"`) and automatic Fock builds are supported; classical SCF remains
unchanged. The resource operator is explicitly the supplied AO-factor model,
even when classical SCF retains dense ERIs. Window, natural, AVAS and entropy
selection retain the actual full selected frame through recompression.

The public method is `native-job-factor-active-operator-enclosure/2`.
`resource.active_space.bound.factor_input` records source/final factor counts
and the Cholesky threshold. Comparison uses the **final recompressed factors**
that also supply resource norms and SF/DF cost rows. The active mismatch includes
their recompression once. The separate prior AO-factorization term now encloses
the actual native AO tensor minus exact products of the supplied factors in the
actual selected full frame, without a PSD-residual assumption. It does not add
active recompression again. The nested `factor_input.source_residual` records
the source convention, screening threshold, maximum and weighted residual
bounds, prior operator-norm bound and outward-composed correction magnitudes.
If that prior bound is epsilon, the combined interval about the actual active
operator's ground energy is `[-(epsilon+L+delta), epsilon+delta]`, with both
endpoint magnitudes added outward. This is not an interval about SCF/trial
energy, and ordinary aggregate budget summation is not thereby certified.

Fixed SF/DF coefficient/rotation widths were admitted first; the allocation,
THC, uniform-preparation and retained-provider extensions are described in
their own sections. Spectral and factory-scenario controls remain refused.
SF/DF cost rows are not certificates for later encoded/register operators.
Plans admit construction, comparison, caller arrays and full native replay
before bounded cache lookup; changed metadata, norms, scalars or budgets force
recomputation, including missing/stale source evidence from older reports.
This covers the finite native AO-source model, not earlier
AO integral generation/screening, physical orthonormality, omitted sectors or total
chemical accuracy. No external runtime, new dependency or script is required.

### Retained-provider jobs

Pinned `engine.interaction` spectral and fixed/searched THC resource jobs may
request `task.active_space.diagnostic="enclosed"` with
`construction="enclosed-hermitian"`. Restricted closed-shell HF/RHF/MP2 and
window/natural/entropy/AVAS selectors are supported within the native 32-AO,
eight-full-orbital, 1024-factor and 4096-determinant limits. Specify at least two
active orbitals for resource circuits. Automatic provider families and source-bound
allocation on actual retained candidates are also admitted; a fresh THC
rank-family fit (`rank_window`) remains refused on this enclosed route. Fixed finite
coefficient/orbital and preparation bindings pass the bounded 278-test
checkpoint. Legacy retained jobs
without this opt-in keep their previous operators and diagnostics.

The actual provider is reconstructed in AO coordinates. The selected full frame
then determines explicitly Hermitian folded resource h/core, without changing
the provider fit, classical SCF/MP2 or selection. For spectral providers the
explicit opt-in also constructs active factors using the native interval-midpoint
projection: independently rounded legacy AO-to-MO factors are not repaired or
silently accepted as symmetric. THC keeps its actual symmetric transported-leaf
factors. The comparison and costs use these actual final quantum factors and
include their construction/transport rounding. Original AO ERIs come from the
native canonical source
with screening zero, matching the retained provider's original source policy.

`resource.active_space.bound.retained_input` is separate from `factor_input`:
it records the provider reconstruction route, full selected-frame hash, source
and actual factor counts, original AO residual, and outward-composed correction.
The bound method is `native-job-retained-active-operator-enclosure/1`. Exactly
one source `Factorization` bound and one active-space bound enter root/encoding
budgets; the legacy outside-MP2 value remains descriptive, not another term.
Only the typed combined correction is outward-rounded, not ordinary budget
summation. The source bound is relative to exact supplied reconstructed factors;
it does not certify equivalence to separately evaluated provider contractions.

Source/comparison/cache storage is admitted before execution and lookup. Cache
reuse requires complete fresh native execution, including original-source replay;
hashes and internally consistent stored claims cannot substitute for it.
This active-source record alone corrects the actual active ground energy, not
classical energy or physical molecular accuracy. The separate finite-encoding
records below compose it with the corresponding encoded operator. Earlier AO
generation, physical orthonormality, omitted sectors, circuit synthesis and QPE
validity remain outside scope. No external chemistry runtime is needed.

The enclosed retained route always binds the SF finite coefficient table.
`task.encoding.df_rotation_precision=true` additionally binds explicit-angle DF,
at the retained row's zero truncation threshold, not the AO source threshold.
For a THC provider, `thc_rotation_precision=true` binds the actual transported
view with method `native-job-retained-finite-table-angle-thc-enclosure/1`.
It does not refit leaves or fabricate `thc_fit` metadata. Optional fixed
`uniform_preparation` controls bind the SF/DF preparations; `thc_preparation_bits`
binds THC flagged preparation and implies explicit orbital accounting.

These records preserve base evidence and replace only overlapping legacy budget
terms. Their typed combined corrections outward-add original-source, active and
encoded-operator discrepancies once; ordinary aggregate budget sums are still
not enclosures. DF/THC cost-only rows without explicit-angle controls do not gain
these angle certificates. Storage quotes cover unrecompressed retained factors,
actual declared THC leaf ceilings and live preparation witnesses. Full fresh
source/operator/control replay remains mandatory before cache reuse.

### Enclosed SF rows

`sf::run_prefix(ctx, reference, corrected, rank, restored_total, common_scalar,
bits)` also encloses an actual retained ordered prefix against the entire
reference. Omitted factors are exact zero comparison branches, not extra native
root labels. It includes omitted-factor, normal-ordering, coefficient and scalar
discrepancies together; a full prefix preserves the same-source result.

Ordinary molecular Cholesky resource jobs with
`task.active_space.diagnostic="enclosed"` and
`task.active_space.construction="enclosed-hermitian"` bind that native enclosure
to their actual final recompressed factors, folded h, T-prime, coefficient width,
cost normalization and reported restoration. The SF encoding row's optional
`sf_operator_bound` uses `native-job-finite-table-sf-enclosure/1`. Its reference
core and common nuclear scalars are supplied separately; no rounded removal
of nuclear repulsion is assumed exact.

The record contains the enclosed scalar/one-body/two-body discrepancies, their
outward norm bound, and explicit combined AO-source/active/SF lower and upper
correction magnitudes. This correction is about the finite SF operator's lowest
energy in the reported common particle sector, not the SCF energy or a trial
expectation. The row replaces its legacy coefficient Numeric term and SF
normal-ordering Factorization term with one enclosed Numeric term. AO and
active contributions remain separate. `coefficient_precision` remains a
descriptive legacy diagnostic only on these rows; do not add its bound again.
Ordinary aggregate budget summation is not an outward enclosure.

The existing selector and dense/direct/fitted Fock scope is unchanged. Fixed
coefficient/DF-rotation widths and explicit fixed uniform preparation remain admitted.
The enclosed SF rank/coefficient allocation below and the separately documented
THC controls are explicit extensions; spectral and retained-provider expansions
are not implicitly enabled.
DF rows and non-enclosed jobs retain their previous arithmetic and budgets.
Source replay precedes bounded cache lookup, and stale/missing or altered
certificates require fresh computation. Planning includes native SF scratch.
This still assumes ideal uniform/spin/swap/SELECT/reflection operations, and
does not certify earlier AO generation/screening, basis/physical accuracy,
omitted sectors, QPE or compiled-circuit synthesis.

### Enclosed finite-angle DF rows

On ordinary molecular Cholesky resource jobs with
`task.active_space.diagnostic="enclosed"`,
`task.active_space.construction="enclosed-hermitian"` and explicit
`task.encoding.df_rotation_precision=true`, an existing DF row gains optional
`df_operator_bound` evidence. Setting `rotation_bits` alone is cost-only and
does not request this record. Existing selector and dense/direct/fitted-Fock
coverage is preserved; allocation and retained providers have their own
bindings, described in their sections. THC has its own explicit enclosure controls described above.
An absent DF row is not
replaced by a fictitious certificate.

The record binds actual post-recompression h/factors, T-prime, C41 threshold,
coefficient/angle widths, retained counts, point lambda and reported scalar
restoration to `native-job-finite-table-angle-df-enclosure/1`. Core and nuclear
constants are supplied separately. The outward-composed AO/active/DF correction
is about the finite DF operator's lowest eigenvalue in the reported common
particle sector, not the classical SCF energy. It does not certify earlier AO
generation/screening, physical orthonormality, basis/physical accuracy, omitted
sectors, QPE, uniform-state preparation or compiled-circuit synthesis.

The row replaces exactly four overlapping terms: second-factorization,
DF normal-ordering shift, coefficient precision and orbital rotation precision.
Prior AO/active and QPE terms remain unchanged. Old coefficient/rotation
diagnostics remain descriptive and must not be added again. Only the explicit
combined correction is outward-rounded; ordinary aggregate budget summation
is not. Planning admits native DF workspace, and cache reuse requires full
native source replay before bounded lookup, plus matching request/row/width/
threshold declarations. Missing or modified evidence requires fresh computation.
SF, ordinary DF and classical results retain their existing calculations.

### Enclosed finite-angle THC rows

Ordinary molecular Cholesky resource jobs with `diagnostic="enclosed"` and
`construction="enclosed-hermitian"` may request `task.encoding.thc`. Explicit
`task.encoding.thc_rotation_precision=true` or fixed `thc_preparation_bits`
additionally attaches `thc_operator_bound`; setting cost-only angle widths does
not. Preparation bits retain their existing implied-rotation behavior; an
explicit false rotation flag is refused. The certificate
uses the actual selected live fit, including fixed/rank-search and factor-space/
integral-objective fits. It does not refit the operator for certification.

The report binds original final active h/factors, selected leaf count, actual
integer-control widths, fixed lambda, actual restored total and separate core/
nuclear constants. One Numeric Bound replaces exactly the old THC fit,
coefficient and rotation terms; those diagnostics remain visible but must not
be added again. Earlier AO/active and QPE terms are preserved. The explicit
outward-composed AO/active/THC correction is about the finite THC operator's
lowest eigenvalue in the reported common particle sector, not classical SCF
energy; ordinary aggregate budget summation is not an enclosure.

Planning includes additional native scratch. Cache reuse requires full native
source replay and matching report/width/normalization/budget declarations;
old or modified records trigger fresh computation. Classical calculations and
SF/DF rows retain their calculations. Allocation and retained providers have
their own bindings, described in their sections. Without fixed THC preparation bits,
uniform/spin/pair-order/SELECT operations remain ideal; synthesis, QPE, earlier AO generation/
screening, physical orthonormality and physical accuracy are not certified.
No external runtime, dependency, imported code/data or new script is required.

With fixed `task.encoding.thc_preparation_bits` (3..64), the actual live native
preparation also gains `thc_preparation.enclosure`. It records exact decimal
turn controls, the padded predicate, inclusive success/failure and failure-
identity endpoints, preparation-only and total operator bounds, and an outward
AO/active/THC/preparation correction. The base `thc_operator_bound` remains
unchanged as the pre-preparation reference. One total Numeric Bound replaces
both the base THC and old point preparation terms; point diagnostics remain
descriptive and must not be added again. Fixed/rank-search fits and both
objectives are supported, as are independent fixed SF/DF uniform controls.
Additional native scratch is admitted. Cache reuse requires complete native
source/control replay plus metadata/budget and point-witness checks; report
fields alone are not authentication. Spin/pair-order/SELECT remain ideal, and
synthesis/QPE and physical-input accuracy are still excluded.

### Enclosed uniform preparation

Enclosed ordinary Cholesky jobs may explicitly set
`task.encoding.uniform_preparation={root_bits=8, conditional_bits=8}` (both
widths 3..64). SF rows then gain `uniform_preparation.enclosure`; DF rows gain
it only with explicit `df_rotation_precision=true` and actual DF evidence.
Widths alone do not enable either option. Without the DF angle flag, DF retains
its ordinary uniform diagnostics and budget. An allocation search takes nested
preparation windows instead of these fixed widths, THC uses
`thc_preparation_bits`, and retained providers bind fixed preparations in
their own section.

The typed enclosure binds original native root weights, exact alias counts,
actual integer angle controls, register layouts, lambda and restoration to the
source-replayed pre-uniform SF/DF comparison. Large integer counts, denominator
and angle numerators are decimal strings, preserving 64-bit controls in JSON
clients. Inclusive failure/success and alias probabilities, per-branch envelopes
and outward weighted contributions are retained. Only the old uniform Numeric
term is replaced; base SF/DF evidence and prior AO/active terms are unchanged.
The old point-arithmetic uniform diagnostics are descriptive, not another term.

`combined_minus_ha`/`combined_plus_ha` in the new enclosure outward-compose the
pre-uniform AO/active/encoding correction with uniform replacement. They refer
to the final flagged finite operator's lowest eigenvalue in the stated common
sector, not the SCF energy. The base combined correction remains a pre-uniform
reference. Ordinary aggregate budget sums are not outward certificates.
Ideal flags/spin/swap/SELECT/reflection, catalyst initialization, compiled
synthesis, QPE, earlier integral generation and physical accuracy remain outside
the claim. Planning includes enclosure scratch; cache reuse requires both
arithmetic/control checks and mandatory full native source replay. No external
runtime, dependency, imported implementation/data or new script is used.

## Enclosed allocation

The allocation searches of "Allocation against an algorithmic allowance" on
an enclosed Cholesky job: each candidate is compared against the original
source and its errors are added outward.

### Enclosed SF prefix and coefficient allocation

On ordinary enclosed-hermitian Cholesky resource jobs, `task.encoding.sf_allocation`
searches the declared positive ordered-prefix ranks and coefficient widths
against the original full source. For example:

```json
"sf_allocation": {
  "algorithm_target_ha": 0.001,
  "min_rank": 1,
  "min_bits": 8,
  "max_bits": 32
}
```

The maximum rank defaults to the actual source count. Each prefix retains the
original T-prime and its own actual scalar restoration. One outward SF bound
includes omitted factors, normal ordering, coefficients and restoration once.
The prior is the maximum outward AO/active directional correction, not the
legacy point factorization term. QPE gets a downward-rounded positive remainder;
native logical costs select the minimum `(Toffolis, qubits, steps, rank, bits)`.
This optimizes only the declared family and existing logical cost model.

`resource.encodings[].sf_enclosed_allocation` retains every candidate, outcome,
prior, selected index and allowance. It is separate from legacy `allocation`.
The final SF bound records `reference_factors` when a strict prefix is selected;
`factors` is the encoded count. A failed search retains the unallocated reference
and emits `SF_ALLOCATION_UNMET`, never a false success. Source replay precedes
cache lookup, including for apparently self-consistent altered histories.

Without preparation windows this uses ideal uniform preparation. Add the
following block inside `sf_allocation` to search finite preparations as well:

```json
"uniform_preparation": {
  "min_root_bits": 8,
  "max_root_bits": 9,
  "min_conditional_bits": 8,
  "max_conditional_bits": 9
}
```

Every prefix/coefficient/root/conditional candidate uses its actual native root
aliases and dyadic-turn controls. The flagged identity-on-failure preparation
is enclosed at unchanged normalization and scalar restoration. The allocation
outward-adds prior, SF and uniform-only errors in that order, then assigns a
downward-rounded positive QPE remainder and costs the explicit angle widths.
Selection minimizes `(Toffolis, qubits, steps, rank, coefficient bits, root bits,
conditional bits)`. Register-padding failure is retained even at high precision;
success and cost are not assumed monotone with increasing widths.

The report method is `native-job-enclosed-sf-uniform-allocation/1`. Its optional
`uniform_preparation` records inclusive windows; each candidate retains exact
root/shared-conditional registers, enclosed probabilities, root/conditional
contributions, the uniform-only bound and SF/preparation total. The existing
candidate `operator_norm_upper_ha` remains the **pre-uniform SF** bound. The
selected row retains separate SF and uniform-only Numeric terms, each once,
and binds its full live uniform report to the chosen history. No-success searches
keep the unallocated reference, with no implied finite-uniform certificate.
Planning/cache admission includes the multiplied history and full source replay.

Fixed top-level preparation controls cannot accompany this search; use the
nested windows. Simultaneous SF/THC allocation is refused unless
`joint_allocation = true` requests the enclosed cross-representation decision. Non-enclosed allocation
keeps its original semantics. This is not catalyst initialization, synthesis/QPE
validity, physical molecular accuracy or outward certification of ordinary
aggregate budget sums. No external runtime or imported chemistry code/data is
required.

### Enclosed DF allocation

Ordinary Cholesky resource jobs with `diagnostic="enclosed"` and
`construction="enclosed-hermitian"` can use `task.encoding.df_allocation`.
The family requires explicit orbital-error accounting: either
`df_rotation_precision=true` with a fixed `rotation_bits`, or an orbital or
preparation search window. Cost-only settings do not enable certification.

For example, within an otherwise configured enclosed resource job:

```toml
[task.encoding.df_allocation]
algorithm_target_ha = 0.01
thresholds_ha = [0.0, 0.00001]
min_bits = 16
max_bits = 20
min_rotation_bits = 16
max_rotation_bits = 20
```

Optional `uniform_preparation` supplies inclusive `min_root_bits`,
`max_root_bits`, `min_conditional_bits` and `max_conditional_bits` (3..64).
Every declared combination is evaluated; feasibility at one threshold/width
does not prune another. The example's target is not a guarantee of feasibility.

The additive resource-level `df_enclosed_allocation` report retains all candidate
outcomes even without a reference DF row. It is separate from legacy
`df_allocation`. Original final active h/factors, fixed corrected one-body
operator and actual scalar restoration determine the source enclosure.
The maximum outward AO/active correction, DF enclosure and optional uniform-only
error enter once, in that order. Selected logical costs use the actual widths
and downward positive QPE remainder. The live DF bound replaces overlapping
point truncation, coefficient, orbital and restoration terms once; optional
uniform error is separate. Failed searches retain the unallocated reference
row or its absence and emit `DF_ALLOCATION_UNMET`.

Cache reuse requires complete native source replay, with admitted bounded
history and decoding storage. Independent per-encoding searches are not a
cross-representation optimum. Synthesis/QPE validity,
earlier integral-generation error and physical accuracy remain outside this
certificate. No external chemistry runtime, dependency or script is introduced.

### Enclosed THC allocation

For ordinary Cholesky jobs with `task.active_space.diagnostic = "enclosed"`
and `construction = "enclosed-hermitian"`, the same allocation controls select
the native original-source enclosure route. Its nonoverlapping prior is the
maximum outward AO/active directional correction. Each actual finite THC and
flagged preparation operator is compared against the original target-frame
one-body matrix, factors and separate core/nuclear scalars. Fitting, coefficient,
orbital, preparation and scalar-restoration discrepancies are counted once.
The point fit/representation diagnostics remain descriptive, not extra bounds.

All widths and, when requested, all independently initialized ranks are retained
under `thc_allocation.scope = "enclosed"`. The actual winning fit is used without
refitting. `history.prior_bound_ha + candidate.operator_norm_upper_ha` is added
outward into `non_qpe_bound`; the positive remainder is rounded downward and
used for native costs and the row's QPE term. The row keeps one enclosed Numeric
term instead of overlapping fit/representation terms. Resource-level precision
and other encoding rows remain references. The separately reported directional
corrections may use a different outward addition order; the allocation's recorded
non-QPE bound defines its allowance accounting.

Exhausted or unrepresentable families retain their full history and an explicitly
unallocated reference row, with the same warning as point allocation. Both local
objectives, fixed fits and independent rank families are supported within the
native domain (2..8 spatial orbitals; independent ranks n..n(n+1)/2). Retained
providers take width allocation only, without a fresh rank family;
cross-representation selection is described in the next section. Full native source replay precedes bounded cache lookup. The prior covers
the named finite AO-source/active model, not earlier integral generation or
screening, physical orthonormality, omitted sectors, basis/physical accuracy,
synthesis or QPE validity. No external chemistry runtime is required.

### Enclosed cross-representation allocation

On the same ordinary enclosed Cholesky job, `task.encoding.joint_allocation=true`
compares the enabled SF, DF and THC allocation families. At least one family is
required. All enabled targets must be bit-identical and positive; SF and DF must
include explicit finite-uniform preparation windows. Joint mode permits all
three families together, including simultaneous SF and THC allocation.

The original finite source is not reprojected. Each family retains its complete
history, nonoverlapping outward error accounting, actual restoration and native
minimum. `resource.joint_allocation` uses method
`native-enclosed-cross-representation-workflow/1` and selects by total Toffolis,
logical qubits, steps, then SF/DF/THC order, without refitting. SF histories stay
in `sf_enclosed_allocation`, DF histories in `resource.df_enclosed_allocation`,
and THC histories in the enclosed `thc_allocation` record. THC rank indices refer
to that record's ranks for rank searches; a fixed fit has no rank index. Failed families
cannot win; if all fail, selected is null and reference rows remain unallocated.

Every family must have the same original-source factor count and outward AO/active
prior. Live selected costs, preparation evidence and downward QPE are checked
before publication. Allowances use the existing native outward-addition
conventions: THC allocation adds the prior
to its already combined operator/preparation bound; its directional display can
differ by rounding because it groups the terms differently. No associativity or
tolerance-based equality is assumed. Histories and cache storage are summed under
the existing 64 MiB joint payload ceiling; oversized explicit windows refuse
before execution. Cache reuse always replays the complete native calculation.
This is optimality over the declared finite families, not over all factorizations
or nonlinear fits. Retained and automatic providers use a separate decision
(`native-enclosed-family-allocation-selection/1`). Earlier AO-generation error,
physical accuracy, synthesis and QPE validity are not covered. Legacy point joint jobs
retain their own method and semantics. No external runtime is needed.

## Rust API: Hamiltonians, factorized operators and spectral sectors

From here on the chapter documents `qemicore_resource` as a library. These
APIs do not change job behaviour by themselves.

### Streamed coefficient norm

The standalone Rust API
`hamiltonian::lambda_from_vectors_with_ctx(ctx, one_body, retained_factors)`
adds admission and cooperative cancellation to the existing streamed coefficient
norm. It reserves one square coefficient row in a MiB-rounded region (minimum
one MiB), checks cancellation between rows and factors, and releases its region
on success or error. Caller-owned matrices/factors are additional. Checked-size
and accumulated-norm overflow are refused. Finite results use the unchanged
legacy arithmetic and reduction order. All 16 Hamiltonian unit tests pass,
including the new admission, cancellation and overflow checks. This foundation
does not itself validate the resource adapter or bound source-model error.
The existing `lambda_from_vectors` entry point remains available.

### Reusable double-factorized operators

**Reusable double-factorized operators (2026-09-11).** The public Rust API
`qemicore_resource::encoding::DoubleFactorized::from_vectors(&ctx, &vectors, threshold)`
retains each factor's selected eigenvalues and orbital-rotation columns.
`summary()` borrows the existing `DoubleFactors` cost view, so it can be passed
to `lambda_double`; `rotations()` exposes the corresponding column-major
matrices. Empty retained factors keep their positions in the input list.

`reconstruct_factor(&ctx, index)` returns one `U diag(f) Uᵀ` matrix.
`coulomb_exchange(&ctx, &density)` contracts the represented two-electron
operator directly to `(J, K)`, without reconstructing the four-index tensor.
It accepts finite general densities, including symmetric and antisymmetric
ones. No spin/occupation scaling is inserted; for a spin-summed RHF density,
the Fock contribution is `J − K/2`. For retained ranks `r_l`, contraction costs
`O(Σ_l(n² r_l + n r_l²))` with `O(n²)` scratch and output.

The constructor requires finite same-sized nonempty square symmetric factors
and a finite nonnegative threshold. All-zero factors and complete truncation
are valid zero operators. It uses the existing eigenvalue ordering, phase
convention and strict truncation comparison; values exactly at the threshold
are discarded. Large retained storage is conservatively reserved at the
untruncated size until the object is dropped, and the representation borrows
its context for that lifetime. Construction and contraction scratch are
admission-checked; returned reconstructed/J/K matrices are caller-owned and
their allocation is checked, not permanently charged. Methods check cancellation
and refuse invalid dimensions or nonfinite arithmetic.

This API represents **only the two-electron operator**. The one-body operator,
nuclear repulsion and frozen-core constant are supplied separately by callers.
Truncation does not automatically update a supplied `T′`, nor does its threshold
certify a Hamiltonian energy error. Normal SCF jobs and resource-cost formulas
are unchanged; encoding-specific workflow budgets are described below.
Automatic solver dispatch and complete quantum-energy certification remain open.

### Double-factorized operators as a mean-field provider

**Shared spectral SCF/correlation provider (2026-09-25; scoped verification complete).**
`DoubleFactorized` implements `qemicore_tensor::mean_field::TwoElectron` over
the retained interaction. J/K/G and paired-spin callbacks require finite
symmetric densities; general exchange accepts nonsymmetric densities. The fixed
linear map supports density differences, and orbital hints fall back to ordinary
density contractions. No original-factor or dense four-index substitution occurs.
`mean_field_workspace_bytes()` reports the rounded eight-matrix plus 4096-byte
admission allowance; the existing five-matrix kernel has a separate funded
child budget. Factor-owned storage is additional and returned matrices are
admission-only, caller-owned outputs. Supply the reported allowance through
finite-basis SCF or shared MP2 settings when composing these APIs. Use the actual
converged reference frame and the same provider for subsequent MP2; the API
does not certify canonicality, basis identity or truncation accuracy. Independent
callback tests and all four spectral-sector integration tests pass outside the
checkout with empty PATH. The latter check RHF/UHF/both ROHF conventions and
restricted/unrestricted MP2 against the same reconstructed interaction at three
truncations and 1/2/8 threads; no ROHF perturbation convention is inferred.
Both scoped strict-lint targets and resource documentation with warnings denied
also pass. This does not add JobSpec
dispatch, a new methodology, an external chemistry runtime or a dependency.

### Orbital transport of retained spectral factors

**Retained spectral orbital transport (2026-09-26; bounded cohort verified).**
`factors.transform(&ctx, &coefficients)` returns
`encoding::spectral_transport::Transformed`, with source-by-target coefficients
C and columns `V_l = C^T U_l`. Source weights remain borrowed unchanged, so every
factor reconstructs as `C^T W_l C`. There is no new eigensolve, normalization,
refit or pruning. Empty factors, zero columns and dependent projected columns
remain present; a projected factor can have more columns than target orbitals.

`columns()` and `weights()` deliberately do not claim a target eigenspectrum or
offer a target DF cost summary. Diagonalize the actual reconstructed target
factors before using spectral cost formulas. Original thresholds and replacement
bounds remain source-frame quantities. Physical overlap/orthonormality checks,
one-body terms, nuclear/core constants and frozen-core folding remain caller-owned.

The view uses the same ordered reconstruction and J/K arithmetic as the original
provider and implements the same signed/general-density `TwoElectron` callbacks.
`spectral_transport::workspace_bytes(source_n, target_n, &retained_ranks)` covers
construction beyond live source and caller coefficients, with separately rounded
retained and scratch regions. Transformed columns stay charged until drop.
`view.mean_field_workspace_bytes()` includes paired outputs and rank-aware
kernel scratch: `2 target_n r_max + r_max^2` entries, with the original
three-square-matrix scratch floor retained. Source/view storage is additional.
Returned reconstruction/contraction matrices are admission-only, caller-owned.
Malformed/nonfinite input, overflow, insufficient memory and cancellation are
refused. All 62 native/supporting, SCF/MP2 and retained-workflow cases pass, with
strict lint, warnings-denied documentation and workspace checks. Independent
congruence/J/K comparisons use 2e-12; classical energy/density comparisons use
1e-10 Ha/1e-9. Original-provider arithmetic and 1/2/8-thread identity are checked.
Family selection is separate work and is pending.
This API is a prerequisite, not automatic interaction-family selection or a
physical-accuracy certificate; it introduces no dependency or external runtime.

### Hamiltonian view and second-factorization error

**Hamiltonian view and second-factorization error (2026-09-11).**
`hamiltonian::SpectralHamiltonian::new(&ctx, &h, &factors, nuclear_repulsion, core_energy)`
binds the reusable factors to a normal-ordered one-body operator and two separate
energy constants, all in atomic units. Inputs must share one **orthonormal
spatial-orbital basis**; the API has no overlap matrix to verify that convention.
`h` may already include the folded core mean field, and `core_energy` is the
electronic core constant, excluding nuclear repulsion. This view borrows the
operators without duplicating their storage or applying core folding a second
time. It takes `h`, **not** the encoding's corrected `T′`.

`mean_field_energy(&ctx, &density)` evaluates
`E_nuc + E_core + tr(P h) + tr(P (J − K/2))/2`, with a symmetric spin-summed
density. For a closed-shell determinant, `P = 2 C_occ C_occᵀ`. General finite
symmetric inputs are functional evaluations; the method does not normalize a
density, check its representability, or converge an SCF solution. It uses the
retained-basis J/K contraction, without a four-index tensor.

`budget::spectral_factorization(&ctx, &original_vectors, &factors)` returns a
typed `Factorization`/`Bound` term for replacing the original factors by their
actual spectral reconstruction. With `D_l = W_l − V_l`, the tensor identity
`W_l⊗W_l − V_l⊗V_l = D_l⊗W_l + V_l⊗D_l` gives the conservative bound
`2 Σ_l ||D_l||₁ (||W_l||₁ + ||V_l||₁)`; these are entrywise matrix one-norms.
The factor two is the existing spin-free Hamiltonian convention. The triangle
inequality and Weyl's inequality bound every energy-eigenvalue shift, including
within a fixed electron/spin sector. Only one reconstructed `n²` matrix is held
at a time; neither a dense residual tensor nor a positive-semidefinite residual
assumption is needed.

The bound assumes the **same normal-ordered `h` and nuclear/core constants** on
both sides. It cannot be used unchanged when holding `T′` fixed changes `h` or
the scalar energy. It covers neither the prior AO/Cholesky approximation nor
basis/active-space and finite-register errors. It is a mathematical bound
evaluated in ordinary f64, not an outward-rounded enclosure of floating-point
roundoff. Its source string records those limitations. It can be composed
explicitly through the existing budget API. The workflow composition below also
accounts for its fixed-corrected-operator convention. Automatic solver dispatch
and complete quantum-energy certification remain open.

### Dense spectral sector ground state

**Native spectral sector ground state (2026-09-11).**
`view.ground_state_sector(&ctx, alpha_electrons, beta_electrons)` solves the
supplied spectral Hamiltonian in one fixed active-electron sector. Each count
may independently range from zero through the spatial-orbital count; already
folded core pairs are excluded. This opt-in Rust reference supports at most six
spatial orbitals, so the largest sector has 400 determinants. It is not an
automatic workflow setting, SCF driver or scalable correlated solver.

For each reconstructed factor W, form its one-body sector operator
`A = Σ_pqσ W[p,q] a†_pσ a_qσ`. Anticommuting the middle pair in A² gives
`H_elec = one_body(h) + ½ Σ_l (A_l² − one_body(W_l²))`.
The implementation assembles only the selected sector, without Pauli pruning,
a four-index integral array, or a full-Fock-space matrix. Its dense reference
cost is `O(L D³ + L n³ + D³)` time and `O(D²+n²)` scratch. Memory is admitted
before allocation and large scratch reservations release on success or failure;
the factors retain their separate ownership reservation.

The result contains total Hartree energy, the requested alpha/beta counts,
ascending determinant masks and normalized phase-fixed coefficients only for
those determinants. Bit `2p` denotes alpha occupation and bit `2p+1` beta.
Nuclear and electronic-core constants are added once, **after** diagonalization
so scalar shifts do not erase small gaps during the solve. The reported residual
is measured from the electronic matrix, with the scalar analytically cancelled;
it is not a floating-point enclosure or a factorization-error certificate.
This solves the retained operator, not an untruncated reference. The separate
factorization bound above can be evaluated explicitly, and resource jobs compose
the encoding-specific terms described above. Automatic solver workflow dispatch
and complete quantum-energy accuracy certification remain open.

### Matrix-free spectral sectors

**Native matrix-free spectral sectors (2026-09-15).**
The explicit Rust API now also offers:

```rust,ignore
use qemicore_resource::hamiltonian::sector::{SectorSolverOptions, SectorStop};
let sector = view.sector(&ctx, alpha_electrons, beta_electrons)?;
let options = SectorSolverOptions::default();
let pair = sector.lowest_ritz(&ctx, &options, None)?;
// Inspect pair.stop and pair.residual_norm_ha before using this approximation.
// ResidualConverged alone is NOT a global ground-state certificate.
```

`sector.determinants()` gives the same ascending interleaved occupations as the
dense reference. Enumeration visits only fixed-occupation combinations, including
vacuum/full sectors, up to 32 spatial orbitals and one million determinants.
`sector.apply(&ctx, &input, &mut output)` streams the same factor identity above,
with `O(L D n² log D + L n³)` work and `O(D+n²)` scratch. It excludes scalar
energy constants. State-vector arithmetic supports f64 and dual tangents; the
stored Hamiltonian and adaptive eigensolve are f64, not differentiated roots.
Neither API builds a determinant matrix, a full-Fock array or an `n⁴` tensor.

The iterative search builds a residual-expanded Rayleigh–Ritz subspace, performs
two full modified Gram–Schmidt passes per expansion and restarts from the lowest
Ritz vector at the explicit subspace limit. Small projected matrices are scaled
before native diagonalization. This follows the matrix-vector/projection and
reorthogonalization principles in [Netlib's eigensolver templates](https://www.netlib.org/utk/people/JackDongarra/etemplates/node103.html)
and [reorthogonalization discussion](https://www.netlib.org/utk/people/JackDongarra/etemplates/node108.html);
it is Qemicore's residual-subspace implementation, not a three-term Lanczos or
implicitly restarted algorithm transcription.

Defaults are an absolute `1e-9` Hartree residual tolerance, 500 Ritz solves and
32 retained directions. Admitted controls permit 1–10000 solves and 2–256
directions, clamped to sector dimension. Workspace is `O(D m + m² + n²)`;
retained determinants, solver scratch/action allowance and returned coefficients
are admitted separately, with large owned allocations charged until drop.
Action ordering, reduction tiles and search controls do not depend on available
memory or thread count. No external chemistry runtime is used.

The result retains electronic/total energies, phase-fixed coefficients, a fresh
electronic residual, iteration/action/restart counts, final subspace dimension
and explicit `ResidualConverged`, `IterationLimit` or `SubspaceExhausted` stop.
A supplied start may exclude a lower invariant eigenspace; even the default
nonuniform full-support start cannot guarantee ground-state overlap for every
operator. Convergence is therefore a measured eigenpair diagnostic, not proof
of the lowest root, an outward-rounded residual bound, or a physical-accuracy
certificate. Scalar constants are restored only after electronic iteration.
The dense oracle remains unchanged. Automatic solver selection and
production-scale convergence benchmarking remain open; the native block
extension below adds multiple roots without changing this single-root method.

## Rust API: tensor hypercontraction

### THC fitting

`qemicore_resource::thc::fit_thc(ctx, vectors, initial_leaves, settings)` fits
real symmetric factors in a common orthonormal spatial basis. Use
`thc::pair_leaves(ctx, n, rank)` for a deterministic starting guess; a supplied
guess is also accepted. Leaves are normalized and the product metric must pass
the explicit conditioning cutoff. No rank is silently dropped.
Factor symmetry is checked to `1e-12` relative to each factor's largest entry,
so simply shrinking an asymmetric matrix cannot make it admissible.
The full pair rank `n(n+1)/2` spans symmetric factors and is useful for validation,
not compression: its `rank × rank` core requires quartic orbital storage.
Factor-objective fits retain the explicit `O(n² + rank² + n·rank + L·rank)` workspace.
The integral objective adds `O(L·n² + L²)` scratch for reconstructed/residual
factors and their Gram matrices. `thc::fit_workspace_bytes` checks the additional
fit allocation, including retained output, but excludes caller-owned inputs.

The default `Objective::Factors` minimizes
`sum_l ||W_l - X diag(Y_l) Xᵀ||_F² / (2 sum_l ||W_l||_F²)`.
The returned core is `Z = Y Yᵀ`, giving
`(pq|rs) ≈ sum_mu,nu X_p,mu X_q,mu Z_mu,nu X_r,nu X_s,nu`.
`Objective::Integrals` instead minimizes `||V-Vfit||_F² / (2 ||V||_F²)` over
all ordered orbital quadruples, where `V` is reconstructed from the supplied
factors. This is the full-integral objective of
[Lee et al. (2021)](https://arxiv.org/abs/2011.03494), Eq. (6), up to a fixed
positive normalization. At fixed leaves, the same linear refit gives the optimal
PSD core `Z`. Residual-factor Gram contractions evaluate the loss and analytic
leaf gradient without materializing `V`. The native variable-projection solver
is not the paper's optimization protocol; no external optimizer is used.
Neither objective includes a lambda penalty or guarantees a globally optimal
compact rank. Prior Cholesky/DF approximation is not part of this fit residual.

Read `leaves()`, `mixing()` and `core()` without changing their invariants;
`reconstruct_factor(ctx, index)` returns one fitted factor and
`contract(ctx, density)` returns J/K for any finite matching density matrix.
The fit never allocates a four-index tensor, and retained storage stays charged
to the context until the result is dropped.

The retained `Factorization` also implements
`tensor::mean_field::TwoElectron<Value = f64>`. Supply `interaction: &fit` to
`scf::finite_basis::Hamiltonian` for real RHF/UHF/ROHF, or to
`corr::active::operators::run` for frozen-core/active projection. These paths use
the **fitted** interaction, not the original factors. J/K/G accept signed
symmetric densities (symmetry tolerance `1e-12 * max(1,max_abs(P))`); general
exchange accepts nonsymmetric densities. Orbital hints use the trait defaults
and do not change the density contraction. Paired builds reuse two sequential
contractions; J-only and exchange-only calls currently also compute the unused
partner. No contraction speedup is claimed.

`fit.mean_field_workspace_bytes()` gives a conservative fixed-MiB class for
scratch plus four simultaneous result matrices, excluding retained fit storage.
Setting a finite-basis consumer's `provider_workspace_bytes` to this value is
sufficient extra allowance, though conservatively larger than necessary because
the consumer also supplies a base provider region. A large leaf core may exceed
that base region. Parent reservation is made once, with nested contraction
admission bounded inside it; returned matrices are caller-owned/admission-only.
SCF and projection budgets still omit provider/model errors: this adapter does
not automatically attach or reinterpret the fit's fixed-one-body replacement
bound. Automatic molecular SCF/correlated dispatch and complete error allocation
remain open; the opt-in resource rank search below is a separate consumer.

`objective`, `stop`, `loss_history`, `relative_residual`, `gradient_norm` and `metric_ratio`
distinguish reaching the residual target from stationarity or an exhausted
iteration/line-search limit. Loss history and relative residual refer to the
selected objective; `factor_relative_residual` always measures the factor fit.
The separate `replacement_error` is the triangle/Weyl
bound `2 sum_l ||W_l-Wfit_l||_1 (||W_l||_1+||Wfit_l||_1)` at fixed normal-ordered
one-body terms and nuclear/core constants. It excludes prior Cholesky, basis,
active-space and finite-register errors; ordinary f64 is not an outward-rounded
enclosure. The opt-in resource setting below consumes this API; there is no
optimal-rank guarantee or chemical-accuracy claim.

### Orbital-frame transport of a retained fit

`fit.transform(ctx, coefficients)` carries the actual retained fit into a supplied
source-by-target orbital map: `X_new = C^T X`, with the original mixing matrix
and core borrowed unchanged. Thus each reconstructed factor is `C^T W_fit C`;
the original input factors are not fitted again. Rectangular maps may produce
dependent or zero leaves, which remain present without renormalization or a
new positive-definite product-metric requirement.

The returned `thc::transport::Transformed` owns its admitted leaves until drop
and exposes `leaves`, `mixing`, `core`, `reconstruct_factor` and general-density
`contract`. `transport::workspace_bytes(source_n, target_n, rank)` covers
construction beyond the live source and caller coefficients: separate MiB-rounded
retained and scratch regions. Only the retained region remains charged on return.
Malformed/nonfinite inputs, checked-size overflow, exhausted memory and cancellation
are refused. The source fit remains borrowed for the view's lifetime.

**Shared mean-field consumers (bounded cohort verified, 2026-09-25).** The view implements
the real `TwoElectron` interface with the same J/K/G validation and arithmetic
as the original fit. Signed symmetric density differences are supported; general
and antisymmetric exchange preserve the supplied density without symmetrizing it.
Orbital hints use the default density callbacks. Supply
`view.mean_field_workspace_bytes()` as the provider allowance to finite-basis
SCF/MP2; retained source and view storage are additional. No fitter rank gate,
leaf normalization or new fit is introduced, including for projected zero or
dependent leaves. The 95-test native, SCF/MP2, retained-workflow and standalone
CLI cohort passes with strict lint, documentation and workspace checks.
The subsequent opt-in retained-rank request below
passes a separate 108-test cohort; the transported-provider cohort alone is not
the verification evidence for that workflow.

### Costing a transported fit

`encoding::thc::analyze_transformed` uses the transported J/K and leaf norms for
the existing logical cost, normalization and ideal electronic scalar restoration.
Supply normal-ordered one-body terms in the target frame; account for nuclear and
frozen-core constants separately. Physical canonical-orbital use requires the
caller to establish `C^T S C = I`. Neither this view nor the analyzer receives the
source overlap matrix. Algebraic transport alone does not certify this condition.
Source rank, including zero columns, is costed; the existing circuit requirement
`rank >= target_n` and `target_n >= 2` remain. Source-frame residuals, stops and replacement bounds
are not transferred into the target norm. This is not automatic same-interaction
resource-job dispatch, optimal compression or an energy-accuracy certificate.

### THC logical costs and scalar restoration

`qemicore_resource::encoding::TensorHypercontraction { rank, rotation_bits }`
implements the `BlockEncoding` cost interface using the nonorthogonal THC
formulas of [Lee et al. (2021)](https://arxiv.org/abs/2011.03494), Eqs. (32),
(42), (43) and the Section III ancilla counts. It reports Toffolis per step,
walk steps, checked total Toffolis, logical qubits and the chosen preparation
rotation width. The two published FeMoCo cost-input tuples reproduce exactly;
this verifies cost arithmetic, not native FeMoCo chemistry.

`encoding::thc::analyze(ctx, h, factors, precision, settings)` connects costs to
native fitted factors. It returns `T_prime = h - K_fit(I)/2 + J_fit(I)`,
`lambda = sum|eig(T_prime)| + sum|Z_tilde|/2`, and
`electronic_offset = trace(T_prime) - sum(Z_tilde)/2`.
`Z_tilde` absorbs each retained leaf's squared norm. Ideal electronic energies
are `lambda * block_eigenvalue + electronic_offset`; nuclear and frozen-core
constants must be added separately, once. Unlike the SF/DF amplified-square
offset, there is no extra positive `lambda_two_body` shift.

Both one-body corrections come from the fitted tensor, keeping the supplied
normal-ordered h fixed. Mixing in unfitted corrections would change the
Hamiltonian and the meaning of its existing replacement bound. The public
analysis retains its output matrix reservation and checks cancellation and
memory without reconstructing an ERI tensor.

The circuit requires at least two spatial orbitals and rank at least the spatial
dimension. Coefficient widths are 1–64 bits and Givens widths 3–64 bits; neither
is selected automatically from an accuracy target. Shape, step and intermediate
counts must be below the exact f64 integer limit, and total Toffolis must fit
u64. Costs exclude initial eigenstate preparation, physical factories/routing
and finite-register energy errors. Factory scenarios can be computed separately
with the existing factory API; opt-in resource jobs include that separate
scenario. Neither API nor workflow produces a compiled quantum circuit.

### THC flagged-preparation analysis

`encoding::thc::preparation::{analyze, analyze_transformed}` additionally takes
an explicit preparation angle width (3..64). It owns the coefficient/rotation
reference and retains a `Layout`, finite uniform amplitudes, signed branch
weights before/after success weighting and a separate failure-identity weight.
The layout uses two `ceil(log2(M+1))`-bit registers: valid labels are the
triangular leaf pairs plus the one-body sentinel. `Layout::row` maps them to
the native one-body-first alias order. Invalid labels preserve the failure flag
and select identity without a coefficient sign.

The declared real-arithmetic operator, excluding its unchanged original scalar,
is `(1-p_fail) H_finite + p_fail lambda I`. `preparation_bound` is
`2 lambda p_fail`; `bound` adds this to the coefficient/rotation reference once.
No postselection, retry normalization or scalar re-centering is performed.
Layouts with fewer than one-quarter valid padded states retain a failure floor
even at 64 bits. Raw amplitude normalization residuals are exposed diagnostics,
not outward-rounded accuracy bounds. Spin and Hermitian pair-order compression
use ideal Hadamards; noncommuting pair products are symmetrized.

The outer `cost` is the separate explicit-width logical variant, also callable
as `preparation::cost`. It enlarges shared phase-gradient and peak adder storage
when necessary, keeping ideal lambda/QPE steps. The reference's nested cost is
the unchanged legacy two-pass estimate. Available catalytic states and ideal
dyadic gates are assumed; catalyst creation, synthesis accuracy, routing/depth
and physical errors are excluded. This is not compiled-circuit validation.

`workspace_bytes` admits and retains all three analysis envelopes until drop;
caller-owned inputs are additional. Cancellation includes preparation entry,
each branch and final publication. The Rust API alone does not change job
behavior. Workflow adoption is explicit as described below; joint allocation,
QPE, fitting/upstream errors and roundoff enclosure remain separate.

## Rust API: finite-register models and allocation

### Finite-register alias preparation

`qemicore_resource::encoding::alias::build(ctx, weights, bits)` constructs a
native table for finite nonnegative weights, at least one positive, and 1–64
keep-probability bits. Weights are normalized with max scaling and a fixed
reduction. Rows are equiprobable; a uniform integer `sigma` in `[0, 2^bits)`
selects the row when `sigma < keep`, otherwise its alternate. Self-aliases
represent certainty without an extra register bit. The comparator convention
is [Babbush et al. (2018), §III.4, Eq. (39)](https://arxiv.org/html/1805.03662v2#S3.SS4).

`Table::counts()` and `denominator()` give exact integer output probabilities,
without enumerating comparator states. `probabilities()` holds the normalized
input, and `l1_error()` measures its L1 difference from that output.
`lcu_error(Energy::hartree(lambda))` gives `lambda * L1`: a triangle/Weyl
replacement bound for a fixed signed-unitary LCU with the same normalization
and ideal operators. Eigenvalue comparisons require both LCUs to be Hermitian.
It is not a QPE precision or a complete circuit bound.

Unlike distribution-first discretization, this implementation first builds a
floating-point alias decomposition and floors its keep thresholds. It measures
the resulting error rather than asserting the reference's per-entry guarantee.
Normalization, underflow and error arithmetic are ordinary f64, not enclosed
roundoff; widths above 53 bits cannot recover lost input precision. Construction
is O(L) with checked admission via `workspace_bytes`, retained memory accounting
and cooperative cancellation. It needs no external executable or data.

This remains a library primitive rather than a new job option. The SF model
above now composes it into nested root/pair preparation and a coefficient-only
workflow budget at fixed ideal scalar restoration. DF/THC preparation,
uniform-state/Givens synthesis and complete circuit-error allocation remain
open. The bounded SF prefix/width/QPE allocator is described above; numerical
defaults and complete-circuit accuracy omissions remain.

### DF coefficient analysis

**Native DF coefficient API (2026-09-20; scoped verification complete).**
`encoding::df_precision::{prepare_branch, analyze, workspace_bytes}` models
signed eigenvalue alias tables at fixed ideal orthogonal rotations. `analyze`
accepts the corrected one-body matrix, the actual retained `DoubleFactors`
summary and a shared 1–64-bit root/conditional width. It uses the same one-body
eigensolver and normalization arithmetic as `lambda_double`. Version 2 omits
empty retained factors from the root sampler, matching the costed nonempty-factor
rank. `root_labels` maps its rank+1 rows to original branch diagnostics; empty
factors keep diagnostics, not sampler rows. It returns exact integer root counts and
spectral-L1 root/conditional replacement contributions in Hartree. Conditional
tables stream one at a time, and eigensolver/table/output memory is admitted
before computation. Invalid summaries, zero total normalization, exhausted
memory and cancellation return typed errors without a partial result.

The original ideal scalar restoration remains fixed, including the amplification
identity. For `C(U diag(e) U^T)`, the norm bound is `sum |e|`; the square
replacement bound is the same `2 eta (r+t)` decomposition as SF, now in spectral
coefficient space. Rotations are not quantized or reconstructed by the analysis.
Eigensolver roundoff, rotation synthesis, uniform-state preparation, other gate
errors, DF truncation and physical errors are excluded. Arithmetic is not outward
rounded. All nine version-2 native tests pass at 1/2/8 threads with identical
diagnostic bits, including the new zero-padding/full-Fock regression. All 112
selected native resource regressions also pass. The method card and generated
references are current. All-target lint and warnings-denied documentation pass,
completing this native coefficient API's scoped verification. The subsequent
joint allocator and its workflow/CLI checks also pass in the final
314-test selected verification checkpoint.

### DF orbital-angle analysis

**Native DF orbital-angle analysis (2026-09-20).**
`encoding::givens::prepare` normalizes a supplied real orbital, fixes its sign
by the first largest-magnitude component and prepares it through adjacent-plane
rotations. Angles are rounded to nearest dyadic turns at 3–64 bits, with ties
away from zero; the exact signed numerators and reconstructed vector are retained.
This is an explicit native convention, not an assertion that a compiled circuit
or another implementation uses the same quantization. Widths above the f64
significand cannot recover angle precision already lost in the input arithmetic.

`encoding::df_rotation::analyze` accepts T-prime and retained `DoubleFactorized`
spectra/rotations, coefficient bits and angle bits. It adds a rotation-only bound
to the existing coefficient bound, weighting the conditional operator changes
by the finite root probabilities. Quantized orbital columns may be nonorthogonal;
each number operator is prepared separately. The fixed ideal scalar restoration
is unchanged. Shape-based memory admission and cancellation are enforced, with
one prepared orbital live at a time and no four-index operator construction.
The model excludes uniform-state preparation, gate synthesis, factor truncation,
physical error and outward-rounded numerical enclosures. It is a Rust API; the
opt-in job-budget integration, the separate native rotation-width search and
that search's ordinary job integration are described in their own sections.
The companion `df_rotation::analyze_vectors` accepts the original factor matrices
and the cost summary, reconstructing just one factor's rotations at a time.
Every retained spectrum must match the supplied summary bitwise at its recorded
threshold. The bound uses the same arithmetic as the retained-rotation API;
`workspace_bytes` admits either path, excluding caller-owned inputs. This avoids
retaining all factor rotations. Spectral equality is not a Hamiltonian identity
check: the rotations are derived from the supplied matrices.

### Uniform-preparation allocation for SF and DF

The separate Rust API `encoding::allocation::uniform::select` passes its native
numerical and strict gates. Its explicit `Settings` combines the existing SF rank and
coefficient family with inclusive `min_root_bits`/`max_root_bits` and
`min_conditional_bits`/`max_conditional_bits` windows in 3–64. It evaluates the
entire rectangular family, subtracts preparation error before assigning QPE,
and minimizes matching native logical costs with deterministic ties. Candidate
history retains unsuccessful outcomes; no monotonic angle-error assumption or
first-feasible shortcut is used. The nested SF job path below uses this API;
it does not enable combining a top-level fixed-width block with allocation.
Its target still excludes the stated synthesis,
catalyst, physical and numerical-enclosure errors.

The matching Rust `encoding::df_allocation::uniform::select` API also passes its
native numerical and strict gates. It combines explicit ordered truncation thresholds and coefficient/
orbital-width windows with both preparation-width windows. Its target additionally
includes the orbital replacement bound. Compact factor labels and actual finite
alias weights are preserved, and each threshold needs its own ideal scalar
restoration. Unsupported empty-factor candidates remain in the history; a
selected index is absent when the entire declared family is unsuccessful.
The nested DF job path below uses this API. Native and ordinary-job numerical
tests and scoped lint, documentation and offline workspace gates pass for both
SF and DF. The final post-cleanup workflow/CLI cohort
contains 227 distinct cases; later repeated checks are not added to that count.
Neither path supplies complete physical certification.

### Joint DF rotation-width search

**Native joint DF rotation-width search.**
`encoding::df_allocation::rotations::{Settings, workspace_bytes, select}` adds an
explicit inclusive 3–64-bit angle-width window to the threshold/coefficient
family. Candidates are ordered by threshold, coefficient bits, then rotation
bits. Each record contains the existing allocation fields, the actual rotation
width and a separate rotation-only bound. Its `allocation.non_qpe_bound` sums
inherited, second-factorization, fixed-T-prime one-body, coefficient and rotation
bounds in that order. The remaining positive allowance goes to QPE, and logical
costs use that candidate's actual angle width. Selection minimizes Toffolis,
qubits, steps, retained factors, retained eigenvalues, threshold index,
coefficient bits and rotation bits lexicographically. All declared candidates
are examined; no monotonic error or cost assumption is made.

Empty retained-factor candidates have no invented coefficient/rotation bounds.
Exhausted allowance and unrepresentable logical counts are separate outcomes.
The history remains memory-reserved until dropped, and one factor's orbital
rotations are reconstructed at a time. Inputs and original matrices are not
modified. The selected threshold needs its own ideal scalar restoration, fixed
across finite-register variants; it must not reuse a different reference
threshold's offset. This is an explicit native Rust API. Its opt-in JobSpec integration is described below; the
existing coefficient-only allocator remains unchanged. Uniform-state preparation, gate synthesis, physical
errors and floating-point/eigensolver enclosures are still excluded.

### THC width allocation on a retained fit

`encoding::thc::allocation::{select, select_transformed}` exhaustively searches
an explicit rectangular family of coefficient widths (1..64), orbital widths
(3..64) and padded-preparation widths (3..64). The fit/rank, ideal lambda and
original scalar restoration remain fixed. Supply a positive total `target`
and a nonnegative `fixed_bound` covering any fitting/upstream errors in the
actual frame; a transported source's original fit bound is not automatically
valid there. The low-level API does not refit; the explicit job control described
above composes it with workflow budgets and optional fresh rank-family fitting.

Every candidate retains separate coefficient, orbital and preparation bounds,
the actual failure probability, remaining QPE allowance and feasible logical
counts or an explicit exhausted/unrepresentable outcome. The minimum is chosen
by total Toffolis, logical qubits, QPE steps, then the three widths. No monotonic
error assumption or first-feasible shortcut discards candidates. Low-density
preparation failure remains even at 64 bits. Cost uses the actual remaining
QPE allowance, not the internal finite-maximal-QPE diagnostic probe.

The complete history plus native analysis envelope is admitted before work;
only history remains charged after return. Cancellation, including after the
last candidate, returns no partial selection. An empty feasible set has
`selected = None`, not a silently relaxed target. Feasibility covers the named
ordinary-f64 model only: synthesis, catalyst creation, physical errors, outward
roundoff enclosure and complete cross-representation allocation remain open.

### THC rank-and-width search

For a fresh rank family, `encoding::thc::allocation::family::select` independently
fits every integer rank in an explicit interval from n through n(n+1)/2, then
searches every declared width triple. Its `Settings` contains the existing
width settings plus `min_rank`, `max_rank` and native fit controls. Here the
inherited `widths.fixed_bound` excludes THC fitting: the actual replacement
bound of each fit is added once. Input h and factor matrices must already share
the actual physically orthonormal frame. No source-coordinate bound is
automatically transferred.

The result retains each rank's local stop/residual/replacement diagnostics and
complete width history, with its own lambda and scalar restoration. Selection
minimizes total Toffolis, logical qubits, steps, rank and the three widths. The
winning native fit is moved into the result without refitting. If no candidate
is feasible, both `selected` and `fit` are absent; no best-error fallback is
presented as success. The older `thc::rank::select` continues to use its separate
first-passing replacement-error policy.

Whole-family admission covers histories, initial leaves, simultaneous incumbent
and current fit, and precision work. Exact retained ownership also funds small
histories and a conservative selected-fit envelope; native large-fit charges
remain additional. Cancellation or failed science returns no partial optimum.
This Rust API is optimal only over the declared local-fit/width family, not over
all nonlinear fits. The workflow adoption above adds explicit jobs, reports and
full native cache replay; synthesis/catalyst creation, physical errors and
roundoff enclosure remain outside its claims.

### THC allocation records and replay

`encoding::thc::allocation::record::{copy, copy_family}` copies complete native
histories into the `schema::thc_allocation::{Info, FamilyInfo}` result types.
The returned `Owned<T>` holds an exact parent-funded reservation, including
small records; borrow `get()` for reporting or serialization. Plan additional
copy storage with `width_bytes` or `family_bytes` while the original native
selection remains owned. Caller-created clones, decoded records and serialized
buffers require separate caller admission. Feasible logical counts are part of
a tagged outcome, not an independently optional field.

`replay`, `replay_transformed` and `replay_family` take separately supplied
trusted controls and the actual target-frame sources. They recompute every
candidate, cost and selection and compare all diagnostic floats by bits,
including signed zero. The family variant independently refits every rank;
retained variants never refit or alter a provider. Budget replay's additional
peak with the original native allocation `workspace_bytes`. Mismatch returns
false; cancellation, memory exhaustion or failed native science returns an
error. Neither permits accepting a cached result.

These records are numerical consistency evidence, not authenticated source
identity or complete selected-fit/coefficient witnesses. The workflow described
above therefore compares complete native recomputations before cache reuse,
not just these summaries. Synthesis and physical-accuracy claims remain excluded.

### Cross-representation allocation API

`encoding::joint_allocation::select` compares complete preparation-aware SF,
DF and independently fitted THC rank/width families against one factor reference.
Its `Settings` enables each family with an optional native settings value; at
least one must be enabled. All enabled targets and inherited bounds must agree
bit for bit. Supply h, the SF/DF fixed T-prime and factors in one physically
orthonormal spatial frame. Their shared Hermitian projections remove tolerated
antisymmetric residues consistently; the SF/DF bounds include any difference
between fixed T-prime and the corrected operator derived from h and retained
factors. Caller inputs are unchanged.

Every enabled family runs to completion. The winner minimizes total Toffolis,
logical qubits, steps, then representation order SF/DF/THC; each family's own
tie-breaking is preserved. The result retains all native histories and the
actual best THC fit without refitting. `selected_counts()` returns the matching
logical cost. Exhaustion leaves `selected` absent, not an unallocated reference
or a best-error substitute. Failure or cancellation discards all partial results.

`workspace_bytes` admits projected sources, simultaneous native work and retained
histories/fit, including small-history ownership. Caller inputs/settings and
subsequent copies need separate admission. Nuclear/core constants and each
selected encoding's scalar restoration remain caller responsibilities. The
owned cross-family records below provide native replay; the public workflow
adapter is described separately below. Neither authorizes refitting a
retained SCF provider or certify synthesis/catalyst, source/active-space,
physical or outward-rounded numerical errors.

### Joint allocation records and replay

`encoding::joint_allocation::record::copy` preserves every enabled native SF/DF/
THC history and the global winner in `schema::joint_allocation::Info`. Feasible
costs are coupled to tagged outcomes; empty DF bounds remain absent, not zero.
SF/DF controls inherit the common target/fixed allowance; the THC family keeps
its existing explicit nested format. Source dimension/count come from the
native selection, not additional copying arguments. No fit is copied or refitted.

`workspace_bytes(n, factors, settings)` quotes wire storage beyond the native
selection. `Owned::get()` borrows the record while exact parent-funded owners
remain alive, including small histories. Caller clones, decoding and serialized
buffers need separate admission. Copying checks shapes and lengths, not the
scientific authenticity of mutable native fields.

`replay(ctx, h, corrected, factors, trusted_settings, record)` recomputes every
enabled native family once and compares every record field, with floating-point
equality by bits, including signed zero. Record controls, selected indices and
canonical hashes are not trusted. The additional native peak is the joint
allocator's `workspace_bytes`; decoded inputs remain caller-funded. A mismatch
returns false; scientific, memory and cancellation failures return an error.
Neither permits accepting a cached result. Records are not full selected-fit/
coefficient witnesses or source authentication. The workflow adapter below
instead references existing row histories and replays the complete native job.

## Rust API: factories

### Factory space/time optimization API

`factory::optimization::select(ctx, request)` exhaustively evaluates the
declared independent-factory, concatenation-level and odd common-distance
windows of the existing four-state barrier model. `Request` supplies the
logical workload, `SurfaceCode`, `Device`, native factory `Settings`, and a
`Search`. Factory counts are 1–4; level/distance windows must fit the model's
1–8 and odd 3–255 ceilings. This is a separate Rust API: existing first-feasible
factory estimates are unchanged; the opt-in workflow above uses this same API.

Choose `Objective::Qubits` or `Objective::ExpectedSeconds`. The other objective
breaks ties, followed by requested factory count, level and distance. Optional
`max_qubits` and `max_expected_seconds` caps are inclusive; a time cap limits
the upper model expectation, **not a deadline** or confidence quantile. Every
candidate is retained, including threshold failures, unmet modeled failure
targets and physical machines excluded by either cap. A resource-limited
candidate retains its native resource report. Numeric failures abort the whole
search rather than hiding an unexamined candidate.

`Selection::candidates()` borrows the complete history; `selected_index()` and
`selected()` are absent if no candidate is feasible. `frontier()` gives candidate
indices for the nondominated feasible qubit/time pairs, coalescing exact pairs
to their first representative. A later distillation level can use fewer qubits
than the first feasible level, so no early-exit or monotonicity shortcut is used.
`workspace_bytes(request)` admits all profiles, histories, frontier and scratch,
including small allocations; the result retains its parent-funded owner until
drop. Caller copies need separate admission. Cancellation is checked through
enumeration, frontier construction and publication.

These are optimized choices **within this declared heuristic barrier family**,
not heterogeneous-distance factories, pipelines, routed layouts, hardware
accuracy or a Hartree error bound. Existing protocol assumptions, ideal retries,
reserved idle tiles and ordinary non-outward-rounded floating-point arithmetic
remain. No external runtime, data or dependency is added.

### Factory optimization records and replay

`factory::optimization::record::copy(ctx, selection)` creates an owned
`schema::factory_optimization::Info` without repeating the search. The record
contains actual logical workload, all resolved model/search controls, version
and convention, complete tagged candidate outcomes, selected index and canonical
frontier. Limited candidates retain full physical resources and cap reasons;
threshold/failure-target rows do not invent machines. Result readers accept
additive fields, but parsing alone is not validation.

The wire copy has its own `record::workspace_bytes(request)` reservation,
additional to the native selection. `Owned::get()` borrows the immutable record.
`into_parts()` transfers the record and its owner without copying; retain that
owner for the full record lifetime. Decoding, serialization and caller clones
need separate admission. Small histories remain charged too. Copying and
publication check cancellation and do not return partial records.

`record::matches(ctx, selection, info)` compares every recorded field with an
already computed immutable selection, without repeating searches or allocating
record-sized comparison buffers. `record::replay(ctx, trusted_request, info)`
recomputes the complete native family using the caller's trusted workload and
model controls, never the imported record's claims. Replay needs the native
search workspace in addition to the borrowed record. Header and bounded-shape
mismatches are rejected before recomputation. Both paths compare exact integers,
float bits (including signed zero), all profiles and unselected/limited rows,
frontier order and selected index. Errors propagate; mismatch is false.

This is numerical consistency evidence under an explicit heuristic model, not
authentication of the logical workload, a routed circuit, a deadline or a
hardware/energy-accuracy certificate. It is the native reporting/cache bridge;
optimized-factory job controls, planning and workflow cache adoption are
connected. Existing serial and
explicit parallel job scenarios are unchanged.

### Explicit heterogeneous factory scenarios

`factory::heterogeneous::estimate(ctx, request)` evaluates a declared machine,
without changing legacy factory or optimized-factory jobs. Supply one through
four `Lane` values, each with an odd `distance`, a `levels` count and positive
`states` assigned per Toffoli. Assignments must sum to four; distances and levels
must fit the existing model ceilings. `data_distance` separately costs the data,
shared consumption ancilla and four ready-state tiles. Lane order is canonicalized
by `(distance, levels, states)`; assignment is never silently optimized.

Each lane reuses its eleven-tile block serially through its recursive levels,
with fifteen intermediate storage tiles per non-leaf level. For an assignment
n at distance d, mean preparation cycles are n*d*mu and variance n*d²*v, using
the existing independent retry moments. The barrier expectation is bounded by
the largest lane mean and the smaller of total mean work or that maximum plus
the square root of summed variances. One lane uses its exact model mean.
Consumption uses the data distance; every reserved tile, including idle factories,
accrues its own distance-specific modeled faults for the upper expected duration.

`Evaluation::controls()` retains every actual control. `outcome()` distinguishes
above-threshold unavailability from a complete evaluated machine, whose
`meets_target` may be false without discarding costs. Zero work activates no
factory, ready-storage or shared ancilla. `workspace_bytes(request)` quotes the
complete retained report and scratch; ownership stays charged until drop, even
for small or unavailable scenarios. Caller clones need separate admission.
Malformed controls, overflow and cancellation return no partial report.

This is a heuristic native scenario, not a physical layout. Transfer/code-conversion
cost and validity are **unmodeled, not established free**; routing, pipelines,
injection infrastructure, decoder/feedforward and fault-conditioned acceptance
are also absent. Expectation bounds are not deadlines or certified hardware
probabilities. Explicit heterogeneous search is described below, and jobs reach
that search through `task.encoding.heterogeneous_optimization`; a single declared
machine has no job key. Existing citations and the scoped licensing review are
retained in the method card; no new source artifact, runtime, dependency or
script is required.

### Heterogeneous factory optimization API

`factory::heterogeneous::optimization::select(ctx, request)` enumerates every
layout in explicit `factories`, `levels`, lane `distances` and `data_distances`
windows. Every positive allocation of four states is considered. Only lane
permutations are identified: different distances, levels and state assignments
remain distinct. Duplicate identical lanes remain independent factory copies.
Canonical order is data distance, factory count, then lexicographic lane tuples
`(distance, levels, states)`.

`candidate_count` counts the whole family without allocating histories or running
the model. `Search::max_candidates` must be 1–4096; an oversized family is refused,
not truncated. Defaults cover counts 1–4, levels 1–2 and lane/data distances 3–7.
`workspace_bytes` quotes complete history/frontier storage, bounded enumeration
scratch and every nested native owner. `Selection` keeps that full parent charge
until drop; copies made by consumers need their own admission.

Choose exact physical qubits or upper expected seconds, with the other cost and
canonical order breaking ties. Optional inclusive `max_qubits` and
`max_expected_seconds` caps are separate from the native modeled failure target.
Each candidate retains its complete native controls/outcome and a disposition:
feasible, target missed, above threshold, or resource limited with cap flags.
Even failed-target evaluated costs survive. `selected()` is absent when no
candidate qualifies; `frontier()` contains canonical nondominated feasible pairs,
coalescing exact duplicate pairs. Zero-work searches still retain the full declared
family, while each native machine activates data storage only. Numerical errors
and cancellation abort the whole search without publishing partial results.

This is exhaustive only within the declared heuristic family. A heterogeneous
layout need not beat a common-distance layout. Optimizing the model does not
supply omitted transfer/code-conversion, routing, pipelines or hardware accuracy.
It is also available through the opt-in job controls below. The method card
retains the source/license scope.

### Heterogeneous optimization records and replay

`factory::heterogeneous::optimization::record::copy(ctx, selection)` copies the
entire immutable native decision into
`schema::heterogeneous_optimization::Info`. It retains all resolved workload,
model and search controls, canonical lane assignments, complete retry profiles,
cap flags, selected index and frontier. Unlike the legacy common-distance search,
heterogeneous failed-target outcomes retain their evaluated physical costs.
Above-threshold outcomes still contain no invented resource counts.

`record::workspace_bytes(request)` admits the wire copy separately from the
live native selection. `Owned::get()` borrows it; `into_parts()` transfers the
record and its lifetime owner without copying. Keep that owner until the record
is dropped. Consumer clones, decoding and serialization buffers need additional
admission. The plain lane/resource types live in the common schema and remain
reexported under the existing native names; numerical arithmetic is unchanged.

`matches(ctx, selection, record)` compares every field without serialization,
record-sized allocation or repeating the search. `replay(ctx, trusted_request,
record)` first rejects incompatible headers and oversized nested shapes, then
recomputes only from the caller's trusted controls. Integers, canonical order,
tags and every floating-point bit must match, including signed zero. A mismatch
returns false; cancellation, invalid trusted inputs, arithmetic or admission
failure propagate as errors. Neither result authorizes trusting a cache source.
Additive JSON parsing alone does not validate consistency or physical accuracy.

These native schema/record APIs also support the opt-in job path below. No
external runtime or dependency is required.

## Rust API: active-space enclosures

The bounds behind the enclosed diagnostic, from the most general (a supplied
matrix) to the one a job binds (a factorized source compared with the actual
active operator).

### Supplied finite-matrix active-subspace bound

`qemicore_resource::budget::active_subspace::run(ctx, matrix, selected, trial)`
is a separate Rust API for a finite real symmetric matrix in an orthonormal
coordinate basis. Matrix entries are in Hartree and are interpreted as exact
real values of the supplied binary64 numbers. `selected` contains nonempty,
strictly ascending coordinate indices; the finite nonzero trial follows that
order. It need not be normalized, stationary or the selected ground state.
Dimensions are 1–4096; this is not an orbital or determinant count inferred
from a molecule. Exact symmetry is checked without averaging triangles.

With selected block A, complement C and coupling B, a trial Rayleigh upper
enclosure u, a Gershgorin complement lower enclosure ell and a coupling-norm
upper enclosure beta give a one-sided bound on
`lambda_min(A) - lambda_min(H)`. All arithmetic is enclosed with adjacent
binary64 endpoints, including normalization and square roots. The
arithmetic first centers on the first diagonal entry, so a large common scalar
does not unnecessarily widen the loss; reported energies restore that scalar.
The stable two-state comparison handles both signs of `ell-u`; zero coupling does not
prove zero loss when an excluded state lies below the selected ground state.
Selecting every coordinate gives exactly zero truncation.

The immutable evidence reports the trial upper energy, excluded lower energy,
coupling upper norm and loss upper bound. `term()` creates an `ActiveSpace`
`Bound` with minus equal to that loss and plus zero. This term applies about
the *selected lowest eigenvalue*, not the potentially excited trial quotient.
Borrowed inputs are additional to `workspace_bytes(n)`; native O(n) scratch is
admitted before work and released at return. Cancellation or failed finite
enclosures return no partial evidence. Default IEEE nearest-even arithmetic
and gradual underflow are required; fast-math/flush-to-zero are unsupported.

The scope is the exact supplied matrix, not the accuracy of its earlier
floating-point integral assembly or a physical molecular Hamiltonian. Callers
must bind the full/selected operator, sectors and common constants to their
actual problem. Basis, factorization, assembly, embedding and omitted-sector
errors remain separate. There is no JobSpec option yet, and existing MP2 and
SC-NEVPT2 workflow diagnostics remain heuristics. Original native code requires
no external interval library or chemistry engine.

### Supplied-integral determinant active-space bound

`qemicore_resource::budget::active_subspace::determinants::run` accepts exact
supplied orthonormal spatial one-body integrals, a flat chemists' ERI tensor,
explicit alpha/beta electron counts, core/active orbital masks and a nonzero
selected trial. The full sector is enumerated; selected determinants doubly
occupy the core mask, may occupy the active mask and leave every other orbital
empty. Trial coefficients follow ascending full occupation strings with
alpha/beta at bits `2p,2p+1`, including core bits. Spatial mask bit p refers to
orbital p. Empty active spaces are valid when the core accounts for all electrons.

Unlike passing a rounded CI matrix to the finite-matrix API, this adapter
encloses determinant assembly itself. Exact one-body and real eightfold ERI
symmetry are required; no tolerance repair or averaging changes the operator.
Its `Bound` term bounds the selected-minus-full **ground** energy within the
declared particle sector, not error about a supplied trial or SCF energy.
No separately rounded core-folded Hamiltonian is used. Common scalar constants
cancel from the loss and are excluded from trial/complement energy evidence.

This dense native reference permits 0–8 spatial orbitals and at most 4096
full-sector determinants. `work_plan` reports full/selected counts and peak
bytes for both endpoint matrices plus all scratch. Inputs are additional;
scalar evidence retains no allocations. Malformed inputs, insufficient memory,
nonfinite enclosures and cancellation refuse without a heuristic fallback.
The default IEEE arithmetic contract of the finite-matrix API still applies.

Assembly rounding is covered; earlier integral generation, AO-to-MO transforms,
factorization, physical basis errors and other particle sectors are not.
Total-spin purity and physical accuracy remain open. The public `enclosed`
adapter above separately binds native job inputs through the transformed actual-
operator comparison. Existing MP2/SC-NEVPT2 terms remain heuristics.

### Enclosed orbital-transform active-space bound

`qemicore_resource::budget::active_subspace::determinants::transformed::run`
accepts supplied AO one-/two-electron integrals and a rectangular coefficient
matrix, then encloses the one-body and ERI contractions before determinant
assembly and core/active restriction. The staged transform carries lower/upper
endpoints throughout; it does not pass rounded midpoint integrals to the bound.
Exact source symmetry proves that symmetry-equivalent transformed entries
represent the same value. Their interval intersection is retained; disjoint
intervals refuse, and no averaging repairs an operator.

The inputs are interpreted as exact binary64 real arrays. The API covers the
algebraic transform, assembly and restriction of the resulting abstract
orthonormal Fock model. It has no overlap matrix and does **not** certify physical
orbital orthonormality, preceding AO integral generation or SCF/selection
accuracy. A separately rounded, core-folded encoding Hamiltonian must also be
compared explicitly before this bound can be attached to its ground energy.
The public `enclosed` adapter above performs that additional comparison for its
declared dense-integral domain; existing default heuristics are unchanged.
Trial/sector/mask/constant conventions match the determinant API.

`work_plan` includes all transform intermediates, retained integral endpoints
and determinant/bound scratch. AO dimension is 0–32, target dimension no larger
than the AO dimension or eight, and full particle sectors have at most 4096
determinants. Caller-owned inputs are additional, and output evidence retains
only scalars. Shape/symmetry/finite/refusal and cancellation checks publish no
partial result. Original native Rust code requires no external runtime or data.

### Comparison with an actual active Hamiltonian

`active_subspace::determinants::transformed::comparison::run` accepts the
reference AO integrals/coefficient frame in `Source`, plus an independently
supplied `Active` one-/two-body Hamiltonian and its electronic scalar. It does
not assume rounded core folding produced exactly the reference restriction.
Actual active orbitals must follow ascending active-mask bits; its particle
counts subtract the number of core pairs from both full spin counts. Exact
one-body/real eightfold ERI symmetry is required for both operators without
tolerance repair. The compressed determinant embedding is checked explicitly.

The full reference is transformed and assembled once. While those endpoints
remain admitted, the actual active operator is independently assembled and its
electronic scalar is added once. An enclosed maximum absolute row sum bounds
the norm of the symmetric operator difference by delta. If L is the reference
restriction bound, the full-minus-actual-active ground-energy correction lies
in `[-(L+delta), delta]`. Both sides matter: a rounded or otherwise altered
active operator may lie below the full reference even with full selection.
`reference()`, `operator_mismatch_upper_ha()`, `minus_ha()` and `plus_ha()` retain
the separate evidence; `term()` is a two-sided `ActiveSpace` `Bound` about the
actual active **lowest eigenvalue**, not an approximate trial or SCF energy.

`work_plan` includes both active endpoint matrices and comparison scratch in
addition to the full transformed-reference peak. Inputs remain caller-owned;
output retains only scalars. Numeric/input/refusal/cancellation failures return
no partial result. Common nuclear constants are excluded from both sides and
cancel; the supplied active electronic scalar is compared, not assumed exact
core folding. Existing transform limits and IEEE arithmetic requirements apply.

The caller must still identify the actual operator used by its workflow or
encoding. This Rust API is not public JobSpec dispatch or molecule/job provenance
authentication. Earlier AO generation, physical orthonormality, other particle
sectors and unspecified later encoding approximations remain separate errors.

### Enclosed factor-input comparison

`qemicore_resource::budget::active_subspace::determinants::transformed::factorized`
provides a separate factor-input Rust API. `Source` contains exact supplied AO h,
real symmetric pair factors and the actual rectangular coefficient frame.
`Active` contains independently supplied final active h, pair factors and an
electronic scalar. `run(ctx, source, sector, space, trial, active)` compares
their ground eigenvalues in the declared sector/partition.

The source model is `g(pq,rs) = sum_l L_l(pq) L_l(rs)`, with exact real products
of supplied binary64 inputs. The API encloses each `C^T L_l C`, intersects
symmetric images, and encloses both reference and actual product sums before
determinant assembly. It never substitutes a rounded reconstructed tensor as
exact data. Reference restriction loss L and actual-operator mismatch delta
give the two-sided correction `[-(L+delta), delta]`. Full selection has L=0,
but dropped/changed/recompressed actual factors can still have nonzero delta.
Common nuclear constants cancel; the active electronic scalar enters once.

`project(ctx, source, space)` explicitly constructs a new Hermitian point-factor
operator, using one midpoint-clamped point per transformed pair and enclosed
full-reference core folding. Its convention is
`enclosed-hermitian-factor-projection/1`. Construction alone is not a certificate:
pass the actual final factors, including any subsequent recompression, to `run`.
No asymmetric supplied matrix is repaired. Negative pair entries are allowed;
the reconstruction uses positive unit weights, not signed factor weights.

Limits are 32 AOs, eight full target orbitals, 4096 full-sector determinants and
1024 factors independently on either side. `projection_workspace_bytes` and
`work_plan` admit complete scratch coexistence before work. No AO n^4 tensor
is allocated, but target n^4 endpoints and dense determinant matrices remain.
Constructed arrays are caller-owned after return (under 1 MiB); comparison
retains scalar evidence only. Refusals and cancellation publish no partial result.

### AO-factorization residual enclosure

`determinants::transformed::factorized::residual::run(ctx, eri, factors, C)`
compares exact supplied AO ERIs with the exact products of actual pair factors.
The separate `run_with(ctx, factors, C, callback)` variant asks for each ordered
row-major AO quartet exactly once, in symmetry-orbit order. It allocates no
four-index tensor. Each orbit must agree exactly, and every factor must be
exactly symmetric; neither path repairs inputs. Callback outputs define a
finite source tensor, not a certified physical integral generator.

For `R = g - sum_l L_l tensor L_l` and `a_mu = sum_p |C_mu,p|`, outward
arithmetic bounds `B = sum_munurs |R_munurs| a_mu a_nu a_r a_s`.
Then `||Delta H|| <= 2B`: four spin combinations and the Hamiltonian's half
prefactor multiply the spatial residual one-norm by two. The symmetric
`Factorization` term bounds every fixed-sector eigenvalue shift with common
normal-ordered h and scalar fixed; orthogonal core/active compression cannot
increase this norm. It does not include a later active replacement.

Unlike the legacy residual-diagonal model, this calculation does **not** assume
a positive-semidefinite residual or trust a rounded/clamped stored diagonal.
It covers actual off-diagonal residuals and product/summation/subtraction
rounding. Source integral generation and the physical validity of C remain
outside the proof. Explicit enclosed public Cholesky jobs bind this API to
their held native dense AO tensor or its bitwise-equivalent canonical streamed
source, and authenticate the evidence through complete native cache replay.
Legacy jobs retain their previous residual-diagonal model.

Limits are 1–32 AOs, zero to eight target columns (not exceeding AO count),
and zero to 1024 factors. Complete native scratch is `4096 + 32*A` bytes;
borrowed inputs and callback work/storage are additional. O(A^4*(R+1)) work
is bounded, not a large-system performance claim. All source entries are
validated even for zero target weights. Nonfinite arithmetic, malformed input,
provider failure, insufficient memory or cancellation returns no evidence.
No external runtime, dependency or script is required.

The native source is
`qemicore_ints::backend::native::mcmurchie_davidson::canonical_eri`.
`run(ctx, basis, screening, callback)` admits a provider for the callback's
lifetime; `Source::get(index)` reads a row-major AO quartet in any order.
It reproduces dense screening and repeated-shell last-writer symmetry scatter
bit-for-bit, rather than reevaluating arbitrary symmetry permutations. Bounds
are evaluated serially, and only one raw shell-quartet block is cached; no
assembled full AO tensor is allocated. A raw block can span a single-shell
basis. `workspace_bytes` conservatively includes provider metadata and native
kernel storage using a four-worst-shell profile, not a minimum-memory or RSS
claim. Consumer work and borrowed inputs remain additional. The source is
limited to 32 AOs and native supported angular momentum; malformed/nonfinite
inputs, memory shortfalls and cancellation refuse without publishing evidence.
Its conventions are `native-md-canonical-eri-stream/1` and, for the held dense
source in public reports, `native-md-held-canonical-eri/1`. Neither certifies
physical integral accuracy or the error discarded by screening.

### Provider-neutral source-to-active enclosure

`determinants::transformed::factorized::retained::run_with` takes one retained
AO `Source` (h, actual pair factors and full selected coefficient frame), sector,
core/active masks, selected trial, actual `Active` operator and original AO ERI
callback. It composes the original tensor-minus-factor residual with the actual
active comparison in the same frame. If the residual bound is B, restriction
loss L and active mismatch delta, the original full-sector ground energy minus
the actual active ground energy is enclosed by `[-(B+L+delta), B+delta]`, with
outward additions. This is not an interval about SCF or trial energy.

`Evidence::source()` and `active()` retain the independent component evidence;
`correction_ha()` returns the combined lower/upper magnitudes. `term()` is one
two-sided `ActiveSpace` bound that **replaces both component terms**. Do not add
the source or active term again. Original h is unchanged, the actual electronic
core scalar enters once, and a common nuclear scalar cancels.

`project_with(ctx, source, sector, space, callback)` additionally constructs the
native explicitly Hermitian active operator and uses its first selected
determinant as trial. It preserves every supplied factor, without refitting or
recompression. The returned `Constructed` owner exposes only immutable operator
and evidence borrows and retains its memory charge until drop. The comparison
variant accepts an independently produced actual operator, including different
factors and scalar; it never silently replaces it with a projection.

Workspace quotes admit sequential native comparison/residual work and, for
construction, retained output and trial storage. Borrowed inputs and callback
work/storage are additional. Every original ordered AO quartet is read once on
success, including zero-weight directions. Existing exact-symmetry, finite-data,
32-AO/eight-target/1024-factor/4096-determinant limits apply. Invalid input,
overflow, provider failure, cancellation or insufficient memory produces no
partial evidence or owner.

This native adapter is a prerequisite for retained-provider molecular jobs,
not their public integration. A caller must authenticate the original source,
reconstructed provider factors, selected frame and actual operator. It does not
assert equivalence to a provider's separately evaluated contractions or certify
AO generation, physical orthonormality, SCF/physical accuracy, omitted sectors,
later encodings, synthesis or QPE. Public retained `diagnostic="enclosed"`
jobs require the separate binding described below. No external runtime,
dependency or script is required.

## Rust API: finite-operator enclosures

Enclosures of the finite SF, DF and THC operators, of their preparation, and
the native enclosed allocation searches.

### Finite-table SF operator enclosure

`determinants::transformed::factorized::sf::run(ctx, reference, corrected,
restored_scalar, bits)` compares the exact supplied normal-ordered factor
Hamiltonian (`Active`: h, factors and scalar) with the actual native finite SF
coefficient-table operator. `corrected` is the supplied T-prime used for
preparation; it is not recomputed. `restored_scalar` is the exact supplied
binary64 offset actually added to the amplified operator. Constants must be
consistent on both sides; no ideal scalar is silently substituted.

`sf::run_with_common_scalar(ctx, reference, corrected, restored_total,
common_scalar, bits)` handles a separately supplied common constant, such as
nuclear repulsion. The reference scalar is the exact real sum of the supplied
electronic/core scalar and common constant, not their rounded binary64 sum.
The actual restored total is still the reported binary64 value. Enclosed
subtraction removes the common constant before SF centering terms are added,
preserving small electronic discrepancies when large equal constants cancel.
Do not pre-subtract that constant in ordinary floating-point arithmetic. The
zero-common wrapper `run` retains its existing evidence; quote, domain and
cancellation stages are unchanged. Nonfinite constants or endpoint overflow
refuse. This native API alone does not change public reports or budgets.

The actual operator is `lambda [q0 C(B0) + sum_l ql (2 C(Bl)^2-I)] + offset I`,
where `C(B)=sum_(pq,spin) Bpq a†p aq - tr(B) I`. The native point lambda and
existing alias rows remain unchanged. Exact integer outcome counts define the
root and conditional probabilities; enclosed base-2^32 decoding and rational
division avoid treating rounded probabilities as exact, including at 64 bits.
Signed off-diagonal pair probabilities are split between their two orientations.

The expansion encloses the actual normal-ordered h, two-body coefficients and
scalar, then compares them with the exact reference factor products. The
full-Fock norm bound is `|delta scalar| + 2 sum|delta h| + 2 sum|delta g|`;
the factors of two include the spin multiplicities and two-body half prefactor.
It bounds every eigenvalue shift in each common fixed sector. Immutable evidence
reports the scalar, one-body, two-body and outward total contributions. Its
symmetric Numeric Bound already includes finite coefficients, normal-ordering
shifts and scalar changes together: do not add those separate terms again.

This native API requires exact symmetry without repair, 1–8 orbitals, at most
1024 factors and 1–64 coefficient bits. Zero factors/branches are allowed when
the native SF normalization is positive; an all-zero normalization refuses.
`workspace_bytes` includes retained conditional endpoints and native table
preparation. No four-index or Fock matrix is allocated. Source matrices are
borrowed; memory refusal, arithmetic overflow and cancellation publish no bound.

Convention `finite-table-sf-operator-enclosure/1` is a supplied-input native
prerequisite, not by itself public job/cache authentication or a replacement of
SF budget rows. It assumes ideal uniform/spin/swap/SELECT/reflection operations.
DF/THC, circuit synthesis, QPE, prior AO/active errors and physical accuracy
remain additional. No new runtime dependency or script is needed.

### Integer-turn orbital and projector enclosures

`determinants::transformed::factorized::orbital::run(ctx, numerators, bits)`
is a supplied-control Rust API, not a public DF certificate. It returns inclusive
component and row-major projector endpoints for one exact orbital prepared
from e0 in sequential adjacent planes. Each signed integer numerator defines
exactly `2*pi*numerator/2^bits`, with widths 3..64, the closed signed half-turn
range, and 1..8 spatial components. Returned evidence retains these controls.
There is no rounded-angle input, output normalization or mutual-orthogonality
assumption across independently prepared orbitals.

The implementation uses exact integer quadrant/octant reduction, an enclosed
Machin/arctangent construction of pi, and interval sine/cosine Taylor series
with explicit first-omitted-term bounds. Exact cardinal rotations remain exact.
It does not use the ordinary `givens::Prepared::encoded()` vector as evidence;
callers can instead supply its exact `Rotation::numerator` values and width.
The mathematical exact vector is unit length; its endpoint arrays are not a
single normalized point vector. The full conservative `workspace_bytes(n)`
charge remains owned by the result until drop, including small dimensions.
Memory refusal and live cancellation return no partial evidence.

This is the native prerequisite for enclosing future DF branch projectors.
It supplies no Hamiltonian error term, eigensolver/ideal-vector error or public
resource/cache certificate. Existing givens, DF rotation and cost-only controls
are unchanged. The implementation is original Apache-2.0 elementary arithmetic,
with no imported code/data, external runtime, new dependency or script.

### Finite-table and finite-angle DF operator enclosure

`determinants::transformed::factorized::df::run(ctx, reference, corrected,
restored_total, common_scalar, settings)` compares the actual finite DF
operator with original supplied h/factors and the exact sum of electronic and
common constants. `Settings` explicitly supplies coefficient bits (1..64),
integer-turn angle bits (3..64), and a nonnegative native C41 threshold.
The bounded domain is 1..8 spatial orbitals and 0..1024 original factors.
Matrices must be finite and exactly symmetric; no repair is performed.

The API reproduces native retained eigenpairs, compact root-table labels and
conditional aliases. Numerical columns generate actual Givens integer
controls; they are not assumed to be exact eigenvectors. Conditional matrices
are signed exact-probability sums of enclosed exact-unit orbital projectors.
These independently prepared orbitals need not be mutually orthogonal. Their
centering trace is the signed coefficient sum, not a rounded projector trace.
Empty/truncated factor spectra have no root row but retain their original
comparison positions. The reference two-body operator uses exact products of
the original factors, not a rounded reconstructed DF tensor.

The actual operator is `lambda*[q0*C(B0)+sum_l ql*(2*C(Bl)^2-I)]+restored_total`,
where `C(B)=D(B)-tr(B)I`. Shared SF/DF kernels expand it into scalar, one-body
and chemists' two-body discrepancies and bound its full-Fock norm by
`|delta scalar|+2*sum|delta h|+2*sum|delta g|`. Evidence reports these components,
their outward sum, actual point normalization, retained counts and settings.
Separate common subtraction before centering preserves small electronic
discrepancies beside large common constants.

This one Numeric Bound includes truncation, numerical control generation,
coefficients, angles, normal ordering and restoration together. Do not add
the corresponding legacy DF representation terms again. Earlier AO/active
errors are additional. Ideal uniform/spin/SELECT/reflection operations are
assumed; circuit synthesis, QPE and physical accuracy are not certified.
The full workspace quote admits native eigensystems/tables, retained endpoints
and one orbital at a time, without a four-index tensor or Fock matrix.

This native API alone does not authenticate a public job. The explicit binding
below separately supplies provenance and replaces overlapping budget terms.
No external runtime, dependency, code/data or script was introduced.

### Finite-table and finite-angle THC operator enclosure

`determinants::transformed::factorized::thc::run(ctx, reference, fit,
restored_total, common_scalar, settings)` and `run_transformed` compare native
finite THC operators directly with original supplied h/pair factors. Settings
specify coefficient bits (1..64), angle bits (3..64), and positive finite QPE
precision solely for the existing cost generator. The domain is 2..8 spatial
orbitals, n..64 retained leaves and 0..1024 reference factors. Finite h/factors
must be exactly symmetric. Zero transported leaves retain their native labels.

The operator is `sum_i t_i A_i + sum_mu<=nu c_mu,nu {A_mu,A_nu}/2 + restored_total`,
where `A_v=D(v*v^T)-I`. Coefficients enclose exact integer alias counts divided
by the exact outcome count at fixed native point lambda. Independently prepared
integer-turn orbitals define exact-unit projectors; neither mutual orthogonality
nor commuting leaves is assumed. Normal ordering preserves symmetrized products
and exact diagonal projector idempotency. The outward full-Fock norm bound is
`|delta scalar|+2*sum|delta h|+2*sum|delta g|`, also valid in common fixed sectors.
Separate common subtraction preserves electronic discrepancies beside large
common constants. Reference factor products are exact real products, not a
rounded THC reconstruction.

One Numeric Bound includes fitting, numerical control generation, finite
coefficients, orbital angles, normal ordering and restoration together. Do not
also add overlapping legacy THC terms. Earlier AO/active errors are separate.
The complete scratch quote covers native analysis, retained endpoints and one
orbital enclosure; production code allocates no four-index or Fock matrix.
Memory refusal, cancellation and arithmetic failures produce no partial evidence.

This supplied-input API does not enable public THC resource-job certificates
or authenticate provenance. Uniform/spin/pair-order/SELECT operations are ideal;
synthesis, QPE and physical accuracy are not certified. No external runtime,
dependency, imported code/data or new script is required. Original Apache-2.0
composition reuses the reviewed native methods; this is not universal patent
clearance.

### Enclosed flagged THC preparation

The native `factorized::thc::preparation::run` additionally composes immutable
finite-THC evidence with supplied exact preparation controls. The controls must
match the retained padded triangular/sentinel layout, including zero leaves,
and use 3..64 angle bits. It encloses success/failure and the failure identity
coefficient using integer turns, not rounded amplitudes. The total Numeric
Bound replaces the base THC term; the separate preparation-only bound must not
be added a second time. Scalar restoration stays unchanged. No refit, padded
statevector or Fock matrix is allocated. Public ordinary-job binding is
described below; synthesis/QPE and physical accuracy remain separate.

### Enclosed flagged uniform preparation

`determinants::transformed::factorized::uniform::run(ctx, control)` encloses
success/failure probabilities from exact predicate counts and integer-turn
rotation controls. Index widths are 0..52 and angle widths 1..64; 1/2-bit turns
are lifted exactly into the native trigonometric enclosure. A rotation numerator
is required for nontrivial predicates and absent for all-valid Hadamard-only
registers. `Control::from_prepared` extracts existing native generator controls
without trusting its point angles, amplitudes or probabilities. Low-density
one-round failure is retained, not normalized away.

`uniform::run_nested(ctx, lambda, root, table, conditional)` returns an outward
uniform-only operator bound and retained per-row history for 1..1025 exact
root-alias rows. Row zero is one-body; later rows are squared. Failed SELECT is
identity, successful operators are fixed Hermitian contractions, root failure
bypasses the inner reflection, and both halves reuse the same preparation and
inverse. Both terms of the nonmonotonic squared envelope
`max(8f(1-f), 2f/(2-f))` are enclosed. The normalization and scalar restoration
remain fixed. Caller-owned table/control memory is additional to the quoted
workspace; nested history retains admission until dropped.

The Numeric Bound covers uniform replacement only. It neither duplicates nor
replaces coefficient/orbital/scalar errors, and assumes ideal flags, SELECT,
Hadamards and reflections. Source and row binding, public jobs/cache/budgets,
compiled synthesis, QPE and physical accuracy remain separate obligations.
Existing point diagnostics, cost-only controls and ordinary jobs are unchanged.

### Enclosed DF family allocation API

`determinants::transformed::factorized::df::allocation::run(ctx, reference,
corrected, common_scalar, &settings)` searches an original supplied DF source.
`reference` contains h, the complete original factor list and the electronic/core
scalar; `corrected` is the fixed T-prime and `common_scalar` is the separate
nuclear/common constant. The native domain is 2..8 spatial orbitals and 1..1024
original factors, with exact symmetry and finite inputs. This is not yet the
public `task.encoding.df_allocation` enclosed-job route.

`Settings` declares a positive `target`, a nonnegative nonoverlapping
`prior_bound`, strictly increasing nonnegative `thresholds`, inclusive
`coefficient_bits: [min, max]` in 1..64 and actual integer-turn
`rotation_bits: [min, max]` in 3..64. Optional `PreparationWindow` adds inclusive
`root_bits` and `conditional_bits` in 3..64; its absence means ideal uniform
preparation. These are explicit finite orbital controls, not cost-only widths.

Each threshold uses the actual native retained spectra and the actual binary64
`energy_offsets` restoration in its documented order with separate scalars.
Every supported candidate compares the finite DF operator directly against
the original h/factors. That discrepancy includes truncation, control generation,
coefficient/orbital errors, normal ordering and restoration once; never add the
overlapping legacy point diagnostics again. Finite preparation uses the same
compact aliases, normalization and restoration, retaining exact counts, original
labels and branch-specific register controls. It contributes a separate
uniform-only bound for identity-on-failure flags and positive inner reflection.

The allowance outward-adds prior, DF and optional preparation in that order,
rounds a positive target remainder downward and costs that actual QPE allowance.
Selection minimizes `(Toffolis, qubits, steps, retained factors, eigenvalues,
threshold index, coefficient bits, orbital bits, root bits, conditional bits)`
over the complete declared family; no monotonicity or first-feasible pruning is
used. Histories retain no-retained-factor, exhausted and cost-unavailable outcomes.
Empty-factor candidates retain their controls/restoration but have no evidence
or allowance: absence means unsupported, not zero error. An unsuccessful family
has no selected index.

`workspace_bytes` admits the complete copied settings/history and peak native
scratch before work. Selection owns the retained charge until drop; source arrays
are additional. Invalid sources (including omitted factors), unsupported controls,
bound overflow, memory refusal or cancellation return no partial selection.
Native costs assume the stated available catalytic states and ideal gates.
This API does not authenticate a molecular job or its prior bound, public reports
or cache reuse, compiled synthesis, QPE algorithm validity or physical accuracy.
Legacy point allocation and public jobs retain their existing semantics.

### Enclosed THC width allocation API

`factorized::thc::allocation::{run,run_transformed}` exhausts an explicitly
declared coefficient/orbital/preparation width family for one retained fit or
transported view. Each candidate compares the actual finite operator directly
against supplied original target-frame h/factors and separate scalars, then
binds its actual native integer preparation controls. No refit, zero-leaf
pruning, first-feasible shortcut or point error estimate replaces this evidence.
The API accepts coefficient windows within 1..64 and orbital/preparation windows
within 3..64, retaining the native 2..8-orbital/n..64-leaf/1024-factor domain.

`Settings::prior_bound` covers only nonoverlapping earlier errors established
by the caller in this target frame. Fitting, finite coefficients, orbital angles,
preparation and scalar-restoration discrepancies are already counted together
by each candidate's operator bound. Their total with the prior is added outward;
the positive remaining target allowance is rounded downward and passed to the
native cost model. QPE precision here is an allowance, not proof of a complete
phase-estimation implementation. Exhausted allowance and unrepresentable costs
remain separate history outcomes. Selection minimizes (Toffolis, qubits, steps,
coefficient bits, orbital bits, preparation bits) over every declared candidate.
History storage stays charged until the returned selection is dropped.

The existing point allocator and public allocation jobs are unchanged. Native
rank-family search is described below. Public source/report/cache binding,
synthesized gates, catalyst initialization and physical-input accuracy are separate work. No external
runtime, dependency, imported code/data or script is required.

### Enclosed THC rank and width families

`factorized::thc::allocation::family::run` independently fits every integer rank
in the requested interval using deterministic native pair leaves and the same
factor-space or full-integral local objective. The domain is 2..8 spatial
orbitals, 1..1024 exactly symmetric finite original factors and ranks n through
n(n+1)/2 (at most 36). Every fit receives the complete enclosed width search
against those original h/factors. The point fit replacement diagnostic remains
visible but is not added again to the bound that already covers fitting.

Each rank records its own electronic offset and actual rounded restoration,
`(electronic_offset + common_scalar) + reference_scalar`, matching the existing
workflow order. The common/nuclear and reference electronic/core constants stay
separate. The finite-operator enclosure includes actual restoration rounding;
neither that offset nor its rounding discrepancy is attenuated by preparation.

The family compares (Toffolis, qubits, steps, rank, coefficient bits, orbital
bits, preparation bits) across every feasible candidate. A feasible early rank
does not stop the search; padding failures can also make feasibility nonmonotone.
All rank/width histories and local stops survive, and the actual winning fit is
moved into the result without refitting. Exhausted or cost-unrepresentable families
return no fallback fit. Any input, fitting, arithmetic, memory or cancellation
error aborts without a partial optimum. Admission includes complete histories,
initial leaves, current/incumbent fit envelopes and peak enclosure scratch;
history and winning-fit storage remain charged until drop.

Optimality is only within the declared independently initialized local-fit family.
Existing transported providers use fixed-view width allocation, not rank refitting.
Public job/report/cache binding, synthesis/QPE validity and physical accuracy
remain separate; no external runtime or new dependency is introduced.
