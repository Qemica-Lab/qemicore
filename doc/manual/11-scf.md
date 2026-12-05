# Mean-field methods and convergence machinery

This chapter covers the self-consistent-field drivers of `crates/qemicore-scf`:
restricted, unrestricted and restricted open-shell Hartree–Fock
(`method.method = "HF"`, `"RHF"`, `"UHF"`, `"ROHF"`), and the machinery they
share with Kohn–Sham jobs. The job keys it concerns are those of the `engine`
block: `convergence`, `max_iterations`, `linear_dependency_threshold`,
`diis_space`, `guess`, `level_shift`, `fock` and `auxiliary`.

Read the settings table first, then the section on Fock builds if the molecule
is large. The remaining sections describe how the iteration works and end with
the validity domain. The Newton rescue and the stability analysis that the
drivers call are in
[Second-order SCF and stability analysis](12-stability.md); functionals and
grids are in [Density-functional theory](13-dft.md).

Everything in this section lives in `crates/qemicore-scf`. The crate contains three
self-consistent-field flavours (RHF, UHF, ROHF), the shared machinery they are built
from, three initial guesses, DIIS, level shifting, the `FockContribution` hook through
which density-functional theory enters, and nuclear gradients, finite-difference and
analytic ([Derivatives](16-derivatives.md)). Two
further modules — `soscf.rs` (trust-region Newton SCF) and `stability.rs`
(post-convergence stability analysis) — are [Second-order SCF and stability analysis](12-stability.md);
they are named here only where the drivers call into them.

**Contents**

- [`ScfSettings`: every setting, its default and its effect](#scfsettings-every-setting-its-default-and-its-effect)
  - [Setting them from a job request](#setting-them-from-a-job-request)
- [Density-fitted and integral-direct Fock builds](#density-fitted-and-integral-direct-fock-builds)
  - [The fitted route](#the-fitted-route)
  - [Opt-in variants of the fitted route](#opt-in-variants-of-the-fitted-route)
  - [Fitted contractions and tensor storage](#fitted-contractions-and-tensor-storage)
  - [Identity, error budget and timings of a fitted job](#identity-error-budget-and-timings-of-a-fitted-job)
  - [The integral-direct route](#the-integral-direct-route)
  - [Correlated methods after a fitted SCF](#correlated-methods-after-a-fitted-scf)
- [Shared machinery (`src/driver.rs`)](#shared-machinery-srcdriverrs)
  - [`prepare` — integrals and the orthogonalizer](#prepare--integrals-and-the-orthogonalizer)
  - [Orthogonalization and the linear-dependency cut](#orthogonalization-and-the-linear-dependency-cut)
  - [`diagonalize` and `diagonalize_shifted`](#diagonalize-and-diagonalize_shifted)
  - [`density_from_coefficients`](#density_from_coefficients)
  - [`commutator_error` — the convergence measure](#commutator_error--the-convergence-measure)
  - [`ensure_finite`](#ensure_finite)
  - [`trace_product`](#trace_product)
- [The iteration, step by step](#the-iteration-step-by-step)
- [RHF (`src/rhf.rs`)](#rhf-srcrhfrs)
- [UHF (`src/uhf.rs`)](#uhf-srcuhfrs)
  - [Spin contamination](#spin-contamination)
- [ROHF (`src/rohf.rs`)](#rohf-srcrohfrs)
  - [The effective Fock matrix](#the-effective-fock-matrix)
  - [Convention dependence, and why the orbital energies are not ionization potentials](#convention-dependence-and-why-the-orbital-energies-are-not-ionization-potentials)
  - [Convergence measure and the first cycle](#convergence-measure-and-the-first-cycle)
  - [Relationship to the other two](#relationship-to-the-other-two)
- [Initial guesses (`src/guess/`)](#initial-guesses-srcguess)
  - [`Core`](#core)
  - [`Gwh` — generalized Wolfsberg–Helmholz](#gwh--generalized-wolfsberghelmholz)
  - [`Sad` — superposition of atomic densities (the default)](#sad--superposition-of-atomic-densities-the-default)
  - [Two fields of one molecule (`guess/guided.rs`)](#two-fields-of-one-molecule-guessguidedrs)
- [DIIS (`src/diis.rs`)](#diis-srcdiisrs)
- [Level shifting (`src/levelshift.rs`)](#level-shifting-srclevelshiftrs)
- [`FockContribution` (`src/fock.rs`) and how DFT enters](#fockcontribution-srcfockrs-and-how-dft-enters)
  - [SCF warm-up (`FockContribution::warmup`, `src/warmup.rs`)](#scf-warm-up-fockcontributionwarmup-srcwarmuprs)
- [Validity domain and known limits](#validity-domain-and-known-limits)
  - [Stub modules](#stub-modules)

## `ScfSettings`: every setting, its default and its effect

`ScfSettings` (`src/driver.rs`) is one `Copy` struct shared by all three
drivers. There is no per-method settings type. The defaults are:

| Field | Type | Default | Where the literal lives | Allowed range | Direction of effect |
|---|---|---|---|---|---|
| `convergence` | `f64` | `1e-8` | `driver.rs` | any positive value; the method card notes that below roughly `1e-11` the residual is dominated by rounding in the Fock build and will not be reached | Threshold on the residual (below). Lowering it tightens the converged density and costs iterations; raising it returns sooner with a larger numeric error term, which is reported in the result's `Budget` rather than hidden. |
| `max_iterations` | `u32` | `60` | `driver.rs` | 1 or more | Iterations attempted before `QError::ScfNoConvergence` (`SCF_NO_CONV`, exit code 10). Raising it only helps a calculation still descending; a diverged one is caught separately by the non-finite-energy check. |
| `linear_dependency_threshold` | `f64` | `1e-7` | `driver.rs` | positive; typical codes use `1e-6` to `1e-8` | Overlap eigenvalues at or below this are dropped when building $X$, which reduces the dimension of the orbital space and therefore the variational space (and hence the energy). Raising it discards more near-dependent combinations. |
| `diis_space` | `usize` | `8` | `driver.rs` | 1 or more; a depth below 2 disables extrapolation and is a supported way to run plain SCF | Upper bound on the number of (Fock, error) pairs retained. Deeper accelerates convergence until the error vectors go nearly parallel; the accumulator then shortens its own history, so this is a cap rather than the depth actually used. |
| `guess` | `InitialGuess` | `Sad` | `guess/mod.rs` | `Core`, `Gwh`, `Sad` | Selects *which* SCF solution is found, not merely how fast. See [Initial guesses (`src/guess/`)](#initial-guesses-srcguess). |
| `level_shift` | `f64` | `0.0` | `driver.rs` | 0 or more; exactly `0.0` takes the unshifted code path with no extra arithmetic | Constant raise applied to the virtual block of the Fock matrix in the orthogonal basis. Damps every step, including ones that did not need damping. Does not move the converged answer. |
| `fock` | `FockBuild` | `Dense` | `driver.rs`: `fock: FockBuild::Dense,` | `Dense`, `Direct`, or `DensityFitted { auxiliary }` with a vendored Coulomb-and-exchange fitting set (`def2-universal-JKFIT`) | Which two-electron representation the Fock builds contract. Fitting changes the answer (a low-rank Hamiltonian, measured at the `1e-5` Ha scale in cc-pVDZ) and is part of the job's identity; each build then costs `naux·n²` rather than `n⁴`. The crate default is `Dense`; the **workflow** resolves an absent `engine.fock` to `df` when the largest rung has more than `FITTED_ABOVE = 120` functions — a property of the problem, never the machine — unless the job is correlated and its basis has no matched RI set, in which case it stays dense so a default never refuses. The resolved choice is written into the canonical spec. Reported on `result.fitting`, budgeted as a heuristic factorization term. See [Density-fitted and integral-direct Fock builds](#density-fitted-and-integral-direct-fock-builds). |
| `second_order` | `SecondOrderSettings` | `mode = OnStall`, `stall_iterations = 8`, `stall_improvement = 0.05`, `max_micro = 20`, `initial_trust = 0.4`, `max_trust = 1.0`, `projection_window = 12` | `soscf.rs` | [Second-order defaults (`SecondOrderSettings`)](12-stability.md#second-order-defaults-secondordersettings) | Newton rescue once DIIS stalls or is projected to miss its budget. |
| `soft_modes` | `SoftModeSettings` | `modes = 0`, `tolerance = 1e-4`, `max_iterations = 20` | `soscf/deflation.rs`: `modes: 0,` | `modes` 0 to 4 | Opt-in deflation of the Newton rescue: once a plain step's CG budget runs out inside the radius, later steps solve the softest Hessian modes exactly and CG the rest. Off by default because `max_micro = 20` truncates ordinary rescues and deflating them would move results. Starved budgets converge sooner (UHF NO 29 → 21 iterations); FeCl²⁺ at 20 takes 47 where the plain step fails, against 44 at `model/ks.rs`'s cap of 100. |
| `stability` | `StabilitySettings` | `mode = Check`, `threshold = 1e-6` (`stability.rs`, `DEFAULT_THRESHOLD`), `max_iterations = 60`, `tolerance = 1e-5`, `classes = {real, complex, spin_flip}` all true, `max_follows = 3`, `follow_step = 0.2` | `stability.rs` | [Stability settings and thresholds](12-stability.md#stability-settings-and-thresholds) | Post-convergence curvature check. |
| `warmup` | `bool` | `true` | `driver.rs`: `warmup: true,` | `true`, `false` | Lets a Fock term that offers one (`FockContribution::warmup`, [`FockContribution` (`src/fock.rs`) and how DFT enters](#fockcontribution-srcfockrs-and-how-dft-enters)) take a cheaper route through the first iterations. Today only a Kohn–Sham term on a grid finer than `coarse` offers one, meta-GGAs included, and only the RHF driver takes it. The converged state is the term's own, tested by the same criterion on the term's own Fock matrix; only the path changes, and with it the last bits (ethanol/cc-pVDZ B3LYP: about 1e-12 Eh, 1.7 → 1.1 s on one core; SCAN and r²SCAN: within 1e-12 Eh of the plain iteration, in more iterations). `false` restores the plain iteration. |
| `electric_field` | `[f64; 3]` | `[0.0; 3]` | `driver.rs`: `electric_field: [0.0; 3],` | finite; set by a property driver, not by a job member | A uniform external field in atomic units, added to the core Hamiltonian and the nuclear term, so that $E(F) = E_0 - F\cdot\mu$. Zero leaves the whole SCF unchanged. The finite-field property drivers set it. |
| `keep_integrals` | `bool` | `false` | `driver.rs`: `keep_integrals: false,` | `true`, `false` | Hands the dense two-electron integrals back on the result, so a consumer that runs after the SCF reads the array the SCF built. Not part of a job's identity. A fitted tensor is never handed back this way. |

Note the two settings whose *effect direction* is not "faster/slower" but "different
answer": `guess` and `linear_dependency_threshold`. The RHF method card
(`src/rhf.card.json`, `reference_deviations`) names exactly these two as the reasons a
Qemicore number will not match another code to all digits.

There is no `damping`, no `energy_convergence`, no `density_convergence`, and no
per-iteration print control. The only convergence criterion is the commutator residual.

One caveat on reading the `convergence` field's own documentation, which describes it
as a threshold on $\lVert FPS - SPF\rVert$: that is the RHF quantity. UHF compares
against the hypotenuse of the two per-spin commutator norms, and ROHF against the
commutator of the *effective* Fock operator with the *total* density. The same numeric
threshold therefore means three slightly different things, and the three residuals are
not directly comparable across flavours.

### Setting them from a job request

**Every one of these is settable from a request**, through the typed `engine`
block, and every one is resolved and hashed — except `soft_modes`, `warmup`,
`electric_field` and `keep_integrals`, which no `engine` member sets: they keep
their defaults unless the Rust API or a property driver sets them.
`crates/qemicore-workflow/src/settings.rs`
maps the block onto `ScfSettings`: each field is optional, each is checked against
its own range with the offending field named, and each resolved value is written
back into the spec *before* it is hashed. So omitting a setting and spelling out
its default give the same run id, while changing a compiled default changes every
id — the id records what ran, not what was typed.

The mapping never restates a default. It reads them from `ScfSettings::default()`
and its nested `Default` impls, whose literals are bound to the method cards by
`card-check`; a second copy of `1e-8` in the CLI would be a second source of truth
that no gate watches.

Two settings accept zero and mean it: `second_order.projection_window = 0`
disables the budget projection, leaving only the stall arm, and
`stability.max_follows = 0` reports an instability without following it. A blanket
"positive integers only" rule would have refused both.

The `params` map on `JobSpec` is not read by the runner and a non-empty one is
refused, so it is not a back door either. The one numerical control still fixed is
`Screening::threshold`, which lives inside the driver rather than on
`ScfSettings`; see the note below.

## Density-fitted and integral-direct Fock builds

`engine.fock` chooses how the two-electron part of the Fock matrix is built:
from stored exact integrals (`dense`), from a density-fitted tensor (`df`), or
from integrals re-evaluated at every build (`direct`).

### The fitted route

`fock = FockBuild::DensityFitted { auxiliary }` (job spec: `engine.fock = "df"`,
optionally `engine.auxiliary`) replaces the dense `n⁴` integrals with the
three-index tensor `B^P_μν` of `qemicore_ints::df`, fitted over a
Coulomb-and-exchange auxiliary set — `def2-universal-JKFIT` unless named. `prepare`
builds one or the other into a `qemicore_ints::Repulsion`, and every consumer in
the crate — the three drivers, the Newton step (`soscf.rs`), the four stability
classes — contracts through that handle's `build_g` / `build_j` / `build_jk` /
`build_jk_pair` / `build_exchange_antisymmetric` / `build_exchange_general`, so
nothing reads the four-index array when the fit is on.

### Opt-in variants of the fitted route

Three opt-in job members change this route and are described in [MP2, integral factorization and active spaces](17-correlation.md#mp2-integral-factorization-and-active-spaces), each
with its measured cost: `engine.auxiliary = "auto"` and its presets fit over
a set generated from the orbital basis, for coverage and not for speed
([automatic auxiliary sets](17-correlation.md#automatic-auxiliary-sets-engineauxiliary--auto));
`engine.coulomb = "split"` builds the Coulomb matrix of a closed-shell
Kohn–Sham job without exact exchange from three-centre integrals contracted
as they are evaluated, storing no tensor, about `30` times slower per build
at the size it was timed
([the split Coulomb build](17-correlation.md#the-split-coulomb-build-enginecoulomb--split));
and `engine.cosx` pairs the fitted Coulomb matrix with seminumerical
exchange, about ten times slower than the dense or RI-JK route at the size
it was timed
([the RI-J + COSX route](17-correlation.md#the-ri-j--cosx-route-enginecosx)). None is a
default.

### Fitted contractions and tensor storage

The fitted contractions live in `qemicore_ints::rij`. Coulomb is two `naux·n²`
passes (`γ_P = Σ B^P_λσ P_λσ`, then `J = Σ_P B^P γ_P`). Exchange of a symmetric
density goes through the density's eigendecomposition, `P = Σ_k p_k u_k u_kᵀ`,
keeping directions above `RANK_THRESHOLD = 1e-12` of the largest, and costs
`naux·n²·rank` — the occupied count for an SCF density. The signed form is what
lets the Newton step's indefinite response densities take the same path. The SCF
itself skips the eigendecomposition: from the second iteration on the drivers pass
the orbitals the density was built from (`Repulsion::build_g_from_orbitals` and
relatives, `rij::exchange_from_orbitals`), whose factor is `√scale · C_occ` with every
sign positive; the dense path ignores them. The
antisymmetric and general densities of the complex and spin-flip Hessians use
`Σ_P B^P D (B^P)ᵀ` at `naux·n³`; the SCF iteration never does. Every reduction is
in a fixed order and every parallel split writes disjoint slots, so the result is
bitwise independent of the thread count (`tests/tests/determinism.rs`).

The fitted tensor is built a slab of orbital pairs at a time (`df::fit`): the
three-centre integrals of a slab come from a dedicated `(ij|P)` kernel, are
multiplied by the metric's inverse root and scattered before the next slab, so
peak memory is the tensor (`naux·n²·8` bytes) plus two slabs of about 8 MB each
and the `naux²` metric matrices (`df::fit_peak_bytes`). Three-centre blocks whose
Schwarz bound is at or below `df::PAIR_NEGLECT = 1e-14` are left zero; the
measured effect is 3e-12 Eh on a 22-atom molecule. Exchange is formed a slab of
at most 32 auxiliary functions at a time, with scratch given by
`rij::exchange_scratch_bytes`.

The SCF holds the tensor in triangular pair storage (`df::fit_packed`,
`Repulsion::FittedPacked`): the `μ ≥ ν` half of every auxiliary slab,
`naux·n(n+1)/2·8` bytes, with the square tensor never built, so the fit's peak
on this route is `df::fit_packed_peak_bytes` and the figure above is the square
fit's. Every builder contracts it to the square tensor's matrix bit for bit:
the Coulomb build sums `γ_P` in the square order from the stored half, the
exchange builds unpack one slab at a time into scratch, and the general
exchange of the stability and response products
(`rij::exchange_general_packed`) works a slab at a time with three slabs of
scratch instead of a second tensor. Energies, iteration counts and run ids are
those of the square route. The plan charges the triangular tensor
(`memory.fitted_bytes`) and, as the route's requirement, the larger of the
fit's peak and the tensor beside the largest build scratch. On alanine
dipeptide/cc-pVDZ (200 functions, 974 auxiliary) the tensor is 157 MB instead
of 312 MB and a fitted RHF peaks at 246 MB instead of 394 MB, for 2–5% more
time on one thread. The distributed fitted build and the correlated methods'
own fits keep the square tensor.

The fit (`qemicore_ints::df::fit`) runs in parallel: one task per unique shell pair
for the metric and the three-centre integrals, each a pure block scattered afterwards
in pair order, and one task per retained auxiliary function for the `J^{-1/2}`
absorption, each writing its own `n²` slab with the auxiliary index summed ascending.
The arithmetic is the serial fit's, so the tensor — and every fitted energy — is
bit-identical to it and independent of the thread count.

### Identity, error budget and timings of a fitted job

Fitted and exact are two Hamiltonians, not two precisions of one. The choice is
hashed into the job's identity; the fit is reported on `result.fitting`
(auxiliary set, functions retained of those offered, compression); and its error
enters the budget as a **heuristic** `factorization` term of
`FITTING_ERROR_PER_ATOM = 1e-4` Ha per atom — measured `1.7e-5`–`5.7e-5` Ha on
water, methane and OH in cc-pVDZ across RHF, UHF, ROHF and MP2
(`tests/tests/density_fitting.rs`), and `1.1e-4` Ha on CO₂/cc-pVTZ against a `3e-4`
budget. Release, best of three: CO₂/cc-pVTZ RHF 2.29 s dense → 0.53 s fitted;
water/cc-pVQZ 4.91 s → 0.88 s. An auxiliary set that is not
a JK-fitting set (`cc-pVDZ-RIFIT` is fitted for correlation integrals) is refused
by name, as is an auxiliary given without `fock = "df"`.

### The integral-direct route

`fock = FockBuild::Direct` (job spec: `engine.fock = "direct"`) stores no two-electron
integral at all. `qemicore_ints::direct::Direct` keeps the basis and its Schwarz
bounds; every builder re-evaluates the screened shell quartets (`bound · bound ·
max|D| ≥ threshold`) and digests each block on the spot, through shell-pair
sub-blocks that stay in cache: for each of a quartet's distinct index images
`(pq|rs)`, `J_pq += (pq|rs) D_rs` and `K_pr += (pq|rs) D_qs`, nothing assumed about
`D`, so one routine serves every builder and several densities share a pass. Tasks
own bra shell pairs, heaviest first, in groups of `GROUP = 64` whose accumulators are
folded in an order fixed by the basis; the result is bitwise independent of the
thread count. It agrees with the dense path to `1e-13` and is the exact path past
the dense array's memory ceiling — naphthalene/cc-pVDZ, 180 functions, which
`dense` refuses at 8.4 GB, runs in 526 s for 17 passes with the stability check off. From the second iteration the drivers build from the
density difference (`qemicore_scf::incremental`: `G(P_new) = G(P_old) + G(ΔP)`, screened
against `max|ΔP|`, rebuilt on a jump, after ten increments, and on every driver restart;
dense and fitted handles untouched), which at a `1e-12` contribution threshold saves
little on a compact molecule and grows with extent. The cost is the kernel once per
build: CO₂/cc-pVTZ RHF 24 s against 2.0 s dense, and the default stability check adds a full pass per
Hessian-vector product (107 s more on that job); `stability.mode = "off"` is the
knob when the check is not wanted. Native backend only.

### Correlated methods after a fitted SCF

A correlated method after a fitted SCF is fitted too. `qemicore_corr::mp2::run_fitted`
builds the `(ia|jb)` block from `B^P_ia` (`ao2mo::occupied_virtual_fitted`: two
half-transforms and one contraction over the auxiliary index, largest intermediate
`naux·nocc·nvir`) and hands it to the same energy summation as the exact path, so on
the reconstructed fitted Hamiltonian the two agree to `1e-11`. The auxiliary is a
*second* fit over a correlation-fitting set — `cc-pVXZ-RIFIT` matched to the orbital
basis, the largest rung of a ladder for the identity and each rung's own below it —
resolved into `engine.auxiliary_correlation` only on jobs it applies to, refused by
name when no matched set is vendored (6-31G) or when the named set is the JK set. Its
error is a second heuristic `factorization` term, `RI_ERROR_PER_ATOM = 1e-4` Ha per
atom; measured against exact MP2: `4.0e-5` (water) and `6.7e-5` Ha (methane) in
cc-pVDZ, `5.8e-5` on CO₂/cc-pVTZ, `9.3e-5` on water/cc-pVQZ. Release, best of three:
water/cc-pVQZ MP2 5.08 s → 0.98 s.

## Shared machinery (`src/driver.rs`)

RHF, UHF and ROHF differ only in how they build a Fock matrix and how they occupy
orbitals. Everything around that lives in `driver.rs` "so the three drivers cannot
drift apart in the parts that are supposed to be the same".

### `prepare` — integrals and the orthogonalizer

Called once, before the first iteration. It requests the overlap $S$, kinetic $T$ and
nuclear-attraction $V$ matrices from the integral engine, forms
$H^{\text{core}} = T + V$, builds the two-electron handle that `settings.fock` asks for — for `Dense`, the exact
integrals in the engine's packed storage when it has one (`engine.eri_packed`) and the
dense array (`engine.eri_dense`) otherwise — with the default `Screening` (Schwarz threshold `1e-12`) and `Derivative::Value`,
computes the nuclear repulsion, and constructs the orthogonalizer.

`prepare` takes a `min_orbitals` argument — the largest occupied count any spin will
need. RHF passes `n_occ`; UHF and ROHF pass `occ.alpha`. If linear dependencies leave
fewer orbitals than that, `prepare` returns `QError::Numeric` with operation
`scf/orthogonalize` immediately, rather than letting the failure surface mid-iteration.

### Orthogonalization and the linear-dependency cut

$X$ is built in `qemicore_tensor::linalg::sqrt_inv_sym`:

$$S = U\,d\,U^{\mathsf T},\qquad X = U\,d^{-1/2}\Big|_{\text{columns with } d_i > \tau_{\text{lindep}}}$$

The filter is a **strict** inequality against `linear_dependency_threshold` (default
`1e-7`). Columns whose overlap eigenvalue does not clear it are simply not built, so
$X$ becomes $n_{\text{bf}} \times m$ with $m < n_{\text{bf}}$ and every subsequent
diagonalization works in the reduced space. If *every* eigenvalue is below the
threshold, `sqrt_inv_sym` errors with "all N eigenvalues below threshold".

The module comment and the method card both call this symmetric/Löwdin
orthogonalization; what the code forms is $U d^{-1/2}$ with columns dropped. For the
full-rank case the distinction does not affect any computed quantity —
$F' = X^{\mathsf T} F X$ and $C = X C'$ give the same orbitals either way — but a
reader comparing the source against the label should know what the code actually
forms. See the naming conflict note in
[`linalg.rs` — eigensolver, orthogonalizer, matrix exponential](05-foundation.md#linalgrs--eigensolver-orthogonalizer-matrix-exponential).

### `diagonalize` and `diagonalize_shifted`

$$F' = X^{\mathsf T} F X, \qquad F' C' = C' \varepsilon, \qquad C = X C'$$

`linalg::eigh` is the symmetric eigensolver of
[`linalg.rs` — eigensolver, orthogonalizer, matrix exponential](05-foundation.md#linalgrs--eigensolver-orthogonalizer-matrix-exponential): cyclic Jacobi up
to dimension 32 (`JACOBI_MAX_DIM`), Householder tridiagonalisation with implicit-shift QL
above it. It rejects a
matrix that is not symmetric to $10^{-9}$, checks cancellation once per sweep, sorts
eigenpairs ascending with `f64::total_cmp` and the index as tie-break, and then
applies `fix_phase`. Column $i$ of $C$ is therefore the $i$-th lowest orbital, and the
sign of each column is reproducible.

> **NOTE — conflict (card vs code), since resolved:** the RHF method card once stated under
> `conventions.orbital_phase_and_ordering` that "column phase is whatever the
> symmetric eigensolver returns and is deliberately not canonicalized". It *is*
> canonicalized, in exactly one place, and `linalg.rs` says so: "Eigenvectors are
> phase-fixed by `fix_phase`, so the result is canonical and not merely
> deterministic." The card's *advice* — do not build a property that depends on
> orbital phase — remains sound; its statement of fact about the code did not hold, and the
> card's entry has since been rewritten without it.

`diagonalize_shifted` is the same thing with the level shift applied to $F'$; it
short-circuits to `diagonalize` when `shift == 0.0`, so the feature costs literally
nothing when off.

The doc comment records the trap: the *virtual* orbital energies returned by
`diagonalize_shifted` carry the shift, so any caller reporting orbital energies must
diagonalize the unshifted matrix. All three drivers do — at convergence, for an
unrelated reason as well (below).

### `density_from_coefficients`

$$P_{\mu\nu} = s \sum_{i=1}^{n_{\text{occ}}} C_{\mu i} C_{\nu i}$$

with `scale` $s = 2$ for the spin-summed closed-shell density and $s = 1$ for a
single-spin density ([Conventions used in this manual](01-orientation.md#conventions-used-in-this-manual)). Occupying the
*lowest* `n_occ` columns re-imposes aufbau every iteration; there is no orbital
following and no maximum-overlap method. The accumulation loop is `mu`, `nu`, `i` in
fixed index order, which is part of the bitwise-determinism contract.

### `commutator_error` — the convergence measure

$$e = FPS - SPF$$

and the residual is `Matrix::norm()`, the Frobenius norm computed through
`qemicore_tensor::reduce::dot` (tiled, tree-folded, thread-count independent). The doc
comment states why this and not an energy change: the commutator "vanishes exactly
when the density commutes with the Fock matrix, which is the converged condition —
unlike an energy change, which can be small while the orbitals are still moving."

The same matrix is the DIIS error vector. There is one measure, used twice.

### `ensure_finite`

Called on **every iteration's** energy, in all three drivers. A diverging SCF
produces `NaN`, and `NaN < threshold` is false, so without the check the iteration
silently runs to the limit and reports `SCF_NO_CONV` — "which reads as 'needed more
cycles' when the truth is 'the arithmetic broke'". A non-finite energy is returned
as `QError::Numeric` instead, because the two failures have opposite remedies.

(Until the audit pass this was called only on the *convergence* branch — after the
residual had already passed a `<` comparison that NaN fails — so the divergence
interceptor sat where divergence could never reach it, and a NaN run ground through
every remaining iteration before misreporting itself. The per-iteration check stops
at the first non-finite energy with the error that names the cause.)

### `trace_product`

$$\operatorname{tr}(AB) = \sum_{\mu\nu} A_{\mu\nu} B_{\mu\nu}$$

for symmetric $A$, $B$, accumulated `mu` then `nu` in fixed index order. Used for
every energy expression and for the electron-count checks
$\operatorname{tr}(PS) = N$.

## The iteration, step by step

All three drivers share this skeleton. Per iteration:

1. `ctx.check_cancelled()?` — cancellation is observed at the top of every cycle.
2. Build the two-electron matrix from the current density, form the Fock matrix.
3. Compute the electronic energy from the density and the Fock matrix built from it.
4. Add any `FockContribution` (energy first, then the Fock term — see
   [`FockContribution` (`src/fock.rs`) and how DFT enters](#fockcontribution-srcfockrs-and-how-dft-enters)).
5. Compute the commutator residual against the **un-extrapolated, un-shifted** Fock
   matrix.
6. Score the previous Newton step, if there was one, and resize the trust region.
7. Report progress through `ctx.progress(iteration, energy, None)`.
8. If `iteration > 1 && residual < convergence`: check finiteness, **re-diagonalize
   the converged Fock matrix**, run stability analysis, return.
9. Otherwise: either take a Newton step (if the second-order path has engaged) or
   DIIS-extrapolate the Fock matrix and diagonalize it (with the level shift, if any).
10. Rebuild the density from the new coefficients.

Two consequences of the `iteration > 1` guard: the minimum possible iteration count is
2, and a system whose guess is already the converged density (H₂/STO-3G, whose MOs are
fixed by symmetry) still performs a second cycle to prove it.

**The re-diagonalization at step 8 is a fixed bug, and the source says so.** RHF's
`orbital_energies_match_the_literature` test (`src/rhf.rs`) records it: the
driver originally returned the orbitals from the diagonalization at the *start* of the
iteration, so on convergence it reported the previous Fock matrix's eigenvalues — for
H₂, which converges in one cycle, that was the bare core Hamiltonian, whose
eigenvalues are around $-1.25$ Ha and look entirely plausible. The total energy stayed
correct throughout, because it is built from $P$ and $F$ rather than from the
orbitals, so nothing else exposed it. The test now pins the literature values for
H₂/STO-3G at $R = 1.4$ bohr, $\varepsilon = (-0.578, +0.670)$ Ha, to a tolerance of
$2\times10^{-3}$ Ha.

## RHF (`src/rhf.rs`)

Closed-shell only: `Molecule::n_occupied_closed_shell()` rejects an odd electron count
or a multiplicity other than 1 with `QError::InvalidInput`.

The pure Hartree–Fock path uses the combined closed-shell builder
`qemicore_ints::two_electron::build_g`:

$$G_{\mu\nu} = \sum_{\lambda\sigma} P_{\lambda\sigma}\left[(\mu\nu|\lambda\sigma) - \tfrac12(\mu\lambda|\nu\sigma)\right],\qquad P = 2\sum_i^{n_{\text{occ}}} C_{\mu i}C_{\nu i}$$

$$F = H^{\text{core}} + G, \qquad E_{\text{elec}} = \tfrac12\left[\operatorname{tr}(P H^{\text{core}}) + \operatorname{tr}(P F)\right]$$

When a `FockContribution` reports an exact-exchange fraction $a_x \neq 1$, the code
takes a different branch: it forms $J$ and $K$ separately with `build_jk` and combines
them as $F = H^{\text{core}} + J - \tfrac{a_x}{2}K$. The comment at `rhf.rs`
is explicit that this is **not bitwise the same arithmetic** as `build_g`, which
accumulates $J - \tfrac12 K$ term by term — which is precisely why the pure path is
guarded by `(hybrid - 1.0).abs() < f64::EPSILON` and left untouched
([A rounding subtlety that is not a bug](09-integrals.md#a-rounding-subtlety-that-is-not-a-bug)).

The returned `RhfResult` carries `energy_total`, `energy_electronic`,
`energy_nuclear`, `orbital_energies` (ascending), `coefficients`, the converged
`density` ($P = 2\sum CC^{\mathsf T}$), `iterations`, `residual`, `n_occupied`, a
`Budget`, and an optional stability `Report`. `homo()` returns
$\varepsilon_{n_{\text{occ}}-1}$ and `lumo()` returns $\varepsilon_{n_{\text{occ}}}$,
both as `Option`.

**Error budget.** All three drivers emit one `ErrorTerm` of their own (a fitted run adds
the fit's `factorization` term beside it): kind `Numeric`, a
symmetric interval of $\max(\text{residual}, \text{convergence})$ around the reported
energy, with `ConfidenceBasis::Bound` and source `"SCF convergence residue"`. It is a
genuine bound because the iteration stopped with a measured residual. The basis-set
and correlation terms are **deliberately absent rather than estimated**; the comment in
`finish` states that "an incomplete budget that says so beats a complete-looking one
that invents its terms." See [The output format (`result.json`)](03-running.md#the-output-format-resultjson).

**Verified properties (unit tests in `src/rhf.rs`).** Variational energy below the
separated-atom limit; density idempotency $PSP = 2P$ to $10^{-7}$; HOMO below LUMO and
bound; the Koopmans check placing the implied H₂ ionization potential in
$[0.45, 0.70]$ Ha against an experimental 0.567 Ha; monotone approach to the
variational minimum from above, checked by truncating the iteration count to 2–5 on
HeH⁺; energy rising on both sides of $R = 1.4$ bohr; and bitwise-identical total
energy at 1, 2, 4 and 8 Rayon threads. `heteronuclear_system_actually_iterates` exists
because H₂/STO-3G converges in one cycle and therefore exercises nothing — HeH⁺ at
$R = 1.4632$ bohr, energy in $(-3.0, -2.7)$ Ha, carries that job.

## UHF (`src/uhf.rs`)

Alpha and beta electrons get independent orbital sets. Both spins start from the *same*
guess density and separate only if the SCF finds it favourable.

$$J^{\text{tot}} = J(P^\alpha) + J(P^\beta), \qquad F^\sigma = H^{\text{core}} + J^{\text{tot}} - a_x K(P^\sigma)$$

$$E_{\text{elec}} = \tfrac12\left[\operatorname{tr}(P^{\text{tot}}H^{\text{core}}) + \operatorname{tr}(P^\alpha F^\alpha) + \operatorname{tr}(P^\beta F^\beta)\right]$$

with $P^\sigma = \sum_i^{n_\sigma} C_{\mu i}C_{\nu i}$ — **no factor of two**. The
asymmetry is the point: Coulomb sees the total density because an electron is repelled
by every other electron, while exchange is per-spin because it only acts between like
spins. Two ERI traversals suffice rather than three, because Coulomb is linear:
$J(P^\alpha + P^\beta) = J(P^\alpha) + J(P^\beta)$.

**Residual.** UHF has two commutators and combines them as a hypotenuse:

$$r = \sqrt{\lVert F^\alpha P^\alpha S - S P^\alpha F^\alpha\rVert_F^2 + \lVert F^\beta P^\beta S - S P^\beta F^\beta\rVert_F^2}$$

The comment gives the reason: "convergence means *both* are stationary, so reporting
the larger would hide a converged alpha sitting next to a wandering beta." DIIS keeps
two independent accumulators, one per spin.

### Spin contamination

The UHF determinant is not an eigenfunction of $S^2$. `spin_squared` computes

$$\langle S^2\rangle = S_z(S_z+1) + n_\beta - \sum_{i \in \alpha\,\text{occ}}\ \sum_{j \in \beta\,\text{occ}} \left|\langle \phi_i^\alpha | \phi_j^\beta\rangle\right|^2$$

from $S^{\alpha\beta} = C_\alpha^{\mathsf T} S C_\beta$, summed in fixed $(i,j)$ order.
The exact value $S(S+1)$ comes from `Occupation::exact_s_squared()`
(`qemicore-mol/src/molecule.rs`), with $S = S_z = (n_\alpha - n_\beta)/2$ — that is,
the *high-spin* identification, which is what a single determinant of this construction
describes. `UhfResult::spin_contamination()` returns the difference.

When the alpha and beta occupied spaces coincide the double sum equals $n_\beta$
exactly and the contamination vanishes to machine precision;
`closed_shell_has_no_spin_contamination` pins that at $10^{-10}$.

**The warning threshold is 0.1, and it lives in the CLI, not the library.**
`crates/qemicore-workflow/src/execute.rs` raises a `SPIN_CONTAMINATION` warning of severity
`Warning`, stage `scf`, when $\langle S^2\rangle - S(S+1) > 0.1$, telling the user to
"treat the energy with caution or use ROHF". The UHF method card states the same
number: "Contamination above roughly 0.1 means the energy describes something other
than the state that was requested; it is always reported, never hidden." The library
itself applies no threshold — it reports `s_squared` and `s_squared_exact` on the
result and lets the caller judge. The markdown report always prints both:

```
spin expectation `S^2` = `0.7531`, against `0.7500` for a pure state — contamination `0.0031`
```

**Measured behaviour of the diagnostic** (`tests/tests/scf_robustness.rs`,
`spin_contamination_is_reported_where_it_is_real`): OH at a bond stretched to 2.5 Å is
required to show contamination above 0.5, while the same molecule at 0.97 Å must be
below 0.05. The test's own note records that it *used* to point at a carbon atom, where
the contamination was an artefact of the initial guess rather than physics; the SAD
guess removed it, and the test was moved to a system where the contamination is real.

**Verified properties.** UHF reduces to RHF to $10^{-9}$ on He, H₂ and water — the test
that catches a wrong density scale factor, a Coulomb term built from the wrong density,
or an exchange term that is not per-spin. The hydrogen atom reproduces the one-electron
STO-3G energy $-0.4665818$ Ha to $10^{-6}$ with $\langle S^2\rangle = 0.75$ exactly.
The spin density $P^\alpha - P^\beta$ integrates against $S$ to the unpaired-electron
count to $10^{-9}$. Energies are bitwise reproducible across thread counts on CH.

## ROHF (`src/rohf.rs`)

ROHF keeps **one** set of spatial orbitals and occupies some of them singly, so the
wavefunction is an exact $S^2$ eigenfunction by construction. `RohfResult::s_squared()`
returns `occupation.exact_s_squared()` — and the doc comment is careful to say this is
"an identity, not a measurement", returned in that shape only for symmetry with the UHF
result.

The price is that no single Fock operator has the ROHF orbitals as eigenvectors; one
has to be constructed.

### The effective Fock matrix

Each cycle builds the UHF-like $F^\alpha$ and $F^\beta$ from the two densities — with
the exchange coefficient **hard-wired to 1.0** (`rohf.rs`), so there is no
hybrid path here. Orbitals are partitioned by index against the occupation:

| Space | Index range | Meaning |
|---|---|---|
| closed | $i < n_\beta$ | doubly occupied |
| open | $n_\beta \le i < n_\alpha$ | singly occupied |
| virtual | $i \ge n_\alpha$ | empty |

The effective operator is assembled block by block in the MO basis, from
$F^\alpha_{\text{MO}} = C^{\mathsf T}F^\alpha C$ and
$F^\beta_{\text{MO}} = C^{\mathsf T}F^\beta C$, writing
$F_c = \tfrac12(F^\alpha + F^\beta)$:

|  | closed | open | virtual |
|---|---|---|---|
| **closed** | *convention* | $F^\beta$ | $F_c$ |
| **open** | $F^\beta$ | $F_c$ | $F^\alpha$ |
| **virtual** | $F_c$ | $F^\alpha$ | *convention* |

The **coupling blocks are fixed by the theory** and are what select the ROHF
stationary point: closed–open through $F^\beta$, open–virtual through $F^\alpha$.
Closed–virtual and open–open take the average in every convention implemented.

The **diagonal closed and virtual blocks are a free choice**. `Convention` (an enum
with exactly two variants) implements:

| Convention | closed–closed | virtual–virtual |
|---|---|---|
| `Roothaan` (the `#[default]`) | $\tfrac12(F^\alpha + F^\beta)$ | $\tfrac12(F^\alpha + F^\beta)$ |
| `Davidson` | $F^\beta$ | $F^\alpha$ |

Guest–Saunders and McWeeny–Diercksen are named in the module documentation as existing
alternatives but are **not implemented**.

The result is transformed back to the AO basis as

$$F^{\text{eff}}_{\text{AO}} = S\,C\,F^{\text{eff}}_{\text{MO}}\,C^{\mathsf T} S$$

so that ROHF can be handed to the same orthogonalize-and-diagonalize path the other
drivers use instead of needing its own.

### Convention dependence, and why the orbital energies are not ionization potentials

**The converged energy is convention-independent; the orbital energies are not.** This
is not an assertion but a test: `energy_is_convention_independent` runs triplet O,
triplet C, and the OH radical under both conventions and requires the total energies to
agree within $10^{-8}$ Ha *and* requires at least one orbital energy to differ by more
than $10^{-6}$ Ha, "so the test cannot pass by the two conventions accidentally
coinciding". Because the diagonal blocks are the free choice, agreement of the energy
is a genuine test of the coupling blocks — which is otherwise very hard to check.

The consequence for the user is stated on the `orbital_energies` field itself: they
must **not** be read as ionization potentials the way Koopmans' theorem allows for RHF.
Their values depend on a choice the theory does not make. `homo()` returns
$\varepsilon_{n_\alpha - 1}$ and `lumo()` returns $\varepsilon_{n_\alpha}$, and both
carry that caveat.

### Convergence measure and the first cycle

The residual is the commutator of the **effective** operator with the **total**
density, $\lVert F^{\text{eff}} P^{\text{tot}} S - S P^{\text{tot}} F^{\text{eff}}\rVert_F$
— "that is the quantity whose stationarity defines ROHF".

Building the effective operator needs a coefficient set, which does not exist before
the first cycle. `rohf.rs` obtains one by diagonalizing the bare core Hamiltonian,
*while the density comes from the configured guess*. The two therefore do not describe
the same determinant on the first pass, which is why `orbitals` (the second-order
handle) is left `None` until a density has been built from a coefficient set: a Newton
step from that mismatched pair "would be a step from nowhere in particular".

Level shifting in ROHF uses $P^\beta$ — the doubly occupied space — as the density
defining the occupied projector, "which is the part the effective Fock matrix treats
unambiguously".

### Relationship to the other two

- Closed shell: no open space, $F^\alpha = F^\beta$, every block is the average, and
  ROHF collapses to RHF exactly. Verified to $10^{-9}$ on He, H₂ and water.
- ROHF is a *constrained* UHF, so at the **global minimum** it can never be lower. The
  source is scrupulous that this is a statement about global minima and not about
  whatever stationary point each method happens to find: an earlier version of
  `uhf_is_variationally_below_rohf` asserted it universally and failed on triplet BH,
  where both methods branch-hop, and on the open-p-shell atoms B, C and N, where UHF
  converged cleanly to a solution half a hartree *above* ROHF. The test now runs OH, CH
  and NH, requires UHF strictly below ROHF, and additionally requires the gap to be
  under 0.05 Ha — "a large one means they are describing different states rather than
  the same one at different rigour". Its own comment records that OH and CH need 62 and
  51 iterations here, which is why the test raises `max_iterations` to 150.

**ROHF does not accept a `FockContribution`.** `rohf::run_with` takes a `Convention`,
not a contribution, and the CLI returns `QError::Unsupported` for "density-functional
theory with ROHF", advising the open-shell case be run as UHF.

## Initial guesses (`src/guess/`)

The module documentation opens with why this is not a detail: "SCF is a fixed-point
iteration with more than one fixed point. A converged result is stationary, but nothing
about convergence guarantees it is the *lowest* stationary point — and the starting
density decides which one the iteration finds."

The evidence is recorded, not hypothetical. With the bare core-Hamiltonian guess,
N₂/STO-3G at its equilibrium bond length converged cleanly — **residual 3e-10** — to
$-106.767$ Ha, while the same code at a slightly shorter bond found $-107.420$ Ha. The
result is a non-monotonic potential curve produced by hopping between solution
branches, with no warning at any geometry, an energy wrong by 0.65 Ha, and every
convergence check green.

`initial_density` returns *densities*, not a Fock matrix, because SAD produces one
directly and has no operator to hand back. `Core` and `Gwh` reach the same shape by
diagonalizing their matrix and occupying $n_\alpha$ and $n_\beta$ orbitals with
`scale = 1`.

### `Core`

Diagonalize $H^{\text{core}}$ directly. `guess/core.rs` is five lines of documentation
and no code — the guess is one arm of a `match` in `guess/mod.rs`. It neglects electron
repulsion entirely, so its orbital *ordering* can differ from the converged one, which
is the mechanism behind the N₂ failure above. Retained as an option and as the
comparison point for GWH.

### `Gwh` — generalized Wolfsberg–Helmholz

$$F_{ii} = H_{ii}, \qquad F_{ij} = \tfrac12\,k\,S_{ij}\,(H_{ii} + H_{jj}), \qquad k = 1.75$$

`K` is a `pub const f64 = 1.75` in `guess/gwh.rs`, documented as "unchanged since
Wolfsberg and Helmholz (1952). It is not fitted here and not a tunable: changing it
changes which SCF solution is found, which is a determinism-relevant choice, not a
knob." Only the lower triangle is computed and mirrored, so the result is exactly
symmetric. A shape mismatch between $H$ and $S$ returns `QError::Numeric`.

GWH damps the too-strong off-diagonal coupling of the core guess by the overlap, as a
crude stand-in for screening. It is not variational and means nothing on its own.
Measured (`tests/tests/scf_robustness.rs`): on N₂ at 1.098 Å the GWH solution lies more
than 0.5 Ha below the core-guess branch — the test's doc records the gap as 0.73 Ha —
and the GWH potential curve over 0.95–1.35 Å has second differences below 0.05 Ha at
0.05 Å spacing and a genuine minimum inside the sampled range. On Ne, HF and methane,
core and GWH agree to $10^{-8}$ Ha.

### `Sad` — superposition of atomic densities (the default)

Each **element** present (not each atom — a sixteen-carbon chain runs one carbon SCF,
cached in a `BTreeMap<u32, Matrix<f64>>` keyed by $Z$) is converged as an isolated,
spherically averaged neutral atom in the *same basis set* as the molecule. Those
densities are written into the block diagonal of the molecular density using spans
derived from `basis.shell_offsets()`.

**Why spherical averaging is the whole point.** An atom with a partly filled p shell
has no single determinant that is spherically symmetric. Occupying $2p_x$ and $2p_y$
but not $2p_z$ — which is what plain aufbau does — "hands the molecule a guess with an
arbitrary axis baked in, and the SCF then has to undo it. That is precisely the failure
this guess exists to fix, so doing it would be self-defeating."

The atomic SCF therefore uses **fractional occupations**:

$$P = \sum_i f_i\, C_{\mu i} C_{\nu i}$$

with a shell's electrons spread equally over its degenerate orbitals. Carbon's $2p^2$
becomes $f = 2/3$ in each of the three 2p orbitals. The resulting density is spherical
regardless of how the eigensolver happened to orient the degenerate subspace, which
also makes the guess independent of that arbitrary choice. `shell_occupations` fills
shells in basis order with capacity $2 \times$ (shell size) each.

Atomic-SCF constants (`guess/sad.rs`):

| Constant | Value | Note from the source |
|---|---|---|
| `ATOMIC_MAX_ITERATIONS` | `50` | "Generous for a five-function atom, and bounded because this is a guess: an atom that has not settled by here contributes what it has." |
| `ATOMIC_CONVERGENCE` | `1e-7` | Threshold on `max_abs` of the density *change*, not on a commutator. "Looser than the molecular criterion on purpose. Tightening it buys nothing — the molecular SCF converges to the same answer from either — and costs time once per element." |
| `ATOMIC_LINEAR_DEPENDENCY` | `1e-7` | Linear-dependency threshold for the atomic orthogonalizer. |

The atomic cycle is plain fixed-point iteration: no DIIS, no level shift, no
extrapolation at all. It seeds from the core Hamiltonian. The molecular multiplicity
handed to `Molecule::new` is 1 for even $Z$ and 2 for odd $Z$, which is irrelevant to
the result because the fractional occupations describe a spherical average rather than
a determinant.

**Best-effort by design.** The atomic SCF is a preconditioner: it cannot change the
answer, only where the molecular iteration starts, so an atom that converges slowly is
not an error. What *would* be a defect is a non-finite guess, so `guess/mod.rs`
checks that every element of the SAD density is finite and falls back to GWH if not,
rather than propagating a failure into a calculation that has not started.

The spin-summed atomic density is split evenly, $P^\alpha = P^\beta = P/2$: "the atoms
were spherically averaged, so there is no spin polarization in them to preserve; UHF
finds any it wants from here."

**The measured before/after, for B, C and N.** `tests/tests/scf_robustness.rs`,
`uhf_matches_rohf_on_open_p_shell_atoms`, records the failure this guess fixed:

> UHF used to converge *cleanly* to a solution roughly half a hartree above ROHF on B,
> C, and N: no warning, no iteration-limit failure, and on carbon a badly contaminated
> $\langle S^2\rangle$ of 3.000 against an exact 2.0. […] UHF now reaches ROHF's energy
> exactly on all five first-row atoms, in two iterations rather than seven.

The mechanism named is the same degenerate-orbital problem behind the N₂ branch hop: a
partly filled p shell has many near-equivalent occupations and aufbau selection among
them is arbitrary. The test today runs B (mult 2), C (3), N (4), O (3) and F (2),
requires $E_{\text{UHF}} \le E_{\text{ROHF}} + 10^{-8}$, and requires contamination
below $10^{-6}$ on all five.

**And it must not be worse where the others already worked.**
`sad_agrees_with_the_other_guesses_on_well_behaved_systems` requires SAD and GWH to
agree within $10^{-8}$ Ha on Ne, HF, water and CO. Separately,
`the_molecular_guess_holds_every_electron` verifies $\operatorname{tr}(PS) = 10$ for
the water guess to $10^{-9}$ — *exactly*, not merely close, because the superposition
is block diagonal and only within-atom terms survive the trace, each contributing its
own $\operatorname{tr}(P_A S_A) = Z_A$. The inter-atomic overlap never enters, which is
why the guess needs no renormalization. The test comment notes it previously asserted
only "within 1.0" and was measured to be exact.

**Where the occupations come from.** `aufbau_occupations(z, nbf)` fills the fixed
sequence `1s, 2s, 2p, 3s, 3p` — through argon — spreading each
partly filled subshell equally over its $2l+1$ degenerate orbitals. The returned
vector is indexed by *orbital*, and orbitals come out of the eigensolver in energy
order, so the question being answered is "which energy-ordered orbitals hold the
electrons" and the answer is the atom's electron configuration: a fact about the
element, not about the basis set.

That is a correction. The previous version read the configuration off
`basis.shells`, filling `shell.size()` orbitals per shell in list order. It agrees
for STO-3G and the split-valence Pople family, which list shells in aufbau order
(`1s, 2s, 2p, 3s, 3p, …`) and were every basis the build vendored at the time — and it is **wrong for a
general contraction**, where the shell list is grouped by angular momentum
instead: cc-pVDZ carbon is `s, s, s, p, p, d`, and filling by position gives
$1s^2\,2s^2\,3s^2$ rather than $1s^2\,2s^2\,2p^2$. The electron count still comes
out right, so nothing downstream would have complained; the guess would just have
been conspicuously bad, on exactly the basis sets a user reaches for when they
want a real answer.

Two failures are now hard errors rather than silent ones: a basis too small to
hold the atom's own occupied subshells (previously a `debug_assert!` on the
electron sum, which is no check at all in a release build), and an element past
krypton, for which no ground configuration is tabulated (`UNSUPPORTED`). From potassium
to krypton, where `4s` precedes `3d` and the sequence stops being a fixed list, the
occupations come from `channel_occupations` instead: electrons per subshell of each
angular-momentum channel, read against each iteration's orbital energies.

### Two fields of one molecule (`guess/guided.rs`)

A job that converges two fields at one geometry in one basis — a continuum job's
gas phase and its field in the continuum — takes them as a pair:
`guided::rhf_after_reference` and `uhf_after_reference` prepare the integrals
once, converge the reference from the configured guess, and start the second
field from its occupied orbitals (`ReferenceOrbitals`, the start a seeded
Hessian and `task.md.scf_start` use), with the never-worse check against the
configured guess and a rerun from that guess if the SCF from the carried
orbitals does not converge. The reference is the plain driver's result to the
bit, whatever follows it, and the second field's energy is its own to the
convergence threshold: the path differs, so its last digits and its iteration
count do. What it saves is the second preparation (a second density fit of the
same molecule) and a few iterations — 20 where the field took 21 to 23 from
the guess on caffeine in C-PCM, not half of them, because a reaction field
converges its last decades at its own rate from any start. A restricted open
shell is not paired; nor is a job with an initial-guess provider, which decides
its own start, or one on another integral kernel.

## DIIS (`src/diis.rs`)

Pulay's direct inversion in the iterative subspace, over the same commutator that
measures convergence.

**Error vector.** $e_i = F_i P_i S - S P_i F_i$, the full matrix, passed in by the
driver. No transformation to the orthogonal basis is applied.

**The bordered system.** With $n$ retained vectors, the code assembles a
$(n+1)\times(n+1)$ matrix in row-major order:

$$\begin{pmatrix} B & -\mathbf{1} \\ -\mathbf{1}^{\mathsf T} & 0\end{pmatrix}\begin{pmatrix}c \\ \lambda\end{pmatrix} = \begin{pmatrix}\mathbf{0} \\ -1\end{pmatrix},\qquad B_{ij} = \langle e_i | e_j\rangle$$

The border entries are $-1$ and the right-hand side's last entry is $-1$
(`diis.rs`), which is an overall sign convention on the constraint row; the
constraint enforced is $\sum_i c_i = 1$ either way. $B_{ij}$ is computed with
`reduce::dot` over the flat matrix storage, in the deterministic reduction path.

**Solver.** Gaussian elimination with partial pivoting, hand-written in `solve_gauss`.
The pivot search uses a **strictly greater** comparison so the lowest index wins a tie,
making the elimination path a pure function of the input. If the best pivot magnitude
in a column is below **`1e-14`**, the solve returns `None` — "the normal DIIS failure
mode as the space becomes linearly dependent near convergence".

**History depth.** A FIFO capped at `settings.diis_space` (default 8). `Diis::new`
clamps the depth to at least 1. The oldest pair is removed once the history exceeds the
depth. A depth below 2 means extrapolation never fires, which is a supported way to run
plain SCF.

**The conditioning guard, and the collapse that motivated it.** This is the part worth
reading carefully. After pushing the new pair, `extrapolate` does not simply solve
once. It runs a loop that drops the oldest vectors one at a time until it gets an
extrapolation it is willing to use:

```
first = 0
while (history length - first) >= 2:
    if solve(first) succeeds and combine(...) accepts the coefficients:
        return the extrapolated Fock matrix
    first += 1
return the input Fock matrix unchanged
```

`combine` rejects a solve whose coefficients fail

$$\sum_i |c_i| \le 10^{4}$$

(`MAX_COEFFICIENT_MAGNITUDE`, `diis.rs`), or whose sum is non-finite. The constant's
own documentation explains the calibration: "The coefficients sum to one by
construction, so a healthy extrapolation has $\sum|c_i|$ of order one, and DIIS earns
its keep with values in the tens. Anything near `1e4` is large terms cancelling — the
signature of a singular $B$ and of an answer dominated by rounding. Loose on purpose:
the retry […] is what actually rescues the collapse, and this only catches the case
where the shortened history is still degenerate."

The measured failure, recorded in the comment inside `extrapolate`:

> As the SCF converges the error vectors become nearly parallel, `B` becomes nearly
> singular, and Gaussian elimination happily returns enormous coefficients that differ
> by cancellation. The result is an extrapolated Fock matrix far from every matrix it
> was built from, and an SCF that had reached `1e-8` walking back out to `1e-1`.
> **Measured on water: the residual bottomed out at iteration 8 and was six orders
> worse by iteration 20.**

Dropping the oldest vectors restores conditioning because they are the ones most nearly
parallel to the rest.

Fixing this had a second, documented consequence: `tests/tests/second_order.rs` records
that `the_two_rohf_paths_agree_on_a_hard_radical` used to assert that DIIS *could not*
converge CN as ROHF — true when written — and that repairing the conditioning collapse
made plain DIIS reach the same solution in **21 iterations** on its own. The test's
claim was downgraded from rescue to agreement rather than left saying something that
had stopped being true ([Measured results for the Newton path](12-stability.md#measured-results-for-the-newton-path)).

**Failure is silent and that is correct.** Every path that cannot produce a trustworthy
extrapolation returns the *input* Fock matrix. "DIIS is an accelerator, and a failed
acceleration must cost iterations, never correctness."

DIIS history is discarded (`Diis::new(settings.diis_space)`) whenever a stability
follow kicks the orbitals, because the history describes the solution being
abandoned — and since the audit pass the *whole* convergence apparatus restarts
with it: the stall detector, the trust region and the Newton flag. Carrying the
old best residual onto the fresh surface made the new descent read as a hopeless
slump, and the Newton rescue fired almost immediately for the wrong reason.

## Level shifting (`src/levelshift.rs`)

Add a constant $b$ to every virtual orbital energy, leaving the occupied ones alone.
The occupied–virtual gap widens by $b$, and since the size of the orbital rotation each
cycle scales roughly as $1/(\varepsilon_a - \varepsilon_i)$, the step shrinks.

**Construction.** In the orthonormal basis, with $\tilde X = SX$ and the single-spin
density $P = C_{\text{occ}}C_{\text{occ}}^{\mathsf T}$:

$$D = \tilde X^{\mathsf T} P \tilde X = (X^{\mathsf T}S)\,P\,(SX), \qquad \tilde F \leftarrow \tilde F + b\,(I - D)$$

The identity $C_{\text{occ}} = X\tilde C_{\text{occ}}$ with $X^{\mathsf T}SX = I$ makes
$D$ exactly $\tilde C_{\text{occ}}\tilde C_{\text{occ}}^{\mathsf T}$ — the occupied
projector in the orthonormal basis — and the doc notes this holds unchanged when linear
dependencies have made $X$ rectangular. The unit test verifies $\operatorname{tr}D = 1$
and $D^2 = D$ to $10^{-13}$ on a two-level model with $S_{01} = 0.3$.

**Why it cannot move the converged answer.** At convergence the density commutes with
the Fock matrix, so the occupied space is spanned by eigenvectors. Adding $b(I - D)$ —
a multiple of the projector onto the *virtual* space — leaves every occupied
eigenvector an eigenvector with an unchanged eigenvalue, and moves only the virtual
eigenvalues. The occupied space, and hence the density and the energy, are fixed points
of the shifted problem exactly when they are fixed points of the unshifted one.

Two consequences follow, and both are handled by the callers rather than here:

1. The converged **orbital energies** are shifted for virtuals, so the drivers
   diagonalize the *unshifted* Fock matrix before returning. (They already do this for
   the re-diagonalization bug of [The iteration, step by step](#the-iteration-step-by-step); the level shift
   is a second, independent reason.)
2. The **convergence test must use the unshifted commutator**, or a shift would look
   like convergence. It does: the residual at step 5 of the loop is computed before any
   shift or extrapolation.

The `apply` function on a zero shift is a bitwise no-op, and `diagonalize_shifted` does
not even call it — it short-circuits to `diagonalize`.

**Measured cost.** `tests/tests/second_order.rs`,
`a_level_shift_costs_iterations_it_does_not_earn_back`, on N₂ stretched to 2.2 Å with
second-order SCF disabled:

| Shift (Ha) | Iterations |
|---|---|
| 0.0 | 6 |
| 0.5 | 22 |
| 2.0 | 52 |
| 5.0 | 108 |

reaching the identical energy in every case. "That monotone slowdown is the mechanism
working as designed (every step is damped, including the ones that were fine), and it
is the reason the shift is off by default rather than a free safety net." (The test
asserts 0.0, 0.5 and 2.0; the 5.0 figure is recorded in its doc comment.)

**Measured benefit, and what it is not.**
`a_level_shift_can_find_a_lower_solution_than_no_shift`: on water with the O–H
distances stretched, plain UHF collapses onto the restricted solution — its energy
matching ROHF's to every digit, "the signature of a spin-polarized solution that was
available and missed" — while a shift of 0.5 damps the early steps enough to find it,
landing **0.016 Ha lower**. The test's own note is emphatic that this is *not* a
convergence fix: the unshifted run converged and reported a clean residual while
sitting on the wrong solution, which is stability analysis's problem
([Stability analysis](12-stability.md#stability-analysis)), and the shift only happens to dodge it here.

**Measured non-benefit.** `a_level_shift_does_not_rescue_what_second_order_scf_does`:
at shifts of 0.5, 2.0 and 5.0 with 200 iterations allowed, the CN radical still fails
to converge as UHF. Only the Newton path converges it. The test asserts the *failure*,
so that if level shifting ever did rescue CN the claim that the second-order machinery
is necessary would be re-examined rather than quietly left standing.

Other verified properties: the shift moves virtual eigenvalues by exactly $b$ and
occupied ones not at all ($10^{-13}$ on the model); on water at shifts 0.2, 0.5 and 1.0
the converged energy is unchanged to $10^{-9}$; the *reported* occupied orbital
energies are unchanged to $10^{-8}$ (the check that would catch the shift leaking into
the occupied block); and HOMO stays below LUMO, so a shift cannot rescue convergence by
breaking aufbau.

**One caveat the source does not state.** The projector $D$ is built from the *current*
density. From iteration 2 onward that density comes from `density_from_coefficients`
and is idempotent, so $I - D$ is a true virtual projector. On the first iteration with
the default SAD guess, the density carries fractional atomic occupations and is *not*
idempotent, so the first shifted step is not exactly a virtual-space shift. It has no
effect on the converged result — the argument above only needs idempotency at the fixed
point — but it means the first step under a level shift is damped by a slightly
different operator than the documentation describes.

## `FockContribution` (`src/fock.rs`) and how DFT enters

`fock.rs` defines the interface between the SCF driver and anything that adds to the
Fock matrix or the energy. It contains no chemistry — the DFT crate implements it,
which is what keeps the libxc FFI out of the driver crate.

**Why the obvious trait shape does not fit.** The module documentation gives three
contributor shapes and notes that "density in, Fock contribution out" fits only the
first:

| Contributor | Shape |
|---|---|
| HF exchange, DFT XC | density in, Fock contribution out |
| Solvation (C-PCM/SMD) | **self-consistent** — contributes to Fock *and* runs its own inner iteration |
| Dispersion (D3/D4) | **energy and gradient only — never a Fock contribution** |

Hence `evaluate` and `update` are separate methods, and `Evaluated::fock` is an
`Option`. "Forcing dispersion to return a zero matrix would be a lie that the geometry
optimizer eventually trips over."

**Types.**

- `Density<'a>` — `Restricted(&Matrix)` carrying the spin-summed
  $P = 2\sum CC^{\mathsf T}$, or `Unrestricted { alpha, beta }`. `total()` returns the
  spin sum. Spin-general from the start, because "the UHF spin-blocked case is the
  general one and RHF is a special case of it".
- `Contribution` — `Restricted(Matrix)` or `Unrestricted { alpha, beta }`, with
  `alpha()` and `beta()` accessors that both return the single matrix in the restricted
  case, so a driver can read it spin-resolved without special-casing.
- `Evaluated { energy: f64, fock: Option<Contribution> }`.

**Trait methods.**

- `name(&self) -> &'static str` — recorded in provenance (`hf-exchange`, `d4`, `cpcm`).
- `exact_exchange(&self) -> f64`, defaulting to `1.0`. The fraction of exact exchange
  the driver must keep. "It lives here rather than in the settings because it is a
  property of the functional, not of the calculation: a hybrid that reports the wrong
  fraction is a different functional, and no caller should have to know the number."
  B3LYP returns `0.20`, PBE0 `0.25`, and `MixedFunctional` rejects any value outside
  $[0,1]$.
- `evaluate(&self, ctx, density) -> Result<Evaluated>` — one call rather than separate
  `fock` and `energy` calls, because an XC term produces both from a single sweep over
  its grid and asking for them separately would double the cost of every SCF iteration.
- `update(&mut self, ctx, density) -> Result<()>`, defaulting to a no-op. Documented as
  where solvation models converge their own surface charges. **No driver calls it
  today.**

**How the drivers use it.** `rhf::run_with` and `uhf::run_with` take
`Option<&dyn FockContribution>`; `rhf::run` and `uhf::run` pass `None`. ROHF has no
such entry point at all.

**More than one term.** The drivers take one contribution. `qemicore-solv`
adds two more implementors — `cpcm::Cpcm`, the conductor-like reaction field,
and `embedding::Embedding`, external point charges — and `sum::Sum`, which
presents several contributions as one: energies add, Fock terms add spin by
spin, and at most one member may rescale exact exchange. The job layer uses it
for a Kohn–Sham calculation in an environment
(`crates/qemicore-workflow/src/environment.rs`). The reaction field is solved
exactly inside `evaluate` at every iteration, so it has no inner state and
does not use `update` either.

Two things happen when a contribution is present. First, the exchange fraction is read
*before* the two-electron build and switches the Fock construction:

$$a_x = 1: \quad F = H^{\text{core}} + G \quad\text{(build\_g, term by term)}$$
$$a_x \neq 1: \quad F = H^{\text{core}} + J - \tfrac{a_x}{2}K \quad\text{(RHF)}, \qquad F^\sigma = H^{\text{core}} + J^{\text{tot}} - a_x K^\sigma \quad\text{(UHF)}$$

The pure Hartree–Fock arithmetic is bit-for-bit what it was before this parameter
existed — asserted, not assumed.

Second, and this is the trap the code calls out explicitly: **the contribution enters
the Fock matrix *after* the energy expression is evaluated.** The expression
$\tfrac12\operatorname{tr}P(H + F)$ is valid for the *two-electron* part only. An
exchange-correlation energy is not $\tfrac12\operatorname{tr}(P V_{xc})$, and folding
it in that way is "a standard and silent error" (`rhf.rs`). So the code
computes $E_{\text{2e}}$ from the pre-contribution Fock matrix, then adds
`evaluated.energy` verbatim, then adds `evaluated.fock` to the operator.

The commutator residual is computed *after* the contribution has been folded into the
Fock matrix, so DFT converges on the Kohn–Sham stationarity condition, not the
Hartree–Fock one.

**Stability analysis is declined outright when a contribution is present**, in both RHF
and UHF (`rhf.rs`, `uhf.rs`) — see
[Stability analysis of Kohn–Sham solutions](12-stability.md#stability-analysis-of-kohnsham-solutions), which also names
the two opt-in routes that analyse a Kohn–Sham solution on its own Hessian.

### SCF warm-up (`FockContribution::warmup`, `src/warmup.rs`)

A term may offer a `Warmup`; the default is none. It contains two optional parts:
- a Hartree–Fock prelude threshold;
- a cheaper evaluation of the same term, with the residual at which it hands over.

`XcContribution` offers the functional on `GridSettings::coarse()` when its own grid
is finer. A functional with a grid floor (SCAN, the r²SCAN family) is offered it
too: the floor governs the grid the result is reported on, and convergence is
declared only there. Because the coarse grid models such a functional more
roughly, its warm-up takes more iterations (ethanol/cc-pVDZ: 15 → 23 for r²SCAN,
15 → 34 for SCAN, for 9.6 → 4.2 s and 20 → 12 s) and is bounded: after 40
warm-up iterations (`Warmup::budget`) the driver discards the DIIS history and
continues with the plain iteration. ωB97M-V runs through the range-separated
provider and has no warm-up. A meta-GGA's SCF quadrature is the blocked one,
with τ and its potential term as six more matrix products per block; no basis
table is held. Its nuclear gradient still samples full tables. The RHF
driver then iterates in stages:

1. **Approximate.** The coarse-grid functional, until the residual is below `3e-2`
   or 6 iterations have passed.
2. **Refresh.** Both evaluations at the current density. The Fock matrix is the
   functional's own on its grid, and the iteration freezes the *defect correction*
   `Δ = V(D) − V_coarse(D)` (energy and matrix).
3. **Corrected.** `V_coarse(D) + Δ`, at the coarse grid's cost.
4. **Back to Refresh** when the corrected residual is below 1% of the last refresh's
   true residual, or below the convergence threshold, or after 6 iterations.

Convergence can be declared only on a Refresh iteration (or with no warm-up), by
the ordinary commutator criterion on the true Fock matrix. The prelude's end
discards the DIIS history and the second-order state. The correction stages keep
them, because `Δ` changes the operator only slightly.

Why defect correction rather than a switch:
- the coarse grid's quadrature error floors its own residual near `3e-3` on ethanol;
- after a hard switch, the real grid needed nearly as many iterations as from the
  guess;
- `Δ` is that quadrature error, which depends only weakly on the density, so few
  refreshes are needed.

Results:
- **Ethanol/cc-pVDZ B3LYP, one core:** 1.71 → 1.11 s.
- **Energies:** within `2e-12` Eh of the plain iteration.
- **The Hartree–Fock prelude** is supported but not offered. Measured, it lost: the
  residual jumps from `3e-2` to `4e-1` when the functional takes over, and the
  prelude's iterations bought no functional iterations.

A term on the coarse grid already has nothing cheaper and keeps the plain iteration
bit for bit (`tests/scf_warmup.rs`). `ScfSettings::warmup = false` switches the
warm-up off.

**Through a sum.** A Kohn–Sham job in an environment hands the driver one term,
the sum of the functional's and the environment's (`qemicore_solv::sum::Sum`),
and a sum offers no warm-up unless it is built to
(`Sum::forwarding_warmup`): then it offers the one member's cheaper evaluation
with every other member evaluated beside it — once a density, remembered for the
refresh that asks again at the same density — and no prelude. The job layer
builds it so for a reaction field of surface charges (C-PCM, COSMO, SMD), whose
evaluation is a contraction beside the quadrature: caffeine at B3LYP/def2-SVP in
C-PCM, 12.7 s without and 11.3 s with, the energy within 3e-11 Eh. Not for the
SCCS continuum, whose every evaluation costs more than the quadrature a warm-up
saves, nor for point charges, left as they were.

**Restricted runs only.** The UHF driver ignores the offer. On a degenerate open
shell (OH, ²Π, SVWN/STO-3G) the warm-up's path selected which π orbital is singly
occupied differently at nearby geometries. Each was a valid UKS solution, but a
central finite-difference gradient across them missed the analytic gradient by
`3e-4` (`tests/tests/dft_gradient.rs`), against `3e-9` with the plain iteration. A
closed-shell aufbau solution has no such choice.

## Validity domain and known limits

Stated from the method cards and the source, not from what these methods can do in
general.

- **Basis sets and elements.** The vendored orbital sets are the Pople,
  correlation-consistent and def2 families that `qemicore capabilities` lists under
  `basis_sets` ([Molecules and basis sets](06-molecules-and-basis.md)). The integral
  engine accepts angular momentum up to $\ell = 6$. The SAD
  guess reads the atom's configuration rather than the basis set's shell
  order, so it is correct for any basis through krypton and refuses beyond it.
- **Integral storage.** On the `dense` route the exact integrals are stored:
  $n_{\text{bf}}^4$ as a dense array, 800 MB at $n_{\text{bf}} = 100$, which
  the RHF card names as the practical size limit, or an eighth of that in the engine's
  packed storage when it has one. Memory binds long before time does; the fitted and
  integral-direct routes are the way past it.
  (The CLI's 4 GiB default corresponds to roughly 150 basis functions — see
  [Doc-versus-code disagreements, and how each was settled](22-validation.md#doc-versus-code-disagreements-and-how-each-was-settled).)
- **Derivatives.** `Derivative::First` is still refused by the integral engines'
  stored-integral entry points. Analytic nuclear gradients are assembled in
  `grad::analytic` from derivative integrals evaluated separately, beside the
  finite-difference `grad::numerical`; see [Derivatives](16-derivatives.md).
- **Correlation.** None in these methods; the correlated methods are in
  [Correlation](17-correlation.md). The Hartree–Fock limit is not the exact answer, and the gap is
  not estimated: the error budget carries the convergence residue and says openly that
  the basis and method terms are missing.
- **Dissociation.** A restricted single determinant cannot describe homolytic bond
  dissociation; the RHF curve dissociates to the wrong limit however tightly it
  converges. `stretched_geometries_are_where_convergence_degrades` documents this
  honestly rather than asserting success: on N₂ at 2.5 Å the test accepts *either* a
  converged result with residual below $10^{-8}$ *or* a structured `SCF_NO_CONV`, and
  requires only that the driver never return a number without saying it failed.
- **Wrong-branch convergence.** The dominant failure mode is not non-convergence; it is
  clean convergence to a stationary point that is not the lowest one. The measured N₂
  case in [Initial guesses (`src/guess/`)](#initial-guesses-srcguess) is the reference example.
- **No published-code comparison.** The RHF card's `reference_deviations` field records
  that no systematic comparison against PySCF, ORCA or Gaussian has been run — the
  oracles are offline by policy — and names in advance the two settings where results
  will not match to all digits: the default guess (SAD, and the guess selects which
  solution is found) and the linear-dependency threshold ($10^{-7}$).
- **No fitted scaling exponent.** The `#[ignore]`d harness `tests/tests/perf.rs`
  reports a cost split rather than an exponent: integral generation was 82% of a single-point calculation at 56 basis
  functions.

### Stub modules

Two files in the crate are one-line stubs and implement nothing:

| File | Contents |
|---|---|
| `src/broken_symmetry.rs` | a one-line `TODO` doc comment: broken-symmetry setup + Yamaguchi spin projection |
| `src/smearing.rs` | a one-line `TODO` doc comment: fractional-occupation smearing |

Both are `pub mod`s in `src/lib.rs`, so they appear in the module list. Neither
exposes a function. A calculation cannot use broken-symmetry starting guesses or
finite-temperature occupations today.
