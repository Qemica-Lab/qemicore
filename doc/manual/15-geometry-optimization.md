# Geometry optimization and numerical gradients

This chapter covers finite-difference derivatives and the internal-coordinate
optimizer. Numerical gradients are what `task.prop = "gradient"`,
`"optimize"`, `"saddle"`, `"irc"` and `"frequencies"` use for the correlated
and multireference methods, with `task.step` and `engine.hessian_step`.
Internal coordinates are an opt-in alternative to the Cartesian RFO driver,
selected with `engine.opt.coordinates = "internal"` and the other
`engine.opt` keys described here; the code is in `qemicore-opt`
(`qemicore_opt::internal`) and `crates/qemicore-scf/src/grad/numerical.rs`.

Read [Numerical gradients](#numerical-gradients) for derivative jobs and
[Internal-coordinate optimization jobs](#internal-coordinate-optimization-jobs)
for the job keys; the Rust API sections after them say how the coordinates,
the optimizer and its chart changes work. Analytic gradients and Hessians are
in [Derivatives](16-derivatives.md); optimization of ECP jobs is in
[Effective core potentials](14-ecp.md).

**Contents**

- [Numerical gradients](#numerical-gradients)
  - [Correlated energies](#correlated-energies)
  - [Multireference energies and field properties](#multireference-energies-and-field-properties)
  - [Semi-numerical Hessians](#semi-numerical-hessians)
- [Carried SCF starts (`engine.opt.scf_start`)](#carried-scf-starts-engineoptscf_start)
- [Automatic-differentiation gradient proof](#automatic-differentiation-gradient-proof)
- [Internal-coordinate optimization jobs](#internal-coordinate-optimization-jobs)
  - [Selecting the internal driver](#selecting-the-internal-driver)
  - [Fragment completion for disconnected graphs](#fragment-completion-for-disconnected-graphs)
  - [Framed linear bends](#framed-linear-bends)
  - [Constraints](#constraints)
  - [Periodic chart resets](#periodic-chart-resets)
- [Internal-coordinate machinery (Rust API)](#internal-coordinate-machinery-rust-api)
  - [Redundant internal coordinates](#redundant-internal-coordinates)
  - [Linear-bend coordinates](#linear-bend-coordinates)
  - [Frame-aware linear-coordinate graphs](#frame-aware-linear-coordinate-graphs)
  - [RFO/BFGS in internal coordinates](#rfobfgs-in-internal-coordinates)
  - [Constrained optimization](#constrained-optimization)
  - [Analytic coordinate curvature and Hessian transport](#analytic-coordinate-curvature-and-hessian-transport)
  - [Chart resets](#chart-resets)
- [Model-surface geometry optimization](#model-surface-geometry-optimization)

## Numerical gradients

Native finite differences remain an independent correctness oracle for the
analytic gradients implemented alongside them.

**Scheme.** Central differences, computed per Cartesian component:

$$\frac{\partial E}{\partial R_{A\alpha}} \approx \frac{E(R_{A\alpha}+h) - E(R_{A\alpha}-h)}{2h}$$

Second-order accurate, and — unlike a forward difference — with no first-order
truncation term to confuse with a genuine analytic-gradient discrepancy.

**Callback contract.** `numerical_gradient` takes an energy callback; it does not
choose an RHF, open-shell or DFT solver. Cost is $6N$ callback evaluations for
$N$ atoms, with no evaluation at the undisplaced centre. Each displacement is
independent, but the loop is serial and atom/axis/plus-minus ordered. The callback
must retain the intended electronic method and rebuild every geometry-dependent
object, including basis centres, grids and any interaction factorization.

The ordinary workflow callback rebuilds the basis and any DFT contribution at
the displaced geometry. Moving a nucleus without its basis or atom-attached grid
would differentiate a different energy functional. This generic API does not by
itself enable derivatives for retained-interaction jobs.

**Boundary guards.** Invalid molecules and steps that
are nonpositive, nonfinite or have a nonfinite doubled value are refused before
callback work. Every displaced coordinate must remain finite and actually change
at the chosen floating-point precision. Nonfinite callback energies, components
and accumulated net gradients are numerical errors. Callback errors propagate;
cancellation is checked after callbacks and before returning, including after
the last progress event. No partial `Gradient` is returned on failure. These
checks preserve the successful stencil arithmetic, default step and tolerances;
they do not establish truncation accuracy, a continuous SCF root or physical
accuracy. All 45 native gradient tests, four DFT-gradient integration tests and
strict lint/documentation gates pass.

**Step size, chosen from measurement.** `DEFAULT_STEP = 1e-3` bohr.
The error of a central difference is
$O(h^2 E''') + O(\sigma_E/h)$: truncation falls with $h$, round-off rises. Measured on
H₂/STO-3G at $R = 1.4$ bohr with the SCF converged to $10^{-8}$:

| $h$ (bohr) | $\lvert g(h) - g(2h)\rvert$ | implied truncation error |
|---|---|---|
| 2e-2 | 3.081e-4 | 1.0e-4 |
| 5e-3 | 1.924e-5 | 6.4e-6 |
| 1.25e-3 | 1.202e-6 | 4.0e-7 |
| 3.125e-4 | 7.514e-8 | 2.5e-8 |

Halving $h$ divides the change by exactly four all the way down to $h = 10^{-5}$ —
clean second-order behaviour with no round-off floor in sight, "because the energy of
this system is far more precise than the convergence threshold suggests". At
$h = 10^{-3}$ that leaves roughly $3\times10^{-7}$ Ha/bohr, comfortably inside the
$10^{-6}$ gate the analytic-gradient agreement test will use. **An earlier draft used
$5\times10^{-3}$ on the assumption that round-off would dominate sooner; the table
above is why it does not.**

The step is stored on the `Gradient` result, because "systems with a rougher surface,
or a looser SCF threshold, move the balance — the two are coupled."

**Sign convention, stated because it is easy to invert.** `Gradient::components` holds
$dE/dR$, not the force. The force on an atom is $-dE/dR$. Past the STO-3G minimum
(0.712 Å = 1.346 bohr) stretching costs energy, so $dE/dz$ on the far atom is
*positive* and the force on it is inward; inside the minimum the signs flip. This is
asserted at $R = 2.0$ and $R = 1.0$ bohr, because "sign errors survive magnitude checks
but not this one."

**Free correctness checks.** `net_gradient()` sums the per-atom gradients, which
translational invariance makes exactly zero for an isolated molecule — a check that
needs no reference value and catches a whole class of indexing and sign errors
(asserted below $10^{-9}$). For linear H₂ on $z$, the $x$ and $y$ components must
vanish by symmetry (also $10^{-9}$). At the golden-suite STO-3G minimum
$R = 1.34592$ bohr the maximum component is below $5\times10^{-5}$.

**The scheme itself is validated, not just a tolerance.**
`converges_at_second_order_in_the_step` computes the gradient at $h = 10^{-2}$,
$5\times10^{-3}$ and $2.5\times10^{-3}$ and requires the ratio of successive
differences to lie in $[3.5, 4.5]$ — "asserting an absolute tolerance instead would
only encode whatever the current step happens to give."

**CLI:** `task.prop = "gradient"` uses the workflow's analytic or numerical
gradient dispatch. The separate AD proof below is a Rust API, not a new CLI mode.

### Correlated energies

*Added 2026-10-30.*

The conventional route of every mainstream code (ORCA `NumGrad`/`NumFreq`,
Gaussian `Freq=Numer`, Psi4 `findif`), wired in
`crates/qemicore-workflow/src/numerical_derivatives.rs`.

**Correlated total energies.** `method.method = "MP2"`, `"CCSD"` or
`"CCSD(T)"` (RHF closed shell, UHF open shell; MP2 exact or RI with
`engine.fock = "df"`; coupled cluster on the dense route) with `task.prop`
`gradient`, `optimize`, `saddle`, `irc` or `frequencies`. The energy this
driver differences at every displaced geometry is the method's **total**
energy — the SCF and then the correlation re-run from scratch with the job's
frozen core and RI set (`execute::correlated_energy`). Until this route the
ordinary executor refused the combination because the driver differenced the
reference energy only and would have returned an RHF gradient under the MP2
label; `tests/tests/numerical_derivatives.rs` holds the MP2 gradient 2.7e-2
Ha/bohr away from the RHF one on water, so the old bug cannot return
silently. Gradient: central differences at `task.step` (default 1e-3 bohr),
6N energies; an optimisation or saddle cycle also evaluates the centre
(6N + 1). Hessian (`frequencies`, and a saddle search's or path's starting
Hessian): central differences of that numerical gradient at
`engine.hessian_step` (default 5e-3 bohr) — finite differences of finite
differences, `6N(6N + 1)` energies plus 6N for the gradient at rest (361 for
water). The result's `gradient.method` is `finite-difference` with
`gradient.step`, and the `NUMERICAL_GRADIENT` warning (Info: the status stays
`ok`) names the method, the step and the count. The plan prices a gradient
and a frequency job as the single-point model times the energies evaluated
(`19×` and `361×` for water) and states the per-cycle count of an
optimisation, saddle or path as an explicit unknown; a coupled-cluster plan's
unknown names the same multiplier.

Validation (PySCF 2.13.1, water at a non-stationary geometry, SCF 1e-12 in
PySCF and qemicore's default 1e-8 commutator here):

| Quantity | qemicore numerical vs. reference | reference |
|---|---|---|
| MP2/cc-pVDZ gradient, all-electron | 1.5e-7 Ha/bohr | PySCF analytic |
| MP2/cc-pVDZ gradient, O 1s frozen | 1.4e-7 Ha/bohr | PySCF analytic (`frozen=1`) |
| CCSD/6-31G gradient | 1.6e-7 Ha/bohr | PySCF analytic |
| CCSD(T)/6-31G gradient | 2e-9 Ha/bohr | PySCF central differences of its CCSD(T) energy, same step |
| UMP2, UCCSD/6-31G gradient, OH radical | 2.1e-7, 1.4e-7 Ha/bohr | PySCF analytic |
| MP2/cc-pVDZ minimum | r(OH) 5.6e-6 bohr, angle 0.009°, E 2e-9 Eh | BFGS on PySCF's analytic gradient to 1e-7 |
| MP2/6-31G wavenumbers at the minimum | 6e-3 cm⁻¹ | central differences (5e-3) of PySCF's analytic gradients, same masses |

PySCF's own `grad.ccsd_t` driver disagreed with central differences of its
CCSD(T) energy by 9e-4 Ha/bohr in this test and was not used. The pinned test
tolerances are 1e-6 Ha/bohr for gradients, 1e-4 bohr and 0.05° for the
geometry and 0.05 cm⁻¹ for the MP2 wavenumbers.

Refused by name: the PNO levels and `method.fno_threshold` (their threshold
truncations make the surface non-differentiable), coupled cluster on a
factorised route, `neb` (every image of every iteration would cost 6N + 1
correlated energies), `anharmonic` and `md` (by their own doors),
`engine.ir_response`, `engine.raman_field`, `engine.raman_intensity` and
`engine.hessian_response = "analytic"` (no analytic correlated dipole or
polarizability derivative exists: the reference's would be another quantity
under the method's label), a contract-chosen level, a basis-set ladder, and
an environment. IR intensities and Raman activities were refused outright
when this section was written; since 2026-11-07 `engine.ir_step` and
`engine.raman_step` on a frequency job give them from the method's own
finite-field dipoles and polarizabilities (the next section).

### Multireference energies and field properties

*Added 2026-11-07.*

`CASSCF`, `NEVPT2` and `CASPT2` take the same route
(`numerical_derivatives.rs`, `Level::Multireference`): `task.prop`
`gradient`, `optimize`, `saddle`, `irc` and `frequencies` are central
differences of the method's total energy, with the restricted reference
(RHF or ROHF), the active space — re-selected by the job's rule — and the
method re-run on the dense integrals at every displaced geometry, and the
Hessian central differences of that gradient. One state is differentiated:
the lowest, or the state a state average names with
`method.multireference.target` (counted from 0), whose energy in the
averaged orbitals, re-optimised at every displaced geometry, is that
state's surface (its NEVPT2 or CASPT2 total for those methods);
`energy.total` and `multireference.reported` then name that state.

`task.prop = "dipole"` on `MP2`, `CCSD`, `CCSD(T)`, `CASSCF`, `NEVPT2` and
`CASPT2` is the method's own dipole by finite field
(`crates/qemicore-workflow/src/field_dipole.rs`):
`μ_k = −(E(+F e_k) − E(−F e_k)) / 2F` with the field `engine.field`
(default `2e-3` au) in the reference's one-electron operator and in the
Hamiltonian the method is handed, six field energies beside the single
point, in the result's `field_dipole` block; `props.dipole` beside it stays
the reference determinant's. `task.prop = "polarizability"` on the same
methods is the second derivative, nineteen field energies, in the
`polarizability` block with `method = "finite-field-energy"`. On a numerical
correlated frequency job `engine.ir_step` gives IR intensities from these
field dipoles along each normal mode and `engine.raman_step` Raman
activities from these polarizabilities, which replaces the refusal of
intensities in the paragraph above; `engine.ir_response`,
`engine.raman_field` and `engine.raman_intensity` stay refused. Nothing is
bounded: the central difference truncates at `O(F²)` and the energies'
convergence enters divided by `2F`.

Refused by name, beside the list above: selected CI and the `avas` and
`entropy` selections (thresholds that can change the space between two
displacements or fields), an untargeted state average (a weighted mean of
surfaces, not a state's), the factorised multireference routes, and
`task.fcidump` or `task.operators` on a derivative job. `MC-PDFT`, the
multi-state treatments, CASSCF on a selected wavefunction and the `uno`
selection compute the energy only. Held by `tests/tests/mr_derivatives.rs`
and `tests/tests/sa_derivatives.rs` against PySCF's analytic CASSCF and
state-averaged CASSCF gradients and its central differences of SC-NEVPT2
(`tests/fixtures/mr-derivatives`, `tests/fixtures/sa-derivatives`).

### Semi-numerical Hessians

*Added 2026-10-30.*

**Semi-numerical Hessians.** SCAN on a restricted closed shell and
Hartree–Fock (RHF/UHF) in C-PCM, COSMO or external charges have analytic
gradients and no analytic Hessian; `frequencies`, `saddle` and `irc` now run
on them from central differences of the analytic gradient at
`engine.hessian_step` (6N gradients, symmetrised after the asymmetry is
measured), as every other frequency job without `engine.hessian_response =
"analytic"` does, and the `SEMI_NUMERICAL_HESSIAN` warning (Info) says so.
Validation: SCAN/def2-SVP water at its qemicore minimum, 1653.954, 3823.191,
3926.678 cm⁻¹ against PySCF's analytic meta-GGA Hessian on an unpruned
(500, 590) grid, 1653.185, 3822.512, 3926.418 (the quadratures differ:
PySCF's (350, 302) grid moves its bend to 1661.7, while qemicore's moves by
0.1 cm⁻¹ between its floor and an unpruned (500, 41) grid); the analytic
SCAN gradient equals central differences of the energy to 1.4e-7 Ha/bohr.
C-PCM HF/6-31G: hydrogen fluoride's stretch at its solvated minimum, 4072.237
cm⁻¹ against 4072.122 from the five-point second difference of solvated
energies; ε = 1 gives the gas-phase frequencies; at water's C-PCM minimum the
continuum moves the bend 16 cm⁻¹ from the gas-phase Hessian at the same
geometry. PySCF's C-PCM Hessian there (1731.2, 3971.1, 4104.9 against
1744.2, 3971.6, 4107.0 cm⁻¹) is on a different cavity (Lebedev surface,
other radii; the energies differ by 1.4 mEh) and is not a like-for-like
check. IR intensities: SCAN by differences of its dipole along each mode only
(`engine.ir_step`); none in an environment.

## Carried SCF starts (`engine.opt.scf_start`)

*Added 2026-12-04. `settings::resolve_opt_scf_start`,
`execute::carried_gradient_at`; tests in
`tests/tests/environment_carried_scf_jobs.rs`.*

Every evaluation of an optimization — an accepted step, a rejected trial, a
displaced geometry of a saddle search's Hessian — is an SCF at a geometry a
step from the last one. By default each starts from the job's configured
guess, as a single point does, so a cycle is a function of its geometry
alone. `engine.opt.scf_start = "previous"` starts each from the occupied
orbitals the geometry evaluated before converged to, carried to this
geometry's overlap (`C (Cᵀ S' C)^(-1/2)`,
`qemicore_scf::guess::guided::ReferenceOrbitals`): the guided driver's
never-worse check holds them against the configured guess, and an SCF that
does not converge from them is rerun from the guess. The first evaluation has
nothing to carry and starts from the guess.

| value | meaning |
|---|---|
| `"guess"` (default) | the configured guess at every geometry; not written back, so naming it keeps the run id |
| `"previous"` | the orbitals of the geometry evaluated before; written back, part of the identity |

It applies to `task.prop = "optimize"` and `"saddle"` on the analytic
RHF/UHF/RKS/UKS gradient of an ordinary molecular job, in the gas phase or in
an environment (C-PCM, COSMO, SMD, external charges), with or without
constraints and on either coordinate driver. It is `INVALID_INPUT` naming
`engine.opt.scf_start` on a finite-difference gradient (a correlated or
multireference energy, `task.step`), on `ROHF`, under a provider block or an
accuracy target, and on the routes with an optimizer of their own (ECP, X2C,
interaction, periodic), at the plan and at the run alike.

The converged state at each geometry is the same to the SCF threshold; the
path to it and the last bits are not, which is why the request chooses. Water
at PBE/STO-3G, gas phase and C-PCM: the same cycle count, the final energy
within 1e-8 Eh and the geometry within 1e-5 Å of the plain job's
(`environment_carried_scf_jobs.rs`). What it saves is the iterations between
the guess and the neighbourhood of the solution, and it is largest where the
guess is poor: ferrocene at PBE0+D3(BJ)/def2-SVP in C-PCM converges from the
superposition of atomic densities in 28 iterations, the last eighteen under
the second-order solver (16 s on 12 threads), and from the cycle before in
2 s.

## Automatic-differentiation gradient proof

*Added 2026-09-10.*

The Rust API `qemicore_scf::grad::autodiff::gradient(ctx, mol, basis)` computes
a closed-shell RHF nuclear gradient with the native integral value kernels
instantiated at forward-mode dual numbers. It runs a tight zero-field native
RHF reference from the core-Hamiltonian guess, then makes one dual pass per Cartesian coordinate. The CLI and
workflow continue to use the existing analytic gradient.

This differentiates the stationary Lagrangian `L = E(P,R) − W:S(R)`, holding
the converged density and energy-weighted density fixed. Stationarity removes
orbital-rotation response from the first energy derivative; the overlap term
retains Pulay response. The Lagrangian's **derivative** equals the energy
derivative, but its **value** is not the energy. It does not differentiate SCF
iterations, return orbital response, or provide higher derivatives.

The proof path accepts at most 32 atoms and 32 AOs, s/p/d shells with at most
12 primitives each, and reserves 16 MiB of kernel scratch. It refuses mismatched
basis centres and overlap-projected references. A smooth stationary branch is
assumed; stability and continuity through root/rank changes are not certified.
The contraction is unscreened, while its SCF reference retains the native
`1e-12` Schwarz threshold. Tests compare water/STO-3G against the analytic
gradient (`1e-8` Ha/Bohr gate) and reconverged central differences (`1e-6`),
and hold the full gradient bitwise equal at 1/2/4 threads. No external chemistry
engine or runtime data download is required.

## Internal-coordinate optimization jobs

The job-level keys of the internal-coordinate RFO/BFGS driver, which is
described under
[Internal-coordinate machinery](#internal-coordinate-machinery-rust-api).

### Selecting the internal driver

*Added 2026-09-16.*

Normal jobs and the CLI can select this driver explicitly:

```json
{"mol":{"geom":"H 0 0 -0.45\nH 0 0 0.45"},
 "method":{"method":"RHF","basis":"STO-3G"},
 "task":{"prop":"optimize"},
 "engine":{"opt":{"coordinates":"internal","bonds":[[1,2]]}}}
```

The graph uses **1-based input atom indices**. Undirected edges are sorted and
deduplicated before hashing; absent coordinates or explicit `"cartesian"` keep
the old identity. No connectivity is inferred. Only standalone minimizations,
optionally with scalar holds, at a fixed molecular level are supported, without accuracy targets,
time budgets or basis ladders. Saddle searches and IRC/NEB endpoint coordinate
selection are refused. Electronic gradients retain the existing method-specific
analytic/finite-difference dispatch and its limitations.

Planning validates the starting primitive rank and adds 8 MiB optimizer workspace,
native reference/response headroom and any XC grid storage to the existing
electronic/property plan. Execution and warm-cache lookup both check the
caller's memory and cancellation. `opt.internal` records the algorithm, canonical
graph, primitive count, fixed rank, actual energy/gradient calls and accepted
back-transform corrections. No artificial displacement or uncertainty certificate
is added. Cache freshness checks structure and consistency; full cache verification
still recomputes the scientific result. A cycle limit produces a failed result
with the evaluated final geometry and gradient for an explicit restart.

### Fragment completion for disconnected graphs

For a deliberately disconnected input graph, opt in to
`engine.opt.fragment_completion = "distance"`. An explicit `bonds: []` treats
every atom as a separate fragment; it is refused without that opt-in. The native
`qemicore_opt::internal::fragments::complete(ctx, mol, bonds)` API uses zero-based
indices and returns the coordinates, input fragments, added links and starting
rank. Jobs/report metadata use 1-based indices throughout.

Completion orders cross-fragment atom pairs by squared separation, then atom
indices. It first adds admissible links joining different components. If needed,
it adds further interfragment links to span all non-rigid motion, including
out-of-plane motion missing from a planar initial tree. Each tentative graph
generates ordinary stretches, bends and torsions; singular or oversized candidates
are skipped. Memory, cancellation and numerical failures are never skipped.
The original graph must itself have valid primitives. Construction requires at
most the existing 3 MiB linearization allowance, 32 atoms and 512 primitives.

`opt.internal.fragment_completion` records the versioned selection policy,
original fragments (including isolated atoms), and separate numerical links.
These are **not chemical bond assignments**. No atom connectivity is inferred
for electronic calculations or other properties. Links and the coordinate chart
are fixed at the starting geometry and do not switch when neighbours exchange.
Cache validation reconstructs the starting links, not links at the final geometry.
Omitted/`"none"` completion preserves old identities; opting in is a distinct job.

This is a distance-ordered, rank-checked numerical policy, not TRIC rotations, a
minimum-link guarantee, a chemical bonding model or a speed/accuracy claim.
Linear or other singular layouts may still be refused. It does not repair an
incomplete coordinate set within an already-connected input fragment, reset a
chart, or silently fall back to Cartesians.

Combine `fragment_completion = "distance"` with `linear_bends = "framed"` to
admit bounded near-linear layouts using the physical-coverage test and fixed
linear frames. The native equivalent is `fragments::complete_with_linear_bends`.
This uses a separately versioned completion policy; each candidate graph selects
its frames, and only the final selected chart is retained for optimization.
Singular frames and insufficient physical coverage are still refused. Links
remain separate numerical coordinates, not chemical bond assignments.

### Framed linear bends

*Added 2026-09-16.*

The default `Coordinates::from_bonds`, ordinary internal-coordinate jobs and
their identities are unchanged. JobSpec/CLI selects this route with
`engine.opt.linear_bends = "framed"`, together with `coordinates = "internal"`.
Omitted or `"none"` preserves scalar behavior and existing canonical identities;
`"framed"` has a distinct identity. Input mode names are case-insensitive.
JobSpec internal constraints and opt-in periodic chart resets are supported as
described below.

The additive result block `opt.internal.linear_bends` carries the frame-policy
version, the full initial primitive list, and initial/final physical and
rotational-gauge dimensions. It is present whenever the framed route is requested,
even when no angle needs replacement. Primitive `atoms` are 1-based; `axis` uses
x=0/y=1/z=2 and `component` is 0 or 1. Cache checks reconstruct those definitions
from the **starting** geometry and reuse the same chart at the returned geometry;
they do not reclassify angles or reselect references/chords at the final geometry.
Missing or altered frame metadata is stale. Full audit separately recomputes the
scientific result. Planning, warm-cache memory admission and cancellation apply
to this mode just as they do to scalar internal optimization.

### Constraints

*Added 2026-09-17.*

Ordinary jobs and the CLI combine `engine.opt.coordinates = "internal"` with
the existing `engine.opt.constraints`. Input atoms are **1-based**, bond targets
are in **Ångström**, and angles/torsions are in **degrees**. An omitted target
holds the input value and is materialized into the canonical job identity:

```json
"opt": {
  "coordinates": "internal",
  "bonds": [[1, 2], [1, 3]],
  "constraints": [{"kind": "bond", "atoms": [1, 2], "value": 1.05}]
}
```

Constraints may be combined with framed linear bends and distance fragment
completion. Frames and numerical links are still selected at the original input
geometry, before initial feasibility corrections. Planning validates feasibility
and independent rank without electronic callbacks. The callback-free native
`optimizer::feasible_start` exposes that same correction and its count;
`optimizer::constrained_modes` validates an attained geometry in the original
chart and reproduces the analytic held-force projector. Both honor the 8 MiB
optimizer workspace admission, cancellation and live reservations.

`opt.internal.constraints` records the versioned analytic-held policy, held
rank and `initial_corrections`. The outer optimizer algorithm is separately
versioned for constrained jobs. `opt.constraints` retains the existing target
and attained-value fields. `opt.initial_energy` is the energy of the **feasible
start**, not necessarily the uncorrected input. Initial corrections are not
optimization cycles, energy evaluations or accepted step corrections. A fully
held job can therefore have one energy/gradient evaluation and zero cycles.
The reported gradient stays raw and can contain nonzero reaction forces even
when the projected convergence measures vanish.

Warm-cache admission reconstructs the original chart and feasible start,
validates held provenance and final targets, and uses analytic rows for exact
projected-force checks. A zero-cycle geometry must match the feasible start,
not the uncorrected input. These structural checks do not certify electronic
values; full native cache audit recomputes the scientific fields.

This remains standalone, fixed-level molecular minimization. No saddle,
nested endpoint, accuracy-target, time-budget or basis-ladder dispatch is added.
Periodic chart resets are opt-in as described below; Cartesian constrained jobs are unchanged.
`verify` retains the existing full physical Hessian diagnostic, not a constrained
Lagrangian-Hessian or constrained-minimum certificate.

### Periodic chart resets

*Added 2026-09-17.*

Set `engine.opt.reset_interval` to an integer from 1 through 10000 alongside
`coordinates = "internal"`. The value is an accepted-cycle interval, not a new
cycle limit. Omitted or null retains the existing fixed-chart driver and job
identity; zero is invalid. This control is limited to standalone molecular
minimization, with the same native methods and scalar holds as fixed-chart jobs.

For example, add `"reset_interval": 1` to the internal-optimization request above.
The original explicit bonds and initially selected numerical fragment links
remain fixed. Each reset rebuilds graph primitives at the evaluated geometry
and re-delocalizes the chart. With `linear_bends = "framed"`, the existing native
near-linear policy deterministically reselects references and axes there.
This is periodic reselection, not bond perception or a singular-source rescue:
the source chart must still be valid when the interval is reached. No reset
occurs at convergence, a stationary start or the final allowed cycle.

The additive `opt.internal.chart_resets` block records the versioned selector,
interval, initial rank/primitive count, evaluated checkpoint geometries in Bohr,
cycle/rank/count transitions and final primitive definitions. Parent rank and
primitive count describe the final chart; `linear_bends.coordinates` still
describes the initial one. Reports and capabilities expose this distinction.

Warm-cache freshness reconstructs each chart from its recorded checkpoint and
the unchanged initial links, validates held feasibility and source/target
coverage, and uses the final chart for final projected-force checks. It never
selects frames merely from the final geometry. These structural checks are not
a certificate of the stored trajectory; full native cache audit recomputes and
compares all scientific fields, including the complete reset history.

Workflow admission adds a bounded **20 MiB** checkpoint allowance to the native
**26 MiB**, plus existing electronic workspace. The trace allowance covers two
copies of the maximum checkpoint history during result assembly; returned
workflow results remain admission-only. Native callbacks run with 35 MiB live
including that trace reservation. Exact-budget, live-reservation and cancelled
warm requests obey the same admission rules as cold execution. No external
engine, data download, new dependency or script is required.

## Internal-coordinate machinery (Rust API)

### Redundant internal coordinates

*Added 2026-09-16.*

The standalone Rust API `qemicore_opt::internal` provides coordinate machinery;
by itself it does **not** change geometry-optimization jobs or the Cartesian RFO
driver (jobs opt in with `engine.opt.coordinates = "internal"`).
Build a fixed list with `Coordinates::new(ctx, molecule, primitives)`, or call
`Coordinates::from_bonds(ctx, molecule, bonds)` to generate stretches, adjacent
bends and four-distinct-atom torsions. Indices are zero-based. Bonds must be
supplied explicitly; no connectivity or chemical bond order is inferred.
Reversed/duplicate edges are canonicalized and ring redundancy is retained.

`coordinates.linearize(ctx, molecule)` returns values, the analytic Wilson
matrix `B = dq/dx`, its pseudoinverse and the retained rank. Rows follow
`coordinates.primitives()`; columns are atom-major x/y/z. Values use Bohr and
radians without extra weighting. Forward-mode dual arithmetic differentiates
the primitive value functions; it does not difference displaced geometries.
The squared-singular-value cutoff is `1e-10` times the largest eigenvalue of
the normalized `BᵀB`. `missing_degrees()` reports non-rigid Cartesian directions
the set does not span; zero certifies local rank only, not global suitability.

`internal_step` and `cartesian_step` apply `B` and `B⁺`; `internal_gradient`
and `cartesian_gradient` apply `(B⁺)ᵀ` and `Bᵀ`. A projected linear step can
discard an inconsistent redundant component. In contrast,
`coordinates.back_transform(ctx, start, target, settings)` accepts absolute
primitive targets and checks **every** residual. It returns actual geometry,
values, rank, iteration count and maximum residual only on success. Torsions
use the nearest periodic image, including across ±π; they do not encode turns.
Defaults are residual tolerance `1e-9` Bohr/radians, 50 corrections, Cartesian
correction norm at most 0.3 Bohr, and at most 16 backtracks per correction.
Targets are not silently projected onto a different attainable geometry.

The dense domain is at most 32 atoms and 512 primitives. A linearization reserves
3 MiB at peak and retains 1 MiB until dropped. Back-transformation needs 4 MiB
with no other live frames, retaining 1 MiB with the result. Other retained frames
are additional. Errors/cancellation release reservations. Coordinate lists
retain the original element order. Nonfinite/singular geometries, linear bends,
undefined torsions, changing rank, incompatible targets and stalled solves
are refused. Disconnected or incomplete graphs remain explicit, not completed
by silently adding coordinates. Explicit opt-in numerical fragment completion
(with the job keys above) and frame-aware linear-bend graph construction (below)
are described separately. The default
scalar graph still refuses linear angles; the constrained internal driver below
holds explicitly supplied independent scalar targets.
The separate internal-space RFO/BFGS API is described below. No external
resource or chemistry runtime is required.

### Linear-bend coordinates

*Added 2026-09-16.*

`qemicore_opt::internal::linear_bend::Pair::new(ctx, molecule, [a,b,c])`
defines two signed transverse bend components for an obtuse angle at `b`,
including exactly 180 degrees. Indices are zero-based; `with_axis` accepts an
explicit Cartesian reference direction. With outward unit bonds `u` and `v`,
unit endpoint chord `t`, and fixed normalized reference `e`, the transverse
axes are `e1 = normalize(t × e)` and `e2 = t × e1`. The components are
`q = [(u+v)·e1, (u+v)·e2]`. They are dimensionless displacements, not angles
in radians. For equal bonds, their norm is `2 sin((π−θ)/2)`.
This is the transverse linear-angle coordinate family also described in the
[geomeTRIC reference implementation](https://github.com/leeping/geomeTRIC/blob/master/geometric/internal.py);
Qemicore evaluates it natively without that package or a Python runtime.

`values` returns the pair; `evaluate` also returns the moving axes and two
analytic Wilson rows in `[component][participating atom][x/y/z]` order.
`hessians` returns `[component][i][j]` analytic Cartesian second derivatives,
where `i,j` flatten the three participating atoms. Forward and nested-forward
automatic differentiation include the geometry dependence of both transverse
axes. No finite differences or post-hoc Hessian symmetrization are used.
Other atoms have zero derivatives. The fixed-size derivative arrays require no
dense heap workspace; cancellation is checked during derivative construction.

The domain is 3–32 atoms, three distinct valid indices, bond/chord lengths at
least `1e-8` Bohr, an angle strictly greater than 90 degrees, and reference/chord
sine at least `1e-6`. Original atom order and finite positions are rechecked.
The default reference is the Cartesian axis least parallel to the initial
chord, with x/y/z tie order. The reference stays fixed; approaching its singular
direction fails instead of silently changing the coordinate definition.

These components carry a **frame**, unlike ordinary scalar angles. Rotating
the explicit reference together with the molecule gives componentwise
covariance. Keeping a laboratory reference fixed preserves the bend norm but
can change the individual components under molecular rotation. At exact
linearity the two bend rows and two bond rows span the four non-rigid degrees
of a triatomic; a bent triatomic has only three shape degrees. The opt-in native
graph and optimizer integration below handles the physical/gauge distinction
explicitly. Ordinary jobs select it through `engine.opt.linear_bends = "framed"`.

### Frame-aware linear-coordinate graphs

*Added 2026-09-16.*

`Coordinates::from_bonds_with_linear_bends(ctx, molecule, bonds)` is a separate
native graph constructor. It replaces angles initially at least 170 degrees
with two transverse components and omits torsions incident to those angles.
It selects a fourth-atom molecular reference in the same input fragment when
its transverse sine is at least 0.1, preferring the largest sine and then the
lowest atom index. The reference direction runs from the bend vertex to that
atom; derivatives include this moving reference. Those components are scalar
invariants under rigid motion.

If no such reference exists, the constructor uses the least-parallel fixed
Cartesian reference axis and adds three unit-direction components of the input
fragment's longest atom-pair chord (distance ties use atom indices). The chord
is an **orientation coordinate, not a chemical bond**. Its three components
are redundant and carry two orientation degrees; bend components can carry
another as a linear molecule bends. These explicit rotational coordinates
keep the raw chart usable through linear/nonlinear physical-rank transitions.
They are not physical vibrational modes and are not TRIC fragment rotations.

References, angle classification, omitted torsions and orientation chords stay
fixed at the starting geometry. Bounds remain 32 atoms and 512 raw/final
generated primitives, with the existing 3 MiB linearization, 4 MiB full-target
back-transformation and 8 MiB optimizer allowances. No bond perception, automatic
fragment connection, chart reset or Cartesian fallback is introduced. Linear
pairs must stay obtuse; singular frames and losses of raw chart rank fail.

For framed coordinates, `linearize` checks the containment of the full non-rigid
Cartesian subspace in the represented row space. With rigid-motion-removing
projector `P`, it forms `R = (I−B⁺B)P`; eigenvalues of `RᵀR` above `1e-14` count
unresolved physical directions. Adding rotational rows cannot conceal a missing
bend. `rank()` counts raw represented directions; `non_rigid_degrees()` reports
the current physical dimension; `rotational_gauge()` gives their excess when
coverage is complete. The ordinary scalar path retains its original rank rule.

The same native `optimizer::run` accepts these coordinates. It checks complete
physical coverage at every frame while retaining the raw chart and its true
geometry-dependent Jacobian. BFGS updates remain in one fixed chart; it does not
pretend a linear molecule has only `3N−6` physical directions. Convergence still
uses projected Cartesian forces and attained Cartesian displacements. The
additive native result `frame_dimensions` reports the initial/final physical and
rotational-gauge counts; `coordinate_rank` includes both. Extra orientation can
consume trust/displacement steps, so no cycle-count advantage is promised.
The returned energy residue remains a local numerical heuristic.

### RFO/BFGS in internal coordinates

*Added 2026-09-16.*

`qemicore_opt::internal::optimizer::run(ctx, start, coordinates, settings,
energy_gradient)` is an opt-in Rust minimizer. It accepts the existing
`rfo::Settings` and the same energy/Cartesian-gradient closure as the Cartesian
driver. The closure must represent a smooth rigid-body-invariant surface and
rebuild all geometry-dependent data. No external optimizer is invoked.

The initial primitive Wilson matrix defines fixed independent delocalized
coordinates. Their coefficients remain fixed, but their derivatives and
pseudoinverse are rebuilt at every geometry. RFO and BFGS operate in this fixed
chart, learning from the actual achieved internal step and transformed-gradient
change. The chart back-transform checks its independent target, not a generally
incompatible vector of redundant primitive targets. This is distinct from the
strict full-target `Coordinates::back_transform` API, whose contract is unchanged.
The initial Hessian uses numerical stretch/bend/torsion preconditioners
0.45/0.15/0.05, not calibrated physical force constants.

Only trials whose actual Cartesian displacement norm fits the trust radius
reach the energy callback. Uphill energy trials are backtracked, never forced
into acceptance at a retry limit. Accepted cycles carry Cartesian forces and
displacements; all four existing convergence criteria must hold. A stationary
start can return after one evaluation and zero cycles. The returned wrapper
contains `result` (the existing `rfo::Optimized` shape), `coordinate_rank`,
actual `evaluations` including rejected energy trials, and `accepted_corrections`
(back-transform corrections in accepted steps only). A cycle-limited result is
nonconverged, retains its last evaluated geometry/gradient and has a NaN energy
residue. A converged residue is a local BFGS heuristic, not a certified bound.

The bounded domain is 32 atoms, 512 explicit primitives and at most 10000 cycles.
The set must span all non-rigid Cartesian degrees throughout the path. Chart
rank changes and undefined primitives fail or cause a shorter trial, not a
hidden Cartesian fallback. Optimizer-only peak admission is 8 MiB, with 5 MiB
reserved during callbacks plus their own required workspace; the returned result
retains 1 MiB until dropped. Cancellation, malformed/nonfinite callback output,
failed back-transformation and exhausted backtracking propagate errors and
release memory. The separate frame-aware constructor above supports bounded
native linear-bend optimization. The constrained native entry point is described
below, and its JobSpec dispatch with the job keys above; the reset driver follows below. Existing
Cartesian optimization jobs and their identities are unchanged.

### Constrained optimization

*Added 2026-09-17.*

`internal::optimizer::run_constrained(ctx, start, coordinates, settings,
constraints, energy_gradient)` accepts the existing `Constraints` type with
scalar bond, angle and dihedral targets. A constraint need not occur in the
supplied graph. Analytic derivatives use the same primitive value conventions;
targets use Bohr/radians and native atom indices are zero-based. Independent
constraint rows are required throughout the path; even consistent duplicate
rows are explicitly refused. Undefined scalar angles/torsions remain errors.

The fixed chart is constructed from the supplied starting geometry. Initial
Newton corrections make the held targets feasible **before** the first energy
callback, and can increase the energy. For chart inverse `J⁺` and held Cartesian
Wilson rows `C`, the internal constraint Jacobian is `A = C J⁺`. An orthonormal
null basis `Z` gives the free coordinates for the RFO step. Back-transformation
jointly solves `Z₀ᵀ(s(x)−s(x₀)) = Z₀ᵀd` and `c(x) = target`, with the tangent
basis fixed for each trial fit. It does not first take an unconstrained step
and then discard the requested free displacement to repair the targets.

BFGS differences the projected Lagrangian gradients `Z Zᵀ g_s` in the same
fixed ambient chart. The free subspace is rebuilt at every geometry; no arbitrary
moving-basis Hessian reuse occurs. After initial feasibility, accepted steps
remain non-increasing in energy and obey the actual Cartesian trust radius,
including nonlinear corrections. Convergence removes rigid and held-coordinate
forces, while the result retains the **raw** Cartesian gradient and evaluated
geometry. The energy residue is a free-subspace local heuristic, not a physical
accuracy bound or minimum-Hessian certificate.

The chart-fit residual tolerance is not a cutoff for discarding small requested
motion: a nonzero chart/free displacement attempts at least one correction.
Only when current projected forces and the full proposed Cartesian correction
already meet all four thresholds may a sub-fit-tolerance request become an
explicit zero request. That point is freshly evaluated and must still satisfy
the recorded force/displacement checks. On these strict entry points, energy
acceptance remains non-increasing; no energy-noise allowance or force-threshold
relaxation is added.
Fixed, framed, constrained and recharted ordinary-job algorithm tags are v2;
cached v1 trajectories are recomputed. The native optimizer suite and all 50
selected molecular/workflow cases pass with this small-motion correction; the
original rough-reference scan also passes its full fresh-curvature audit.

#### Numerical-resolution recovery

Numerical-resolution recovery is a **separate, explicit opt-in** native API:
`internal::optimizer::resolution::run`. Supply ordinary optimization settings,
constraints (possibly empty), and a `resolution::Settings` with positive finite
`energy_tolerance: Energy`, `force_ratio` strictly between zero and one, and
`maximum_steps` within the optimization cycle limit. There is no implicit default.
An uphill trial must fit that energy window, its attained-step quadratic model
must predict descent within the same window, and both fresh projected maximum
and RMS forces must fall by the declared factor. Existing force/displacement,
held-target, callback and trust gates are unchanged. Exhausting the count does
not force acceptance. `Optimized::resolution` retains the policy and observed
uphill count, cumulative increase and maximum increase; strict paths return `None`.
This is not a rigorous callback-error bound or physical accuracy certificate,
and observed recovery energies need not be monotone. Reset and ordinary-job
drivers do not enable it. Native policy/resource/cancellation regressions and
all 19 rough-seeded RHF points pass with explicit recovery at 1e-12 SCF
convergence. The independently replayed strict path retains its energy-resolution
refusal; these bounded results are not universal convergence guarantees.

`thermo::rotor::scan::relaxed::run_with_resolution` accepts `ResolvedSettings`
containing the unchanged relaxation settings and the explicit recovery policy.
Each point has its own count; the scan and per-point optimization records retain
the selected policy/evidence. The final independent energy/force audit remains
mandatory. Existing `scan::relaxed::run` remains strict. No external runtime is
required and no global-basin, continuous-branch or electronic-accuracy claim is
inferred from successful recovery.

#### Result metadata and bounds

`constraint_rank` and `initial_constraint_corrections` accompany the existing
native result metadata. The free chart dimension is `coordinate_rank −
constraint_rank`; the frame's physical/gauge counts still describe the full
unconstrained coordinate space. Fully held stationary starts can finish with one
callback and no optimization cycles. Empty constraints use the unchanged
unconstrained path. The existing 32-atom/512-primitive/10000-cycle bounds and
8 MiB optimizer admission apply; held rows are bounded by `3N`, fitting allows
50 corrections, and callbacks retain the existing 5 MiB optimizer reservations.
Cancellation, rank loss, unreachable targets, fitting failures and callback
errors propagate and release storage. Cycle-limited results retain a feasible,
evaluated restart geometry with an unestimated residue.

### Analytic coordinate curvature and Hessian transport

*Added 2026-09-17.*

`qemicore_opt::internal::second_order` supplies native, callback-free second-order
representation changes. It is a prerequisite for correctly transporting a local
model across chart changes, not a chart-reset policy. Every scalar primitive,
referenced/axial bend and orientation component now has analytic mixed Cartesian
derivatives through the existing nested-forward scalar. Moving molecular
reference atoms and moving transverse axes are differentiated too. Wrapped
torsions differentiate their local continuous branch, not a jump by `2π`.

For the primitive Wilson matrix `B` and coefficients `g_q`, define
`K(g_q) = Σ_i (g_q)_i ∇²_x q_i`. The APIs implement:

- `curvature(ctx, coordinates, molecule, weights)`: stream `K(weights)`, including
  for an incomplete held-coordinate list. Weights remain constant.
- `to_cartesian(ctx, coordinates, molecule, g_q, H_q)`:
  `g_x = Bᵀ g_q`, `H_x = Bᵀ H_q B + K(g_q)`.
- `to_internal(ctx, coordinates, molecule, g_x, H_x)`:
  `g_q = (B⁺)ᵀ g_x`, `H_q = (B⁺)ᵀ [H_x − K(g_q)] B⁺`.
- `transport(ctx, molecule, source, target, g_source, H_source)`: apply the
  forward and inverse transformations at the **same Cartesian geometry**.

The curvature term must be retained away from stationarity. These are the
standard nonlinear chain-rule forms, also documented in the primary
[geomeTRIC Hessian-transform implementation](https://github.com/leeping/geomeTRIC/blob/master/geometric/internal.py).
Qemicore uses its own native derivatives, rank policy and bounded storage, not
that engine or a runtime dependency.

Inverse mapping of redundant coordinates is not unique. The API chooses the
minimum-norm primitive gradient and projects the Hessian through `B⁺`; a round
trip guarantees the represented Cartesian tangent-space Hessian, not arbitrary
discarded rigid/gauge blocks. Forward mapping retains supplied redundant
normal-gradient coefficients: their Cartesian gradient can vanish while their
coordinate-curvature contribution is nonzero. Both Hessian-transform endpoints
must span all physical directions. A Cartesian gradient outside the represented
space by more than `1e-8 × max(1, max_abs(g_x))` is refused; the accepted maximum
reconstruction defect is reported. Input Hessians must be finite, correctly
sized and symmetric within `1e-12 × max(1, max_abs(H))`. Outputs are not silently
symmetrized or claimed to be exact physical Hessians.

The same formulas apply to one scalar Lagrangian `L = E − Σ λ_a c_a` with fixed
supplied multipliers. Curvature weights can describe those held coordinates.
The API does **not** infer or change multipliers, transfer a projected BFGS
history across changing multipliers, select new frames, fix singular source
charts, or schedule optimizer resets. The separate reset driver below supplies
energy-Hessian transport, fresh held multipliers and periodic selection.
Changing primitive graphs/frames explicitly is distinct from the default
fixed-chart optimizer, whose behavior and job identities are unchanged.

Bounds remain 32 atoms and 512 primitives. Curvature uses a retained 1 MiB
allowance and never materializes the full primitive-by-Cartesian Hessian tensor.
Each transform admits 8 MiB including its retained 3 MiB output; transport
admits 11 MiB because its first transform remains live while constructing the
second. On return, only the target's 3 MiB remains. Caller-held reservations are
additional. Cancellation and validation/arithmetic failures release workspace.
No finite-difference derivative, electronic callback, external resource or new
dependency is introduced.

### Chart resets

*Added 2026-09-17.*

`internal::optimizer::reset::run` is an opt-in native minimizer with a required
positive accepted-cycle interval and a coordinate-selection callback. At each
interval, unless the run has converged or reached its cycle limit, the selector
receives the current evaluated molecule and old coordinates. Returning their
clone re-delocalizes the same primitive set; returning newly constructed
coordinates changes the graph, redundancy or explicit reference frames. No
energy callback or geometric displacement is needed for a reset. Source and
target must both be valid and span the physical subspace at that geometry;
schedule replacement before the source becomes singular. This is an explicit
policy, not automatic bond perception, a singular-chart rescue or a Cartesian
fallback. JobSpec/CLI offers the bounded fixed-link policy described above
under "Periodic chart resets".

Between resets, BFGS learns the **scalar energy Hessian**, using raw chart-energy
gradient differences. At a reset, `s = Uᵀq` lifts the model as `g_q = U g_s` and
`H_q = U H_s Uᵀ`; the native second-order forward and inverse transformations
include both gradient-curvature terms before reduction into the new chart.
The stored model is not legacy fixed-chart projected-gradient BFGS history.

With analytic held Cartesian rows `C` and chart inverse `B_s⁺`, each constrained
step computes `A = C B_s⁺` and fresh least-squares multipliers
`λ = (A⁺)ᵀ g_E`. Its RFO model is
`H_L = H_E − (B_s⁺)ᵀ [Σ λ_a ∇²_x c_a − K(U Aᵀλ)] B_s⁺`.
This is the scalar Lagrangian curvature at fixed current multipliers; subsequent
steps/charts refit them. Keeping energy history separate from exact held
curvature avoids differentiating changing projections as a scalar Hessian.
The same coupled free/held fit, feasible-start checks, actual Cartesian trust
limit, downhill acceptance and raw-gradient reporting are retained.

The bounded native API admits **26 MiB**, including two retained 1 MiB result
reservations. The 13 MiB work allowance and those outputs leave 15 MiB live
during either caller callback; callback-owned workspace is additional. At peak,
a 3 MiB Cartesian transform remains live during an 8 MiB inverse transform.
Bounds remain 32 atoms, 512 primitives per chart and 10000 accepted cycles.
`Recharted` returns the evaluated optimizer result, reset cycle/rank/row-count
records and final coordinate definitions. Its `coordinate_rank` is the final
rank, not a promise of constant rank. The caller owns full selector policy and
selection provenance. No reset is recorded at an unevaluated trial, stationary
start or final cycle. A cycle limit remains explicitly nonconverged/restartable.
No minimum-character certificate or production-speed improvement is claimed.

## Model-surface geometry optimization

*Added 2026-09-11.*

`qemicore_workflow::model::Surface::new(ctx, initial, basis, sites, quadrature)`
captures an owned, immutable basis/model definition. It validates the initial
native domain and positive equal valence occupations using a zero-seed
fixed-mesh assembly; the constructor does not solve SCF or certify derivatives.
`surface.evaluate(ctx, geometry)` supplies the full native model gradient and
its reference. It preserves shell ordering, normalized coefficients, exponents
and pure/Cartesian conventions, moving only the atom-attached centres. A custom
basis name is descriptive: no library lookup or external data access occurs.

`surface.optimize(ctx, start, qemicore_opt::Settings::default(), constraints)`
uses the existing RFO/BFGS optimizer. The last argument is a slice of
`qemicore_opt::Constraint`, with zero-based atom indices and targets in Bohr
or radians. Constraints are validated against this start and enforced before
the first evaluation. Every trial geometry gets a fresh co-moving basis,
full gradient and tight model SCF using the same configured quadrature orders.
The underlying fixed radial scale depends on the unchanged basis/model
exponents, not on optimizer geometry or available resources.

The result is `ModelOptimization { optimization, final_state }`. The first
field is the ordinary optimizer outcome, including accepted cycles and the
geometry reached. **Always inspect `optimization.converged`:** a cycle ceiling
returns `false` and retains the reached geometry for restart. The second field
is a freshly computed `ModelGradient` at that geometry; its energy and every
gradient component must match the optimizer's final values bitwise. A
converged SCF does not imply a converged geometry. Constraint-projected force
criteria can be satisfied while the raw force retained in `final_state` is
nonzero, since that is the force the constraint holds against.

Atom identities/order, charge and multiplicity cannot change within a surface.
Leaving the bounded integral domain or failing refinement, overlap-rank, SCF,
numeric, constraint, cancellation or memory checks aborts with a structured
error, not a partial successful optimization. No fallback relaxes tolerances.
The adapter caps accepted cycles at 256 and constraints at `3N`; a 4 MiB
optimizer reservation plus temporary 1 MiB surface and gradient workspaces
fits the bounded layout in a 48 MiB context. Reservations release on errors.

This adapter is separate from physical `JobSpec` execution and store/cache
interfaces. The model-only JSON wrapper (`model-run`, in
[Effective core potentials](14-ecp.md)) adds no physical parameter set,
wider element coverage or physical accuracy claim. Its model and optimization residuals are
heuristic diagnostics; neither stationary-branch continuity nor a physical
minimum is certified, and no Hessian/frequency/stability check is performed.
