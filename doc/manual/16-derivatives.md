# Derivatives and the differentiable core

This chapter covers nuclear derivatives of the energy and what is built on
them: which gradients are analytic (`task.prop = "gradient"`), harmonic
frequencies and normal modes (`task.prop = "frequencies"`), the opt-in
analytic Hessian (`engine.hessian_response`), infrared and Raman intensities,
isotope masses and mixtures, thermochemistry and its hindered-rotor
replacements (`engine.thermo`), anharmonic levels (`engine.anharmonic`) and
MD infrared spectra. The second half documents the differentiable core: the
dual-number scalars of `qemicore_tensor::dual` and the Rust response and
Hessian building blocks in `qemicore-scf`, `qemicore-dft`, `qemicore-ints`
and `qemicore-workflow` that the analytic routes are assembled from.

Read "Gradients" and "Frequencies and normal modes" first; the job-level
sections come before the library sections throughout. Numerical gradients and
internal-coordinate optimisation are in
[Geometry optimization](15-geometry-optimization.md), derivatives on
effective-core-potential references in [Effective core potentials](14-ecp.md),
and the functionals and grids the DFT gradient differentiates in
[Density-functional theory](13-dft.md).

**Contents**

- [Gradients](#gradients)
  - [Which gradients are analytic](#which-gradients-are-analytic)
  - [The exact DFT gradient and its grid response](#the-exact-dft-gradient-and-its-grid-response)
  - [Memory held and planned by analytic gradients](#memory-held-and-planned-by-analytic-gradients)
  - [Finite differences on a radical with a GGA](#finite-differences-on-a-radical-with-a-gga)
  - [ROHF analytic gradients](#rohf-analytic-gradients)
- [Frequencies and normal modes](#frequencies-and-normal-modes)
  - [Normal-mode vectors](#normal-mode-vectors)
  - [Explicit isotope masses](#explicit-isotope-masses)
  - [Named-isotope masses](#named-isotope-masses)
  - [Nuclear-Hessian controls (`engine.hessian`)](#nuclear-hessian-controls-enginehessian)
- [Analytic frequencies](#analytic-frequencies)
  - [Requesting an analytic Hessian (`engine.hessian_response`)](#requesting-an-analytic-hessian-enginehessian_response)
  - [Kohn–Sham analytic frequencies](#kohnsham-analytic-frequencies)
  - [The `freq_analytic` result, spectroscopy and cache](#the-freq_analytic-result-spectroscopy-and-cache)
- [Infrared and Raman intensities](#infrared-and-raman-intensities)
  - [Finite-difference infrared intensities (`engine.ir_step`)](#finite-difference-infrared-intensities-engineir_step)
  - [Analytic infrared intensities (`engine.ir_response`)](#analytic-infrared-intensities-engineir_response)
  - [Static Raman activities (`engine.raman_step`)](#static-raman-activities-engineraman_step)
  - [Finite-field Raman response (`engine.raman_field`)](#finite-field-raman-response-engineraman_field)
  - [Laser-dependent Raman cross sections (`engine.raman_intensity`)](#laser-dependent-raman-cross-sections-engineraman_intensity)
- [Isotope mixtures](#isotope-mixtures)
  - [Isotope-mixture infrared spectra (`engine.isotope_spectrum`)](#isotope-mixture-infrared-spectra-engineisotope_spectrum)
  - [Isotope-mixture thermochemistry](#isotope-mixture-thermochemistry)
  - [Isotope-mixture Raman](#isotope-mixture-raman)
- [Thermochemistry controls](#thermochemistry-controls)
  - [Frequency scaling](#frequency-scaling)
  - [Independent zero-point-energy scaling](#independent-zero-point-energy-scaling)
  - [Independent thermal-energy and entropy scaling](#independent-thermal-energy-and-entropy-scaling)
  - [Extended thermochemistry (`engine.thermo`)](#extended-thermochemistry-enginethermo)
- [Hindered-rotor jobs](#hindered-rotor-jobs)
  - [Supplied-potential rotors (`engine.thermo.rotors`)](#supplied-potential-rotors-enginethermorotors)
  - [Rigid scan-derived rotors (`engine.thermo.rotor_scans`)](#rigid-scan-derived-rotors-enginethermorotor_scans)
  - [Relaxed scan-derived rotors](#relaxed-scan-derived-rotors)
  - [Mode matching for scan jobs (`engine.thermo.rotor_matching`)](#mode-matching-for-scan-jobs-enginethermorotor_matching)
  - [Model-path mode matching](#model-path-mode-matching)
  - [Joint counting for scan jobs (`engine.thermo.rotor_counting`)](#joint-counting-for-scan-jobs-enginethermorotor_counting)
- [Hindered-rotor library](#hindered-rotor-library)
  - [Constant-inertia rotor model](#constant-inertia-rotor-model)
  - [Rotor cutoff refinement](#rotor-cutoff-refinement)
  - [Selected-mode replacement](#selected-mode-replacement)
  - [Rotor geometry and local inertia](#rotor-geometry-and-local-inertia)
  - [Rigid torsional scans and Fourier fitting](#rigid-torsional-scans-and-fourier-fitting)
  - [Relaxed torsional scans](#relaxed-torsional-scans)
  - [Local relaxed-path curvature and inertia](#local-relaxed-path-curvature-and-inertia)
  - [Scan-wide relaxed curvature and metric audit](#scan-wide-relaxed-curvature-and-metric-audit)
  - [Removed scan-grid refinement drivers](#removed-scan-grid-refinement-drivers)
  - [Variable-inertia quantization](#variable-inertia-quantization)
  - [Variable-inertia cutoff and thermal refinement](#variable-inertia-cutoff-and-thermal-refinement)
  - [Scan-derived variable-inertia models](#scan-derived-variable-inertia-models)
  - [Joint model-grid and spectrum refinement](#joint-model-grid-and-spectrum-refinement)
  - [Rotor-mode correspondence](#rotor-mode-correspondence)
  - [Axial rotor cyclic groups](#axial-rotor-cyclic-groups)
  - [Joint rigid-torsion counting](#joint-rigid-torsion-counting)
- [Anharmonic intensities, resonances, partitions and hybrid levels (`engine.anharmonic`)](#anharmonic-intensities-resonances-partitions-and-hybrid-levels-engineanharmonic)
- [MD infrared spectra (`task.md.dipoles`, `task.md.ir`)](#md-infrared-spectra-taskmddipoles-taskmdir)
- [MD: the SCF of each step started from the step before (`task.md.scf_start`)](#md-the-scf-of-each-step-started-from-the-step-before-taskmdscf_start)
- [MD: trajectory files and continuation](#md-trajectory-files-and-continuation)
- [MD: the force-error estimate, measured](#md-the-force-error-estimate-measured)
- [The gradient of a density-fitted reference](#the-gradient-of-a-density-fitted-reference)
- [MD: held against PySCF](#md-held-against-pyscf)
- [MD: where the sample starts (`task.md.equilibration`)](#md-where-the-sample-starts-taskmdequilibration)
- [MD: bonds to hydrogen held fixed (`task.md.constraints`)](#md-bonds-to-hydrogen-held-fixed-taskmdconstraints)
- [Static polarizability response route](#static-polarizability-response-route)
- [Saddle searches, verification and constraints](#saddle-searches-verification-and-constraints)
  - [Saddle searches](#saddle-searches)
  - [Hessian verification of a converged structure (`engine.opt.verify`)](#hessian-verification-of-a-converged-structure-engineoptverify)
  - [Constraints (`engine.opt.constraints`)](#constraints-engineoptconstraints)
- [Intrinsic reaction coordinate](#intrinsic-reaction-coordinate)
  - [Retained reaction paths](#retained-reaction-paths)
  - [The path step and its corrector](#the-path-step-and-its-corrector)
  - [Periodic Hessian recomputation](#periodic-hessian-recomputation)
  - [Retained path Hessians](#retained-path-hessians)
  - [Complete Hessian coverage](#complete-hessian-coverage)
  - [Endpoint refinement](#endpoint-refinement)
  - [Endpoint refinement verification](#endpoint-refinement-verification)
- [Nudged elastic band](#nudged-elastic-band)
  - [Initial path interpolation](#initial-path-interpolation)
  - [Endpoint preparation](#endpoint-preparation)
  - [Endpoint Hessian character](#endpoint-hessian-character)
  - [Geometric adaptive insertion](#geometric-adaptive-insertion)
  - [Energy-aware adaptive insertion](#energy-aware-adaptive-insertion)
  - [Image pruning](#image-pruning)
- [The differentiable core](#the-differentiable-core)
  - [Derivative-order certificates](#derivative-order-certificates)
  - [Differentiable spectral split](#differentiable-spectral-split)
- [Response and Hessian building blocks](#response-and-hessian-building-blocks)
  - [Supplied-Hamiltonian RHF and UHF response](#supplied-hamiltonian-rhf-and-uhf-response)
  - [Supplied-Hamiltonian Kohn–Sham response](#supplied-hamiltonian-kohnsham-response)
  - [Explicit exchange-correlation geometry response](#explicit-exchange-correlation-geometry-response)
  - [Hybrid integral derivative assembly](#hybrid-integral-derivative-assembly)
  - [Molecular Kohn–Sham first response](#molecular-kohnsham-first-response)
  - [Kohn–Sham dipole and Hessian adapter](#kohnsham-dipole-and-hessian-adapter)
  - [Molecular UHF first response](#molecular-uhf-first-response)
  - [Supplied-Hamiltonian ROHF response](#supplied-hamiltonian-rohf-response)
  - [Fixed-weight second-derivative contractions](#fixed-weight-second-derivative-contractions)
  - [Third basis-function derivatives and mixed Becke weights](#third-basis-function-derivatives-and-mixed-becke-weights)
  - [Mixed exchange-correlation energy response](#mixed-exchange-correlation-energy-response)
  - [Kohn–Sham analytic Hessian](#kohnsham-analytic-hessian)
  - [UHF analytic Hessian](#uhf-analytic-hessian)
  - [Molecular RHF first response](#molecular-rhf-first-response)
  - [Nuclear dipole response adapters](#nuclear-dipole-response-adapters)
  - [RHF analytic nuclear Hessian](#rhf-analytic-nuclear-hessian)

## Gradients

### Which gradients are analytic

`task.prop = "gradient"` dispatches by what can be assembled, and
`settings::uses_analytic_gradient` is the one rule both resolution and execution
ask. Analytic: Hartree–Fock restricted-closed-shell and unrestricted,
exact dense/direct ROHF with full-rank stationary shared orbitals, and
**every functional this build has** on the restricted/unrestricted references.
Finite differences: fitted ROHF and any job that states `task.step` (which is
then part of its identity). ROHF uses its own physical spin-Fock/shared-Pulay
assembly, not the unrestricted orbital-energy expression.

### The exact DFT gradient and its grid response

The DFT gradient is exact, and getting there took the piece production codes
usually neglect. Beyond the basis-function term there is the **grid response**:
the quadrature points are atom-centred and translate with their owner, and the
Becke weights depend on every nuclear position through the fuzzy-Voronoi
partition. That partition is written once over a `Real` trait and evaluated at
`f64` for the grid and at `Dual` for its derivative — the first port of the
differentiable core ([The differentiable core](#the-differentiable-core)) — so the weights are bit-identical to what they were
and their derivative is one seeded evaluation per nuclear coordinate.

What it is worth, on water/STO-3G/SVWN against a finite difference with the grid
rebuilt at every displacement:

| grid | basis term alone | with the grid response |
|---|---|---|
| coarse | 1.4e-4 | 1.4e-7 |
| medium | 7.7e-7 | 1.5e-7 |
| fine | 2.6e-7 | 1.5e-7 |

The left column is why a coarse grid used to change a gradient's *correctness*
and not merely its cost. The right column is the finite difference's own floor.
A GGA adds the `v_σ ∂σ/∂R` term, which contracts the second derivatives of the
basis functions; PBE and B3LYP reach the same floor.

### Memory held and planned by analytic gradients

What it holds: the gradient samples the basis again, beside the table the
reference keeps (8 bytes a function and grid point, 32 when the functional reads
`∇ρ`). It builds a table with first derivatives, 32 bytes a function and point,
and for a functional that reads `∇ρ` the packed second derivatives, 48. Each is
checked against the memory budget when it is built and none is reserved, so a
run's largest single request is its largest table, while 40 bytes a function and
point are alive at once under a local functional and 112 under a
gradient-corrected one (`xc::gradient_workspace_bytes`). For a job that takes
analytic gradients `qemicore plan` prices what is alive, on the point count the
grid builder visits
(`GridSettings::pruned_points`). An optimization or a saddle search holds, at each
geometry, the reference and then those tables. A gradient, finite-difference
frequencies, a reaction path and a band are evaluated after the reported single
point, whose table is still alive, and hold that as well. A displaced-Raman or
analytic-infrared frequency job, whose Hessian differences analytic gradients,
and an internal-coordinate optimization carry the same tables beside or inside
the quote they already had. Until 2026-10-12 the plan priced the reference alone:
water in 6-31G on the default grid was planned at 7,353,712 bytes under SVWN
against a first-derivative table of 12,784,512, and a gradient under a ceiling
equal to its plan was refused after its SCF. It is now planned at 21,308,448.
The plan is an admission threshold and not the need. The result store admits the
whole plan before anything runs, so no ceiling under it is admitted and what is
admitted completes; a direct run plans nothing at entry and completes under any
ceiling that holds its largest table beside what the job already retains
(`tests/tests/ks_plan_admission.rs`, `tests/tests/ks_gradient_plan_admission.rs`).
A single point on the ordinary contribution (`task.prop = "energy"`, a functional
without range separation or nonlocal correlation) builds none of this: its SCF
runs the blocked quadrature and keeps no table. Until 2026-12-03 it was planned
with a reference's table all the same — 2.49 GB for caffeine in def2-SVP, which
holds 0.47, and 65 GB for four of them — and is now planned at its Hartree–Fock
plan with one evaluation's block scratch: 0.50 GB and 33.6 GB. Every job that
samples a table after its SCF — gradients, optimizations, finite-field
properties — and the range-separated and nonlocal functionals are planned as
they were.
Three families are not thresholds: an analytic-infrared frequency job, a
displaced-Raman job and an internal-coordinate optimization admit their whole
plan at entry in a direct run too, so for them the plan is the smallest ceiling,
and it rose wherever the plan did (H2/6-31G PBE in internal coordinates on an
unpruned (50, 23) grid: 10 MiB to 13,183,120 bytes).
A finite-difference derivative builds no derivative table and is priced at the
reference, as before; so is a finite-field property. Each displaced reference of
those is also built beside the reported single point's table, which that quote
does not add: for those two families the plan is one reference and not what is
alive, and no refusal follows only because a table is checked when it is built
and not held against the budget.

### Finite differences on a radical with a GGA

One measurement is recorded because it looks like a failure and is not: a
**radical with a GGA** makes finite differences an unreliable oracle. OH/PBE
differs by `4.8e-6`, `3.2e-8` and `4.5e-5` at steps of `1e-3`, `3e-4` and
`1e-4` — noise, since it does not fall as the step falls. The formula is held
instead at a **fixed density**, where no SCF sits between it and the derivative
it claims to be: `1.7e-10` for SVWN and PBE, `1.3e-10` for B3LYP.

### ROHF analytic gradients

For an existing ordinary native ROHF state, the Rust API
`scf::grad::analytic::restricted_open::gradient(ctx, mol, basis, state)` rebuilds
the physical spin Focks by unscreened integral-direct J/K and contracts the
native derivative integrals with the same shared Pulay multiplier. No effective
orbital energies, extra SCF, finite differences or four-index AO array enter
this gradient assembly. Both ROHF conventions and atom-attached Cartesian/pure
s-through-i shells are admitted without the response proof's 32-AO or
twelve-primitive limits. Full overlap rank and matching occupations, densities,
metric, energy and shared stationarity are required; fitted states are refused.
The supplied state must describe the same native zero-field, point-nuclear
Hamiltonian: raw state data cannot attest provenance. The existing derivative
screening policy is retained. `work_plan` exposes conservative shape-only output
and workspace admission, independent of worker count. The result retains its
output reservation and reports the energy consistency difference, not a
physical-error bound. Custom-basis SCF fixtures use an explicit core guess;
the named-basis SAD guess is not a generic custom-shell initializer.

Ordinary ROHF jobs now use this assembly for exact dense/direct gradients,
including the gradients consumed by optimization, numerical Hessians, saddle
searches, IRC and NEB. With a functional (ROKS) the same assembly runs on the
Kohn–Sham spin operators (`gradient_with_term`: the exact exchange scaled by
the functional's fraction, the term's potentials in the operators behind the
multiplier) and the functional's own quadrature gradient is added; a ROKS job
takes it for `gradient` and `optimize` and nothing else
([DFT restrictions](02-capabilities.md#exchangecorrelation-functionals)). Omitted `engine.fock` follows the ordinary size-dependent
Fock selection: automatically fitted references still use numerical gradients.
An explicit positive `task.step` selects finite differences of the requested
model and becomes part of the canonical identity. Analytic gradients carry
`gradient.method = "analytic"` without a fictitious displacement. Job ROHF uses
the existing Roothaan convention; the library API separately accepts either
convention. Conservative shape admission is checked before SCF and on cache
reuse, with retained parent matrices and nuclear workspaces accounted for.
Projected overlap spaces are refused before SCF; a rank change along a geometry
path is not silently switched to a different gradient algorithm. Use a full-rank
basis/cutoff or explicitly request numerical gradients. Insufficient shared
stationarity is also refused: tighten SCF convergence rather than interpreting
the consistency gates as physical accuracy. The existing bounded analytic
Hessian/IR routes keep their own domain and controls. No external resources are
required.

## Frequencies and normal modes

### Normal-mode vectors

**Normal-mode vectors** now accompany fresh `task.prop = "frequencies"`
results in `freq.normal_modes`. Its `symbols`, `geometry_bohr` and `masses_u`
record the reference frame, atom order and tabulated nuclear masses. `modes`
has one entry for each `freq.wavenumbers` entry, in the same ascending order,
including imaginary modes and excluding rigid-body motion. Each entry contains
dimensionless `displacements[atom][xyz]` and `reduced_mass_u`. The Markdown
report lists effective masses and points to the complete vectors in its embedded
JSON. A single atom has an empty mode list, not a fabricated vibration.

For a unit mass-weighted eigenvector `q`, form `u_i = q_i / sqrt(m_i)` and
`d_i = u_i / sqrt(Σ u²)`. The reported direction is `d`, with `Σ d² = 1`,
and its effective mass is `1 / Σ(q_i²/m_i) = Σm_i d_i²`. This is the normalized
Cartesian convention described in [Gaussian's vibrational-analysis note,
Eqs. (11)–(13)](https://gaussian.com/wp-content/uploads/dl/vib.pdf), not a claim
of comparison against that program. The Rust API uses electron masses;
the result converts them to unified atomic mass units. With this convention,
an equal-mass diatomic has effective mode mass `m`, not the `m/2` appropriate
to its unnormalized bond-length coordinate.

To visualize a mode, use `R = geometry_bohr + amplitude_bohr * displacements`.
No thermal or zero-point amplitude is implied. The largest-magnitude Cartesian
component is made positive; an exact tie uses the earliest atom/axis component.
Degenerate modes are only defined as a subspace, so individual vectors need not
match after rotations or geometry changes. Frequencies remain finite differences
of gradients, not analytic second derivatives, and existing non-stationarity
warnings still apply. The analysis refuses inconsistent rigid/internal mode
counts when an unresolved zero eigenspace prevents that separation.

The addition needs no extra SCF evaluations, external executable or downloaded
data. Old JSON and cached results may omit `normal_modes`; absence is not an
empty computed mode set. Existing frequency settings and calculation identities
are unchanged. Explicit isotope masses and opt-in IR intensities have since
landed (see below). Frequency jobs use numerical Hessians by default; the bounded
native analytic RHF/UHF/ROHF/RKS/UKS Hessian is also opt-in through `engine.hessian_response`
([The differentiable core](#the-differentiable-core)).
The analysis reserves a conservative peak workspace during
the call; its returned, caller-owned arrays are not persistently charged after
return.

### Explicit isotope masses

**Explicit isotope masses** for `task.prop = "frequencies"` are supplied as
`"engine": {"thermo": {"masses_u": [16.0, 1.0, 2.0]}}` for a molecule in
O/H/H input order. This illustrative mass array is user-supplied, not a lookup
of certified isotope masses. Supply one value per atom in unified atomic mass
units; the numerical domain is `1e-6..=1e6` u. Equal isotope labels must have
exactly equal numeric masses. Numerical-only input performs no automatic rounding
or named-isotope lookup.

The electronic energy, electronic symmetry, Cartesian Hessian and atom symbols
are unchanged. Frequencies and mode patterns use the explicit mass-weighted
Hessian and rigid projector; thermochemistry uses the same masses for translation
and inertia. Its full rotational symmetry is redetected at the strict geometry
tolerance with operations required to preserve both element and exact mass:
HDO has rotational symmetry number one, while the electronic water symmetry
remains unchanged. This includes nonabelian groups, not just the SCF subgroup.
No additional electronic or gradient evaluations are needed.

Actual masses are in `freq.normal_modes.masses_u`; non-default explicit arrays
also appear in `thermo.masses_u` and the report. Exact tabulated-default arrays
canonicalize to omission; changed arrays enter the run identity. Empty arrays,
wrong counts and out-of-domain values are refused during resolution, before
electronic calculation. Explicit masses on other job types are refused. This
does not yet change IRC/dynamics masses or optimization verification. No
natural-abundance spectrum, nuclear-spin statistical weight, isotope-dependent
electronic correction, isotope uncertainty model or external resource is added.

Rust callers can reuse a supplied Hessian with `vibrations::run_with_masses` and
pass the corresponding frequencies to `thermo::run_with_masses`. The latter
detects mass-preserving symmetry itself. Symmetry detection has conservative
cubic candidate-storage admission, separate frame-storage admission based on
accepted directions, and cancellation checks within and around the search;
vibrations and thermal arithmetic retain their own scoped reservations.

### Named-isotope masses

**Named-isotope masses** are opt-in through a separate source request. All seven
integration tests and the standalone 1/2/8-thread CLI/cache/audit test pass,
alongside scoped strict lint, documentation and the workspace check. The final
capability-status refresh also passes all 27 registry tests and both standalone
CLI tests.

```toml
[engine.thermo.isotopes]
labels = ["O-16", "H-1", "H-2"]
dataset = "ame2020-h-ar/1"
```

Labels follow input atom order and must match those atoms' elements. Only
canonical `Symbol-A` spelling is accepted; `D`, `T`, leading zeros, whitespace,
charge suffixes and missing/unsupported labels are refused. The bundled subset
contains 40 selected nuclides from H through Ar, not all isotopes of that range;
see `data/isotopes/README.md` for the enumeration and source. The optional dataset
version defaults to the compiled selection and is retained in canonical input.
No table is downloaded or read at runtime. See the complete standalone example
in [`examples/named-isotopes.toml`](../examples/named-isotopes.toml).

Resolution materializes `engine.thermo.masses_u` from the reviewed neutral-atom
masses while retaining names and dataset. If numerical masses are also supplied,
they must agree bit-for-bit; rounded or conflicting values are refused. This
redundant canonical form resolves idempotently. Named arrays stay explicit even
if a selected mass happens to equal the legacy default. Named and numerical-only
jobs may have identical physical outputs but distinct source provenance and run
identities. Omitted names leave existing numerical-only/default identities and
the legacy element mass table unchanged.

Both numerical and supported analytic Hessians, normal-mode projection, IR,
Raman and thermochemistry use the same resolved mass array, without extra SCFs.
The additive `thermo.isotopes` report carries source masses, marginal mass
uncertainties, tables/pages, dataset checksum, citation, adaptation and license.
The AME2020 II data adaptation is CC BY 3.0, with attribution and full terms
retained under `data/isotopes`; it is licensed data, not public domain. These
are neutral-atom masses, not bare nuclear masses. Source correlations are not
imported and uncertainties are not propagated, independent-error models or
certified bounds on molecular results. No abundance mixture, nuclear-spin
weight, topology-label inference or isotope-dependent electronic correction
is supplied.

Planning includes source-report workspace; both fresh and cached execution
check admission/cancellation. Ordinary cache reuse reconstructs known source
fields and checks actual normal-mode and thermochemistry masses. It does not
certify the entire cached electronic calculation; `--verify-cache` remains the
separate full native audit. Old unnamed result documents may omit the new block.

### Nuclear-Hessian controls (`engine.hessian`)

One opt-in block steers the molecular Hessian behind a frequency job and an
optimizer's verification. Absent, every Hessian is the one it always was and
the run id is unchanged; present, it is written back with every member the
route reads (an empty block and its defaults spelled out are one run id), and
the result gains `freq.hessian` (or `freq_analytic.hessian`) describing what
ran. Each member is refused by name on a route that does not read it, and the
block on any other job (energies, IRC, NEB, anharmonic, ECP, X2C, periodic,
interaction, isotope spectra), at the plan and the run alike. A
finite-difference frequency job **in an environment** (C-PCM, COSMO, external
charges) reads `seeded` alone — its displaced fields start from the orbitals
of the field converged in the environment at the reference geometry — and
writes back that member alone; every other member is refused there by name
(the surface does not have the molecule's point group, and the refinements,
the reconstruction, the recheck and the error model were validated on the
gas-phase gradient), as is the block on any other job in an environment.

**Finite-difference frequencies.** `engine.hessian = {}` changes no number:
the diagnosed central build is the plain one to the bit and adds the element
and column asymmetry (`freq.hessian.asymmetry`: largest `|H_ij − H_ji|`, its
element, `‖H − Hᵀ‖/‖H‖` and the per-column maxima). `symmetry = true` carries
the reference's point-group operations (detected once, verified to 1e-6 bohr;
otherwise C1 with warning `HESSIAN_SYMMETRY_C1`) and displaces one atom per
orbit, reconstructing the other rows — water 12 gradients instead of 18, the
same frequencies to 1e-3 cm⁻¹. `richardson = {soft_below, capture,
max_columns}` (defaults 200 cm⁻¹, 0.99, unlimited) refines only the columns
behind the soft modes at two more gradients each. `method = "o1numhess"`
replaces the stencil by the seminumerical O1NumHess reconstruction from O(1)
gradients (worth it above about 20 atoms; refuses `symmetry`, `richardson`,
`grid_recheck` and `uncertainty`). `seeded = true` starts every displaced SCF
from the reference orbitals carried to the displaced overlap,
`C (Cᵀ S' C)^(-1/2)` (analytic-gradient RHF/UHF/RKS/UKS only), and changes the
Hessian only at the SCF convergence level. `grid_recheck = {threshold}`
(default 100 cm⁻¹, functionals only) recomputes the plain central Hessian with
the molecule rotated against the integration grid when a mode is softer than
the threshold and reports each rechecked mode's rotated wavenumber, overlap and
the largest shift — 24 cm⁻¹ for water's modes on the coarse SVWN grid.

**Error bars.** `uncertainty = true` adds per-mode bars to the Hessian report
(`uncertainty.modes`: `sigma`, `bound`, `shift`, `interval`, `sign_resolved`,
`cluster`, `grid_shift`): on the finite-difference route from the asymmetry as
independent element standard deviations (Richardson-aware), with a grid
recheck's largest shift added to the bound of each rechecked mode; on the
analytic route (which needs `solver`) from the block solve's residuals — the
first-order Hessian error as a signed `shift` toward the exact Hessian and its
magnitude plus the Ritz-estimated second-order remainder as the `bound` (with
`correct`, the remainder alone). The bars are propagated to the
thermochemistry as `thermo.uncertainty`, symmetric heuristic numeric terms on
the zero-point energy, thermal energy, enthalpy, entropy and free energy, kept
beside the thermochemistry rather than in the energy budget, which a Hessian
error does not move. None of the models is a rigorous bound: one asymmetry
sample per element, first-order perturbation theory, and a Ritz value standing
in for the lowest orbital-Hessian eigenvalue.

**Analytic frequencies.** With `engine.hessian_response = "analytic"`,
`solver = {tolerance, max_rounds, stopping, frequency_tolerance, correct}`
(defaults 1e-9, 100, `"residual"`, 0.1 cm⁻¹ for `"frequency"`, false) solves
all `3N` response equations in one shared block subspace instead of one Krylov
solve per coordinate (RHF/UHF/ROHF/RKS/UKS), within the solver tolerance of the
per-coordinate Hessian; `stopping = "frequency"` stops once the predicted
largest frequency error is below the target — the first-order estimate plus
the image of the second-order remainder `‖r_A‖‖r_B‖/λ` (λ the supplied lowest
orbital-Hessian eigenvalue, else the round's lowest Ritz value). The first-
order part alone vanishes in a shared Galerkin subspace and is identically
zero for ROHF, so without the remainder the rule could stop early (ROHF OH:
predicted 1e-12 cm⁻¹, actual 0.12); when λ ≤ 0 the predicted error is
infinite and the solve runs to its residual tolerance. `correct = true` subtracts
the first-order residual error (the Hylleraas form). `freq_analytic.hessian.solver`
reports rounds, products, Fock builds, the predicted error, the affine
consistency check, the smallest Ritz value and the residual norms. The block
result is not served from the store's algebraic analytic-frequency guard; it
is recomputed. `polar_tensor = "density"` (with `solver`) or `"field"` (RHF)
forms the analytic IR intensities of `engine.ir_response = "analytic"` from
atomic polar tensors — no further solve from the block's retained density
derivatives, or three field responses — instead of one dipole response per
mode, agreeing with the per-mode route to 1e-5 relative on water; the tensor
and its translational sum rule are reported.

**Verification.** On an `optimize` or `saddle` job with `engine.opt.verify =
true` the block reads `method`, `symmetry` and `seeded` for the verification
Hessian, or `lowest_modes = {roots, residual_tolerance, max_products}`
(defaults 3, 100 cm⁻², 60) to verify from the lowest modes alone by a
Jacobi–Davidson iteration on central-difference Hessian-vector products,
preconditioned by the model Hessian. `opt.verification.lowest_modes` reports
the Ritz wavenumbers, residuals, the wavenumber bounds they imply, products,
gradients and convergence; the imaginary count is over the roots found, so a
verdict that matters should still come from a full Hessian.

## Analytic frequencies

The analytic Hessian is opt-in and bounded. This section is the job-level
route; the Rust APIs it is assembled from are under "Response and Hessian
building blocks" at the end of the chapter.

### Requesting an analytic Hessian (`engine.hessian_response`)

```toml
[mol]
geom = "He 0 0 0\nH 0.8 0.1 -0.05"
charge = 1
mult = 1
[method]
method = "HF"
basis = "STO-3G"
[task]
prop = "frequencies"
[engine]
hessian_response = "analytic"
ir_response = "analytic"
```

Use `qemicore plan --request job.toml` or `qemicore run --request job.toml`.
This example illustrates dispatch, not an optimized equilibrium structure.
One unscreened native reference supplies primary RHF/UHF/ROHF/RKS/UKS energy, Cartesian gradient,
analytic Hessian and (when requested) analytic IR. The canonical job materializes
the native reference's convergence `1e-11`, iteration ceiling `200`, core guess,
overlap cutoff `1e-10`, and ordinary default DIIS/second-order/stability controls.
Conflicting explicit controls are rejected, not silently overridden. Omit
`task.step` and `engine.hessian_step`: this Hessian takes no displacement.
Only fixed-basis, all-electron HF/RHF/UHF/ROHF (optionally a functional on
HF/RHF/UHF), dense Fock and the bounded native full-rank s/p/d domain below are
supported; fitted, ladder, accuracy-target, model/ECP, relativistic and
ROHF-plus-functional requests are refused. HF selects UHF for
open shells; explicit UHF also accepts closed shells. The UHF algorithm is
`native-uhf-hyperdual-cphf-frequencies-v1`, distinct from the unchanged RHF
identity. Its coupled-spin Hessian workspace is 16 MiB rather than RHF's 8 MiB.
ROHF uses the ordinary job's Roothaan convention, explicitly recorded as
`reference_convention = "roothaan"`, and the distinct algorithm
`native-rohf-hyperdual-cphf-frequencies-v1`. It reuses shared stationary orbitals
and physical spin Focks, not UHF response or effective orbital-energy derivatives.
Its Hessian scratch is also 16 MiB. `engine.rohf_convention` remains an X2C-only
control; the Rust molecular ROHF API separately supports both conventions.
Ordinary ROHF exact dense/direct gradients use the native shared-Pulay assembly;
frequency Hessians remain numerical by default, now over those analytic gradients.

### Kohn–Sham analytic frequencies

For KS, add `functional = "PBE0"` inside `[method]` (or supply
the ordinary `method.xc` mixture). Use the normal `engine.grid` controls; the
actual functional/grid is retained across energy, Hessian and analytic IR.
The distinct algorithms are `native-rks-hyperdual-cpks-frequencies-v1` and
`native-uks-hyperdual-cpks-frequencies-v1`. `freq_analytic.kohn_sham` records
functional label, exact exchange, grid settings/actual points and the true
GMRES orbital-equation residual convention. Custom coefficients remain part
of canonical job identity, not inferred from that label. The optional
`mixed_xc_evaluations` is `(3N)^2`, counting both ordered XC traversals;
`mixed_evaluations` still counts the `3N(3N+1)/2` mixed integral contractions.
Planning includes extra spatial AO derivatives and simultaneous native/primary
storage. Displaced spectroscopy preserves the unscreened KS model; static
Raman retains raw CPKS tensors/residuals in `raman.kohn_sham`. Grid convergence,
cutoff/rank/root continuity and physical accuracy are not certified. This KS
JobSpec extension passes all 24 analytic-frequency API tests, including the six
new KS cases. All five standalone CLI cases and the final 20 molecular-response
and four Raman regressions also pass. This is not a full-workspace test or physical-accuracy claim.

### The `freq_analytic` result, spectroscopy and cache

`freq_analytic` includes the full symmetric Hessian (rows, Ha/Bohr²), gradient,
same-reference energy, actual SCF iterations, Cartesian electronic-response
iterations and residuals (HF recurrence, KS true GMRES), pre-average asymmetry
and translational residual. It also
contains signed wavenumbers, rigid modes, unscaled ZPE and Cartesian normal
modes with input geometry and actual masses. `engine.thermo` isotope masses and
RRHO/quasi-RRHO/scaling controls work as on numerical frequencies; scaling affects
thermochemistry, not raw Hessians, modes or spectra. A nonstationary gradient
produces `FREQ_NOT_STATIONARY`; real frequencies alone are not a minimum proof.

`engine.ir_response = "analytic"` adds `freq_analytic.infrared` using the shared
primary reference: one nuclear response per positive mode and no extra SCF.
Alternatively, `engine.ir_step` adds `infrared_finite_difference` with two
unscreened displaced SCFs per positive mode and a fixed coordinate origin,
including for ions. These IR controls remain mutually exclusive.
`engine.raman_step` adds static Raman activities from unscreened displaced CPHF/CPKS
polarizabilities (two SCFs per positive mode). With `engine.raman_field`, each
polarizability instead uses six unscreened finite-field SCFs. Raman nuclear
mode derivatives are still central differences; their real step, field and
additional SCF counts are recorded separately. No external engine is invoked.
Displaced UHF/ROHF Raman uses `static-uhf-cphf`/`static-rohf-cphf`
(or `static-finite-field` with a field),
always with unscreened integrals. Unlike the numerical-Hessian Raman route,
this bounded analytic-frequency block records aggregate asymmetry/counts only;
it does not include per-displacement `hartree_fock` response records.

Planning admits retained output, reference, Hessian and optional spectroscopy
scratch before SCF, also on cache hits. Warm-cache checks reconstruct modes from
the stored Hessian and check metadata and spectral arithmetic; they are not a
new electronic calculation. `--verify-cache` independently recomputes and compares
the entire typed analytic result and preserves mismatched stored evidence.
The route is opt-in and bounded, not a speed or physical-accuracy guarantee.

## Infrared and Raman intensities

### Finite-difference infrared intensities (`engine.ir_step`)

**Harmonic infrared intensities** are opt-in on frequency jobs:

```json
"engine": {"ir_step": 0.005}
```

`ir_step` is a finite displacement in `1e-5..=0.05` bohr along each
Euclidean-unit Cartesian normal mode, separate from `engine.hessian_step`.
Omission keeps the previous identity, output and cost; a supplied step enters
the canonical identity. Other job types refuse it. Qemicore performs two
additional native SCF/dipole calculations per positive-frequency mode, rebuilding
the geometry-dependent basis and any DFT grid each time. The Hessian, frequencies,
electronic result and thermochemistry are not changed. No external engine,
package, lookup data or script is used.

The additive `freq.infrared` block retains `step_bohr`, `dipole_evaluations`,
`origin_bohr`, `dipole_derivatives_au` and `intensities_km_mol`, in the same order
as `freq.wavenumbers`. A derivative is in `e/sqrt(m_e)` for the normal coordinate
`Q = sqrt(effective_mass_me) * displacement_bohr`; intensities are integrated
harmonic absorption strengths in km/mol. Explicit isotope masses change the
mode direction and effective mass used here. Uniformly multiplying masses by
four halves derivatives and quarters intensities. Thermochemical
`frequency_scale` is not applied to either IR quantity.

Every displaced dipole is transformed back to the fixed input-frame origin
`[0,0,0]` bohr before differencing. For ions this adds `charge * origin` to the
usual charge-centred dipole: differentiating about a moving nuclear-charge
centre would introduce a spurious term. Signed derivatives follow mode phases;
intensities do not. Compare summed intensities within degenerate subspaces.
Imaginary and zero modes have `null` entries, not absorption bands; a monatomic
system has empty arrays and requires no extra dipole evaluations.

The conversion and mass-coordinate convention follow the harmonic dipole
treatment in [Porezag and Pederson (1996)](https://doi.org/10.1103/PhysRevB.54.7830),
with the conversion recomputed from CODATA 2018 SI constants. The independent
atomic-unit expression used to check it is also present in
[Psi4's native vibration analysis](https://github.com/psi4/psi4/blob/master/psi4/driver/qcdb/vib.py).
These are documentation references, not runtime dependencies or molecular
benchmark data. Qemicore differences dipoles along modes, not the paper's
field-differentiated forces.

Use a stationary geometry at the same electronic level. Central differences
have second-order truncation and amplify SCF noise; compare smaller steps and
tighter SCF convergence. Small forbidden-mode residues are not forced to zero.
Hessian diagnostics are not bounds on IR error. The IR block supplies no Raman
activity, line broadening, anharmonicity, root-continuity certification or
calibrated intensity uncertainty. The Rust `vibrations::infrared` callback must return
reconverged dipoles about one fixed origin for modes belonging to the supplied
molecule. Temporary geometry/output storage is admitted and cancellation is
checked before and after every callback; failures do not return partial bands.

### Analytic infrared intensities (`engine.ir_response`)

**Native analytic IR** is an alternative opt-in on all-electron HF/KS frequency jobs:

```json
"engine": {"ir_response": "analytic", "fock": "dense"}
```

Omit `ir_step` on this route. Qemicore evaluates the fixed-origin nuclear dipole
derivative from native dual position integrals and implicit HF/KS density response,
then divides by the square root of the effective mode mass. One additional
unscreened native RHF/UHF/ROHF or RKS/UKS reference is reused across positive modes, with one nuclear
response solve per mode. Atoms and sets with no positive modes need no extra SCF.
The 32-atom/AO s/p/d, at-most-12-primitives-per-shell AD proof limits apply.
Both the primary and IR references must retain full overlap rank; fitted/direct,
relativistic/ECP model references and accuracy targets are refused. ROHF
uses the ordinary job's Roothaan convention, recorded as `reference_convention`.
It supports numerical Hessians or the analytic Hessian route described in [The differentiable core](#the-differentiable-core).
`HF` selects UHF for open shells; explicit `UHF` also supports closed shells.
UHF uses `native-uhf-nuclear-cphf-ir-v1`; ROHF uses
`native-rohf-nuclear-cphf-ir-v1`; the RHF algorithm identity is unchanged.
Before UHF/ROHF/KS positive-mode response, each AO spin density must agree with the
primary state within 2e-7 in absolute matrix entries, and the total energies
must agree within 2e-7 Ha. Mismatches are refused, not silently combined.
`primary_density_max_difference` and `primary_energy_difference_hartree` report
these checks; they are absent for RHF and when no positive modes require SCF.
They are consistency diagnostics, not physical-error or root-continuity bounds.

The additive `freq.infrared_analytic` block holds `dipole_derivatives_au`,
`intensities_km_mol`, raw per-mode responses, the fixed origin `[0,0,0]`, actual
SCF/response counts and the algorithm identity. It records the separate IR
reference's basis, energy, zero screening threshold, SCF convergence `1e-11`,
200-iteration ceiling and overlap cutoff `1e-10`. HF CG residuals are recurrence
residuals, not independently recomputed true residuals. KS uses the true relative
GMRES orbital-equation residual, explicitly labelled in the `kohn_sham` metadata.
There is no dipole
displacement field and no zero-valued fictitious step. The legacy `freq.infrared`
shape remains unchanged and is absent when the analytic route is selected.

For KS, use `method.method="RHF"`/`"UHF"` (or `"HF"`) with a named functional
or explicit `method.xc` mixture and one fixed orbital basis. The resolved primary
radial/angular/pruning controls construct the response grid; the actual functional
object supplies SCF, geometry derivatives and the density kernel. RKS and UKS use
`native-rks-nuclear-cpks-ir-v1` and `native-uks-nuclear-cpks-ir-v1`. Metadata records
functional label, exact exchange, canonical grid and actual point count; the
complete mixture coefficients are part of canonical job identity, not inferred
from the label. Primary total RKS density is split into its two equal spin halves
for consistency checks. Planning accounts for both live primary and response XC
tables and their separate scratch peaks, without building a grid or running SCF.
Missing or inconsistent KS cache metadata requires recomputation. Analytic KS
Hessians are a separate opt-in (`engine.hessian_response = "analytic"`); without
it the KS IR route uses numerical nuclear modes.

Without `engine.hessian_response = "analytic"`, RHF/UHF/ROHF Hessian/frequencies use the
job's numerical gradient-difference settings. The tighter unscreened IR reference
is explicitly distinguished from those settings. Root/rank continuity across
Hessian displacements, global electronic stability and physical intensity
accuracy are not certified. The same null-band, phase, isotope, degenerate-mode
and no-frequency-scaling conventions apply as above. Cache hits require the
current algorithm and consistent reference, origin, mode, mass and band metadata;
request/domain/rank/memory validation is not bypassed by a hit.

Omitting `ir_response` preserves legacy identity and behavior. Explicit
`"finite-difference"` with `ir_step` resolves to that omitted default. The native
Rust `vibrations::infrared_response` callback takes a unit nuclear direction and
returns d(mu)/ds in e; it is called once per positive mode, with retained output
memory admission and cancellation. Modes and responses must describe the same
molecule/electronic level; the generic projector cannot certify that correspondence.

### Static Raman activities (`engine.raman_step`)

**Static harmonic Raman activities** are opt-in for native RHF/UHF/ROHF and RKS/UKS
frequency jobs, using `"engine": {"raman_step": 0.005}`. The step is in bohr
along a Euclidean-unit Cartesian mode, finite in `1e-5..=0.05`; it is independent
of `ir_step` and `hessian_step`. Omission preserves earlier identities and costs;
each supplied step enters canonical identity. IR and Raman can be requested
together and share the same computed modes, including explicit isotope masses.

For closed-shell RHF, the default route rebuilds the basis, converges a fresh native RHF reference and solves
the three-direction static coupled-perturbed HF response at each positive and
negative mode displacement: two additional SCF/CPHF evaluations per positive
mode. Dense, direct and density-fitted representations retain the request's
SCF settings. Correlated responses, accuracy targets and requests
on other job types are refused, as are overlap-projected displaced references.
The CPHF solver's convergence/curvature failures propagate. This does not certify
electronic-root continuity across displacements. Numerical Hessians remain the
default; the separate bounded analytic RHF/UHF/ROHF/RKS/UKS frequency option is described in [The differentiable core](#the-differentiable-core).
No package, external engine, isotope table, script or runtime download is used.

UHF/ROHF now use `static-uhf-cphf` or `static-rohf-cphf` by default, without
`raman_field`. Each positive/negative mode displacement converges a fresh native
reference and solves coupled-spin UHF or nonredundant shared-orbital ROHF response.
The latter uses physical alpha/beta Focks, not effective ROHF orbital-energy
denominators. Dense/direct/DF representations are preserved. These routes require
full overlap rank and finite positive curvature along the CG search directions;
they do not certify global stability or root continuity. Nuclear mode derivatives
remain central differences, not analytic nuclear Hessians.

`freq.raman.hartree_fock` records raw field-row/dipole-column tensors in a0^3,
three-direction iteration counts, algorithm/reference labels and the largest
CG recurrence relative residual, with a `1e-9` ceiling. Unlike CPKS diagnostics,
this residual is not independently recomputed. Entries follow positive-mode
order, +step then -step. Symmetric tensors feed Raman invariants, while raw
asymmetry remains available. `scf_evaluations` is two per positive mode, zero for
an atom/no positive modes. Legacy RHF and finite-field metadata are unchanged.
Memory planning includes parent/displaced reference storage, response workspace
and Raman data, but not a complete nuclear-gradient/provider-scratch bound.
Cache hits require current diagnostics and obey cancellation/memory preflight.

For native DFT (`HF`/`RHF`/`UHF` plus a named functional or composed `xc`),
the default is `static-rks-cpks` or `static-uks-cpks`. Every displacement rebuilds
the native grid and stationary reference, then solves three CPKS directions.
This uses two additional SCFs per positive mode, not electric-field differences.
Dense/direct/DF integrals and hybrid exchange are preserved. The electronic
derivative is analytic at a fixed geometry/grid; the nuclear mode derivative
still uses central differences. Full overlap rank is required at each displaced
reference, and ROHF-DFT remains unsupported.

`freq.raman.kohn_sham` retains raw unsymmetrized tensors, algorithm/reference
labels and true relative residuals (tolerance `1e-9`), in positive-mode order,
positive displacement then negative displacement. Activities use symmetric
tensors; screened-XC asymmetry is not solely iterative solver noise.
`scf_evaluations` records displaced CPKS SCFs, zero for no positive modes.
Planning admits simultaneous parent/displaced grid and reference storage,
CPKS/kernel workspaces and retained Raman data; this Raman-stage estimate is
not a complete nuclear-gradient/provider-scratch bound. Cache hits must carry
current response metadata and pass cancellation/memory preflight. No global
stability, root-continuity or calibrated activity-accuracy certificate is implied.

`freq.raman` records `response = "static-rhf-cphf"`, `step_bohr`,
`polarizability_evaluations`, `max_response_asymmetry_au`,
`polarizability_derivatives_au`, `activities_angstrom4_u` and
`depolarization_ratios`. Arrays follow `freq.wavenumbers`; derivative tensors
use the input frame. For `Q = sqrt(effective_mass_me) * displacement_bohr`,
the derivative of static polarizability is in `a0^2/sqrt(m_e)`. The activity
combines its isotropic and anisotropic parts as `45*mean^2 + 7*gamma^2` and
is converted to Angstrom^4/u. The perpendicular/parallel depolarization ratio
for linearly polarized incident light is `3*gamma^2/(45*mean^2+4*gamma^2)`.
These are the harmonic invariants in
[Porezag and Pederson, section II.A](https://doi.org/10.1103/PhysRevB.54.7830).
Qemicore uses mode-displaced static responses, not that paper's
field-differentiated force implementation or molecular benchmark values.

Nonpositive modes have null activity/derivative/ratio entries. An exactly dark
real mode has zero activity but a null ratio, since 0/0 is undefined. An atom
has empty arrays and no extra response evaluations. Derivative signs follow
mode phases; activities and ratios do not. Uniformly multiplying isotope masses
by four halves derivatives and quarters activities, leaving ratios unchanged.
Compare summed activities for degenerate subspaces. Thermochemical frequency
scaling and temperature do not modify Raman results.

These are static off-resonance activities, **not laser-dependent intensities
or differential scattering cross sections**. No laser wavelength, thermal
population factor, line broadening, resonance correction, anharmonicity or
calibrated activity uncertainty is supplied. The reported maximum raw
polarizability asymmetry diagnoses the displaced electronic responses; it
does not bound activity error. Use a stationary geometry, tight SCF convergence
and a step-refinement comparison. Small forbidden-mode residues are retained.

Rust callers can use `vibrations::raman` with a finite symmetric static
polarizability callback in a0^3. It must recompute the same model in the same
input frame at each displaced geometry; supplied modes must belong to that
molecule and its masses. IR and Raman share validated mode/geometry admission
and displacement helpers; cancellation is checked before and after callbacks.
Large temporary geometry/output arrays are reserved for the call, and returned
arrays are caller-owned. Failures do not return partial Raman activities.

### Finite-field Raman response (`engine.raman_field`)

**Native finite-field Raman response** extends static activities to supported
DFT and open-shell mean-field references:
`"engine": {"raman_step": 0.005, "raman_field": 0.001}`.
The positive finite field must lie in `1e-5..=0.01` atomic units, E_h/(e*a0).
It selects finite-field response; omission selects HF/CPHF or native DFT/CPKS
and identity. The field and mode displacement are independent, identity-bearing
controls. A Raman field without `raman_step`, on another property, or with a
correlated method or accuracy target is refused. `engine.field` and
`engine.response` still belong to standalone response jobs, not frequency jobs.

At each positive/negative mode displacement, six native SCFs provide dipoles
at fields along ±x, ±y and ±z. Their central field differences give static
polarizabilities, symmetrized with maximum raw asymmetry retained. Each dipole
origin is fixed across the six fields at one geometry, so it cancels from the
polarizability, including for ions. The outer normal-mode difference uses the
same invariant/unit/mass calculation as CPHF Raman. It costs **twelve additional
SCFs per positive mode**; nonpositive modes are skipped and atoms cost zero
additional responses. The native RHF/UHF/ROHF flavour, supported functional,
grid and dense/direct/DF settings are reused; existing model refusals remain.

Results use `response = "static-finite-field"`, add `field_au` and
`scf_evaluations`, and retain the usual `polarizability_evaluations` count
(two per positive mode). Legacy HF CPHF/older results omit these two additive fields;
CPKS omits `field_au` but records its displaced SCF count.
Raw frequencies, IR, thermochemistry and electronic results are unchanged by
choosing this response route. Cancellation is checked before/after every
field-perturbed call; failures do not return a partial band list. Existing
mode/displacement and per-SCF memory admission apply; no extra array, script,
external engine or runtime data dependency is introduced.

This is a nested numerical derivative, not analytic DFT/open-shell response.
Both central differences have second-order truncation; reducing either step
also amplifies SCF/grid noise. Tighten convergence and refine the field and mode
steps independently. Unlike the CPHF path's explicit full-rank restriction,
this path uses the finite-field SCF's overlap handling and does **not certify
rank or electronic-root continuity** across geometry/field perturbations.
The recorded asymmetry is a diagnostic, not an activity error bound. Laser
dependence, resonance, anharmonicity and calibrated uncertainties remain absent.

### Laser-dependent Raman cross sections (`engine.raman_intensity`)

**Ordinary-job cross sections (scoped verification complete).** Native,
workflow, cache/admission and standalone CLI/audit checks pass. The seven
named-isotope composition tests and standalone CLI
thread/cache/audit test now also pass.
Frequency jobs with `engine.raman_step` can explicitly request:

```json
"raman_intensity": {"laser_wavelength_nm": 532.0, "temperature_kelvin": 300.0}
```

Place this object under `engine`; both controls are required. Wavelength is
finite and positive, temperature finite and nonnegative, and their atomic-unit
conversions must be representable (a positive temperature cannot silently
underflow to zero kT). Omission retains legacy activity-only jobs and identity.
The controls are part of scientific identity and independent of the temperature
and scales in `engine.thermo`. The standalone request is in
[`examples/raman-intensity.toml`](../examples/raman-intensity.toml).

`freq.raman.intensity`, or `freq_analytic.raman.intensity` for an analytic
Hessian, retains the method/geometry convention, explicit conditions, actual
incident/thermal energies in Hartree and ordered `lines`. Open channels expose
`scattered_energy_hartree`, `power_m2_sr` and `photon_m2_sr`; nonpositive bands
are null, dark bands have zero strengths, and closed Stokes channels are null.
Binary64 SI-area conversion can underflow to zero; it does not supply an
intensity-accuracy bound or distinguish numerical underflow from a dark band.
The shared postprocessor adds no SCFs to the HF/open-shell/KS or finite-field
routes. Numerical activities, IR, frequencies and thermochemistry are unchanged.

Planning includes checked storage for the native array and two wire copies.
The parent reserves that combined bound before a separately capped native child
uses its funded subset; cancellation/progress remain shared. Returned report
storage is caller-owned. Current-request plan admission precedes cache reuse,
and the complete known derived report is recomputed from stored frequencies,
activities and current controls. Missing or altered reports miss the cache.
This is not an independent check of the stored electronic response: existing
response guards and full native cache audit remain distinct. The scoped
adapter runtime/CLI verification is complete; no production accuracy claim follows
from the native arithmetic tests.

#### Cross-section library API

**Native laser-dependent cross-section API (scoped verification complete).**
`qemicore_opt::raman::run` postprocesses aligned native wavenumbers (cm^-1)
and activities (Angstrom^4/u), with explicit typed incident-photon energy and
thermal energy kT. It performs no new electronic solve. `Spectrum.lines`
preserves input order; nonpositive modes are null, dark real modes have zero
strength, and `Line.stokes` is absent when no positive scattered photon energy
is available. The anti-Stokes channel has zero strength at kT=0.

Each open channel retains its scattered photon energy and separate
`power_bohr2_sr` and `photon_bohr2_sr` differential cross sections. Multiply
areas by `METRES_PER_BOHR.powi(2)` for m^2/sr. The second convention counts
photons rather than power; it differs by incident/scattered photon energy.
Conditions refer to random molecular orientations, 90-degree observation,
linear incident polarization perpendicular to the scattering plane and
unanalysed outgoing light. No extra degeneracy multiplier, frequency scale,
rotational line structure, resonance/dispersion correction, broadening,
experimental photon flux or collection angle is inferred. Supplied activities
must belong to the supplied frequencies/model/isotope assignment.

`raman::workspace_bytes` supplies checked per-call admission. Invalid bands,
overflow, insufficient memory and cancellation return no partial spectrum;
returned vectors are caller-owned. In numerical verification, ten native
spectrum regressions and the full 257-test optimization
library pass standalone with an empty PATH, including independent SI
normalization and first/second/mixed derivative checks. These are numerical
checks, not experimental accuracy certification.

## Isotope mixtures

Natural-abundance mixtures on an analytic frequency job. Masses for a single
isotopologue are set under "Frequencies and normal modes" above.

### Isotope-mixture infrared spectra (`engine.isotope_spectrum`)

**Complete isotope-mixture IR** is opt-in through `engine.isotope_spectrum` on
an ordinary `engine.hessian_response = "analytic"` frequency job. See
[`examples/isotope-spectrum.toml`](../examples/isotope-spectrum.toml). Both
`max_isotopologues` and `max_mode_work` are required: the former bounds the
complete ordered product (at most 65,536 assignments), and the latter bounds
`K*(3N)^3` dense-analysis proxy units, not elapsed time. Exceeding either limit
refuses the request; no rare assignment is silently discarded. The native
analytic reference's existing all-electron RHF/UHF/ROHF/RKS/UKS domain applies.
Numerical or named mass overrides cannot be combined with this source-owned
composition, and no finite-difference or external-runtime fallback is selected.

The canonical request records the embedded AME mass dataset, NUBASE abundance
dataset and per-element percentage-sum normalization. Source versions cannot be
arbitrarily substituted. Source data carry CC BY 3.0 attribution and license
metadata separately from the Apache-2.0 implementation; no download is needed.
The result `freq_analytic.isotope_spectrum` retains all actual isotope masses,
raw source abundances and normalized probabilities, full signed component modes,
raw Cartesian dipole-response evidence, and indexed probability-weighted IR
sticks. Exactly `3N` additional dipole responses reuse the primary reference and
Hessian, without another SCF. Lines are neither broadened nor merged, and masses
and frequencies are not averaged. Representative source composition and marginal
source uncertainties do not establish sample-specific composition or accuracy.

Primary frequency and thermochemistry fields remain reference-only; the mixture
block supplies harmonic IR, **not mixture thermochemistry or Raman**. Ordinary
cache reuse rebuilds the reference, derivatives and complete spectrum before
accepting a hit, so it does not promise acceleration. Planning includes bounded
ordinary cache-replay storage; optional full sampled cache audits retain their
own additional document/comparison overhead and can require a larger budget.

### Isotope-mixture thermochemistry

**Ordinary isotope mixture thermochemistry** is a separate opt-in through
`engine.isotope_spectrum.thermo`; see
[`examples/isotope-thermo.toml`](../examples/isotope-thermo.toml). Its explicit
controls cover proper-fit geometry tolerance, complete permutation search/order/
closure limits, assignment action work, Hessian covariance work and all five
local model/within-species agreement tolerances. Temperature (K), total pressure
(Pa), harmonic/quasi-RRHO entropy and empirical frequency scales come from the
existing `engine.thermo` controls. Numerical/named mass overrides and rotor
replacements are refused; there is no implicit isotope-dependent rotor model.

The separate `freq_analytic.isotope_thermo` block uses the same primary analytic
reference and raw Hessian, without another SCF. Every original assignment retains
its actual-mass thermal correction. Complete proper-action species and actual
stabilizers determine counting; local Hessian covariance includes continuous
rotation kernels for linear molecules and atoms. All fit residuals, permutations,
maps/stabilizers, species probabilities, raw component corrections/inertia and
warnings, model checks and within-species agreement remain in the output.
Weighted component ZPE/U/H and entropies receive ideal species mixing entropy
exactly once. Gibbs is the mixture enthalpy correction minus T times total
entropy. Electronic energy is separate; primary-reference thermochemistry and
IR/Raman results remain unchanged. No probability normalization, repeated
degeneracy factor, mean masses, isotope exchange, spin weighting or physical
accuracy/minimum certificate is inferred. Native empirical and nonpositive-mode
exclusion conventions still apply.

Planning uses the declared group-order ceiling to fund the complete group,
assignment partition, native corrections, copied evidence and bounded hostile
cache input before electronic work. Action and covariance work limits must
cover that ceiling, not just a guessed smaller group. A cache hit requires a
fresh primary calculation and complete comparison of all retained evidence;
omitted requests reject stray thermal blocks. Omission preserves prior job
identity and output. Bounded end-to-end checks pass for RHF/UHF/ROHF/RKS/UKS;
standalone worker/cache/audit checks cover RHF. Consult the
capability flags for the precise tested scope; this is not physical validation.

### Isotope-mixture Raman

For supplied-data Rust callers, `qemicore_opt::isotope_spectra::raman::run`
borrows that native isotope spectrum and accepts a common Cartesian static-
polarizability gradient plus explicit photon and thermal energies. It retains
each component's tensor derivatives, activities, depolarization ratios and both
power/photon scattering conventions, with separately probability-weighted
Stokes/anti-Stokes channels. The result owns additional admitted storage and
keeps the source borrowed; derivatives must belong to its geometry/model/frame.
This supplied-gradient layer itself generates no electronic response and supplies
neither mixture thermochemistry nor a physical-accuracy certificate.

**Ordinary isotope Raman** additionally accepts the explicit nested controls in
[`examples/isotope-raman.toml`](../examples/isotope-raman.toml):
`cartesian_step_bohr`, `laser_wavelength_nm` and `temperature_kelvin`. This route
is verified within the bounded native analytic-frequency domain. It obtains the
common tensor gradient through Cartesian central differences of native unscreened static
CPHF/CPKS polarizabilities. Unlike the isotope IR path, it performs **6N extra
displaced SCFs**, separately recorded in `freq_analytic.isotope_raman`. The step
is not the primary mode-normal `engine.raman_step`, and no finite-field fallback
is selected. Each displaced geometry, energy, raw/symmetrized tensor, SCF and
response iteration count, residual and KS grid metadata is retained. Actual
isotope masses, probabilities and modes refer to the sibling IR block; both
unweighted component and weighted stick power/photon channels are retained.
Ordinary cache hits recompute every displaced response and all Raman fields.
Omitting this nested request preserves the IR-only identity and calculation.
Neither thermal isotope redistribution nor spin statistics is included.

## Thermochemistry controls

### Frequency scaling

**User-supplied thermochemical frequency scaling** is available for
`task.prop = "frequencies"` through, for example,
`"engine": {"thermo": {"frequency_scale": 0.8}}`. This illustrates syntax,
not a recommended factor for any method. The dimensionless value must be finite
and positive. The default is one, and explicitly supplying one canonicalizes
to the same request and identity as omission. A non-unit factor changes the
identity and appears as `thermo.frequency_scale` in JSON and in the report.
The setting is refused for other tasks.

Every positive vibrational wavenumber is multiplied by this factor before the
existing thermochemistry formulas are evaluated. It affects thermochemical
ZPE, vibrational thermal energy and entropy (each unless independently overridden
below), and therefore the U/H/G corrections.
Quasi-RRHO damping, its equivalent free-rotor entropy, and the 100 cm⁻¹
low-frequency diagnostics use scaled modes too. Imaginary and zero modes
remain excluded. Translation, rotation, electronic entropy, the electronic
energy, raw `freq.wavenumbers`, normal-mode vectors and `freq.zero_point_energy`
are unchanged. Consequently, with a non-unit factor, `thermo.zero_point_energy`
is scaled while `freq.zero_point_energy` remains the raw harmonic ZPE. No extra
SCF or gradient evaluations are required.

This is a uniform user-controlled approximation, not a calibration claim.
Suitable factors depend on the method, basis and target quantity; a spectral
factor need not be the best factor for ZPE, enthalpy or entropy, as described in
[NIST's statistical-thermodynamics tutorial](https://cccbdb.nist.gov/thermox.asp).
Qemicore does not select factors, download tables or estimate their uncertainty.
Independent component scales are described below. No external program or data
service is needed to execute this option. Older results without
`thermo.frequency_scale` are unscaled. Non-finite input modes and unrepresentable
scaled quanta/corrections are refused; the thermochemistry call admits its
linear temporary workspace and checks cancellation. Returned diagnostic arrays
are caller-owned and not persistently charged after return.

### Independent zero-point-energy scaling

**Independent zero-point-energy scaling** uses `engine.thermo.zpe_scale`, for
example `"engine": {"thermo": {"frequency_scale": 0.8, "zpe_scale": 0.9}}`.
These numbers demonstrate syntax, not recommended physical factors. The ZPE
override must be positive and finite and applies to **raw** positive modes:
`ZPE = sum(zpe_scale * raw_wavenumber / (2 * WAVENUMBERS_PER_HARTREE))`.
It does not compound with `frequency_scale`. In this example thermal occupation,
entropy, quasi-RRHO damping and low-frequency diagnostics use 0.8, while ZPE
uses 0.9. The same additive ZPE change enters U/H/G; their thermal population
terms and entropy stay unchanged. Imaginary and zero modes remain excluded.
An atom still has zero ZPE. Electronic results, raw frequencies, modes, raw
frequency-block ZPE, IR intensities and Raman activities are unaffected.

Omission inherits `frequency_scale`, or one when that too is absent. Explicitly
matching the inherited value canonicalizes to omission and keeps old identities;
a different override is hashed and recorded as `thermo.zpe_scale`. Explicit one
with a non-unit thermal scale is retained and restores unscaled thermochemical
ZPE. Older results without this field use the inherited scale. Both controls
are frequency-job settings and are refused on other tasks.

Rust callers use `thermo::Conditions.zpe_scale: Option<f64>` with the same
inheritance rule. The override adds one linear pass over modes, no array and no
SCF or gradient evaluation. Nonfinite/underflowed/overflowed positive ZPE
contributions and nonfinite sums are refused; existing memory admission and
cancellation checks still apply. Separate empirical scaling is not an
anharmonic calculation or a calibrated uncertainty estimate. No new script,
external chemistry package, runtime table or download is required.

### Independent thermal-energy and entropy scaling

**Independent thermal-energy and entropy frequency scaling** uses
`engine.thermo.thermal_scale` and `engine.thermo.entropy_scale`. Both are positive
finite dimensionless factors on **raw positive frequencies**, not multipliers
on the resulting energy or entropy and not compounded with `frequency_scale`.
Each omitted override inherits `frequency_scale` (or one). For example:

```json
{"engine":{"thermo":{"frequency_scale":0.8,"zpe_scale":0.9,"thermal_scale":0.7,"entropy_scale":0.6}}}
```

These values illustrate syntax, not recommended or calibrated factors.

| Term | Effective frequency scale | Changed corrections |
|---|---|---|
| ZPE | `zpe_scale`, otherwise `frequency_scale` | ZPE and its additive part in U/H/G |
| Thermal vibrational population above ZPE | `thermal_scale`, otherwise `frequency_scale` | U/H/G, not ZPE or S |
| Vibrational entropy, including quasi-RRHO damping and equivalent rotor | `entropy_scale`, otherwise `frequency_scale` | S/G, not ZPE, U or H |

The 100 cm⁻¹ soft-mode list and harmonic `THERMO_LOW_FREQUENCY` warning use the
entropy-scaled frequencies; changing only `thermal_scale` does not move them.
Translation, rotation, electronic entropy, electronic energies and all raw
frequency/IR/Raman results are unchanged. Imaginary and zero modes remain
excluded, and scaling an atom changes no thermochemical number.

Nonredundant overrides enter the canonical identity, plan and matching optional
`thermo.thermal_scale`/`thermo.entropy_scale` result fields. Overrides equal to the
inherited frequency scale canonicalize to omission, preserving previous
identities and numerical results. Explicit one with a non-unit inherited scale
is meaningful. Older results lacking these fields retain the inheritance rule.
Both controls are refused outside frequency jobs.

Rust callers use the corresponding optional fields on `thermo::Conditions`.
The calculation remains linear over modes, with no additional mode arrays, SCF
or gradient calls; numerical overflow/underflow, memory admission and cancellation
are checked. User-supplied independent scales are empirical corrections: when
energy and entropy use different frequencies, they need not derive from one
partition function, so thermodynamic derivative consistency is not guaranteed.
This supplies neither anharmonicity, hindered rotors, calibrated factors nor an
uncertainty estimate. No external engine, runtime data or new script is needed.

### Extended thermochemistry (`engine.thermo`)

Four members of a molecular frequency job's `engine.thermo`, refused by name
on the X2C, ECP, periodic, retained-interaction and isotope-spectrum routes:

- `enthalpy = "harmonic" | "head-gordon" | "head-gordon-undamped-zpe"`: the Li,
  Gomes, Sharada, Bell and Head-Gordon (2015) interpolation of a soft mode's
  energy toward `kT/2` (eq 4, zero-point level damped too; or eq 14). Written
  back only when not harmonic; `thermo.enthalpy_model` names it.
- `torsions = {scan, include_methyl_like, include_terminal_hydrogen, min_overlap, max_wavenumber}`
  (native analytic frequency jobs only, defaults true, true, 0.5, 600 cm⁻¹):
  rotatable single bonds are detected from the geometry, each is assigned the
  normal mode carrying most of its torsion, and every torsion assigned a mode
  with a resolved top symmetry becomes one fresh rigid scan with the numerical
  members of `scan` through the existing `rotor_scans` path.
  `thermo.torsions` reports every torsion's decision (`replace`,
  `below-overlap`, `above-wavenumber`, `imaginary`, `mode-taken`,
  `symmetry-unresolved` with warning `THERMO_TORSION_NOT_SCANNED`), its leading
  overlaps and the rejected bonds. Refused beside explicit rotors, scans,
  `rotor_matching` and `rotor_counting`.
- `solvation = {solvent, solvent_geom, cavity, concentration_molar | pure_liquid, grid_spacing_bohr}`:
  Garza's (2019) solvation entropy (`S_εα` by default, or `S_ε`) on the gas
  thermochemistry, reported as `thermo.solvation` beside it. The solvent is
  named from Garza's table (a C-PCM job names its solvent only by a dielectric
  constant); water (experimental structure) and the noble gases have built-in
  geometries, every other solvent needs `solvent_geom`.
- `scale_table = {method, basis, source}` looks up a published scale factor
  (NIST CCCBDB, or Kesharwani–Brauer–Martin 2015; method and basis default to
  the job's level; `source` is required only when both list the level), applies
  it to the thermochemistry and adds its published spread to `thermo.uncertainty`
  as heuristic Method terms (quadrature and linear sums over modes), beside any
  Hessian error bars. Refused beside an explicit scale. The default stays unscaled.

`enthalpy`, `solvation` and `scale_table` are refused beside hindered rotors.

## Hindered-rotor jobs

Frequency jobs can replace selected harmonic modes by one-dimensional quantum
rotors. The job-level controls come first; the library layers they compose are
in the next section.

### Supplied-potential rotors (`engine.thermo.rotors`)

**Ordinary supplied-potential rotor jobs (bounded integration verified).**
Ordinary molecular frequency requests accept `engine.thermo.rotors`, an explicit
array of `mode`, `inertia_au`, `offset_hartree`, `coefficients_hartree`, `symmetry`,
`cutoffs` and `tolerances` records. The complete
[supplied-model example](../examples/supplied-rotor.toml) illustrates syntax with a
synthetic diatomic calculation, **not a physical torsion model of that molecule**.
The mode index is zero-based in the original vibrational frequency array (rigid
modes already removed). It must identify a positive mode. The job limits are
128 atoms, 64 selected modes, 64 potential harmonics, 16 scheduled solves and
cutoff 128. The model is refined at `engine.thermo.temperature`; two consecutive
passing intervals are required. Exhaustion fails with `TARGET_UNREACHABLE`.
The underlying frequency route's own method, basis and response limits still
apply; the rotor limits do not expand that electronic-structure domain.

The adapter removes selected modes before the harmonic sum, preserving raw
frequency/ZPE/normal-mode/IR/Raman results. The enclosing thermochemistry U/H/G/S
include torsional contributions, but `zero_point_energy` and
`entropy_vibrational` contain only remaining harmonic contributions.
`thermo.rotors` separately records canonical models, original frequencies,
levels, thermal statistics and executed convergence histories, plus
`ground_energy_correction_hartree` and `entropy_torsional_hartree_per_kelvin`.
An arbitrary supplied-offset ground energy is not automatically harmonic ZPE.
Potentials must use the molecular electronic reference. Harmonic scaling,
quasi-RRHO and isotope masses do not rescale the supplied rotor model.

Omission preserves legacy identities/results; empty arrays canonicalize to
omission, model order is canonicalized by mode, and zero-only trailing Fourier
pairs are removed. Retained-interaction, periodic and relativistic/model routes
refuse the controls. Planning admits a conservative native/retained-data peak
plus bounded cache storage. Cache reuse replays all rotor and thermochemical
derived fields from the canonical models and cached original frequencies; it
is not a full SCF/Hessian audit. `--verify-cache` remains the optional full
recalculation, with additional audit storage beyond the ordinary plan.
No external runtime, new source dataset or dependency is required. Automatic
torsion/inertia construction, molecular scans, coupled rotors, nuclear-spin
statistics and physical validation remain open.
Six workflow adapter, six ordinary-job and two standalone CLI cases verify this
bounded integration, including both Hessian routes, isotope masses, unchanged
raw spectroscopy, resource admission, cache tampering, 1/2/8-worker identity and
full cache audit. All 41 legacy frequency regressions pass, preserving the
existing cancellation-result contract. These are implementation checks, not
validation of a supplied physical torsion model.

### Rigid scan-derived rotors (`engine.thermo.rotor_scans`)

**Fresh rigid scan-derived frequency jobs (bounded RHF path verified).**
The opt-in `engine.thermo.rotor_scans` list explicitly assigns positive original
mode indices, oriented single-bridge axes, bonds/formal charges and all scan/fit/
quadrature/cutoff tolerances. See `doc/examples/rigid-rotor-scan.toml`; its mode
assignment is a plumbing example, not a validated physical torsion assignment.
The first adapter requires an ordinary native analytic-frequency job and rebuilds
that same unscreened full-rank HF/KS reference at every training, midpoint and
closure geometry. Actual default, explicit or named isotope masses feed the
geometry metric. No external chemistry engine, empirical fit or runtime data
is needed. The existing analytic-reference domain remains in force.

Each model must pass the full joint refinement before its selected harmonic mode
is excluded from harmonic sums. Final rotor thermal energies and log partition
are explicitly shifted to the primary electronic reference; entropy and heat
capacity are not origin shifted. Raw frequencies/ZPE, modes, IR and Raman remain
unchanged. `thermo.rotor_scans` retains every fresh SCF energy/iteration count,
executed fit/grid/spectral/quadrature history, final samples/coefficients/levels,
actual masses, reference shift and distinct torsional terms. The combined ground
correction is not total harmonic ZPE. Exhaustion publishes no adopted correction.

Up to eight requested rotors use the native 16-grid/16-cutoff and 64-harmonic
bounds. The full retained/native peak and bounded-cache allowance are checked
before electronic work or cache lookup. Cache freshness recomputes the primary
electronic reference and all scan-derived/thermal evidence, while full cache
verification also replays the Hessian. Cached payloads larger than four MiB miss.
Finite-difference Hessians, mixing scan-derived and supplied
rotor replacements, automatic chemical assignment and physical calibration are
not implemented by this adapter. Native/adaptor tests, independent RHF job
reconstruction, cache-tampering recovery and standalone 1/2/8-worker/full-audit
tests pass, with scoped strict lint and API documentation checks. This verifies
the tested RHF composition, not every underlying HF/KS family or physical
thermochemistry. The capability explicitly names this tested reference scope;
its metadata-only refresh and standalone capability check also pass.

### Relaxed scan-derived rotors

**Relaxed scan-derived frequency jobs (bounded RHF path verified).**
Each explicit `engine.thermo.rotor_scans` model may request a `relaxation` block;
[`examples/relaxed-rotor-scan.toml`](../examples/relaxed-rotor-scan.toml) lists every
control. This opt-in extension of the rigid adapter is verified end to end for
native RHF. Start from a natively optimized primary frequency geometry.
The four-atom bonded `torsion` must have the oriented `axis` as its middle atoms;
the current native domain is 4–32 atoms. Every optimizer force, displacement,
cycle and trust control is explicit. Optional `resolution` requests bounded
numerical recovery; omission retains the strict optimizer, not a default recovery.

Each angle is independently seeded and constrained, then freshly checked with
the same native reference's energy, gradient and analytic Hessian. Local curvature
and response yield a path tangent and variable inertia. Joint refinement retains
all requested grid/model/spectral gates. Both initial and final relaxed zero-angle
geometries must agree with the primary frequency geometry under the explicit
proper-alignment `geometry_tolerance_bohr`; the common-reference energy gates and
one-time thermal shifts also apply. In the verified default path, modes and
divisors remain explicit: rigid-tangent mode matching and rigid-fragment joint
counting are refused here. The model-path matching extension below is separately
verified end to end for RHF.

Each result record's `relaxation` retains optimized geometries, raw gradients,
optimizer/recovery counts, fresh derivative defects, curvature spectra and path
metrics. Grid records distinguish `relaxed_sampling` from rigid `sampling` and
retain unavailable metrics as absent. The evaluation list counts fresh derivative
audits, not every optimizer trial. Memory admission includes retained native/wire
evidence and a bounded, request-sized cache payload allowance. Cache acceptance
rebuilds the primary Hessian/modes and repeats the complete relaxed scan/audit,
then compares the complete typed thermochemistry. A cache hit therefore still
costs a full scientific replay; `--verify-cache` additionally performs the
independent full-job audit. Plan for these costs when running campaigns.
Legacy rigid quotes and omitted request-field identities remain unchanged.
All 28 adapter tests, three molecular integrations and two standalone CLI cases
pass, including independently reconstructed thermochemistry, actual geometry and
path metrics, primary-reference refusal, four deep-cache corruption repairs,
1/2/8-worker identity, reports and full cache audit. Legacy scan/matching/counting
regressions, strict lint and documentation gates pass. Other reference families
remain unverified end to end for this adapter. No external engine, runtime data or
new script is required. Global branch discovery, whole-group relaxed counting and
physical thermochemical calibration remain outside this implemented composition.

### Mode matching for scan jobs (`engine.thermo.rotor_matching`)

**Opt-in mode matching for fresh scan jobs (bounded RHF path verified).**
`engine.thermo.rotor_matching` supplies the four native correspondence gates:
`degeneracy_tolerance_cm1`, `minimum_support`, `minimum_margin` and
`maximum_coupling`. Each `rotor_scans` entry may then omit `mode`; a supplied
index is a checked assertion, not a fallback. Without this option every mode
remains required and legacy inputs/results retain their representation.
All candidate requests must share one canonical explicit topology. Every axis
must pass the native positive-singleton, support, margin, collision and coupling
gates before scans begin; ambiguity fails the job without partial replacement.

Matched records preserve the original request and separately report
`assigned_mode`. `thermo.rotor_scans.matching` retains all original wavenumbers,
transitive groups, mode/group support, local inertias, margins and pairwise
couplings. The convention is `native-matched-rigid-rotor-thermochemistry/1`.
Cache validation rebuilds the primary native Hessian and mode provenance before
replaying correspondence and every scan; no cached selected index is trusted.
The job quote includes native matching's five-MiB serial peak and an additional
32-MiB fresh-mode cache owner. Actual isotope masses are used throughout. This
does not infer chemical candidates, topology, symmetry, global branches or
physical independent-rotor validity. All 19 rotor-adapter, two native RHF matching
integration, three legacy scan integration and two standalone CLI tests pass,
including named/numeric isotope adapter evidence, independent mass metrics,
deep cache tampering, 1/2/8-worker identity and full audit. Strict lint and API
docs pass. The molecular fixture is RHF, not all-reference-family or physical
validation.

### Model-path mode matching

**Model-path matching in ordinary jobs (bounded RHF path verified).**

Explicitly select each candidate's declared motion source with:

```toml
[engine.thermo.rotor_matching]
tangent_source = "model-path"
degeneracy_tolerance_cm1 = 1.0
minimum_support = 0.8
minimum_margin = 0.5
maximum_coupling = 0.2
```

These example gates are explicit numerical choices, not calibrated chemical
criteria. A model with `relaxation` uses its differentiated local stationary-path
tangent; other candidates use native rigid geometry. Omission, or the explicit
`"rigid-fragment"` policy, retains the legacy behavior and canonical identity.
Both policies keep supplied `mode` indices as checked assertions. Omitting a
mode requests adoption only after every local and pairwise matching gate passes.

Relaxed correspondence is evaluated in the exact primary frequency geometry.
The adapter rebuilds the same native analytic-frequency reference and checks
its electronic energy and reconstructed full modes against the primary job;
it does not approximately rotate a final scan tangent back into this frame.
The result's `matching.model_paths` retains raw reference geometry, masses,
gradient/Hessian and one tagged source per canonical candidate, even when output
scan records are reordered by adopted mode. All-rigid model-path requests need
no additional electronic derivative reference and record that absence explicitly.
The convention is `native-model-path-matched-rotor-thermochemistry/1` unless a
separate valid all-rigid joint-counting convention applies.

Negative/soft local paths, ambiguous modes, conflicting explicit assignments,
bad provenance, resource exhaustion and cancellation produce no adopted result.
The complete twelve-MiB native matching peak is priced alongside retained source
copies and the serial electronic callback. Full cache replay reconstructs the
primary sources and every scan and compares complete typed evidence. This can
be expensive; a cache hit does not skip the scientific replay. Relaxed models
still require explicit per-axis divisors and refuse `rotor_counting`: local mode
correspondence is not a whole-group counting proof. Native, ordinary molecular
and standalone RHF verification pass, including six deep cache-corruption
repairs and worker/cache/full-audit checks. This is not broader reference-family,
global-path, counting or physical-accuracy certification. No external chemistry
engine, runtime data download, dependency or new script is introduced.

Capability metadata separates this policy under
`hindered_rotors.fresh_scan_jobs.mode_matching.model_path`, with
`verification_in_progress = false` and `end_to_end_tested_references = ["RHF"]`.
Verified legacy rigid matching
and explicit-mode relaxed scans retain their own completed checkpoints. Relaxed
mode indices are mandatory without this opt-in; explicit divisors remain
mandatory with either policy.

### Joint counting for scan jobs (`engine.thermo.rotor_counting`)

**Joint counting adoption for fresh scans (bounded RHF path verified).**
`thermo::rotor::equivariance::run` rebuilds the complete motion group and derives
its action on every torsion coordinate. It retains repeated angular actions from
distinct nuclear permutations, audits action composition, and analytically checks
the Fourier potential and intrinsic inertia coefficients under every operation.
The potential gate bounds the complete sum, with constant energy origins
cancelling; each inertia is checked relative to its destination mean.
`ModelMismatch` retains all evidence but `into_accepted()` refuses adoption.
No smaller subgroup is substituted when a model fails.

Ordinary analytic-frequency scan jobs opt in through
`engine.thermo.rotor_counting`; all geometry, chart, polynomial and finite-work
controls are explicit. See [the ethane example](../examples/joint-counted-rotor-scan.toml).
Every axis still requires an explicit topology and bridge. A per-axis `symmetry`
may be omitted in this path, or asserted as one; other values are refused.
Without joint counting an explicit per-axis divisor remains required.
Mode assignment is independent: supply `mode`, or opt into `rotor_matching`.

Individual full-circle spectra and their thermal records remain undivided.
The native external order replaces the old rotational divisor, and one
joint/external subgroup index adjusts the combined torsional entropy. Total
entropy and Gibbs energy include both adjustments. Energies, heat capacities,
eigenlevels and unreplaced harmonic contributions do not change. JSON retains
the full group, charts, actions, polynomial checks, work counts and both entropy
adjustments in `thermo.rotor_scans.counting`. Cache acceptance rebuilds this
evidence and every scan; matched jobs also rebuild the Hessian and modes.
The memory quote includes retained native and wire evidence and comparison buffers.

This remains conventional classical symmetry division of finite quantum-rotor
statistics, not an exact quantum-sector partition, nuclear-spin weights,
chemical candidate discovery or physical calibration. The approximate example
is optimized natively in the molecular regressions; a source-use review was
carried out. No external runtime, imported code/data or new dependency is used.
All 474 native optimization tests, 23 rotor-adapter tests, four new molecular
integrations and two standalone CLI tests pass. The new molecular/CLI suites ran
in the existing optimized release profile with unchanged numerical gates,
outside the checkout, empty PATH and normal stacks. Tests cover explicit/matched
mode adoption, the ethane external/joint orders 6/18 and single index 3,
unchanged spectra and energies, resource/cancellation refusal, deep cache repair,
1/2/8-worker identity, reports and full cache audit. This verifies the bounded
RHF path, not broader reference families or physical accuracy.

## Hindered-rotor library

The Rust APIs under `qemicore_opt::thermo::rotor` behind the jobs above, from
the one-dimensional models to scans, scan-derived models and symmetry
counting.

### Constant-inertia rotor model

**Explicit hindered-rotor library model (bounded core verified).**
`qemicore_opt::thermo::rotor::run(ctx, inertia, potential, cutoff, symmetry)`
solves one constant-inertia quantum torsion in a real Fourier basis. Inertia is
in electron-mass Bohr²; `Fourier` supplies a typed Hartree offset and ordered
cosine/sine coefficient pairs beginning at harmonic one. The cutoff is 1–128,
with at most 64 potential harmonics and no active harmonic above the cutoff.
The explicit symmetry divisor (1–64) must divide every active harmonic.

`Spectrum::levels_relative_to_offset` retains ascending levels without losing
small gaps to a large common offset. `Spectrum::thermal(ctx, temperature)`
returns finite-level log partition, ground/mean/Helmholtz energies, entropy and
heat capacity. The supplied energy zero is not moved to a computed potential
minimum. A ground energy is therefore a ZPE only when the caller's minimum
defines zero. The conventional symmetry division does not derive quantum
permutation or nuclear-spin sectors and can yield negative low-temperature
entropy. Energies are Hartree; entropy and heat capacity are Hartree/K.

`workspace_bytes(cutoff)` quotes dense assembly/eigensolver/residual scratch;
inputs and returned levels after the call are caller-owned. Algebraic residuals
do not bound omitted states or establish cutoff convergence. The API does not
identify torsions, build inertia, scan/fit surfaces, replace harmonic modes or
add a job control by itself. Existing RRHO/quasi-RRHO behavior is unchanged;
the separate ordinary-job integration is described above. Automatic molecular
scan/inertia construction and physical validation remain open.

### Rotor cutoff refinement

**Rotor cutoff refinement (bounded native controller verified).**
`thermo::rotor::refinement::run` takes the native inertia/potential/symmetry
and explicit `Settings`: 3–16 strictly increasing cutoffs (1–128), 1–32 strictly
increasing temperatures, and positive tolerances for energy, entropy, heat
capacity, log partition and omitted/retained partition ratio. No empirical
tolerance is selected automatically. Every active harmonic must fit the first
cutoff. Two consecutive adjacent-cutoff comparisons must meet every tolerance
at every temperature, including an analytic-model omitted-state tail guard.

`Refinement` distinguishes `ObservedConvergence` from `CutoffExhausted`, retaining
the full requested schedule and every executed step. `into_converged` refuses
exhaustion with `TARGET_UNREACHABLE`. Comparisons exclude the common potential
offset so a large offset cannot hide changes; returned spectra/statistics restore
it. The final spectrum can be explicitly passed to the mode-replacement adapter.
The logarithmic tail guard concerns omitted eigenvalue indices, not retained
Ritz errors or energy/entropy moments, and is not outward-rounded. Observed
stability is not a rigorous total-error or physical-accuracy certificate.
`workspace_bytes(settings)` includes the largest scheduled native solver and
controller records; returned storage becomes caller-owned. No job control,
surface scan, inertia builder or external runtime is added by this library API.
All eleven controller cases and 45 existing rotor/replacement/thermochemistry
cases pass with empty PATH and normal stacks. Native build, strict library/all-test
lint and warnings-denied documentation also pass; the methodological limitations
above remain applicable.

### Selected-mode replacement

**Explicit selected-mode composition (bounded library adapter verified).**
`thermo::rotor::replacement::run` accepts the ordinary molecular inputs plus
`Replacement { mode, spectrum }` records. Each mode is a unique zero-based
index into the original frequency array with a strictly positive frequency.
Selected entries are excluded before harmonic sums are evaluated; their ZPE,
thermal energy, entropy and soft-mode diagnostics are not counted twice.
Harmonic scales and quasi-RRHO apply only to the remaining harmonic modes.

`Corrected` keeps that harmonic record separate from sorted rotor contributions
and total U/H/G/S corrections. `ground_energy_correction` combines remaining
harmonic ZPE with supplied-offset torsional ground energies; it is not labelled
a total ZPE. Caller potentials must share the electronic reference energy.
`run_with_masses` uses native mass-preserving rotational symmetry but does not
infer an isotope adjustment of supplied rotor spectra. Empty selections retain
ordinary numerical results. Inputs and returned storage after the call are
caller-owned; the workspace quotes include copied data and native scratch.
The domain is at most 128 atoms, 384 frequency entries and 64 replacements.
This library adapter adds no ordinary-job controls and does not certify mode
assignments, potential references, independent rotors or basis convergence.
All eight composition, seven spectrum and 30 legacy thermochemistry tests pass
with empty PATH and normal stacks. Native build, strict library/all-test lint
and warnings-denied documentation pass. These checks verify the bounded native
implementation, not physical rotor accuracy or ordinary-job support.

### Rotor geometry and local inertia

**Molecular rotor geometry and local inertia (bounded native API verified).**
`thermo::rotor::geometry::run(ctx, molecule, topology, axis, masses_u, displacement)`
constructs an explicit rigid-fragment rotation. Supply a connected H-Ar bond
graph, an oriented single bridge bond in zero-based atom indices, one mass in u
per atom and a typed `Angle` displacement within ±2π. Positive angles rotate the second pivot's
component right-handed about the first-to-second axis; this is not an absolute
dihedral target. Input order, the fixed fragment and both pivot positions are
preserved. Rings, disconnected graphs, non-single axes and mismatched topology
are refused. A single bond is not by itself evidence of chemical rotatability.

The result contains the rotated molecule, sorted moving indices, the local
inertia in electron-mass Bohr², the unprojected fragment inertia and a projected
Cartesian tangent in Bohr/radian. The tangent removes overall translation and
rotation in the mass-weighted metric, so it can move both fragments and differs
from the raw geometry derivative. Explicit masses control this calculation;
graph isotope labels do not silently replace them. A conservative one-MiB owner
covers all work for 4–128 atoms, with cancellation and numerical-rank guards.

This is a local rigid-fragment kinetic metric, which can vary with angle. It is
not automatically passed to the constant-inertia spectrum, nor is it a relaxed
path, surface scan/fitting driver, coupled-rotor quantum Hamiltonian or new job
option. Physical validation and automated model construction remain open.
All eight new geometry cases and 56 existing thermochemistry cases pass outside
the checkout with empty PATH and normal stacks. Strict native library/all-test
lint, warnings-denied documentation and method-card/reference checks pass.

### Rigid torsional scans and Fourier fitting

**Rigid torsional scans and Fourier fitting (bounded native API verified).**
`thermo::rotor::scan::run` takes the original molecule, matching topology,
oriented bridge axis, explicit masses, `Settings` and a geometry-to-`Energy`
callback. The callback must rebuild all geometry-dependent electronic objects
and return a converged finite energy. It can call Qemicore's native SCF code;
no external chemistry engine or script is required. This is a rigid scan, not
constrained relaxation or an ordinary-job option.

Controls explicitly choose an odd 5–513-point training grid, 0–64 harmonics,
symmetry divisor, positive Hartree tolerance and positive callback workspace
quota. At least `2*harmonics+3` points are required. The driver also evaluates
an equally sized midpoint grid and fresh full-turn closure, for `2*points+1`
callback calls. Each geometry is rebuilt from the same original, so rotations
do not accumulate. The complete workspace is funded before work; callbacks
receive separately capped funded contexts with shared cancellation/progress.

The result retains both grids, closure, fitted `Potential`, diagnostics and
`ObservedAgreement` or `SamplingMismatch`. Use `into_accepted()` to refuse a
poor fit. `potential.fourier()` exposes the native solver's potential view but
does not by itself establish acceptance. Energies are relative to the sampled
zero-displacement electronic energy, retained separately—not an inferred minimum.
The supplied symmetry removes forbidden harmonics; resulting discrepancies
must still pass. Reported inertia reference/range/span does not silently select
a constant-inertia approximation.

Finite-grid checks can expose some aliases but cannot exclude harmonics aliased
on both grids or narrow unsampled features. Callback error and rounding also
remain. The scheduled refinement API below adds explicit grid and reference-inertia
selection checks. Bounded relaxed scans and local metric audits are described
below; adaptive/refined relaxed sampling, constructed-model job integration and
physical validation remain open.
All eight scan regressions and 64 earlier thermochemistry cases pass, together
with a native RHF/STO-3G integration case using independently rebuilt sampled
energies and an off-grid fit check. Final-source runs use empty PATH and normal
stacks outside the checkout. Strict native library/all-test and integration lint,
warnings-denied documentation and method-card/reference checks pass. These are
implementation and native-composition checks, not physical rotor benchmarks.

### Relaxed torsional scans

**Relaxed torsional scans (bounded native API verified).**
`thermo::rotor::scan::relaxed::run` takes a molecule, matching explicit topology,
a four-atom bonded torsion, explicit masses, settings and a native energy/gradient
callback returning `(Energy, Vec<[f64; 3]>)`. Every training, midpoint and closure
point starts from an independently rebuilt rigid rotation of the original input.
The existing internal-coordinate RFO optimizer holds that seed's dihedral and
relaxes the other coordinates. This scalar-coordinate path supports 4–32 atoms,
at most 512 generated primitives and at most 10000 cycles per point. Singular or
incomplete charts and cycle exhaustion are refused, without a Cartesian fallback.

Settings contain the existing scan controls, explicit optimization thresholds
and a positive typed `closure_rmsd_tolerance`. Each final geometry receives a
fresh electronic energy/gradient evaluation. Energy must agree with the optimizer
within the scan tolerance; freshly projected forces and the held dihedral must
pass their convergence checks. The callback must rebuild all geometry-dependent
objects and supply a converged finite energy and correct raw Cartesian gradient.
Final records retain geometries, raw gradients, energies, targets, cycle/callback
counts and audit diagnostics, not full optimization trajectories. Relative
energies reference the *relaxed* zero-displacement point, not a presumed minimum.

`ObservedAgreement` requires training and independently relaxed midpoint fit
errors, fresh full-turn energy closure and properly aligned atom-order-preserving
geometry closure to pass. `SamplingMismatch` retains the evidence;
`into_accepted()` refuses it. Errors/cancellation produce no partial scan. The
whole four-MiB owner, native optimizer quote and callback quota are parent-funded;
nested optimizer/callback contexts preserve quotas and retained-child ownership.

No relaxed-path inertia is returned: a rigid seed's inertia is not that kinetic
metric. First-order stationarity is not minimum-curvature or global-basin
certification, and independent seeds do not establish branch continuity. Finite
grid aliases and callback rounding remain possible. The separate local path and
scan-wide audit APIs below provide curvature and relaxed-path metric evidence.
Adaptive relaxed sampling, constructed-model jobs and physical validation
remain open. No external chemistry package, new dependency, data or script is
required; a source/licence review was carried out.

All eight new relaxed-scan cases pass within the full 326-test native optimization
suite, alongside all three native RHF scan integration cases (329 total).
Verification covers independent closed-form relaxed minima and off-grid energies,
fresh-audit/cycle failures, energy-versus-geometry closure, resource/cancellation
ownership, upper bounds, branch cuts and worker identity. The RHF case checks
actual energy lowering and independently rebuilt final energies/gradients.
Final-source runs use empty PATH and normal stacks outside the checkout. Strict
native library/all-test and integration lint, warnings-denied API documentation
and method-card/reference checks pass. These checks do not establish physical
barrier accuracy or constrained minimum curvature.

### Local relaxed-path curvature and inertia

**Local relaxed-path curvature and inertia (bounded native API verified).**
`thermo::rotor::path::run` accepts a finite 4–32-atom geometry, four distinct
dihedral indices, explicit masses in u, a raw Cartesian energy gradient/Hessian
and explicit thresholds. It uses native analytic dihedral derivatives to check
`g = lambda C` and form `L = H(E) - lambda H(q)`. The coordinate-curvature term
is essential at constrained stationary points with a nonzero reaction force.
Raw energy-Hessian projection alone is not this minimum test.

All `3N-7` free Cartesian curvatures are retained. `ResolvedMinimum` requires
every eigenvalue to exceed the requested absolute curvature floor, relative floor
times the largest absolute free curvature, and a numerical floor derived from
eigenpair residuals, dimension, machine epsilon and raw-Hessian scale (retained
through Lagrangian subtraction). This numerical policy is not
an outward-rounded eigenvalue bound. A resolved negative
eigenvalue yields `NegativeCurvature`; other insufficiently positive spectra yield
`Unresolved`. Neither status returns a metric, and `into_metric()` refuses it.
Inconsistent raw derivatives, stationarity, rigid invariance and numerical audits
are errors, not a usable partially checked result.
The raw-input symmetry check precedes Lagrangian construction. Its pre-averaging
asymmetry is retained and included in the numerical floor; symmetric averaging
prevents input-scale antisymmetric roundoff from being amplified by cancellation.

For a resolved local minimum, differentiated stationarity gives `C t = 1` and
`Z^T L t = 0`. External motion is then removed in mass-weighted coordinates.
The result retains a zero-momentum Cartesian tangent in Bohr per radian and local
inertia in electron-mass Bohr squared. The tangent follows increasing **absolute
dihedral**, not a presumed sign of the rigid-scan displacement. Mass changes
alter the zero-momentum frame and kinetic metric; supplied electronic derivatives
remain unchanged. No average/constant inertia is selected implicitly.

`stationarity_tolerance` is in Hartree/Bohr; `curvature_floor` is in
Hartree/Bohr squared. `relative_curvature_floor` and `hessian_tolerance` are
positive dimensionless thresholds no larger than one. The latter checks the
relative rigid block of the Lagrangian Hessian; approximate input consistency can
dominate the reported mass-projected response residual. The full eight-MiB peak
is funded before differentiation. Invalid, cancelled or underfunded calls return
no partial result. Derivative computation and its workspace are separate.

These checks concern the supplied local derivatives. Approximate Hessians remain
approximate, and algebraic audits do not bound their bias. No global-basin,
branch-continuity, exact-minimum or physical-accuracy certificate follows.
Adaptive relaxed-grid refinement, scan-derived variable-inertia models and constructed-model
ordinary jobs remain open. The implementation is original and native, and a
source-use review was carried out; no external package, dataset or script is required.

All eight new path cases pass within the full 334-test native optimization suite,
alongside all four native RHF scan/path integration cases (338 total). Independent
closed-form relaxed paths, classical momentum equations and displaced geometries
check the tangent and inertia; native RHF compares analytic and two-step numerical
Hessians with independently relaxed neighbors. A cancellation regression exposed
antisymmetric roundoff and now passes after the production symmetry correction,
with its assertions and tolerances unchanged. Final-source executables pass with
empty PATH and normal stacks outside the checkout. Strict native/integration lint,
warnings-denied API documentation and method-card/reference checks pass. These
are local implementation/composition tests, not calibrated physical rotor data.

### Scan-wide relaxed curvature and metric audit

**Scan-wide relaxed curvature and metric audit (bounded native API verified).**
`thermo::rotor::scan::relaxed::audit::run` borrows a complete native relaxed scan
and explicit masses, then requests fresh energy, raw gradient and Hessian at
every training, midpoint and full-turn geometry. It validates grid/identity/held
coordinate consistency and checks fresh energy/gradient agreement. Source status,
potential, diagnostics and optimizer summaries are not adopted as evidence.
Fresh relative energies are refitted and energy/geometry closure is recomputed.

Each point retains local Lagrangian curvature and, only at a resolved constrained
minimum, its zero-momentum tangent and inertia. Negative or unresolved points do
not stop sampling; their counts remain explicit and prevent acceptance. A complete
sampled inertia range is supplied only when all points are resolved. Endpoint
inertia agreement is checked separately. `into_accepted` requires all fresh fit,
closure and local-curvature checks. No average or constant-inertia model is made.

The bounded 4–32-atom, odd 5–513-point API funds four MiB of retained evidence and
one transient Hessian plus the larger of the eight-MiB path workspace and explicit
callback quota. The borrowed scan remains caller-owned. Capped callback descendants
retain parent funding; cancellation, malformed/inconsistent derivatives and native
numerical failures return no partial audit. Finite samples do not establish seed
optimizer history, a continuous/global branch, unseen-grid bounds or physical
accuracy. Adaptive relaxed refinement, scan-derived variable-inertia models and constructed-model
job adoption remain separate open work. No new runtime, dependency or data is needed.

All eight audit cases pass within the 342-test native optimization suite, alongside
all five native RHF integration cases (347 scoped scientific cases). The full RHF
grid initially checked 19 native analytic Hessians and three independent local
analyses using a native-converged zero-angle reference. After the small-motion
optimizer correction, the complete audit also passes from the original rough
reference (3111.18 s), with unchanged optimizer/audit thresholds.
Final-source binaries pass outside the checkout with empty PATH and normal stacks;
strict lint, warnings-denied API documentation and method-card/reference checks
pass. Separate tight electronic controls can expose numerical energy-resolution
refusals; strict paths still refuse unresolved uphill steps, while explicitly
selected bounded recovery retains its evidence. Neither the passing rough fixture
nor a prepared reference establishes arbitrary-seed robustness.

### Removed scan-grid refinement drivers

**Scan-grid refinement drivers (removed 2026-11-18).** Two stand-alone
library drivers once repeated a scan on increasing grids:
`thermo::rotor::scan::refinement::run` (rigid scans, with the
reference-inertia approximation `reference_inertia_model`) and
`thermo::rotor::scan::relaxed::refinement::run` (independently seeded relaxed
scans). Neither was reached by a job, and both were removed as dominated by
the joint model-grid and spectrum refinement below
(`thermo::rotor::scan::model::refinement`), which refines the grid together
with the variable-inertia model and the spectrum and is what every rotor job
runs. What remains of them: `scan::model::refinement::{MAX_STEPS, Status}`
(now defined there) and the relaxed comparison
`scan::relaxed::refinement::{Changes, compare}`, which the joint refinement
uses for its shared-angle and reference-geometry checks.

### Variable-inertia quantization

**Supplied variable-inertia quantization (bounded native API verified).**
`thermo::rotor::variable::run` takes an `Inertia` Fourier polynomial in
electron-mass Bohr squared, a Hartree `Fourier` potential and explicit `Settings`.
It selects the intrinsic one-dimensional Laplace–Beltrami operator
`-1/(2 sqrt(I)) d/dtheta [1/sqrt(I) d/dtheta]` on the periodic circle, with
measure `sqrt(I) dtheta`. This is not the flat-measure inverse-inertia operator,
nor an automatic full-dimensional molecular Hamiltonian reduction.

The real angular Fourier basis has a nontrivial weighted overlap. Native overlap
whitening and symmetric eigendecomposition are followed by independent generalized
residual and weighted-normalization checks. The potential offset stays outside
diagonalization and grid comparisons. No mean-inertia approximation is made:
the Fourier constant only normalizes the integration measure, whose overall
constant cancels from the generalized eigenproblem.

The model accepts cutoff 1–128, up to 64 harmonic pairs and symmetry 1–64.
Every active potential and inertia harmonic must fit the cutoff and respect
the symmetry. A conservative Fourier triangle envelope must be positive with
lower/upper ratio above 1e-8; this can refuse positive polynomials and is not
an outward-rounded enclosure. Numerically singular overlaps are also refused.

Specify odd `points` in 5–4095, strictly greater than `2*cutoff+64`, positive
typed `energy_tolerance` and dimensionless `overlap_tolerance` in (0,1]. The
controller evaluates `N, 2N+1, 4N+3` points at the same cutoff. Both adjacent
intervals must meet the overlap-entry, Hamiltonian-entry and all-level tolerances.
`QuadratureMismatch` retains both discrepancies and the last spectrum;
`into_accepted()` refuses it. The result also keeps inertia envelopes and all
three conditioning, generalized-residual and normalization records.

The sixteen-MiB full peak is funded before numerical allocation. Native errors,
nonfinite arithmetic, memory failure and cancellation return no partial result.
The final `Spectrum` supplies the existing finite-level thermal statistics;
quadrature agreement does **not** establish angular-cutoff or thermal-tail
convergence. The constant-inertia cutoff controller above does not apply to
this operator; use the separate variable-inertia controller below. Scan-to-model fitting, full molecular reduction,
ordinary-job adoption and physical validation remain separate work. A
source/licence review was carried out; no external runtime is required.

All twelve new cases pass within the full 375-test native optimization suite:
an exact varying-metric arc-length oracle, direct weighted weak-form quadrature,
constant-inertia equivalence, explicit quadrature mismatch, insufficient-cutoff
counterexample, origin/offset/scaling/symmetry and extreme-energy invariants,
overflow, exact resources, cancellation, maximal sizes and worker identity.
The final executable passes outside the checkout with empty PATH and normal
stacks. Strict library/all-test lint, warnings-denied API docs and method-card/
generated-reference checks pass. No physical rotor calibration is implied.

### Variable-inertia cutoff and thermal refinement

**Variable-inertia cutoff/thermal refinement (bounded native API verified).**
`thermo::rotor::variable::refinement::run` composes the supplied intrinsic model
with three to sixteen increasing cutoffs and one to thirty-two increasing
temperatures. `Settings::quantization` supplies the native baseline controls;
its cutoff must equal the first scheduled cutoff, and its fixed quadrature
point count must admit every scheduled cutoff. The complete schedule is
validated before the seventeen-MiB parent-funded peak is reserved.

Every cutoff recomputes all three native quadrature grids. History retains both
matrix/all-level discrepancies and all three algebraic audit records, including
quadrature mismatch. Two consecutive cutoff intervals must have **both endpoint
quadratures accepted**, all-temperature ground/mean/Helmholtz-energy, entropy,
heat-capacity and log-partition changes within their explicit tolerances, and
the current omitted-partition diagnostic passing. Any failed gate resets the
counter. `CutoffExhausted` preserves the history, last complete quantization
and statistics; `into_converged()` refuses it. No quadrature tolerance adapts
silently to cutoff growth.

For this intrinsic operator, arc length gives a free circle with circumference
`L = integral sqrt(I) dtheta`. Cauchy–Schwarz implies
`L² <= (2*pi)² I_mean`, so the free kinetic levels are at least `m²/(2 I_mean)`.
Min-max comparison with the Fourier potential envelope gives a paired Gaussian
omitted-partition diagnostic. `kinetic_lower_scale` reports this tail-only lower
scale; the actual operator still retains its nonconstant inertia and measure.
The result retains the potential envelope and maximum log tail ratio over all
requested temperatures. This is not an outward-rounded bound on numerical Ritz
levels, total errors, entropy or heat-capacity tails. Numerical quadrature and
retained-level errors remain outside that analytic-model estimate.

The potential constant is excluded from intermediate statistics/comparisons and
restored only for final spectrum/statistics, preserving small observable changes
even beside a large absolute energy. Native errors, arithmetic overflow, memory
failure and cancellation (including final progress) return no partial result.
No scan fitting, physical model selection, ordinary-job adoption or calibration
is implied. No external chemistry engine is required.

All twelve new controller regressions pass within the full 387-case native
optimization suite, run outside the checkout with empty PATH and normal stacks.
They cover independent arc-length statistics and larger-cutoff quantization,
tail/refusal gates, reset logic, offset invariance, validation, resources,
cancellation, maximum bounds and worker identity. Strict library/all-test lint,
warnings-denied API docs and method-card/generated-reference checks pass.

### Scan-derived variable-inertia models

**Scan-derived variable-inertia construction (bounded native APIs verified).**
`thermo::rotor::scan::model::run` executes a fresh rigid scan before fitting the
inertia samples. `run_relaxed` takes a relaxed scan and derivative callback and
rebuilds the complete native curvature/path-metric audit before fitting. It does
not adopt stored status, potential or optimizer-summary fields as fresh evidence.
The returned `Construction` retains the complete fresh scan/audit and an optional
owned `Model`. Missing negative/unresolved relaxed metrics leave the model absent.

Supply inertia `Settings { harmonics, relative_tolerance }` independently of
potential-fit controls. Inertia harmonics are 0..=64 with at least `2*harmonics+3`
training points. The source symmetry applies to both fits. Each inertia error is
divided by the sampled zero-angle inertia: training residual, held-out midpoint
residual, full-turn fitted residual and raw endpoint closure must separately pass
the positive relative tolerance (at most one). Projection is normalized before
restoring electron-mass Bohr-squared units; inertia is not treated as an energy.

The coefficient triangle envelope must meet the intrinsic quantizer's positive
conditioning guard. `SourceMismatch`, `InertiaMismatch` and `UnsupportedInertia`
are retained rather than clipped or converted to a constant-inertia fallback.
`into_accepted()` refuses all three. The model keeps separate fit/envelope gates,
even when the source also fails. `model.inertia()` and
`model.potential.fourier()` borrow inputs for explicit variable-inertia quantization
or cutoff refinement; obtaining these views alone does not imply acceptance.
The caller still supplies compatible cutoff, quadrature and thermal controls.

Potential energy remains relative to `model.reference_energy`, the sampled
zero-angle electronic energy, not an inferred minimum. Angular origin and
direction remain those of the scan. The relaxed displacement increments the
absolute held dihedral with derivative one, so no extra coordinate Jacobian is
inserted. This composes the specified intrinsic reduced model; it is not a full
molecular rovibrational derivation or electronic-state/branch-tracking procedure.

`workspace_bytes` and `relaxed_workspace_bytes` quote four MiB for retained
evidence/model/scratch plus the full native scanner or auditor peak. The whole
quote is parent-funded before callbacks, whose native quotas stay enforced.
Domain, callback, numerical, memory and cancellation errors return no partial
construction, including cancellation at final progress. Finite fit mismatches
retain evidence. Grid/cutoff convergence, unseen aliases, global branches,
physical calibration and ordinary-job adoption remain separate responsibilities.
No external engine, dataset or runtime is required; an original source-use and
licensing review was carried out.

All thirteen new construction cases pass within 400 final-source native tests,
including analytic metric/arc-length references and separately rebuilt relaxed
audits. The native RHF integration passes 51 scan evaluations, fresh off-grid
energy/inertia comparisons and intrinsic quantization. Strict native/tool and
integration lint, warnings-denied docs and 46 card-check units pass. Scientific
executables run outside the checkout with empty PATH and normal stacks. The
older full eight-case integration replay also passes, including its long fresh-
Hessian audit (3591.15 s). No physical calibration is
inferred, and this does not verify the later joint-refinement controller.

### Joint model-grid and spectrum refinement

**Joint model-grid and spectrum refinement (bounded native APIs verified).**
`thermo::rotor::scan::model::refinement::{run, run_relaxed}` repeats fresh
construction on 3–16 increasing odd model grids. The relaxed entry point performs
independently seeded scans and fresh derivative audits, not warm-started points
or adoption of caller-edited summaries. Keep source, potential/inertia fit,
quadrature, cutoff and temperature controls fixed. Baseline point counts and
symmetry must match; both requested harmonic counts must fit the first cutoff.
All later grid/cutoff controls are checked before callbacks.

Each accepted construction gets a complete independent variable-inertia
cutoff/thermal refinement. Source, fit or positivity failure retains diagnostics
and skips its spectrum. Two consecutive model-grid intervals must pass both
endpoint construction and spectral statuses, potential/inertia difference
envelopes and all six thermal observables at every temperature. Both electronic
references must remain within tolerance of the first grid. Relaxed work also
checks first-reference and exactly shared training/midpoint/closure geometries.
Any failure resets the interval count; exhaustion is not convergence.

Inertia differences use the first available complete model's sampled zero-angle
inertia, retaining its grid and never substituting a mean inertia. Cross-grid
thermal comparisons keep each potential's constant and include the adjacent
electronic-reference difference, comparing in a common frame without adding
either huge absolute electronic reference. The reference shift changes energy
and log partition, not entropy or heat capacity. Raw inner spectra remain
relative to their respective sampled references. History retains every full inner refinement or its
explicit absence, all diagnostics and reset counts. The final construction and
final relaxed scan remain available on exhaustion. `into_converged()` refuses
exhaustion with `TARGET_UNREACHABLE`.

The entire quote is 32 MiB for overlapping sources/models and bounded histories
plus the maximum serial native peak, funded before callbacks. Returned storage
becomes caller-owned. Domain, native/callback, arithmetic, resource and
cancellation failures return no partial result, including final-progress
cancellation. This is observed finite-grid stability, not global branch coverage,
full rovibrational reduction, a rigorous total-error bound, physical calibration
or ordinary thermochemistry-job adoption. No external engine or data is required.
All 415 native optimization tests pass (60.73 s), including fifteen new joint
cases. The positive relaxed fixture uses explicitly requested bounded recovery;
all original force/displacement thresholds and recovery evidence are checked,
and a separate test preserves the strict-source refusal. No implicit recovery
or tolerance relaxation is introduced. The new native RHF integration passes
201 scan evaluations, independent final construction/refinement replay and
larger-cutoff comparisons (27.46 s). Both executables ran outside the checkout
with empty PATH and normal stacks. Strict native/integration lint,
warnings-denied API docs and method-card/generated-reference checks pass.
These checks are not physical calibration or ordinary-job adoption.

### Rotor-mode correspondence

**Local rotor-mode correspondence (bounded native API verified).**
The native `thermo::rotor::correspondence::run` API accepts explicit candidate
axes/topology, actual masses and the complete sorted unscaled harmonic basis.
Cartesian-unit mode displacements are converted to mass-weighted directions;
normalization, effective masses, mutual orthogonality and absence of external
motion are checked without repairing the inputs. Caller-owned provenance must
still ensure that modes and geometry describe the same electronic surface.

Explicit `Settings` supply a nonnegative adjacent-frequency grouping tolerance
in cm^-1, minimum group support and margin in (0,1], and maximum squared tangent
coupling in [0,1). Grouping is transitive. Scores of entire groups are invariant
to orthogonal changes within each group; individual scores need not be. Imaginary
and zero modes are not filtered out before choosing a winning group. Nonpositive
or multimode winners, weak/competing evidence, collisions of locally eligible
proposals and excessive candidate coupling have explicit reasons and no assigned
mode. No second-choice or input-order tie resolution is used.

The result retains all mode/group overlaps, raw captured fractions, local inertias
and unordered candidate couplings. `all_assigned()` reports only that these local
gates passed. It does not certify chemical rotatability, independent rotors,
physical accuracy or any Hamiltonian reduction. One to 64 distinct candidate
axes and 4–128 atoms are supported with five MiB admitted before work. Invalid
domains, memory exhaustion and cancellation return no partial result. Returned
evidence becomes caller-owned. No bonds/axes/symmetries are inferred; the opt-in
ordinary-job adapter is described separately above. All 427 optimization tests
(including eleven new correspondence/scale cases) and a native RHF/two-isotope
integration against independently projected two-step geometry differences pass
outside the checkout with empty PATH and normal stacks. Strict lint and
warnings-denied API docs pass. Verification also exposed and fixed small-Hessian
scaling in shared native vibration analysis: the projected matrix is normalized
before eigensolution and eigenvalue units restored afterward. Matching guards
are unchanged; this is numerical verification, not physical calibration.

### Axial rotor cyclic groups

**Axial rotor cyclic groups (bounded native API verified).**
`thermo::rotor::axial_symmetry::run` takes one explicit single-bridge axis,
connected labelled topology, actual masses and explicit `Settings` containing
`position_tolerance_bohr` and `max_search_nodes`. It checks both rigid fragments
using graph- and mass-preserving permutations, fixing each pivot and comparing
every generator power with its axial rotation. Every candidate order through
fragment size minus one is retained, including rejected orders. Complete accepted
groups include global-index generators and all-power residuals in Bohr.

`Resolved(n)` requires accepted orders to be exactly the divisors of one maximal
group. `UnresolvedAtTolerance` and `NonclosingOrderSet` do not select a group or
relative repeat. The shared assignment-node ceiling applies to both fragments;
exhaustion and cancellation return errors without partial evidence or order-one
fallback. The existing 4–128-atom geometry domain and metric guards apply. Two
MiB are admitted before work; returned evidence becomes caller-owned.

`relative_repeat_order` is the LCM of resolved fragment orders, not an adopted
thermochemical symmetry divisor. This API neither selects chemical candidates
nor changes jobs, nuclear-spin counting or partition functions. Complete
internal/external counting and ordinary-job adoption remain open. Original
Apache-2.0 implementation; a source-use review was carried out. No external
runtime, imported implementation/data, dependency or new script is required.
All 438 optimization tests, including eleven axial-symmetry cases, and the native
RHF methanol integration pass outside the checkout with empty PATH and normal
stacks. The molecular check distinguishes electronic energy periodicity from
mass-preserving nuclear permutations; it is not physical thermal calibration.
Strict native/integration lint and warnings-denied API documentation also pass.

### Joint rigid-torsion counting

**Joint rigid-torsion counting (bounded native API verified).**
`thermo::rotor::counting::run` takes explicit topology, actual masses, a family of
single-bridge axes and explicit numerical/work controls. It discovers complete
proper-rotation permutations, not just the abelian operation list used by orbital
character tables, and recomputes axial generators. Full model discovery cuts all
selected bridges into rigid components, adds each incident hinge's opposite pivot,
and searches every labelled automorphism preserving the selected edges. Each
augmented fragment must admit a proper rigid fit. This includes permutations
requiring combined motions that are absent from the reference's rigid subgroup.
`model_operations` retains all fragment residuals; `augmented_fragments` identifies
their atom lists. `compound_generators` records additional model members needed
to generate the complete admitted set. Products outside that set are refused.
Without selected torsions, both fit controls must admit the same rigid group;
their numerical differences cannot create an internal counting factor.
The entire proper set must close, every generator must preserve the selected axis
family, and the normalized mass-tangent Gram matrix must pass the explicit rank
gate. An operation exchanging an active axis with a frozen one is refused, not
silently dropped. Duplicate undirected axes are invalid; accepted axes and full
permutation evidence are canonically ordered.

`orders.external`, `orders.joint` and `orders.internal_index` describe the full
SO(3)/full-circle rigid-torsion configuration model. The last is a subgroup index;
the external subgroup need not be normal. These are classical configurational
counts, not quantum nuclear-spin sectors or a per-axis factorization. Their use
with an approximate Hamiltonian still requires its energy and measure to respect
the same model. Existing explicit job and spectrum divisors are unchanged.

External and `fragment_rms_tolerance_bohr` tolerances are unweighted proper-fit RMS
in Bohr, distinct from the axial maximum-atom tolerance. Both RMS and maximum fit
residuals are retained. Separate external/model/per-axis assignment limits (including
`max_model_search_nodes`), a shared product ceiling and a group-order
ceiling yield no partial counts on exhaustion. `workspace_bytes` prices complete
retention before work for 4–128 atoms, up to 64 axes and a caller-selected group
cap up to 65536. A source-use review was carried out; the implementation uses
native alignment and original group closure, without GAP or new dependencies.

All 459 final-source optimization tests and the native RHF integration pass
outside the checkout with empty PATH and normal stacks. This includes independent
Cartesian enumeration at a generic propane conformation, geometry-driven
nonclosure, isotope labels, resource/cancellation limits, maximum domains and
native electronic-energy checks. Strict native/integration lint and
warnings-denied API docs pass. This is not physical thermal calibration or
automatic adoption of a divisor by ordinary jobs.

## Anharmonic intensities, resonances, partitions and hybrid levels (`engine.anharmonic`)

Seven further members of `engine.anharmonic`, each absent unless asked (absent,
the job, its numbers and its run id are what they were; present, written back
with every default spelled out). Mode indices are zero-based positions in
`anharmonic.harmonic` (ascending wavenumber).

- `intensities = {max_quanta}` (default 2, at most 3) computes the SCF dipole —
  nuclear term included, about the coordinate origin, from the same SCF as the
  gradient on the analytic RHF/UHF route (one more SCF on ROHF or a
  finite-difference gradient) — at every
  displaced geometry of the force field, assembles the dipole surface
  (`qemicore_opt::anharmonic::displacements`) and reports second-order
  anharmonic IR intensities of fundamentals, overtones and combinations
  (`anharmonic.intensities`: band origins, transition moments, km/mol, the
  double-harmonic value of each fundamental, polyad weights, the dipole route
  spread). The dipoles are always gas-phase: an anharmonic job in an
  environment is refused.
- `resonances = {preset, fermi_coefficient, darling_dennison, second_order_couplings}`
  runs the full resonance treatment on GVPT2's window and treatment
  (`engine.anharmonic.gvpt2`, its defaults when absent): the Fermi coefficient
  test `|W/Δ|`, 1–1 and 2–2 Darling–Dennison detection (defaults 100 cm⁻¹
  window, 10 cm⁻¹ coupling) and VPT2+K couplings; `preset = "literature"` is
  the Yang–Bloino protocol (coefficient 0.4, both Darling–Dennison classes) and
  is written back as its members. With every addition off the levels are
  GVPT2's to the bit. Result `anharmonic.resonances`.
- `threshold_free = {variant, alpha, beta}`: `"hdcpt2"` (default; the switch of
  Piccardo, Bloino and Barone 2015 eq 73, `α = 1` cm², `β = 5e5` cm⁻²) or
  `"dcpt2"`. Smooth constants and zero-point energy for thermochemistry; not
  the method to read single bands from. Result `anharmonic.threshold_free`.
- `selected_vci = {states, selection_threshold, pt2_threshold, max_configurations, max_iterations, symmetry_tolerance}`
  (defaults 8, 2 and 0.1 cm⁻¹, 10⁶, 50, one block) runs heat-bath selected
  VCI on the job's Watson Hamiltonian **in place of the dense VCI**: the
  dense VCI then neither runs nor is admitted against its 4096-configuration
  ceiling, `anharmonic.vci` is absent from the result (and its truncation
  from the canonical document), and `engine.anharmonic.vci` beside
  `selected_vci` is refused by name. A job without `selected_vci` runs the
  dense VCI exactly as before. Each state's Epstein–Nesbet correction is
  reported on the state as its error estimate (not in the energy budget),
  with intensities when dipoles were computed. The selected space's sparse
  workspace (the space, the sparse Hamiltonian over it and the
  second-order perturbers, bounded only by `max_configurations`) is not in
  the plan's memory figure, which says so.
- `ensemble = {martin_grid, dd_grid, coefficient_grid, variants, max_quanta, frequency_tolerance, intensity_tolerance, intensity_floor, min_weight, escalation}`
  reruns the polyad stage over the threshold grid (defaults 5 × 5 × 4 plus
  VPT2, DVPT2, DCPT2, HDCPT2) and reports per band the reference value (the
  `resonances` treatment when present, else the literature protocol), the
  spread across members — a model-form sensitivity, not a confidence interval —
  the mixing, and, for a band whose spread, intensity spread or mixing passes
  its tolerance, the escalation to a local selected VCI with its residual
  error (`escalation = {enabled, couplers, min_coupling, max_modes, levels, selection_threshold, pt2_threshold}`).
- `hybrid = {method, functional, basis, geom, warn_overlap, min_overlap, rescale}`
  takes the cubic and quartic constants (and dipole derivatives) from a second,
  lower level with an analytic gradient, at that level's own stationary
  geometry (`geom`; absent, the job's, which must then be stationary there
  too), after a Duschinsky gate: a matched `J²` below `warn_overlap` (0.9)
  raises `ANHARMONIC_HYBRID_OVERLAP`, below `min_overlap` (0.7) refuses. The
  cost is a lower-level Hessian and force field beside the job's Hessian.
  Result `anharmonic.hybrid`.
- `partition = {primary, auxiliary | auxiliary_threshold}` evaluates only the
  primary stencil and the auxiliaries' singles (automatic auxiliaries by
  `max_p |φ_ppτ|/ω_τ ≥ 0.02` from the primary constants); spectators stay
  harmonic. Result `anharmonic.partition` (evaluations against the full
  count, undetermined constants, fundamentals). Every constant with a
  primary index is exact; the auxiliaries' own fundamentals lack the
  couplings among non-primary modes (`φ_aajj`, `φ_ajk`), so they are not
  full GVPT2 levels — read the primary bands.

Refused by name, at the plan and the run alike and before any SCF: values out
of range, `partition` with `four_mode_quartic` or `hybrid`, `hybrid` with
`four_mode_quartic`, a lower level equal to the job's or without an analytic
gradient, a `hybrid.geom` with other atoms, and partition modes out of range.

## MD infrared spectra (`task.md.dipoles`, `task.md.ir`)

`task.md.dipoles = true` records the SCF dipole (nuclear term, coordinate
origin, same SCF as the step's gradient) of every MD evaluation as
`md.dipoles`. `task.md.ir = {window, max_lag_fraction, padding, quantum_correction, blocks, max_wavenumber, min_wavenumber, peak_threshold, reference, match_tolerance}`
(defaults Hann, 0.5, 8, none, 1, 4500 and 50 cm⁻¹, 0.02) implies the dipoles
and reports `md.infrared`: the dipole-derivative autocorrelation spectrum,
peaks with block standard errors (`blocks ≥ 2`), the natural resolution and
the Nyquist limit. `quantum_correction = "harmonic"` returns the same spectrum
as `"none"`: the harmonic correction `βħω/(1 − e^{−βħω})` on the dipole
spectrum, under the quantum absorption prefactor `ω(1 − e^{−βħω})`, is `ω²`
times the dipole spectrum, which is the line shape reported (until 2026-11-30
the factor was applied to it a second time). An MD job computes no frequencies of its own, so a
comparison takes supplied bands (`reference = [{label, wavenumber}]`, matched
within `match_tolerance`, default 100 cm⁻¹); each matched gap is reported with
a heuristic Method error term on the reference transition energy inside the
block, not in the energy budget. At least 16 dipoles (steps + 1) are needed.

## MD: the SCF of each step started from the step before (`task.md.scf_start`)

*Added 2026-11-22. `qemicore_workflow::md`; tests
`tests/tests/md_scf_start_jobs.rs`.*

By default every step of an MD job converges its SCF from the job's
configured guess, as a gradient job at that geometry would.
`task.md.scf_start = "previous"` starts it from the occupied orbitals the step
before converged to, Löwdin-orthonormalized in the new geometry's metric — the
start the seeded Hessian uses across its stencil
(`qemicore_scf::guess::guided::ReferenceOrbitals`), with its never-worse check
and its fall-back to the configured guess when the carried orbitals fail it or
the SCF from them does not converge. Analytic RHF and UHF gradients only
(Hartree–Fock and Kohn–Sham); a finite-difference gradient and ROHF are
refused under `task.md.scf_start`. `"guess"` is the job without the member;
`"previous"` is written back and is another job.

The surface is the same and the trajectory is deterministic, but it is not
the default trajectory to the bit: each SCF stops at the same threshold from
a different start. `md.scf` reports `first_iterations` (from the guess),
`later_iterations` (summed) and `later_evaluations`.

**What it buys, measured** (CLI, release build, 2026-11-22, SCF convergence
1e-8, 0.5 fs, 300 K):

| Trajectory | Iterations a step, guess → previous | Wall time, guess → previous | Largest energy difference between the two runs |
|---|---|---|---|
| water RHF/def2-SVP, 50 steps | 13 → 10.9 | 0.8 → 0.8 s | 1.0e-9 Eh |
| water B3LYP/def2-SVP, 50 steps | 11 → 9.9 | 4.8 → 4.7 s | 5.5e-11 Eh |
| water RHF/cc-pVTZ, 50 steps | 14 → 11.8 | 12.9 → 12.9 s | 4.2e-10 Eh |
| methanol RHF/def2-SVP, `engine.fock = direct`, 20 steps | 15 → 12.1 | 4.7 → 4.2 s | — |
| methanol RHF/def2-TZVP, dense, 20 steps | 16 → 12.9 | 19.1 → 19.8 s | — |

Fifteen to twenty per cent fewer iterations, and no wall time to speak of on
exact stored integrals, where a step is the integral build and the gradient
and an iteration costs little; 1.13 times on the integral-direct build, where
an iteration is an integral sweep. The energy drift and the largest excursion
of the conserved quantity are those of the default run to the digits printed.
The start is only a half-femtosecond step from converged, but the SCF has
five orders of magnitude to go to 1e-8 either way. A larger gain needs an
extrapolated start with a looser, time-reversible convergence
(extended-Lagrangian or always-stable predictor-corrector propagation), which
is not here, or fitted integrals in the forces
([the gradient of a density-fitted reference](#the-gradient-of-a-density-fitted-reference)).

## MD: trajectory files and continuation

*Added 2026-11-22. `qemicore_workflow::md::{extxyz, continuation}`, the
`qemicore trajectory` command; tests `tests/tests/md_continuation_jobs.rs`.*

An MD job is at most 100 000 steps of one SCF each and writes its result when
it ends; a run that is killed leaves nothing. Three members and one command
make a long trajectory a chain of shorter jobs and give its frames to other
tools:

| | |
|---|---|
| `task.md.final_state = true` | the result reports `md.final_state`: `positions` (bohr), `velocities` (bohr per atomic unit of time) and `time_fs` after the last step. Written back only when true |
| `task.md.velocities = [[vx, vy, vz], …]` | start from these velocities, one per atom, instead of drawing them at `temperature_k`; used unchanged — no rigid motion removed, nothing rescaled. Written back |
| `qemicore trajectory --request <job.json> --result <result.json> --continue <next.json> [--steps n]` | writes the job that carries the trajectory on: the same document with the final geometry, `task.md.velocities`, `final_state = true`, `n` further steps (the job's own count when absent) and the seed moved on by one, so a thermostat does not replay the noise of the run it continues |
| `qemicore trajectory --request <job.json> --result <result.json> --extxyz <file>` | writes the stored frames (`task.md.stride`) as extended XYZ: species, positions in Å and forces in eV/Å per atom, and `energy` (eV, potential), `step` and `time` (fs) on the comment line — what atomistic machine-learning tools read. The forces are minus the stored gradients |

The request is needed beside the result because a result does not carry the
elements or the job to continue.

**A continuation carries the dynamics on; it is not the uninterrupted run to
the bit.** The geometry passes through ångström text (seventeen significant
digits, so only the unit conversion rounds), a thermostat's random stream
starts anew, and the conserved quantity, the drift and the sampling
statistics are those of the new job alone. Measured on water RHF/STO-3G, NVE:
twenty steps continued for twenty more end within 1e-8 bohr, 1e-8 atomic
units of velocity and 1e-8 Eh of forty uninterrupted steps; the continued job
starts at the first one's final energy and temperature to every digit
printed.

**There is no checkpoint during a run.** What is saved is the end of a
finished job, so the unit of loss is one job: choose `steps` accordingly.
Velocities are not in the frames; only the final state carries them.

Refused as `INVALID_INPUT`: under `task.md.velocities`, a count other than
the atoms' or a non-finite component; under `result`, a result without a
trajectory, without `md.final_state` (the message names
`task.md.final_state`), or of another job's atoms.

## MD: the force-error estimate, measured

*Measured 2026-11-22; nothing changed.*

An MD job takes the SCF convergence threshold — the commutator norm the SCF
stops at — as each evaluation's estimate of its force error, and the
integrator refuses a run whose bound on the work of that error is too large.
A commutator norm is not a force error, so the estimate was held against the
forces of the same geometry converged to 1e-12 (CLI gradient jobs, distorted
water and methanol, RHF and B3LYP in def2-SVP, `engine.convergence` from 1e-4
to 1e-8, twenty cases): the largest error of any gradient component was
between 0.00 and 0.17 times the threshold, and never above it. At the default
1e-8 it was 4.7e-11 to 1.3e-9 Eh/bohr. The estimate is therefore conservative
by a factor of six or more in every case measured, and the refusal it feeds
errs toward refusing. Two molecules of first-row atoms: a measurement, not a
bound; a system whose SCF converges toward another solution is outside it.

## The gradient of a density-fitted reference

*Added 2026-11-23. `qemicore_ints::df_gradient::two_electron`,
`qemicore_scf::grad::analytic::two_electron_term`; tests in
`crates/qemicore-ints/src/df_gradient.rs`,
`crates/qemicore-scf/tests/fitted_gradient.rs` and
`tests/tests/fitted_gradient_jobs.rs`.*

With `engine.fock = "df"` the SCF energy is that of the fitted integrals
`[μν|λσ] = Σ_PQ (μν|P) (J⁻¹)_PQ (Q|λσ)`, and its analytic gradient has to be
the derivative of that energy. The two-electron term is

```
dE₂ = 2 Σ_P Σ_μν Z^P_μν ∂(μν|P) − Σ_PQ ζ_PQ ∂(P|Q)
C^P_μν = Σ_Q (J⁻¹)_PQ (μν|Q)          c_P = Σ_μν C^P_μν D_μν
Z^P_μν = ½ c_P D_μν − ½ x Σ_s (Pˢ C^P Pˢ)_μν      ζ_PQ = Σ_μν C^P_μν Z^Q_μν
```

with `D` the total density, `Pˢ` the spin densities and `x` the fraction of
exact exchange: three-centre and two-centre derivative integrals only, no
four-centre ones. The derivative on the auxiliary centre of `(μν|P)` comes
from translational invariance. `J⁻¹` is the same pseudo-inverse the fit
itself uses. The one-electron, overlap, nuclear and exchange-correlation
terms are those of the exact route.

**This replaces a defect.** Until this date a gradient job on a fitted
reference contracted the fitted density with the *exact* four-centre
derivative integrals: neither the gradient of the fitted energy nor that of
the exact one. On water RHF/def2-SVP that gradient was 1.9e-5 Eh/bohr from the
finite difference of the job's own energies; the gradient is now within 2e-7
of it (restricted and unrestricted Hartree–Fock) and within 1e-7 of the
forward-mode derivative of the fitted energy. Every fitted gradient job, and
what reads its gradient (optimizations, numerical Hessians, saddle searches),
therefore returns different numbers from this build on; a store written
before it holds the old ones under the same identity.

**The Kohn–Sham gradient in an environment takes it too** (2026-12-04).
`qemicore_solv::gradient::run_kohn_sham` still handed a fitted density to the
exact four-centre derivatives, and above 120 functions an environment job's
default reference is fitted: ferrocene at PBE0/def2-SVP in C-PCM was 1.4e-5
Eh/bohr from a Richardson-extrapolated difference of the job's own energies
on a carbon component and is 3e-7 from it now. Solvated Kohn–Sham
optimizations and frequency jobs above the fitted threshold therefore return
different numbers from this build on. The refusal of a *named*
`engine.fock = "df"` on a derivative job in an environment is gone with it.

**The assembly reads the fit the SCF made, a batch of auxiliary functions at
a time** (2026-12-04; `df_gradient::two_electron_from_fit`,
`df::FitFactors`, `ScfSettings::keep_fit`, `RhfResult::fit`). The gradient
used to make a fit of its own: the three-centre integrals evaluated again,
the metric diagonalised again, the coefficients `C = (μν|Q) J⁻¹` formed
through the explicit inverse and held whole beside `Z` and an `nbf × nbf`
exchange matrix per auxiliary function. It now reads the tensor the Fock
builds read, `B^p_μν = Σ_Q (μν|Q) L_Qp` in triangular pair storage, and the
inverse root `L = J^{-1/2}` it absorbed, so `C^Q = Σ_p L_Qp B^p`. A
closed-shell reference converged for a gradient keeps both
(`keep_fit`; the analytic gradient jobs, optimizations, seeded Hessians and
the environment's gradient ask for it) and the gradient evaluates no
three-centre integral and diagonalises nothing; an unrestricted reference,
and one handed over without its fit, has the fit made again by the same
routine (`df::fit_packed_with_root`), to the same gradient bit for bit
(`crates/qemicore-scf/tests/fitted_gradient.rs`). `Z` is formed 128 auxiliary
functions (whole shells) at a time — the batch's coefficients packed, each
function's exchange as two blocked `nbf³` products a spin — folded into `ζ`,
contracted with that batch's derivative integrals and overwritten.

Ferrocene at PBE0/def2-SVP in C-PCM (221 functions, 1194 fitting functions,
12 threads), a gradient job:

| | exact derivatives (before 2026-12-04) | a fit made again, held whole | the SCF's fit, in batches |
|---|---|---|---|
| time | 52 s | 35 s | 33 s |
| the two-electron term | 35 s | 5 s | 2.7 s |
| peak resident memory | 1.10 GB | 2.30 GB | 1.22 GB |
| largest distance from Richardson-extrapolated differences of the job's energies, three components | 1.4e-5 Eh/bohr | 4.5e-7 | 1.8e-8 |

A fitted gradient therefore moves from this build on — by up to 4.6e-7
Eh/bohr on that molecule, toward the differences of the energies — and with
it every fitted optimization, saddle search and Hessian of gradients, in the
gas phase as in an environment. What remains of a displaced gradient there
(11 s): the fit 1.1 s, the field 2 s from the reference's orbitals, the
two-electron term 2.7 s, the exchange-correlation gradient 2.0 s, the
reaction field's potential derivatives 1.7 s, the cavity and the grid 0.9 s.

**MD admits it.** `task.prop = "md"` with `engine.fock = "df"` was refused
because the forces were not the gradient of the energy; it now runs, and the
energy it conserves is the fitted one.

**Measured** (development laptop, 14 threads, `--memory-gib 16`, def2-TZVP,
`def2-universal-JKFIT`). The fitted two-electron gradient of ethanol takes
0.28 s; the exact gradient job spends about 3.5 s there. Whole jobs:

| job | exact | fitted |
|---|---|---|
| methanol MD, 20 steps, HF | 18.5 s | 6.7 s |
| methanol MD, 20 steps, PBE | 41.3 s | 26.4 s |
| methanol MD, 20 steps, B3LYP | 41.0 s | 39.3 s |
| ethanol gradient, PBE | 8.6 s | 4.9 s |
| methanol gradient, B3LYP | 2.1 s | 1.5 s |
| ethanol gradient, HF | 4.1 s | 0.87 s |

The last row was 10.0 s until 2026-11-23: the default stability analysis of
a fitted Hartree–Fock reference took 4.6 s there against 0.3 s for the SCF it
follows, and a gradient job converges and analyses the reference twice. The
analysis now takes its orbital blocks from the fitted factors (chapter 12,
"The same blocks from density-fitted factors"). The pure-functional jobs are bounded by the
exchange-correlation gradient, which fitting does not touch, and the hybrid
MD gains little for a reason not yet traced. The fitted and exact forces
differ by the fitting error, up to 6e-5 Eh/bohr on these molecules: they are
gradients of two different energies.

**A gradient job analyses its reference once** (2026-11-23). The job's
single point converges and analyses the reference; the gradient then
converges it again (once for an analytic gradient, 6N times for finite
differences) and, under the default `engine.stability.mode = "check"`,
analysed it again each time with nothing reading the answer. Those repeats
are gone; `"follow"` still runs wherever an SCF runs, because it decides
which solution the gradient is taken on. Energy, gradient, diagnostics,
warnings and the identity are bit for bit the same on HF, UHF, ROHF, MP2
and PBE gradient jobs, stable and unstable.

**A gradient job converges its reference once** (2026-11-23). The analytic
gradient of a gradient job is assembled from the job's own single point —
its orbitals, density and, for Kohn–Sham, the exchange-correlation term it
converged under — where it used to converge the same SCF a second time
(`execute::Converged`, handed to `analytic_gradient`). It applies to
restricted and unrestricted Hartree–Fock and Kohn–Sham references, exact and
fitted, and under `"follow"` the gradient is taken on the solution the
single point descended to. Energy, gradient, diagnostics, warnings and the
identity are bit for bit the same on thirteen jobs compared (HF, PBE, B3LYP
with D3, UHF, UKS, fitted and exact, a fine grid, a followed UHF
instability). Where the single point starts from a supplied guess or runs
on another integral kernel (`engine.eri_kernel`), the second SCF used to
start from the default guess on the default kernel; the gradient is now
that of the reported solution, and can differ from the old one at the level
of the SCF convergence. Not covered, each keeping its second convergence:
ROHF (its assembly converges its own reference), a job in an environment
(its own assembly), a basis ladder, the Lebedev grid scheme, and
finite-difference gradients, which have no use for the centre. Whole jobs:

| gradient job | two convergences | one |
|---|---|---|
| ethanol def2-TZVP HF, exact | 4.87 s | 4.1 s |
| ethanol def2-TZVP HF, fitted | 1.15 s | 0.87 s |
| ethanol def2-TZVP PBE, fitted, fine grid | 12.1 s | 11.3 s |
| water cation def2-SVP UKS PBE, fitted | 0.41 s | 0.25 s |
| stretched water def2-SVP UHF, fitted, follow | 0.57 s | 0.30 s |

The HF row of the first table was 5.2 s and 1.3 s before these two changes.

**An MD step no longer repeats a stability analysis that only reports.**
Under the default `engine.stability.mode = "check"` every step of a
trajectory analysed its SCF and nothing read the answer; the job's own single
point still analyses the starting structure. `"follow"`, which changes the
solution, still runs at every step. Positions, energies and the identity are
the same; on a fitted Hartree–Fock trajectory the analysis was four fifths of
the wall time (26.4 s to 6.7 s above).

**Not covered.** Restricted-open-shell fitted references keep finite
differences. The fit's integrals are rebuilt for the gradient instead of
being handed over from the SCF. No screening of the three-centre derivative
integrals. The other factorised builds — the split Coulomb build
(`engine.coulomb = "split"`), seminumerical exchange, a generated auxiliary
set (`engine.auxiliary = "auto"`) — and the range-separated functionals
refuse gradient jobs as before. Hybrid and meta-hybrid functionals on the
fitted route agree with finite differences as closely as on the exact one
(PBE0, r2SCAN0, unrestricted B3LYP on water/def2-SVP: 3.5e-6 Eh/bohr on both,
the quadrature's limit).

## MD: held against PySCF

*Measured 2026-11-23; fixture `tests/fixtures/md-pyscf`, test
`tests/tests/md_pyscf_reference.rs`. Nothing changed.*

Until this date an MD trajectory had only been held against itself: energy
conservation, time reversal, continuation. PySCF 2.13.0's `pyscf.md.NVE` is
the same velocity-Verlet scheme, so from the same positions and velocities
the two programs must produce the same trajectory, and the integrator, the
masses, the unit of time and the forces all enter the comparison. Water in
def2-SVP, 0.5 fs, 20 steps, exact integrals:

| | positions | potential energy | kinetic energy |
|---|---|---|---|
| RHF | 9e-9 bohr | 1e-10 Eh | 1e-10 Eh |
| PBE, default grid | 5e-5 bohr | 2.5e-6 Eh | 1.1e-6 Eh |
| PBE, `fine` grid | 2e-6 bohr | 3e-8 Eh | 5e-8 Eh |

(largest difference over the 21 frames). The Hartree–Fock trajectories are
the same to the convergence of the two SCFs. The Kohn–Sham ones differ by
the quadratures — PySCF at grid level 5 with the quadrature's own derivative
switched on, which it omits by default — and close in as this build's grid is
refined. One molecule, microcanonical only: PySCF's thermostat is a
Berendsen one, which this build does not have, so the thermostatted
integrators are not cross-checked.

## MD: where the sample starts (`task.md.equilibration`)

*Added 2026-11-23. `qemicore_opt::md::samples::equilibration`; tests in
`crates/qemicore-opt/src/md/tests.rs` and
`tests/tests/md_equilibration_jobs.rs`.*

`md.samples` — the decorrelated frames, the mean potential energy and its
error — is drawn after an equilibration prefix is discarded. The default
rule discards the first fifth of the stored frames whatever the run did.
`task.md.equilibration = "auto"` chooses the start instead (Chodera, *J.
Chem. Theory Comput.* 12, 1799 (2016)): for a candidate start `t₀` the rest
of the potential-energy series is worth `N_eff = (n − t₀)/s(t₀)` independent
samples, `s` its statistical inefficiency by the same blocking the sample
uses; a relaxation is a long correlation and inflates `s`, so the start with
the most effective samples sits just behind it. The candidates are 64 evenly
spaced starts in the first half of the series plus the default rule's own
start, so the choice is never worth fewer effective samples than the
default. `md.samples.discarded` reports it. Only the sample changes: the
trajectory is the same frame for frame. The member is written back, and in
the identity, only when it says `"auto"`.

Measured on water RHF/STO-3G at 300 K, 4000 steps of 0.5 fs, every frame
stored:

| start, thermostat | rule | discarded | frames kept | error of the mean |
|---|---|---|---|---|
| equilibrium geometry, Bussi | fraction | 801 | 115 | 8.5e-5 Eh |
| | auto | 32 | 153 | 7.2e-5 Eh |
| equilibrium geometry, Langevin | fraction | 801 | 119 | 1.2e-4 Eh |
| | auto | 32 | 159 | 1.0e-4 Eh |
| O–H stretched by 0.25 Å, Bussi | fraction | 801 | 107 | 9.1e-5 Eh |
| | auto | 1984 | 127 | 7.2e-5 Eh |
| O–H stretched by 0.25 Å, Langevin | fraction | 801 | 107 | 1.8e-4 Eh |
| | auto | 1984 | 169 | 7.7e-5 Eh |

A well-started run keeps a third more frames. A badly started one discards
more, and its Langevin mean moves from 5e-4 Eh above the equilibrium-start
mean to 2e-4 below it. **The stretched runs chose the last candidate of the
search (half the run)**: that is the sign of a run too short for its
relaxation, and the sample of such a run should be read as provisional
whichever rule drew it. A series that never equilibrates gets a start
anyway; a relaxation slower than half the run is outside the search; and the
choice reads the potential energy alone, so a slow coordinate that does not
show in it is not seen. One molecule: a measurement, not a guarantee.

## MD: bonds to hydrogen held fixed (`task.md.constraints`)

*Added 2026-11-23. `qemicore_opt::md::constraints`,
`md::Settings::constraints`; tests in `crates/qemicore-opt/src/md/tests.rs`
and `tests/tests/md_constraints_jobs.rs`.*

The time step of a trajectory is set by its fastest motion, which is the
stretch of a bond to hydrogen (a period near 10 fs), and every step is an SCF
and a gradient. `task.md.constraints = "h-bonds"` holds every bond between a
hydrogen and a heavier atom at the length it has in the starting structure,
so the step can follow the next fastest motion instead.

- **Which bonds.** Each hydrogen with its nearest non-hydrogen atom, when
  that atom is within 1.3 times the sum of the two Cordero covalent radii.
  `md.constraints` lists the pairs. A structure with none is refused.
- **How.** RATTLE (Andersen 1983): after the drift the positions are moved
  back onto the constraints along the bond directions before the drift, with
  that displacement over the step added to the velocities; after the second
  half kick the relative velocity along each held bond is removed. Both are
  iterated to 1e-12. Constraint forces do no work, so the conserved quantity
  is the unconstrained one.
- **Counting.** Each held bond removes one degree of freedom, and the
  temperature divides by the reduced count (`md.degrees_of_freedom`).
  Starting velocities, drawn or given, are projected onto the constraints;
  drawn ones are then rescaled to the target. A constrained run's own end
  state is unchanged by that projection, so continuations chain.
- **Where.** `"nve"` and `"bussi"`. The Langevin thermostat is refused (its
  noise would have to be constrained too). Written back, and in the
  identity, only when it holds something.

Measured: RHF/def2-SVP, 300 K, microcanonical, 120 fs each, the root mean
square fluctuation of the conserved energy per atom in Hartree and the wall
time of the methanol run:

| step | water, free | water, held | methanol, free | methanol, held | methanol wall, held |
|---|---|---|---|---|---|
| 0.5 fs | 5.2e-6 | 3.8e-7 | 3.9e-6 | 5.9e-7 | 26.7 s |
| 1.0 fs | 2.3e-5 | 1.6e-6 | 1.7e-5 | 2.4e-6 | 13.5 s |
| 1.5 fs | 6.2e-5 | 3.6e-6 | 4.2e-5 | 5.5e-6 | 9.1 s |
| 2.0 fs | 1.8e-4 | 6.7e-6 | 9.5e-5 | 1.0e-5 | 6.8 s |
| 3.0 fs | refused (energy error) | 1.8e-5 | refused (energy error) | 2.4e-5 | 4.7 s |

A held run at 1.5 fs conserves energy as a free run at 0.5 fs does (25.4 s
for methanol), for a third of the evaluations; at 2 fs it is within a factor
of three of that and still better than a free run at 1 fs. The free run
cannot take 3 fs at all.

**What a constrained run is not.** It samples a different ensemble: the
held lengths do not fluctuate, so averages that depend on them (an X–H
stretch band in an MD infrared spectrum, a bond-length distribution) are not
those of the free molecule, and no correction back is applied. The lengths
are those of the starting structure, not equilibrium ones: start from an
optimized geometry. Bonds only — angles (a rigid water) are not held. The
held runs above also start with less kinetic energy, since the temperature
is shared over fewer degrees of freedom. Two small molecules: a measurement,
not a guarantee for a system with other fast motions.

## Static polarizability response route

The electric-field counterpart of the nuclear response above: how a
polarizability job chooses between finite fields and the coupled-perturbed
equations.

**The polarizability's route** (`engine.response`) is `finite-field` by
default: six converged SCF runs in applied fields, differenced. `"analytic"`
replaces them with three preconditioned conjugate-gradient solves against the
orbital Hessian the second-order SCF already builds — the coupled-perturbed
equations — which takes no step and so carries no truncation. On water in
6-31G the two agree to `3e-4` in every component and the analytic job runs in
a fifteenth of the time. It is an explicit choice rather than a default
because each reference needs its own orbital Hessian. Native UHF now solves
both spin channels together, including their Coulomb coupling; native ROHF
solves the closed–open, closed–virtual and open–virtual rotations of the shared
orbitals. ROHF uses physical spin Fock matrices, not convention-dependent
effective orbital energies. Native RKS/UKS now adds the XC kernel to this route:
request `method = "RHF"` or `"UHF"` (or the usual `"HF"` alias), a native named
`functional` or composed `xc`, and `engine.response = "analytic"`. Correlated,
ROHF-DFT and picture-changed X2C responses remain refused. Finite-field remains
available and remains the default for supported mean fields.

The KS equations use restarted right-preconditioned GMRES rather than HF's CG,
with one shared orbital rotation for RKS and coupled independent rotations for
UKS. Success requires a verified true relative residual no larger than `1e-9`.
`polarizability.kohn_sham` records the versioned algorithm, reference, residual,
tolerance and raw unsymmetrized tensor (row = applied field, column = dipole
component). The existing `polarizability.au` remains symmetrized. Screened XC
potentials need not have a globally symmetric Jacobian, so asymmetry is not
merely solver noise. No global stability or physical-accuracy certificate is
implied. Planning includes an unpruned-grid upper bound and persistent grid,
reference, kernel and solver storage; provider scratch remains additional.
This standalone polarizability path does not enable analytic DFT Raman.

The real ROHF Hessian includes mixed shared-rotation curvature. Projecting the
UHF occupied–virtual Hessian alone is insufficient: a rotation redundant for
one spin still couples to that spin's nonzero gradient at second order. The
correction is derived from the full spatial `C exp(K)` energy variation;
the opposite alpha/beta closed–virtual gradients generally remain nonzero
even when their ROHF sum vanishes.

The open-shell APIs are `qemicore_scf::cphf::open_shell::{solve_uhf,solve_rohf}`.
They require a stationary reference orthonormal in its AO metric (the API does
not receive the overlap matrix). A projected-gradient check rejects a visibly
nonstationary reference; CG refuses nonpositive search curvature. Neither is
a certificate of global orbital stability. This is static, spin-independent
electronic response, without spin flips, nuclear relaxation or frequency
dependence. Workspace admission and cancellation cover the new solves;
caller-owned integrals and integral-provider scratch are additional. Plans
include reference/response memory but do not predict response runtime.
The SCF energy budget is not a polarizability error bar: basis convergence,
reference quality and electronic-root continuity remain separate checks.

The analytic response uses the same dense, direct, or density-fitted integral
representation as its SCF reference. It accepts no `engine.field` setting and
records no field step in the canonical request. The result reports
`polarizability.method = "analytic"`, `field_au = 0`, and an `iterations` entry
for each of the three directions. Finite-field calculations retain their
existing defaults and run identities.

## Saddle searches, verification and constraints

Optimizer controls that rest on a computed Hessian. The optimizer itself is
described in [Geometry optimization](15-geometry-optimization.md).

### Saddle searches

**A saddle search** goes uphill along one mode of a computed Hessian and
downhill along the rest; the mode is chosen by `engine.opt.follow` on the first
cycle and by overlap with the mode followed last cycle afterwards, so crossing
eigenvalues do not swap it. `engine.opt.recompute_hessian = N` replaces the
Bofill-updated Hessian with a freshly computed one every `N` cycles, at the
structure reached, for a search long enough that the update has drifted; both
are part of the identity.

### Hessian verification of a converged structure (`engine.opt.verify`)

**Verification** (`engine.opt.verify = true`) computes the finite-difference
Hessian at the converged structure and reports its character on the `opt`
block: imaginary modes found against the count sought, zero for a minimum and
one for a saddle, with the three lowest wavenumbers. The forces converge at a
saddle exactly as they do at a minimum — planar ammonia converges in two cycles
with every force in the plane, and only the Hessian's `−1081 cm⁻¹` mode says it
is the inversion transition state — so a mismatch is the `OPT_CHARACTER`
warning rather than a silently plausible structure. Six gradient evaluations
per atom, which is why it is opt-in and part of the identity.

### Constraints (`engine.opt.constraints`)

**Constraints** (`engine.opt.constraints`) hold a bond, an angle or a dihedral
through an optimization. Each held coordinate's Wilson row joins the rigid-body
rows the optimizer already projects out of the gradient, the Hessian and the
step, so the energy is minimized on the constraint surface's tangent plane, and
after every displacement the geometry is pulled back onto the surface by Newton
corrections to `1e-10`; the step BFGS learns from is the one actually taken.
The bond row is analytic, the angle and dihedral rows central differences of
the value functions, since the closed forms carry sign conventions and a sign
wrong in one converges smoothly to a slightly wrong structure. The `opt` block
reports each constraint with its target and the value reached. Water with one
O–H held at 1.05 Å lands on `1.05000` while the other relaxes to `0.993` and
the angle to its own minimum.

## Intrinsic reaction coordinate

### Retained reaction paths

**Retained reaction paths** (`task.prop = "irc"`) now include
`irc.forward.trajectory` and `irc.reverse.trajectory`. Each array begins with
the same starting saddle at index zero, followed by every evaluated iterate,
including the endpoint: exactly `steps + 1` points, even when `IRC_INCOMPLETE`
warns that a direction ran out of steps. Each point contains `geometry` in
bohr (the endpoint's element/atom order), `energy` in Hartree, `arclength` in
`sqrt(m_e) bohr`, and `gradient_norm` in `Eh/(sqrt(m_e) bohr)`. The norm uses
the same saddle-frame rigid-body projection as the convergence test.

Newly computed points also carry `gradient`: one x/y/z Cartesian **energy
gradient** per atom, in **Eh/bohr**, at that point's saved geometry. The sign is
`dE/dx`, not force (`-dE/dx`). These vectors are neither mass-weighted nor
rigid-projected; any residual net translation/rotation component remains in
the output. Their ordinary Cartesian norm is therefore not `gradient_norm`,
which continues to report the projected mass-weighted convergence diagnostic.
The saddle and final endpoints both have gradients, even if the path stops
at its step ceiling. Hessian-stencil gradients are not trajectory entries.
No extra evaluations or settings are needed, and calculation identities are
unchanged. Older JSON/cache entries may omit the field; absence does not mean
a zero gradient. Reports count the gradients actually present and include the
vectors in embedded JSON. Memory admission covers both coordinate and gradient
arrays on both branches, including the shared starting copy.

Lengths start at zero independently on each outward branch; reverse lengths
are not negative. They accumulate the discrete mass-weighted step lengths,
not an exact continuous curve length or a length in `sqrt(u) bohr`. The first
step uses the requested arclength along the unit transition vector. The report
lists retained point counts and carries the complete arrays in embedded JSON.
No extra energy/gradient evaluations, new path settings or changed calculation
identities are needed. Older JSON and cached results may omit `trajectory`;
absence does not mean an empty computed path.

Both branch capacities and a conservative dense workspace are admitted against
the context memory budget before diagonalization or callbacks. The reservation
lasts for the solver call; returned caller-owned arrays are not persistently
charged after return. Cancellation, invalid inputs and malformed callback
results are refused without publishing a partial successful path. Retention
does not change the path algorithm or optimize its
endpoints further. A reaction-path Hamiltonian and variational transition-state
theory remain unimplemented; opt-in Hessian samples are described below.

### The path step and its corrector

Each path step takes a half-step of `arclength/2` down the mass-weighted
gradient to a pivot and then finds the minimum of the energy on the sphere of
that radius about the pivot: Gonzalez and Schlegel's method. The first solve
is on the quadratic model at the step's start (its gradient and the
Bofill-carried Hessian) — the **predictor**. The **corrector** then repeats
the solve about the point reached, with the gradient evaluated there and a
Bofill-updated Hessian, until a solve moves the point by less than
`tolerance × arclength`; the true gradient is then along the radius from the
pivot, which is the method's condition.

The corrector is the default, `engine.irc.corrector = {"max_iterations": 8,
"tolerance": 1e-3}`. Each iteration taken costs one more gradient — typically
two or three a step where the path bends, none where it is straight — and its
geometry is not a trajectory point, so `trajectory` still has `steps + 1`
points. The result's `irc.corrector` records the resolved controls, and each
endpoint's `corrector_evaluations` and `corrector_unconverged` record the
gradients spent and the steps whose last solve was still above the tolerance
when the budget ran out (the point kept is the last one evaluated;
`IRC_CORRECTOR_UNCONVERGED` warns).

`"engine": {"irc": {"corrector": {"max_iterations": 0}}}` takes the predictor
alone: one gradient per step, a point on the sphere that is the method's
point only where the surface is quadratic and the Hessian exact. That was the
only step, and the default, until 2026-11-30, described as the
Gonzalez–Schlegel method without qualification; on `H₃` at UHF/STO-3G it
leaves 0.02 to 0.59 of the gradient across the radius over the first five
steps, where the corrector leaves `3e-6`. Results from before that date have
no `irc.corrector` and are predictor-only paths. The corrector controls are in
the identity: the default path, and so its run id, is not the one a job
without the block had before. A tolerance outside `(0, 1)` and use outside
`task.prop = "irc"` are refused.

### Periodic Hessian recomputation

**Periodic IRC Hessian recomputation** is opt-in:
`"engine": {"irc": {"recompute_hessian": 2}, "hessian_step": 0.003}`.
The positive integer is a per-branch interval in accepted path steps. At step
`N`, `2N`, and so on, a fresh Cartesian finite-difference Hessian is computed
at the current geometry only if the branch needs another step. It replaces the
propagated Hessian after mass weighting; the existing saddle-frame rigid-mode
projection is unchanged. Bofill updates continue between refreshes. A converged
endpoint or an exhausted step budget triggers no unused recomputation.

Rebuilding uses the same native energy/gradient evaluator and
`engine.hessian_step` as the starting Hessian. Each refresh costs six extra
gradient evaluations per atom (more SCF work when the gradient itself is
numerical). These displaced stencil geometries do not enter `trajectory`;
the latter still contains exactly `steps + 1` points. The solver's conservative
workspace reservation also covers the finite-difference matrices. Callback
failures, non-finite Hessians and cancellation propagate as errors.

The result's `irc.recompute_hessian` records the requested interval and each
endpoint's `hessian_recomputations` records actual rebuilds, excluding the
starting Hessian. Explicit zero counts mean no refresh was needed; absent
fields mean the option was not used or the result predates it. The Markdown
report displays the same controls and counts. Omission retains the original
Bofill-only behavior and canonical identity; enabling or changing the interval
changes the identity. Zero intervals and use outside `task.prop = "irc"` are
refused. Recomputing alone does not retain Hessians or compute variational TST.

### Retained path Hessians

**Retained IRC Hessians** are a separate opt-in:
`"engine": {"irc": {"retain_hessians": true, "recompute_hessian": 2}}`.
Each trajectory's starting point and actual scheduled rebuild points carry
`hessian`, a `3N`-by-`3N` array of rows in **Eh/bohr²**. Both matrix axes use
`3 * atom + axis`, with atoms in input order and axes x, y, z. These are
unweighted Cartesian Hessians, not rigid-projected matrices or Bofill estimates.
Each matrix belongs to that point's saved geometry. The generic Rust solver
retains its caller-supplied starting matrix; the workflow computes that matrix
with the same native finite-difference builder used by subsequent refreshes.

Retention alone adds no gradient evaluations and leaves the path unchanged. Without
`recompute_hessian` or completion below, only the starting Hessian is saved in each branch. Refresh
points occur only before another step is needed, so final endpoints have no
fresh Hessian, even with interval one, unless completion below is enabled.
Other points omit `hessian`; absence is
not a zero matrix. A branch has `1 + hessian_recomputations` retained matrices
when refreshing is enabled. Result `irc.retain_hessians` records true, and the
report gives counts and units alongside the complete embedded JSON.

Omission or explicit false preserves default behavior and canonical identity;
true changes the identity. Older results may omit all new fields. Admission
includes the maximum number of retained dense matrices, shared starting copy
and row metadata, with checked size arithmetic, before callbacks. As with the
trajectory, the reservation lasts through the solver call; returned output is
caller-owned. Memory grows as `O(K N² + S N)`, for K retained Hessians and S
path points. Cartesian gradients are retained at every new point as described
above; path-Hamiltonian couplings, variational TST and further endpoint
optimization are separate from this Hessian-retention option.

### Complete Hessian coverage

**Complete IRC Hessian coverage** is opt-in:
`"engine": {"irc": {"complete_hessians": true}, "hessian_step": 0.003}`.
This implies `retain_hessians = true`, including when retention is explicitly
false. After **both** branches finish, every point without a Hessian is sampled
at its exact saved Bohr geometry, including the final endpoints. Starting and
scheduled refresh matrices are reused; Bofill estimates are never exported.
The pass changes no coordinates, gradients, energies, convergence decisions,
lengths or transition frequency. It does not force additional propagation
refreshes. The Rust API takes `Settings.complete_hessians: Option<f64>` as a
positive finite Bohr displacement; the JSON boolean uses `engine.hessian_step`.

Each missing matrix costs `6N` additional gradient evaluations. Native gradient
failures, non-finite values and cancellation fail the job without publishing a
partial successful path. Memory admission counts matrices at every point in
both maximum-capacity branches plus the shared start; completed matrices stay
reserved until the solver returns. Output remains caller-owned.

Results set `irc.complete_hessians = true` and report each branch's
`hessian_completions` separately from in-path `hessian_recomputations`.
With successful completion, `1 + hessian_recomputations + hessian_completions`
equals the number of trajectory points, `steps + 1` (treat an absent refresh
count as zero when refreshing is disabled). Reports distinguish both costs.
Omitted/false completion preserves earlier behavior and canonical identity;
true changes identity, with implied retention canonicalized consistently.
Older results may omit these additive fields. Complete derivative coverage is
not a reaction-path Hamiltonian, variational TST or endpoint minimization.

### Endpoint refinement

**Separate IRC endpoint refinement** is opt-in:
`"engine": {"irc": {"endpoint_opt": {"max_cycles": 100}}}`.
An empty `endpoint_opt` object enables the existing RFO optimizer's defaults;
omission disables refinement and preserves prior canonical identity. Explicit
defaults and the empty object canonicalize identically. Supported controls are
`max_cycles`, `max_force`, `rms_force`, `max_displacement`, `rms_displacement`,
`trust_radius` and `max_trust`, with the same units and validation as `engine.opt`.
Do not put these in `engine.opt` for an IRC job. Constraints,
`follow` and optimizer Hessian recomputation are refused inside `endpoint_opt`,
even when explicitly false/empty; use separate optimization/frequency jobs for
those features. The nested `verify` control is supported as described below.

After both paths and any requested Hessian completion, Qemicore runs native
unconstrained RFO from each exact saved endpoint, forward then reverse, using
the same method, basis and energy/gradient evaluator. Refinement uses the
optimizer's model Hessian and BFGS updates, not the indefinite IRC Hessian.
Original `trajectory`, endpoint geometry/energy/barrier, `reached_basin` and
`connects` are unchanged. (`reached_basin` is true for a direction once its
mass-weighted gradient norm has been above `engine.irc.gradient_threshold` and
has fallen back under it; a gradient that is small because the point is still
beside the saddle is not an arrival, and such a direction walks on to the step
ceiling and `IRC_INCOMPLETE`.) Refinement does not repair an incomplete path or
verify its connectivity. Completing path Hessians does not provide Hessians
at the distinct refined geometries.

Each endpoint's optional `refinement` block contains symbols, geometry (bohr),
energy and electronic barrier (Eh), actual Cartesian energy gradient (Eh/bohr),
convergence, accepted cycle count and projected Cartesian force/displacement
diagnostics. Its barrier is saddle energy minus **refined** energy, separate
from the path endpoint barrier; neither includes thermochemistry or an error
interval. Zero-cycle results report zero displacement and energy change.
`converged` means the RFO criteria were met, **not** that a Hessian verified a
minimum. Cycle exhaustion emits `IRC_REFINEMENT_INCOMPLETE` for each affected
branch and retains its explicitly unconverged refinement; original IRC warnings
remain. Callback failures, invalid/non-finite gradients and cancellation fail
the call without publishing partial successful refinement output.

Refinement adds optimizer evaluations, including rejected trials; these do not
enter IRC trajectory, step or Hessian counts. Admission includes extra dense
workspace and both maximum cycle histories, including vector capacity growth,
before any callback. Reservations last through the solver call; returned output
is caller-owned. Settings and refinement results are additive JSON fields that
older results may omit. No external chemistry runtime, data or script is needed.

### Endpoint refinement verification

**IRC refinement verification** (`engine.irc.endpoint_opt.verify = true`)
checks each converged refined geometry with a fresh native finite-difference
Hessian, after both refinements finish. It uses `engine.hessian_step` (bohr)
and costs six additional gradient evaluations per atom per checked branch,
including zero-cycle refinements that meet the requested force criteria.
Unconverged refinements are skipped and have no verification result. Existing
path Hessians are never reused for this check, and original paths, refinement
results and path Hessian counts are unchanged.

The nested `refinement.verification` reports `imaginary`, `expected` (zero),
up to three `lowest_wavenumbers` (cm⁻¹) and `step` (bohr). Nonzero imaginary
counts emit `IRC_REFINEMENT_CHARACTER` per branch. Zero is consistent with a
local minimum at the requested convergence thresholds, not proof of a global
minimum or reaction connectivity. Loose force thresholds can accept a structure
near a saddle; shallow dissociation coordinates can retain negative curvature
even after default force/displacement criteria pass. Inspect the modes with a
separate frequency job before interpreting such an endpoint as a minimum.

Omitted/false verification preserves prior canonical identity and output;
true is identity-bearing. Extra dense workspace is admitted before callbacks;
the normal-mode solver also makes its own conservative reservation. Budget,
callback, cancellation and numerical errors (including ambiguous separation
of rigid modes) fail the call without partial success. No external runtime is
needed.

## Nudged elastic band

### Initial path interpolation

**A band's initial path** (`engine.neb.interpolation`) is drawn by linear
interpolation of the Cartesians by default, which is adequate for bond making
and breaking and fails on a large internal rotation, where it passes atoms
through one another. `"idpp"` draws it by the image-dependent pair potential of
Smidstrup et al. (2014): pairwise distances interpolated between the endpoints,
each interior image relaxed on its own pair potential from the linear guess
before the first SCF. On a 180° rotation of a peroxide hydrogen the linear
path collapses its O–H bond by more than half a bohr on the way; the
pair-potential path holds it to under a tenth of that. Recorded on the band
block and part of the identity.

### Endpoint preparation

**Native NEB endpoint preparation** is opt-in for `task.prop = "neb"`:

```json
{"engine":{"neb":{"endpoint_opt":{"max_cycles":100},"interpolation":"idpp"}}}
```

Supply the reactant in `mol` and the product in `product`, with matching atom
order, charge and multiplicity. An empty `endpoint_opt` object enables the
default unconstrained native RFO optimizer for each endpoint. It uses the same
method, functional/grid, integral representation and energy/gradient evaluator
as the band. Cycle, force, displacement, trust and optional `verify` controls
are accepted; constraints and saddle-only controls are refused here.
Use separate jobs when those are required. Omission
keeps the supplied endpoints and preserves old request identities. Enabled
settings are materialized in the canonical request and change its identity.

Preparation precedes product superposition and either linear or IDPP
interpolation. `neb.endpoint_opt` retains resolved controls and separate
`reactant`/`product` records: initial coordinates, final energy and full gradient,
actual energy/gradient callback counts (including rejected trials), and an
`optimization` block with initial energy, final coordinates, convergence and
accepted cycles. Coordinates are in bohr and gradients in Hartree/bohr. These
records keep the input frames; the product in `neb.images` is subsequently
aligned to the prepared reactant. Top-level electronic results still describe
the input reactant; the band's barrier and reaction energy reference its
prepared endpoints.

An endpoint that hits its cycle ceiling is retained at its last evaluated
geometry and emits `NEB_ENDPOINT_NOT_CONVERGED`; the band still runs between the
prepared endpoints. Interior-band convergence is independent of endpoint
convergence. Neither establishes minimum character or that two endpoints occupy
distinct basins. Refinements can collapse to the same basin; no connectivity
or Hessian-character certification is performed. Callback failure or cancellation
returns no partial band. Zero-cycle endpoints still record their initial
evaluation. This adds two optimizer sequences and no external engine or data.

The opt-in path admits conservative dense optimizer/eigensolver scratch,
retained cycle traces and band arrays before callbacks, with checked arithmetic
and context cancellation. Chemistry kernels admit their own memory; returned
records are caller-owned. The legacy no-preparation allocation path is unchanged.
Iteration-limited bands retain the last evaluated coordinates with their matching
energies/forces, without an extra unevaluated FIRE step. Converged default bands
are unchanged. Newly computed iteration-limited results have corrected final
coordinates; existing stored results are not rewritten. Older JSON can omit
endpoint preparation.

### Endpoint Hessian character

**NEB endpoint Hessian character** is independently opt-in within preparation:

```json
{"engine":{"hessian_step":0.003,"neb":{"endpoint_opt":{"max_cycles":400,"verify":true}}}}
```

Both endpoint optimizations finish first. Each converged endpoint then receives
a fresh native central-difference Hessian and mass-weighted non-rigid vibration
analysis, in its original frame, before product alignment and band construction.
The optimizer's approximate Hessian is never reused. `engine.hessian_step` is
the positive finite displacement in bohr (default `0.005`); it is refused for NEB
unless verification is enabled. Absent/false `verify` performs no checks and
preserves the prior identity. True and its resolved displacement are identity-bearing.

Each checked endpoint retains `optimization.verification`: `imaginary`, expected
count `0`, up to three `lowest_wavenumbers` in cm⁻¹, and `step` in bohr. Negative
wavenumbers denote imaginary modes. `verification_evaluations` records the actual
additional energy/gradient callbacks, separately from RFO `evaluations`: `6N_atoms`
per checked endpoint. Even an atom receives its stencil and has an empty
non-rigid spectrum. Hessians are discarded after analysis rather than retained.

An unconverged optimizer result is skipped, retains its cycle-limit warning,
has no verification block, and records zero verification evaluations. Absent
verification/count fields in disabled or older results are not a successful
check. Negative curvature emits `NEB_ENDPOINT_CHARACTER`; neither that warning
nor a successful check alters endpoint geometries, optimization records, or the
band. Callback failures and cancellation return no partial band; admission
includes additional dense Hessian/vibration scratch before preparation begins.

These are local numerical curvature diagnostics, not global-minimum or
distinct-basin certification. Zero imaginary modes does not certify strictly
positive curvature: soft or nearly zero modes may depend on the displacement
and convergence criteria. Inspect questionable modes with tighter optimization
and independent frequency calculations. No external engine, script or data is used.

### Geometric adaptive insertion

**Geometric adaptive NEB insertion** is opt-in:

```json
{"engine":{"neb":{"images":3,"max_iterations":200,"adaptive":{"max_images":15,"max_spacing":0.5}}}}
```

The image-cap and spacing controls are required. `max_images` caps the number of interior
images and must be at least the initial `images`; both exclude the two endpoints.
`max_spacing` is a positive finite distance in bohr measured along the full
`3N_atoms` Cartesian vector between adjacent band images. It is not atom RMSD,
mass-weighted distance, or a new pairwise superposition. The product is aligned
once, after any endpoint preparation/checks and before initial linear/IDPP
interpolation, as for a fixed-size band.

After each evaluated iteration, the longest segment exceeding the threshold is
split at its Cartesian midpoint if the cap allows it and another iteration
remains. Exact ties select the lowest segment index. At most one image is added
per iteration; without optional pruning below, existing images are never deleted
or reinterpolated. An insertion
resets FIRE velocities, time step, mixing and climbing-image selection, then
reevaluates the new band before any further motion. No old-topology force is
applied to it. Newly inserted midpoints do not rerun IDPP and can still collide
with atoms or lie on an unintended reaction channel.

The global `max_iterations` covers both insertion and ordinary relaxation. No
midpoint or FIRE step is taken after the last evaluation. Returned image energies
and forces therefore belong to their returned geometries. Additional images add
one energy/gradient evaluation each on subsequent iterations; fixed endpoints
are still evaluated once per band. The native evaluator, method and integral
representation are unchanged. Cancellation or malformed callback data stops
without returning a partial band. Before callbacks, admission reserves
conservative scratch for the requested maximum image count and initialization,
including IDPP cycle storage when used, not only the initial count.

`neb.adaptive` records `initial_images`, `max_images`, `max_spacing`, actual
`insertions`, `largest_spacing` in the final evaluated band and `spacing_satisfied`.
An unmet spacing request emits `NEB_SPACING_UNRESOLVED`; an image cap or the
iteration ceiling may prevent further refinement. `neb.converged` remains the
interior-force/climbing convergence flag, independent of geometric spacing.
Conversely, satisfied spacing does not mean forces have converged. All enabled
controls enter the canonical identity; omission preserves old fixed-size
identities/results, and older JSON can omit the new diagnostic block.

This is a deterministic sampling refinement heuristic, not a transcription of
AutoNEB, barrier-error control, distinct-basin verification or an assurance of
the correct reaction path. The image cap also limits cost, not accuracy. No
external engine, new script or runtime data is needed.

### Energy-aware adaptive insertion

**Energy-aware adaptive NEB insertion** adds one optional control:

```json
{"engine":{"neb":{"images":3,"max_iterations":200,"adaptive":{"max_images":15,"max_spacing":0.5,"max_energy_gap":0.01}}}}
```

`max_energy_gap` is a positive finite absolute adjacent-image energy difference
in Hartree, not a relative energy, gradient threshold or estimated barrier error.
After each evaluated iteration, if any energy gap exceeds this limit, split the
segment with the largest absolute gap; otherwise use the geometric rule above.
Exact ties use the lowest segment index. Descending and ascending segments are
treated alike, using the evaluated energies of the current band, including fixed
endpoints. This energy-first policy deliberately has no implicit weighting or
unit-dependent combination of distances and energies. It may consume the image
cap before geometric spacing is satisfied. The same midpoint construction,
single global iteration budget, dynamics reset and memory admission apply; no
additional electronic evaluation is needed to select a segment.

The result adds `max_energy_gap`, `largest_energy_gap` (both Hartree) and
`energy_gap_satisfied` to `neb.adaptive` only when enabled. Unmet gaps emit
`NEB_ENERGY_GAP_UNRESOLVED`, even if forces or geometric spacing have converged.
All three criteria are independent. Omitting the control preserves geometric-only
behavior and canonical identity; old result files need none of the new fields.
Enabled values are identity-bearing. Small endpoint-energy differences can hide
an unsampled extremum: even all thresholds satisfied do not certify the barrier,
reaction channel or endpoint basins. Refine and inspect the path independently.

### Image pruning

**Conservative native NEB image pruning** is separately opt-in:

```json
{"engine":{"neb":{"images":7,"max_iterations":200,"adaptive":{"max_images":15,"max_spacing":0.5,"max_energy_gap":0.01,"prune":{"min_images":3,"min_spacing":0.1}}}}}
```

Both pruning fields are required. `min_images` is an interior-image floor between
one and the initial `images`, not a requested final count. `min_spacing` is a
positive finite full-3N Cartesian distance in bohr, strictly less than half
`max_spacing`. This separation keeps geometric insertion and removal thresholds
from immediately undoing one another. Omitting `prune` preserves insertion-only
behavior, canonical identity and result shape; enabled fields are identity-bearing.

After an evaluated iteration, permitted insertion takes priority. If no insertion
occurs, at most one eligible interior image can be removed, only if the floor
allows it and another evaluation iteration remains. Eligibility requires both
adjacent distances to be at most `min_spacing`, and the merged neighbor distance
must not exceed `max_spacing`. With `max_energy_gap`, the merged absolute energy
difference must meet that limit too. The smallest sum of the two adjacent distances
wins; exact ties select the lowest image index. At capacity, safe removal elsewhere
can free a slot for insertion on a later evaluated iteration.

Endpoints, the current climbing image, the first highest-energy interior image,
and strict local sampled energy maxima/minima are protected. A plateau need not
retain every member. Removal does not move survivors, but changes their neighbors:
FIRE velocities/time step/mixing and climbing selection reset, then all surviving
interior images receive fresh energy/gradient evaluations before any further motion.
No removal occurs after the last evaluation; final forces refer to the new topology.
Requested-cap admission remains conservative. Failure or cancellation returns no
partial band and releases scratch. No external engine or new script is used.

`neb.adaptive.prune` records `min_images`, `min_spacing` and actual `removals`.
Final interior count is `initial_images + insertions - removals`. Removed images
are not part of the final band. Zero removals and counts above the floor are normal,
not convergence failures: this threshold defines eligibility, not a spacing target.
As with insertion, pruning is a local sampling heuristic. It can shortcut a curved
path or miss unsampled extrema; protected samples do not certify a barrier, path
accuracy or distinct endpoint basins. Inspect and refine the path independently.

## The differentiable core

`qemicore_tensor::dual` carries a `Dual` scalar and a `Real` trait naming the
field operations a kernel may use. A kernel written against `Real` runs
unchanged on `f64` and on `Dual`, which is forward-mode automatic
differentiation with no tape and no change to the reduction order that bitwise
determinism depends on. The decision is recorded in the architecture's
open-questions list, with reverse mode left open for the day a kernel has many
inputs and one output. The Becke partition ([Gradients](#gradients)) is the first port, and the
shape every later one takes.

`Dual<R = f64>` now supports nested real coefficients. The default `Dual` is
still a value plus one first derivative. `HyperDual = Dual<Dual>` carries four
channels: `value.value` is the value, `value.derivative` and `derivative.value`
are two first directional derivatives, and `derivative.derivative` is their
mixed second derivative. `HyperDual::directions(value, u, v)` seeds an affine
input map; using the same direction twice gives a second directional derivative
without a factorial factor. A curved input map must also supply its mixed
input derivative. See the [hyper-dual formulation](https://arxiv.org/abs/1801.03614)
for the mathematical chain-rule construction; Qemicore reuses its native dual
arithmetic and requires no external AD package.

```rust
use qemicore_tensor::dual::{HyperDual, Real};
let x = HyperDual::directions(2.0, 1.0, 1.0);
let y = x.powi(3);
assert_eq!(y.value.value, 8.0);
assert_eq!(y.derivative.derivative, 12.0);
```

Further nesting carries higher scalar derivatives, at doubled scalar storage
per level (`Scalar::SIZE`: 16 bytes for `Dual`, 32 for `HyperDual`). The shared
fixed-order reductions carry every channel. Comparisons and screening still
follow the base value; branch ties retain the existing choices. `abs` at zero
uses the symmetric-zero derivative convention, not a claim of differentiability.
Zero integer/real powers have constant derivatives; the minimum integer power
is handled without overflowing an intermediate integer exponent.

The native integral proof covers mixed second derivatives of contracted
Cartesian/pure s/p/d overlap, kinetic, nuclear-attraction and repulsion blocks.
The Boys near-zero branch retains higher Taylor terms needed by nested AD;
the value terms remain below double-precision resolution there. This does not
certify arbitrary-order derivatives of every approximate kernel. A scalar-generic
kernel is not by itself an implicit derivative of a converged SCF solution:
orbital response, Pulay terms and root/rank continuity still matter. Frequency
jobs default to the existing numerical nuclear Hessian; general implicit AD
and root-switch handling remain open. The bounded native RHF Hessian API below and
the opt-in frequency route above connect the mixed kernels to implicit orbital
response while preserving numerical defaults.

### Derivative-order certificates

**Derivative-order certificates.** Dual arithmetic is exact for field
operations and elementary functions, so nesting costs those kernels nothing. A
kernel that truncates a series, a continued fraction or a Taylor step was
truncated for its value, and each derivative order has a remainder of its own.
`Real::ORDER` is the nesting depth of a scalar (0 for `f64`, 1 for `Dual`, 2
for `HyperDual`), and each approximate kernel declares a
`qemicore_tensor::dual::Certificate`: its name and one tested tolerance per
derivative order, so the certified order is the number of tolerances. A scalar
nested deeper is refused. A kernel that returns `Result` returns
`UNSUPPORTED` naming the kernel and its ceiling (`Certificate::admit`); a
kernel with no error channel panics with the same words
(`Certificate::require`). In `qemicore-ints` every scalar-generic function
that reaches one of the two ladders and returns `Result` asks first: the
public `autodiff::stationary` Lagrangians, the Lagrangian contraction behind
the first- and second-order entry points, the finite-nucleus and `p·V·p` shell
kernels, the local-ECP attraction assembly, the molecular X2C assembly and the
Gaussian nuclear pair energy. The infallible shell kernels between those and
the ladders (`nuclear_at`, `coulomb_at`, `eri_at`, `local_gaussian_at`) cannot
ask, so a new in-crate caller of theirs that nests deeper meets the panic.
The check is one runtime comparison against a constant of the scalar
type, so results at the certified orders are bitwise what they were. It is
deliberately not a compile-time assertion, which would fire inside every
generic caller at monomorphisation, where no error can be returned or tested,
and not at all under `cargo check`.

| kernel | certified order | tolerance per order | what stops it |
|---|---:|---|---|
| `tensor::special::erfc` (`try_erfc` returns the refusal) | 4 | 5e-14 each, of the envelope `(2/√π) e^{-x²} (2+2\|x\|)^{k-1}` | the order the tests reach |
| `tensor::linalg::expm_skew` | 2 | 4e-15 each, per unit of `max(1, ‖K‖)` and of the generator directions' Frobenius norms; held on 2×2 plane rotations and on dense rank-two generators of dimension 3 and 16 along non-commuting directions, and not a bound in the dimension | the order the tests reach |
| `ints::boys` ladder, `nmax ≤ 25` | 2 | 1e-14 relative to `x = 30`; above it 2e-15 absolute, or 2e-11 of the entry where that is smaller | third order is short by `δ⁶/6!` of the degree-8 Taylor step, 3.4e-13 at a half step; the measured error is that term to five percent |
| `ints::boys` ladder beyond its table, through `nmax = 34` | 2 | 3e-13, 1e-10 relative | the series stops on its value term; second order is short by 2.5e-11 near `x ≈ 1e-7`, third is wrong in its leading digits |
| inverse-square ladder `G_n(T)` of the `1/r²` ECP term | 2 | 6e-13, 5e-8 relative | the same stopping rule; second order reaches 1.3e-8 near `T ≈ 5e-8` and steps down through 4.5e-11 near `T ≈ 2e-5` to the 3e-11 held from `T = 1e-3`; third is wrong by a third at `T = 0` |
| analytic-angular factors (`series`, `scaled_spherical`) | 2 | 1.5e-14 relative; 6e-14, 2e-13 of `k!/(2z^{k+1})` | the order the tests reach |
| fixed-mesh semilocal `integrate` | 2 | 1e-9 Ha/Bohr, 2e-9 Ha/Bohr² against a difference on the same mesh | the order the tests reach; this certifies the quadrature sum, and the refinement reports that say whether the mesh resolves the integral exist for the value and the first tangent only |
| `tensor::spectral::invariant_split` | 2 | 2e-15 each, of an entry of a block projector's derivative, per unit of `max(1, ‖A‖, residual/ε)/gap` and of the direction norms over the gap (`‖A₁‖/gap`, then `‖A₁‖‖A₂‖/gap² + ‖A₁₂‖/gap`), where `residual` is the coupling the eigensolver left across the cut, which the result reports; held without the residual term on rotated families of dimension 6 and 40 with degenerate blocks and with the gap at the cut narrowed to 1e-6, and on the 2×2 avoided crossing with a coupling of 1e-6, and with it on that crossing with a coupling of 5e-15 to 1e-14 and on a dimension-6 family whose couplings across the cut are all below the eigensolver's stop, where the figure without the term fails by up to 20 times; not a bound in the dimension and not a statement about the frames, which are gauge-dependent | the order the tests reach |

Each certified order of the series and recurrence kernels is tested against a
closed form or direct quadrature and against a central difference of the
next-lower order whose tolerance is derived from the step. The fixed-mesh
kernel is held to the difference alone, on its own mesh. The tests assert the
tolerance in the table; where a certificate's source comment also quotes a
smaller error seen when the figure was set, that is an observation and nothing
holds it. `expm_skew` at a generator of full rank above 2×2 has no closed form
in the tests, and a matrix product's rounding grows with the dimension, so its
figure is for the families and sizes named.

Two limits are recorded, not removed. The second-order windows of the two
value-stopped series are real: closing them means a stopping rule that
examines every carried channel, which changes existing first- and second-order
bits. A Cartesian second derivative of `G_n(q|x|²)` is
`4q² x_i x_j G_n″ + 2q δ_ij G_n′`, so the inverse-square window enters a
geometric Hessian multiplied by `4qT`. The absolute error it leaves is about
`1e-15 q` in the ladder's units and grows in proportion to `q`: rounding
against a diagonal element, whose `2q G_n′` term has no window, and a relative
error of up to the certified size in an off-diagonal one, which at that
geometry is itself only `4qT` across. A test holds both for two s shells
against a closed form. A third limit predates the certificates and was found
while tightening their tests: above `x = 30` the Boys ladder recurs upward
from `F₀`, which multiplies the tail `F₀` dropped by `(2n+1)/(2x)` a step. That
contracts below `n ≈ x` and grows above it, so just above the switchover the
relative error of a value is 4e-14 at `n = 34`, passes 2e-11 near `n = 50` and
reaches the entry itself near `n = 80`. No admitted integral asks for a ladder
above 25 and the tests reach 34; a taller ladder above the switchover is not
covered at any order, and a test records where it fails. And the public
generic entry points
`qemicore_ints::autodiff::stationary::{hf_lagrangian, hybrid_lagrangian}`
return `UNSUPPORTED` for a scalar nested deeper than `HyperDual`, where they
previously returned a third derivative three digits short. The Gaussian
nuclear pair energy and the analytic-angular moments refuse the same way.

### Differentiable spectral split

**A differentiable spectral split.** The symmetric eigensolver stays
`f64`-only: an eigenvector has no derivative inside a degenerate eigenvalue,
and its sign is a convention on values. What has a derivative is the subspace
of a group of eigenvalues that a gap separates from the rest.
`qemicore_tensor::spectral::invariant_split(ctx, a, split, gap)` returns
orthonormal frames of the subspace of the `split` lowest eigenvalues and of its
complement, and the blocks of `a` in them, for `f64`, `Dual` and `HyperDual`
matrices. It needs the one gap at the cut; eigenvalues may coincide or cross
inside either block. At `f64` it is `linalg::eigh` cut at `split`, and the
value channel of a dual call is that result bit for bit. Each dual level then
solves one Sylvester equation between the two blocks, whose only small
denominator is the gap.

```rust
use qemicore_common::ctx::Ctx;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::dual::Dual;
use qemicore_tensor::spectral::{Gap, invariant_split};

// A(t) = [[t, 1], [1, -t]] at t = 0: eigenvalues -r and r, r = sqrt(t² + 1).
let t = Dual::variable(0.0);
let one = Dual::constant(1.0);
let a = Matrix::from_col_major(2, 2, vec![t, one, one, -t])?;
let gap = Gap { relative: 1e-6, absolute: 0.0 };
let split = invariant_split(&Ctx::new(), &a, 1, gap)?;
// The lower projector is (1 - A/r)/2, so dP₀₀/dt = -1/2.
let projector = split.lower_projector()?;
assert!((projector.get(0, 0).derivative + 0.5).abs() < 1e-14);
```

The frames are in the *transported* gauge, which the result names (`gauge`):
the derivative of a frame has no component inside the frame's own subspace.
That is not the gauge of the eigenvectors, so the derivative channels of a
frame are not eigenvector derivatives, and those of a block are a full
symmetric matrix and not eigenvalue derivatives on a diagonal. Only
gauge-invariant contractions are certified and tested: the block projectors
`L Lᵀ` (`lower_projector`, `upper_projector`), the spectrum of a block as a
set through its power sums `Tr(Mᵖ)`, and the identities `LᵀL = 1`, `LᵀU = 0`
and `A L = L M` in every channel. Mixed second derivatives of the frames and
blocks themselves depend on which direction is the outer dual level. The two
orders differ by a rotation inside the subspace, `L₀(X₂ᵀX₁ − X₁ᵀX₂)` with
`Xᵢ` the first-order motion out of it, which a test exhibits; projectors and
power sums agree in both orders.

The caller supplies the floor, `Gap { relative, absolute }`, and there is no
default: a separation at or below `max(absolute, relative · ‖A‖)` is
`UNSUPPORTED`, and the result reports the separation found and the floor
applied, as diagnostics of conditioning and not as an error bound. The floor
is the caller's statement about the problem; it does not guard against the
eigensolver. The frames are `eigh`'s, and the solver for dimensions up to 32
stops on an absolute off-diagonal of 1e-14 and leaves a smaller coupling in
place, so two eigenvalues that close, or a matrix that small, come back with
frames that are not an invariant subspace. The split measures the coupling its
frames leave across the cut (`residual`, the Frobenius norm of `Uᵀ A L` on
values) and refuses, as `UNSUPPORTED` and whatever floor was set, a gap at or
below `(residual + n ε ‖A‖) / RESOLUTION`, with `RESOLUTION = 1e-6`
(`gap_resolution`, reported as `gap_resolution` in the result). The second term
is the solver's rounding, which the measurement cannot see below. This is a
limit of the solver and not a default: the caller's floor is applied as well.
Before it existed, `[[t, s], [s, −t]]` with `s = 5e-15`, `t = 0.3 s` under a
relative floor of 1e-6 returned a projector whose off-diagonal was 0 where it
is −0.479, and a rotated matrix cut through an exact degeneracy returned a
projector derivative of 1.8e14; both are refused now and are tests. A coupling
below the stop at a gap that is clear of it is admitted, and is why the
certificate's unit carries the residual: the derivatives are then off by about
`residual/gap` of their size. The gap is
judged on values, so every scalar refuses the same matrices. The input is
validated in every scalar channel: one that is not finite, or not exactly
symmetric, is `INVALID_INPUT` on `tensor.spectral.a`, because an asymmetric
tangent would give a plausible, wrong derivative.
`invariant_split_workspace_bytes::<T>(n)` is reserved for the call, and a
scalar nested deeper than `HyperDual` is refused by the certificate above. The
references are commutator closed forms for rotated families, the closed form
of the 2×2 avoided crossing, Richardson-extrapolated central differences of
the `f64` eigensolver to 1e-9, and for the mixed channel the same differences
of the first-order split. No continuity is claimed across a refused gap, and a
frame's value-level sign can flip where the eigensolver's phase pivot ties,
which leaves the projectors continuous and the frames not. Nothing in the
workspace calls this kernel yet. The SCF response path avoids eigenvector
derivatives on purpose, and no job, gradient or property route depends on it.

## Response and Hessian building blocks

The Rust APIs behind the analytic infrared and frequency routes, in the order
they build on one another: supplied-Hamiltonian response solvers, explicit
integral and exchange-correlation derivatives, molecular references that own
one SCF, and the Hessians and dipole responses assembled from them.

### Supplied-Hamiltonian RHF and UHF response

The native supplied-Hamiltonian RHF response API is
`qemicore_scf::cphf::directional::solve`. It takes a full-rank stationary reference,
the AO overlap derivative, and the explicit Fock derivative `h' + G'(P)` at fixed
AO density. It includes metric transport and solves the occupied–virtual orbital
response with the existing RHF Hessian; it does not differentiate SCF iterations.
The returned density derivative includes both pieces, and one-body expectations
follow `Tr(P' V) + Tr(P V')`. Total AO and transported MO Fock derivatives are
also returned, with output memory reserved for the response's lifetime.

The coefficient derivative uses symmetric metric transport within occupied and
virtual spaces. It is a derivative of a noncanonical orbital frame, not of each
canonical eigenvector; rotations within those spaces do not change the density
response. An occupied–virtual root instability or changing overlap rank is not
resolved by that gauge choice. The caller must supply derivatives of the same
Hamiltonian used for the reference (dense, fitted or direct); neither automatic
integral-derivative assembly nor an XC kernel is inferred. This is a reusable
first-response interface, not a general higher-order SCF AD implementation.

The coupled-spin counterpart is
`qemicore_scf::cphf::directional::unrestricted::solve`. It accepts a common
overlap and overlap derivative, separate full-rank stationary alpha/beta Focks
and orbital frames, fixed spin occupations, and explicit fixed-density Fock
derivatives for both spins. These derivatives may differ by spin. The Coulomb
response couples both densities; exchange acts within each spin. One coupled
solve returns alpha/beta density, orbital-frame and AO/MO Fock derivatives,
with one electron per occupied spin orbital. A total one-body expectation uses
the sum of the two spin-density derivatives; a spin expectation uses their
difference. Empty and fully occupied spin channels are supported.

The same smooth-root and fixed-rank restrictions apply. Degeneracy within an
occupied or virtual space is handled by the transported-frame gauge, not by
dividing by internal orbital-energy gaps. The output reservation is
`unrestricted::output_bytes(nbf)`; temporary response admission is
`cphf::open_shell::workspace_bytes(nbf, 1)`. The shared Hessian constructor
additionally checks room for `16 * nbf^2 * 8` bytes; caller inputs and integral
provider scratch are also additional. Cancellation or a failed response returns no
partial result. This supplied-Hamiltonian API does not itself assemble molecular
integrals. Its native molecular adapter below supplies that assembly, but UHF
Hessian jobs, ROHF/KS moving-metric response, spin-flip response and a
stability/physical-accuracy certificate are not supplied by that interface.

### Supplied-Hamiltonian Kohn–Sham response

The supplied-Hamiltonian KS counterpart is
`qemicore_scf::cpks::directional::{solve_rks, solve_uks}`. It accepts the full
reference overlap and explicit overlap derivative, including the latter's
metric-induced change in both spin densities. Both hybrid Coulomb/exchange and
the native `FockResponse` callback act on that change. One native GMRES solve
then returns relaxed spin densities, transported orbital frames and total AO/MO
Fock derivatives. The kernel supplies the fixed exact-exchange fraction; both
physical reference Focks and explicit fixed-density Fock derivatives must
already include XC. Explicit XC basis/grid geometry changes are the caller's
responsibility, not inferred from a density-only callback.

Both static and directional CPKS now freeze direct-integral screening at the
reference density (total density for RKS, both one-spin densities for UKS).
`Repulsion::linearized` exposes this borrowed density map through `TwoElectron`;
the same mask is used for normalized Krylov vectors, tiny solutions, metric
transport and final density response. Dense arithmetic and ordinary SCF
screening are unchanged. Fitted response exchange directly contracts the same
retained factors, avoiding trial-density eigentruncation and its absolute
eigensolver tolerance; it does not substitute exact integrals for fitted ones.
This is a piecewise derivative of a fresh direct build,
not a derivative through screening threshold crossings or incremental SCF
history. Reference Focks and explicit derivatives must follow that convention.
Static polarizability and displaced Raman metadata use
`native-cpks-gmres-fixed-screen-v2`; cache guards reject the earlier v1 response
records rather than treating them as verified under the new convention.

`solve_rks` takes the closed-shell `cphf::directional` reference/perturbation
shapes and enforces one shared rotation. Its returned densities each contain
one electron per occupied spatial orbital; sum them for the total density
derivative. For a spin-asymmetric callback it is the sum of transported
occupied–virtual Fock derivatives that vanishes. `solve_uks` permits separate
spin drives and returns independently relaxed spin frames. Both require full
overlap rank, metric orthonormality, stationarity and fixed occupations. Neither
canonical eigenvector differentiation nor rank/root tracking is promised.

`cpks::directional::workspace_bytes(nbf, kernel)` admits retained output, solver
scratch, callback scratch and the shared constructor; persistent tables, input
arrays and integral-provider scratch are additional. The output reservation
lasts until drop. Callback shape/symmetry/finite and zero-image checks precede
use, including zero perturbations. No extra SCF solve or finite difference is
performed. This verified supplied-derivative library interface does not itself
assemble molecular KS geometry derivatives or provide an analytic KS Hessian job.

### Explicit exchange-correlation geometry response

The native explicit XC part is available separately through
`qemicore_dft::xc::geometry::Integrator::new(ctx, functional, grid, basis)`.
This geometry-prepared integrator owns immutable basis values, spatial gradients
and, for GGA functionals, spatial Hessians. Shell ownership and centres are checked
against the grid partition, and each supplied weight must match its unpartitioned
weight times that partition. Native Cartesian/pure s-through-i functions are
supported without the bounded HF AD proof's 32-AO restriction. No second basis
argument is accepted by the response, so changed exponents, centres or function
ordering cannot silently mismatch the retained tables. The ordinary SCF
integrator constructor and its memory requirements are unchanged.

`response(ctx, [alpha, beta], displacements)` holds both AO density matrices
fixed and differentiates the semilocal energy and potential along `R(t) = R + t*u`, where
`t` is dimensionless and each component of `u` is an explicit `Length`.
`response_closed` takes **half** the spin-summed density. The implementation
includes Becke-weight response, owner-attached point motion, basis motion and
all GGA density-gradient/product terms. Exact exchange and relaxed density
response are separate; do not add them to the input densities. `integrator()`
exposes ordinary value and fixed-grid density-response calls over the same
functional and tables. This same borrowed integrator implements both
`FockContribution` and `FockResponse`, so an SCF and its response can use the
actual owned custom functional instead of reconstructing it from its name.
The returned `energy_derivative` includes `w' e + w e'` in fixed point order;
it is **not** `0.5 Tr(P V_xc')`. Integral, nuclear and stationary Pulay terms
must still be added for a total KS energy derivative. There is no finite
difference or SCF solve in the geometry-response API.

`storage_bytes(grid, nbf, gga)` reports retained table/grid storage, including
the actual grid capacities. `construction_workspace_bytes` additionally admits
the larger of `40 * atoms` bytes for validation or 16 KiB per 256-point sampling
task for native shell transformations, with a one-MiB scratch floor. This
scratch stays reserved through basis/Hessian sampling. Functional-object storage and
caller-owned basis/densities are additional. `workspace_bytes(closed)` covers
direction scratch and retained output; `output_bytes(closed)` remains charged
until the returned response is dropped. The same context accounts for live
prepared tables plus response storage. Cancellation/failure returns no partial
response. Thread scheduling never changes the per-matrix-entry point order.

This derivative holds grid topology, pruning decisions, contractions, functional
parameters and screening branches fixed. It does not certify quadrature accuracy
or differentiation through density cutoffs. It is a prerequisite for molecular
KS nuclear response, not itself its automatic assembly or an analytic KS Hessian
job, which are separate layers below. Full GGA energy Hessians also require second geometry derivatives of the
density gradient, including spatial third AO derivatives.

### Hybrid integral derivative assembly

The matching hybrid integral building block is
`qemicore_ints::autodiff::response::unrestricted::assemble_hybrid`.
It streams the existing native dual integral kernels at fixed one-spin AO
densities and fixed `exact_exchange` in `[0,1]`, returning overlap, core,
`h + J(Pa+Pb) - exact_exchange*K(Ps)` and their explicit nuclear derivatives.
`Terms::exact_exchange` records the fraction. These matrices exclude semilocal
XC; add its potential and explicit geometry derivative before supplying the
full KS perturbation. Neither relaxed density terms nor the derivative of a
changing hybrid fraction are included. The existing `assemble` entry point
selects fraction one for UHF.

This integral path retains the native AD proof domain: at most 32 atoms/AOs,
Cartesian/pure s/p/d shells and at most twelve primitives per shell. It uses
unscreened integrals, fixed contractions/topology and atom-attached centres;
the higher-angular-momentum XC API does not widen this integral domain.
`OUTPUT_BYTES` (1 MiB) remains charged until drop and `WORKSPACE_BYTES` (16 MiB)
is temporary; cancellation and both spin-density checks are unchanged. This
is an explicit derivative assembly API, not an automatically converged
molecular KS reference or an analytic frequency job by itself.

### Molecular Kohn–Sham first response

Native molecular first response is assembled by
`qemicore_dft::molecular::Reference::new(ctx, mol, basis, functional, grid, spin)`.
It consumes the actual functional and prebuilt consistent molecular grid,
retains geometry tables and one zero-field, all-electron, full-rank unscreened
RKS/UKS reference, and borrows the immutable molecule and basis. Custom mixtures
are never reconstructed from a display name. The domain is the native integral
AD proof domain above, with core guess, 1e-11 SCF convergence, 200 iterations
maximum and a 1e-10 overlap cutoff; overlap pruning is refused. Ordinary SCF
and workflow defaults are unchanged. Grid construction before transfer remains
caller-owned; the constructor checks the partition against the ordered nuclei.
Restricted references reconstruct both physical spin Focks and refuse unequal
potentials, including for custom spin-asymmetric functionals. The construction
planner rejects atom/AO dimensions outside the 1..=32 proof domain.

`directional(direction)` accepts one dimensionless Cartesian seed per atom;
a unit seed selects a derivative per Bohr. The returned integral and XC pieces
remain separate, `fock_explicit` includes both, and `relaxed` holds the coupled
spin density/frame/full-Fock response. `energy_derivative` includes integral,
nuclear and explicit XC energy terms and the physical spin `P F P : S'` Pulay
subtraction. It is not half the XC potential trace. No displaced SCF, numerical
fallback or extra SCF iteration is used. Fixed parameters, occupations,
pruning/cutoff branches and a smooth stationary root are prerequisites.

`construction_workspace_bytes(grid, nbf, gga)` admits geometry construction or
live geometry tables plus SCF construction, whichever is larger. The SCF
reference retains 12 MiB, reserves 16 MiB live iteration storage, and separately
admits the larger of 16 MiB native kernel scratch or the native XC value-callback
allowance. The lower-layer `qemicore_scf::cpks::molecular::Reference` accepts a
supplied contribution and explicit value-workspace allowance; it does not
assume that a generic response-kernel estimate bounds value evaluation. Only
the DFT owner guarantees retention of its actual functional/grid object.

The molecular `workspace_bytes()` describes additional peak storage beyond
the live reference for a direction. Integral, XC and relaxed-response results
retain their existing reservations; the wrapper retains another 1 MiB for full
explicit Focks and small contraction/seed storage. Invalid inputs, inconsistent
reference values, nonfinite results, memory limits and cancellation return no
partial response. This first-response API is not an analytic KS Hessian,
frequency/IR job, root-continuity guarantee or physical-accuracy certificate.

### Kohn–Sham dipole and Hessian adapter

`workflow::molecular_response::KohnShamReference::new` accepts the same molecule,
basis, owned functional/grid and spin convention. `dipole(direction)` reuses
that reference and consumes the sum of both relaxed spin densities, including
for restricted KS. It returns the electric dipole, nuclear energy derivative,
iteration count and true relative GMRES residual. The dipole derivative includes
nuclear charge motion, moving position integrals and relaxed density motion.
Both fixed-coordinate-zero and moving-center-of-nuclear-charge conventions are
retained; charged-molecule translations must not conflate them. Directions use
the same dimensionless seeds as the molecular response API.

Its `workspace_bytes()` admits an additional 1 MiB for spin sums plus the larger
of the molecular-response and property-contraction peaks. Large response arrays
are released before the dipole contraction; all temporary reservations are gone
when the small result returns, including on failure/cancellation. This Rust
adapter is the consumer used by the opt-in numerical-Hessian KS analytic IR
route above. Its explicit `new_second_order` constructor additionally supports
`hessian()` and `hessian_workspace_bytes()`, retaining the same actual KS state
for both Hessian and dipole response. The Hessian's output reservation remains
live until drop and must be included when admitting subsequent IR responses.
It can supply `vibrations::run`/`run_with_masses` and `infrared_response` directly
in Rust; opt-in analytic KS frequency JobSpec dispatch now uses the same owner.
All 20 shared-consumer integration tests pass, including four new Hessian/IR
cases. Neither
construction certifies a stable root or turns residuals into physical uncertainty.

### Molecular UHF first response

`cphf::directional::unrestricted::molecular::Reference::new(ctx, mol, basis)`
converges one zero-field all-electron UHF reference with explicitly unscreened
native ERIs. It uses the same bounded proof domain and fixed SCF controls as the
RHF molecular API below. Calling `directional` streams one shared native-dual
shell traversal for overlap, core and both spin Focks, checks their values
against the retained reference, and solves the coupled density/frame/Fock
response without another SCF. The energy derivative includes nuclear repulsion
and spin-resolved Pulay weights computed as `P_alpha F_alpha P_alpha +
P_beta F_beta P_beta`; it is independent of internal occupied-frame rotations
and does not substitute canonical energy labels for a noncanonical multiplier.

Construction retains 12 MiB and temporarily reserves 16 MiB. Explicit integral
response retains 1 MiB and temporarily reserves 16 MiB; the subsequent coupled
response has its own output/workspace/Hessian admission described above. Both
returned pieces retain their reservations until drop. Cartesian and pure s/p/d,
32 atoms/AOs and 12 primitives per shell are the supported proof domain, with
fixed exponents/contractions/charges/topology and smooth fixed-rank roots.
`ints::autodiff::response::unrestricted::assemble` is also a public supplied-
density contraction API, independently of SCF. This does not enable molecular
new JobSpec modes, fitted/X2C/ECP response or physical error bounds. The experimental
Rust Hessian API described next is a separate bounded extension with native tests.

### Supplied-Hamiltonian ROHF response

The experimental supplied-Hamiltonian ROHF API
`cphf::directional::restricted_open::solve` retains one shared orbital frame.
Supply the common overlap, full square shared coefficients in closed/open/virtual
order, physical alpha/beta Focks, occupations and the same integral provider.
The perturbation is an overlap derivative and two explicit fixed-density spin
Fock derivatives. It returns shared C', both AO density/Fock derivatives and
transported MO Fock derivatives with solver diagnostics and retained admission.
Only the projected ROHF response gradient vanishes: beta closed/open, alpha
open/virtual and the sum of spins closed/virtual. Individual spin virtual/occupied
blocks may remain nonzero; treating this as two UHF responses is incorrect.
Roothaan/Davidson effective orbital energies never enter the response equations.
Metric-density transport, shared rotations and the full ROHF curvature are
included; no additional SCF or finite difference is used by the implementation.
Full overlap rank, smooth fixed occupations and stationary shared-orbital roots
are required. Closed/open/virtual internal gauges are transported rather than
canonicalized. Exact/short memory, finite-data, curvature and cancellation
contracts are explicit. The native molecular adapter now assembles nuclear
perturbations in either ROHF convention, and its `hessian()` combines 3N first
responses with mixed integrals and the full shared Pulay-multiplier derivative.
The molecular response and Hessian APIs are verified. No KS response or physical/root
certificate is implied, and no external resources are required.

### Fixed-weight second-derivative contractions

The experimental explicit second-derivative API
`ints::autodiff::second::uhf_lagrangian(ctx, mol, basis, [pa, pb], w, first, second)`
holds both unit-occupation spin densities and the total energy-weighted density
`w = w_alpha + w_beta` fixed. Native hyper-dual kernels return the Lagrangian
value, both first derivatives and their mixed derivative. The value includes
`-w:S` and is not the SCF energy. Coulomb uses the total density; exchange keeps
the two spin channels separate. One unscreened shell traversal streams all
quartets, with 32 MiB scratch admission and no derivative four-index tensor.
The same bounded s/p/d domain applies. The fixed-weight contraction alone is not
a relaxed UHF Hessian: density and Pulay-weight responses must be added on the
same stationary Hamiltonian. All four new contraction tests and the complete
253-test integral suite pass.

`ints::autodiff::second::hybrid_lagrangian(ctx, mol, basis, [pa, pb], w,
first, second, exact_exchange)` generalizes that fixed-weight contraction with
a finite exact-exchange fraction in `[0, 1]`. Fraction one is the UHF path;
zero excludes exchange. The fraction, spin densities and full physical Pulay
multiplier remain fixed. Both first derivatives and the mixed derivative come
from the native hyper-dual traversal, with the same 32 MiB workspace and bounded
s/p/d domain. This is the **integral contribution**, not a complete KS Hessian:
explicit XC/grid mixed energy derivatives and relaxed density/Pulay response
must be added using the same functional and reference. No numerical fallback,
extra SCF or external resource is used.
Analytic KS Hessian jobs additionally require the relaxed owner and workflow
integration described below.

### Third basis-function derivatives and mixed Becke weights

The separate `qemicore_dft::basis_eval::third::evaluate` API samples all ten
symmetric spatial third derivatives of contracted Cartesian/pure s-through-i
Gaussian AOs. `Table::get` accepts any permutation of three Cartesian indices;
`values` exposes point/AO/component order with `COMPONENTS` and `INDEX` defining
the packing. Coordinates are in Bohr and a center derivative has the opposite
sign to a point derivative. Shape-only `output_bytes` and `workspace_bytes`
include retained output and concurrent construction scratch; output remains
reserved until the table is dropped. This analytic product-rule table does not
change ordinary SCF sampling and is not itself a nuclear or XC Hessian.

`qemicore_dft::grid::becke::mixed::Direction` prepares two affine nuclear
directions and evaluates partition weights with both first derivatives and the
mixed second derivative, in the four `HyperDual` channels. Points move with their
owner in both directions; atomic radii and partition topology stay fixed. The
shared native Becke kernel supplies the arithmetic. Nuclear points use the
constant second-order limit of the thrice-smoothed partition. The checked
1–256-atom API retains all geometry and point scratch under `workspace_bytes`
admission, checks cancellation, and rejects nonfinite intermediate arithmetic
even when the value kernel could otherwise return its fallback weight. This is
only a partition derivative, not a complete XC energy derivative or relaxed KS
Hessian. Its numerical and scoped strict verification is complete.
No external runtime resource is required.

### Mixed exchange-correlation energy response

`qemicore_dft::xc::geometry::second::Integrator` owns first-response tables and
the additional spatial AO derivatives required for explicit mixed XC energy
response. `first_order()` exposes the same functional/grid owner for SCF values,
density kernels and first geometry response. `energy(ctx, [pa, pb], first,
second)` returns the XC energy, both first derivatives and their mixed derivative
as `HyperDual`, at fixed spin AO densities and typed affine nuclear directions.
All point-owner/basis motion, mixed Becke weights and density-invariant product
rules are included; exact exchange and relaxed density/Pulay responses are not.
The constructor admits combined table/scratch storage and retains all large
arrays; `workspace_bytes()` describes additional streaming evaluation admission.
Unsupported kernels, invalid densities/directions, memory failure, nonfinite
arithmetic and cancellation are errors without partial scalar results. Grid
topology, pruning, density-cutoff branches and basis contractions stay fixed.
Native numerical and scoped strict verification passes; this API does not enable KS analytic
Hessian or frequency jobs and does not certify grid or physical accuracy.

### Kohn–Sham analytic Hessian

`qemicore_dft::molecular::Reference::new_second_order` explicitly prepares those
tables and converges one native RKS/UKS reference. The ordinary `new` constructor
keeps first-response storage unchanged and refuses a Hessian request. A prepared
reference's `hessian()` solves 3N first orbital responses, combines fixed-spin
hybrid integral and XC curvature, and adds relaxed spin-density and full
physical `W = Pa Fa Pa + Pb Fb Pb` multiplier derivatives. No further SCF or
finite difference is performed. Returned Cartesian matrices are symmetric,
but the largest ordered XC/relaxation difference before averaging, translation
residual, same-reference gradient, Arnoldi counts and true GMRES residuals are
retained as diagnostics rather than physical error bounds. The native
all-electron, zero-field, full-rank 32-atom/AO s/p/d domain remains in force.
`second_order_construction_workspace_bytes` covers preparation plus SCF;
`hessian_workspace_bytes` covers additional retained output, compact directional
responses and the largest temporary kernel region before any response solve.
Only the one-MiB result reservation remains after success. Failed or cancelled
evaluation returns no partial Hessian. All 217 DFT tests pass, including eight
Hessian tests, alongside strict DFT lint/docs and offline workspace compilation.

### UHF analytic Hessian

`cphf::directional::unrestricted::molecular::Reference::hessian()` supplies that
relaxation in a bounded Rust API. All eight new Hessian tests and the complete
228-test SCF suite pass, including two-step native gradient differences.
It solves 3N coupled-spin first responses and differentiates the full AO matrix
product `W = Pa Fa Pa + Pb Fb Pb`, so it does not substitute canonical orbital
energy labels for noncanonical multipliers. Mixed integrals stream per Cartesian
pair without a derivative ERI tensor or another SCF. The returned object retains
a symmetric atom-major Hessian in Ha/Bohr², same-reference gradient, measured
pre-averaging asymmetry, translation residual and per-direction CG diagnostics.
These diagnostics do not certify physical accuracy or root continuity. Retained
output reserves 1 MiB, compact response workspace 16 MiB and the mixed-kernel
phase an additional 32 MiB; including the live 12 MiB reference, the admitted
peak is 61 MiB. The opt-in UHF frequency job adapter is verified separately
(standalone verification complete).

### Molecular RHF first response

For native all-electron nuclear directions,
`cphf::directional::molecular::Reference::new(ctx, mol, basis)` converges one
explicitly unscreened RHF reference. Its `directional` method reuses that state
and assembles the explicit overlap/core/Fock derivatives by native dual
integrals. Both basis and attraction centers move with each atom's dimensionless
Cartesian seed; contractions, exponents and topology are fixed. The response
includes the relaxed AO density, transported orbitals and total energy derivative
in Ha/Bohr (including nuclear repulsion and Pulay response). It does not require
the caller to supply derivative matrices or run finite differences.

This path inherits the existing AD proof limits: at most 32 atoms/AOs and s/p/d
shells with at most 12 primitives each, full overlap rank and a smooth fixed
closed-shell root. It is not the default workflow, a fitted/relativistic/model-ECP
response or a production analytic Hessian. The derivative assembly streams
quartets without a four-index derivative tensor; its bounded reference retains
ordinary dense value ERIs. Reference storage is charged at 12 MiB, plus 16 MiB
construction scratch. Explicit derivative output retains 1 MiB and uses 16 MiB
temporary kernel scratch; the implicit response's own reservations are additional.
Property consumers still need their explicit observable derivative V', including
any moving origin, before contracting `Tr(P' V) + Tr(P V')`.

### Nuclear dipole response adapters

The first native consumer is
`qemicore_workflow::molecular_response::Reference::new(ctx, mol, basis)`.
Call `reference.dipole(&direction)` with one dimensionless Cartesian seed per
atom to reuse the unscreened reference and obtain dipole and energy derivatives.
The result includes the dipole about the center of nuclear charge, its fixed-zero
value, both origin conventions' derivatives (in e), the origin derivative and
CG iteration/recurrence-residual diagnostics. The residual is not an independent
true-residual or stability certificate. For fixed molecular charge Q,
`mu'_fixed = sum Z R' - Tr(P' r) - Tr(P r')` and
`mu'_moving = mu'_fixed - Q O'`. A uniform translation t therefore gives Q*t
about fixed zero and zero about the moving center, including ions.

`qemicore_props::dipole::directional::evaluate` exposes the same contraction
for supplied P/P' without depending on SCF. Those matrices must describe the
same moving basis and direction; stationarity and charge conservation remain
the caller's responsibility. `qemicore_ints::autodiff::position::assemble`
supplies the three fixed-zero position matrices and tangents independently of
Fock assembly, with 1 MiB retained output and 1 MiB temporary scratch. The
property contraction uses an additional 1 MiB temporary dual-density allowance.
The workflow adapter releases intermediate response/property matrices before
returning its small result; only reference storage remains charged.

This experimental Rust adapter inherits the molecular response proof limits
above and has no JobSpec, serialization or cache identity of its own.
`Reference` is the all-electron RHF adapter. The separate
`qemicore_workflow::molecular_response::UnrestrictedReference` offers the same
`new`, `state` and `dipole` interface for native UHF. It sums both spin densities
and their coupled nuclear responses before the electric-dipole contraction,
including the same basis/nuclear and fixed-/moving-origin terms. Directions
reuse one SCF history. A 1 MiB temporary allowance covers the summed densities;
only the 12 MiB reference reservation remains after returning the small result.
The native molecular UHF domain and smooth-root restrictions above apply.
`RestrictedOpenReference` provides native ROHF dipoles in either effective-Fock
convention with one shared orbital response. These adapters do not support
fitted/model-ECP/relativistic/KS nuclear dipole response. UHF analytic IR and
analytic-frequency dispatch use the UHF adapter; ROHF analytic-frequency dispatch
uses the shared-orbital adapter in the ordinary Roothaan job convention. The
separate numerical-Hessian analytic-IR route also uses that adapter, verifying
its energy and both spin densities against the primary reference. Existing
CLI frequency jobs keep numerical dipole differences as their existing opt-in
IR route. The separate `engine.ir_response = "analytic"` route described in
the frequency section now connects this response to native harmonic IR with
explicit metadata; it does not make the nuclear Hessian analytic.

### RHF analytic nuclear Hessian

The SCF molecular reference also exposes `reference.hessian()`. It returns a
`3N × 3N` Cartesian energy Hessian in Ha/Bohr², the gradient of the same
unscreened reference, and one CPHF iteration count/residual per coordinate.
It reuses the reference's single SCF and solves 3N first-order response systems;
there are no displaced geometries or finite differences in this calculation.
Opt in through a frequency JobSpec with `engine.hessian_response = "analytic"`.
Omission (or explicit `"finite-difference"`) retains numerical frequency dispatch
and its existing identities. The analytic route is an additive `freq_analytic`
result, mutually exclusive with `freq`; it has no displacement field.

For fixed reference weights, the integral layer evaluates
`L = E_nuc + P:h + Γ:ERI − W:S` using nested dual numbers. The mixed channel of
`qemicore_ints::autodiff::second::rhf_lagrangian` is the explicit second
derivative, not by itself a relaxed energy Hessian. The SCF consumer adds
`H_AB = L_AB|P,W + P_B:F_exp,A − W_B:S_A`.
The derivative of `W = 2 C_occ Fmo_oo C_occᵀ` includes the complete transported
occupied Fock block. This avoids assigning derivatives to individual degenerate
occupied eigenvectors; occupied–virtual instabilities are still not resolved.

Both ordered relaxation contributions are evaluated before averaging the
matrix. The maximum pre-average asymmetry and post-average Cartesian
translation row sum are returned, not silently projected away. They are
diagnostics, not certified Hessian-error bounds. At a nonstationary geometry,
rotation of the gradient gives `H (ΩR) = Ωg`, so rotational directions must not
be assumed to be Hessian zero modes.

The existing bounded reference domain applies: at most 32 atoms, shells and
AOs; Cartesian/pure s/p/d; up to 12 primitives per shell; full overlap rank;
fixed closed-shell occupations; native unscreened all-electron, zero-field RHF.
Reference storage is 12 MiB. The Hessian retains another 1 MiB until dropped,
uses 8 MiB compact-response scratch, and admits 32 MiB scratch for each streamed
mixed integral contraction. First-response reservations are additional during
their stage. No four-index derivative tensor is retained. Failure or
cancellation returns no partial Hessian and releases temporary reservations.
This quadratic-in-directions reference implementation is not a production-speed
claim. Broader, fitted, model-ECP and relativistic analytic
Hessians and calibrated derivative uncertainty remain
open. No new dependency, script, download or external chemistry runtime is used.
