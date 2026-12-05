# What the engine computes

This chapter is the catalogue of what a job can ask for: every value of
`method.method` and what is said of each method, the exchange–correlation
functionals (`method.functional`, `method.xc`), dispersion corrections, the
vendored basis sets, the environment models (`method.solvent`, `embedding`),
the anharmonic and answer properties, the file exports, and the table of
quantities a result reports. Each section states what the job sets, what the
result carries, and what is refused.

Read the method table first; it names the section that describes each
method. How a job document is written and run is in
[Running jobs](03-running.md); the theory and implementation of the
correlated methods are in [Correlation](17-correlation.md), of the
functionals in [DFT](13-dft.md).

**Contents**

- [The method table](#the-method-table)
  - [Which number is the correlation energy](#which-number-is-the-correlation-energy)
- [Named MP2 variants](#named-mp2-variants)
- [Coupled cluster](#coupled-cluster)
  - [CCSD and CCSD(T): what runs and what the result carries](#ccsd-and-ccsdt-what-runs-and-what-the-result-carries)
  - [Open-shell coupled cluster](#open-shell-coupled-cluster)
  - [Frozen natural orbitals](#frozen-natural-orbitals)
  - [Coupled-cluster basis-set ladders](#coupled-cluster-basis-set-ladders)
  - [The focal-point composite](#the-focal-point-composite)
  - [The density-based basis-set correction](#the-density-based-basis-set-correction)
  - [Coupled-cluster combinations that are refused](#coupled-cluster-combinations-that-are-refused)
- [Pair-natural-orbital coupled cluster](#pair-natural-orbital-coupled-cluster)
  - [PNO routes, thresholds and the result](#pno-routes-thresholds-and-the-result)
  - [Iterative triples](#iterative-triples)
  - [PNO on factors](#pno-on-factors)
  - [Domains and local fitting](#domains-and-local-fitting)
  - [The domain criterion](#the-domain-criterion)
  - [Named threshold sets](#named-threshold-sets)
  - [Extrapolation in the PNO threshold](#extrapolation-in-the-pno-threshold)
- [Multireference methods](#multireference-methods)
  - [Active space, reference, sizes and the result](#active-space-reference-sizes-and-the-result)
  - [Worked multireference requests](#worked-multireference-requests)
  - [CASPT2 options](#caspt2-options)
  - [MC-PDFT](#mc-pdft)
  - [Factorised routes and refused combinations](#factorised-routes-and-refused-combinations)
- [Excited states](#excited-states)
- [Exchange–correlation functionals](#exchangecorrelation-functionals)
  - [Named functionals](#named-functionals)
  - [SCAN, the r²SCAN family and ωB97M-V](#scan-the-r²scan-family-and-ωb97m-v)
  - [ωB97X-V, ωB97X-D4, B97M-V and B97M-D4](#ωb97x-v-ωb97x-d4-b97m-v-and-b97m-d4)
  - [Composable functionals](#composable-functionals)
  - [Double hybrids](#double-hybrids)
  - [Density-corrected DFT](#density-corrected-dft)
  - [Restrictions and grid defaults](#restrictions-and-grid-defaults)
- [Fock-build options, certify mode and analyses on the mean-field route](#fock-build-options-certify-mode-and-analyses-on-the-mean-field-route)
  - [Seminumerical exchange, density screening and other builds](#seminumerical-exchange-density-screening-and-other-builds)
  - [Certify mode](#certify-mode)
  - [Density analyses on these routes](#density-analyses-on-these-routes)
- [Empirical dispersion](#empirical-dispersion)
  - [The dispersion Hessian](#the-dispersion-hessian)
  - [Dispersion in an environment](#dispersion-in-an-environment)
  - [The dispersion result block](#the-dispersion-result-block)
  - [Dispersion validation and refusals](#dispersion-validation-and-refusals)
  - [Explicit damping parameters](#explicit-damping-parameters)
- [Basis sets](#basis-sets)
- [Environment models: implicit solvent and charge embedding](#environment-models-implicit-solvent-and-charge-embedding)
  - [Solvent, cavity, charges and what the job reports](#solvent-cavity-charges-and-what-the-job-reports)
  - [Environment combinations that are refused](#environment-combinations-that-are-refused)
  - [Worked examples: water in C-PCM and in point charges](#worked-examples-water-in-c-pcm-and-in-point-charges)
  - [SMD](#smd)
  - [Gradients in a continuum beyond Hartree–Fock](#gradients-in-a-continuum-beyond-hartreefock)
  - [Continuum controls](#continuum-controls)
  - [COSMO-SAC](#cosmo-sac)
  - [The learned SMD correction](#the-learned-smd-correction)
  - [Molecular SCCS](#molecular-sccs)
  - [Excitations in a continuum](#excitations-in-a-continuum)
- [Anharmonic vibrations](#anharmonic-vibrations)
  - [Resonances and four-mode quartics](#resonances-and-four-mode-quartics)
- [Answers: rates, equilibria, pKa and redox potentials](#answers-rates-equilibria-pka-and-redox-potentials)
  - [The four answers](#the-four-answers)
  - [Intervals, shared error sources and targets](#intervals-shared-error-sources-and-targets)
  - [Species from structures](#species-from-structures)
  - [Certified solvation in an answer](#certified-solvation-in-an-answer)
  - [Explicit solvation shells](#explicit-solvation-shells)
  - [Climbing the species](#climbing-the-species)
  - [Named references](#named-references)
  - [Uncertainty of the transmission coefficient](#uncertainty-of-the-transmission-coefficient)
  - [Limits of the answer jobs](#limits-of-the-answer-jobs)
- [Exports](#exports)
  - [The active-space Hamiltonian as an FCIDUMP](#the-active-space-hamiltonian-as-an-fcidump)
  - [Property operators](#property-operators)
  - [A formatted checkpoint](#a-formatted-checkpoint)
- [Properties reported](#properties-reported)

## The method table

`crates/qemicore-workflow/src/execute.rs` upper-cases `method.method` and matches it. This
is the complete table:

| `method.method` | Resolves to | Condition | Notes |
|---|---|---|---|
| `HF` | RHF | multiplicity implies a closed shell | `plan.rationale` = `"pinned"` |
| `HF` | UHF | open shell | `plan.rationale` = `"open-shell HF resolved to UHF"` |
| `RHF` | RHF | closed shell only | open shell → `INVALID_INPUT` naming `method.method`, message quotes the multiplicity and the unpaired count and points at UHF/ROHF |
| `UHF` | UHF | any | |
| `ROHF` | ROHF | any | with a functional it is ROKS: the energy, its gradient and an optimisation (see below) |
| `MP2` | MP2 on RHF | closed shell | `plan.level` = `MP2/<basis>`; unrestricted MP2 on UHF for an open shell, and for a closed shell with `method.reference = "uhf"` (energy only); beside the energy, numerical `gradient`, `optimize`, `saddle`, `irc` and `frequencies` ([§ Numerical derivatives of correlated energies](15-geometry-optimization.md#correlated-energies)) and the finite-field `dipole` and `polarizability` ([§ Numerical derivatives and field properties of multireference energies](15-geometry-optimization.md#multireference-energies-and-field-properties)) |
| `SCS-MP2`, `SOS-MP2`, `kappa-MP2`, `sigma2-MP2` | the named second-order variant where MP2 runs as a single point: RHF on a closed shell, UHF on an open one, dense or fitted (`engine.fock = "df"`) | `task.prop = "energy"` only | spin-component scaling with the published coefficients, or energy-gap regularisation with `method.mp2.kappa` (default `1.1` Eh⁻¹) or `method.mp2.sigma` (default `0.4` Eh⁻²); `correlation.variant`; see the "Named MP2 variants" paragraph below |
| `MP2-F12` | the RHF energy job, then explicitly correlated MP2 in the 3C(FIX) approximation (fixed SP amplitudes, approximation C, CABS singles, STG-6G geminal) — **research track**, labelled so in the capabilities and in every result | closed shell only, `task.prop = "energy"` only, all-electron, dense integrals, gas phase | `plan.level` = `MP2-F12/<basis>`; optional `method.f12` = `{gamma, ri_basis, cabs_threshold}` (`gamma` default `1.0` Bohr⁻¹; `ri_basis` the RIFIT set matched to `method.basis`), resolved and written back; `energy.correlation` is MP2 plus the F12 correction plus the CABS singles, itemised in `correlation.f12`; refused by name: open shells, `method.frozen_core`, a functional, cells, X2C and ECP, solvent, embedding, a fitted or Cholesky reference, ladders and the contract; validated against PySCF 2.13 `mp2f12_slow` on He and H₂ in cc-pVDZ only |
| `CCSD` | CCSD on RHF; UCCSD on UHF for an open shell, and for a closed shell with `method.reference = "uhf"` (energy only) | `task.prop = "energy"`; `"excitations"` for EOM-CCSD (closed shell only); on the dense route the numerical `gradient`, `optimize`, `saddle`, `irc` and `frequencies` and the finite-field `dipole` and `polarizability` | `plan.level` = `CCSD/<basis>`; see the limits below, [§ Numerical derivatives of correlated energies](15-geometry-optimization.md#correlated-energies) and [§ Numerical derivatives and field properties of multireference energies](15-geometry-optimization.md#multireference-energies-and-field-properties) |
| `CCSD(T)` | CCSD, then the perturbative triples `(T)`, on RHF; UCCSD(T) on UHF for an open shell, and for a closed shell with `method.reference = "uhf"` (energy only) | `task.prop = "energy"`; on the dense route the numerical `gradient`, `optimize`, `saddle`, `irc` and `frequencies` and the finite-field `dipole` and `polarizability` | `plan.level` = `CCSD(T)/<basis>`; see the limits below |
| `ROHF-CCSD`, `ROHF-CCSD(T)` | UCCSD on the ROHF determinant in semicanonical orbitals, with the semicanonical `(T)` of Watts, Gauss and Bartlett | open shell only, `task.prop = "energy"` only | `plan.level` = `ROHF-CCSD(T)/<basis>`; not PySCF's default ROHF-based `(T)`; see the open-shell paragraph below |
| `PNO-CCSD`, `PNO-CCSD(T)` | coupled cluster in pair natural orbitals on RHF, in PAO domains, from factors only (`engine.fock = "df"` or `engine.cholesky_threshold`; the dense route is refused) | closed shell only, `task.prop = "energy"` only | `plan.level` = `PNO-CCSD(T)/<basis>`; thresholds in `method.pno`; see the paragraph below |
| `EOM-CCSD` | `CCSD`, canonicalised | `task.prop = "excitations"` only | another spelling of `CCSD` on an excitation job; refused on every other property |
| `DLPNO-CCSD(T)`, `DLPNO-CCSD`, `PNO-LMP2` | — | — | `UNSUPPORTED`, hint names `PNO-CCSD(T)` or `PNO-CCSD`: domains (Mulliken or differential overlap), local fitting and `(T1)` exist under `method.pno`, but the PNO correction, fitting domains and weak-pair triples follow native rules, so the numbers differ from ORCA's by about its own truncation error |
| `CASSCF` | complete-active-space SCF from RHF orbitals (closed shell) or ROHF orbitals (open shell) | `task.prop = "energy"`; numerical `gradient`, `optimize`, `saddle`, `irc` and `frequencies` and finite-field `dipole` and `polarizability` of one state on the dense route; needs `task.active_space` | `plan.level` = `CASSCF/<basis>`; see the multireference limits below |
| `NEVPT2` | CASSCF, then second-order NEVPT2 on that state | as `CASSCF`; bounded by memory (32 orbitals in all only with `method.multireference.evaluation = "frame"`) | `plan.level` = `NEVPT2/<basis>`; `method.multireference.contraction` = `sc` (default), `pc` or `uc` |
| `CASPT2` | CASSCF, then internally contracted CASPT2 on that state | as `CASSCF`; bounded by memory (32 orbitals in all only with `method.multireference.evaluation = "frame"`) | `plan.level` = `CASPT2/<basis>`; optional real or imaginary level shift, IPEA shift (`method.multireference.ipea_shift`, zero unless named) and regulariser of the diagonal denominators (`method.multireference.regularizer`); see the paragraph below |
| `MC-PDFT` | CASSCF, then the pair-density functional energy of each state with `method.multireference.on_top` | as `CASSCF`, `task.prop = "energy"` only, dense integrals only | `plan.level` = `MC-PDFT/<basis>`; `engine.grid` is the on-top quadrature; see the paragraph below |
| `RPA` | the reference's energy job (RHF, or RKS with `method.functional`), then the direct random-phase approximation or a σ-functional on its orbitals | closed shell only, `task.prop = "energy"` only, dense integrals only | `plan.level` = `RPA@HF/<basis>`, `RPA@PBE/<basis>` or `σ(S1)@PBE0/<basis>`; `method.rpa`; see "The direct RPA and σ-functionals" in [MP2, integral factorization and active spaces](17-correlation.md#mp2-integral-factorization-and-active-spaces) |
| `SCI` | selected CI (heat-bath or CIPSI selection, Epstein–Nesbet PT2) in the reference's orbitals | `task.prop = "energy"` only; `task.active_space` optional | `plan.level` = `SCI/<basis>`; without an active space, every orbital above the frozen core (at most 32) |
| anything else | — | — | `UNSUPPORTED`, hint: *"this build implements HF, RHF, UHF, ROHF and MP2, with the MP2 variants SCS-MP2, SOS-MP2, kappa-MP2 and sigma2-MP2 (energies); CCSD and CCSD(T) energies on a closed-shell RHF or an open-shell UHF reference, on the ROHF determinant in semicanonical orbitals as ROHF-CCSD and ROHF-CCSD(T), and their closed-shell pair-natural-orbital forms PNO-CCSD and PNO-CCSD(T); and CASSCF, NEVPT2, CASPT2 and SCI energies in an active space (task.active_space), with MC-PDFT energies on the CASSCF; and RPA energies on a closed-shell reference (method.rpa). Higher coupled-cluster models, spin-restricted and spin-adapted open-shell coupled cluster, and multireference CI and coupled cluster are not implemented; state-averaged CASSCF, with NEVPT2 or CASPT2 on each state, is method.multireference.states, and multi-state perturbation theory on those states is method.multireference.multistate. …"* |

The resolution is decided by the requested method *and* the multiplicity,
because "HF" alone is ambiguous for an open shell. The choice is always recorded
in `plan.rationale`, never left implicit.

The method name is matched without regard to case, and for the coupled-cluster
and multireference methods the canonical spelling (`CCSD`, `CCSD(T)`, `CASSCF`,
`NEVPT2`, `CASPT2`, `SCI`) is what the run id is taken over, so `"ccsd(t)"` and
`"CCSD(T)"` are one job, and so are `"casscf"` and `"CASSCF"`.

### Which number is the correlation energy

**Correlated methods: MP2, CCSD, CCSD(T), CASSCF, NEVPT2, CASPT2 and SCI.**
`energy.correlation` holds the total correlation energy of the method
requested, and `energy.total` is `energy.scf` plus it. For the four
multireference methods the definition runs the other way: `energy.total` is
the method's own total energy, and `energy.correlation` is that total less
`energy.scf`, the Hartree–Fock energy of the job's own reference — so for
CASSCF it is the static correlation and orbital relaxation the active space
recovers, not a dynamic-correlation energy.

## Named MP2 variants

MP2 and MP2-F12 are described by their rows of the method table. This
section covers the spin-component-scaled and regularised variants; the
double hybrids, which also carry a scaled second-order term, are under
the exchange–correlation functionals below.

**Named MP2 variants: `SCS-MP2`, `SOS-MP2`, `kappa-MP2`, `sigma2-MP2`.**
`method.method` names the variant (`crates/qemicore-workflow/src/mp2_variants.rs`
over `qemicore_corr::mp2::variant`): spin-component scaling with the published
coefficients — SCS `6/5` on the opposite-spin and `1/3` on the same-spin
component (Grimme 2003), SOS `1.3` on the opposite-spin one alone (Jung et al.
2004) — and energy-gap regularisation of every pair term, `(1 − e^{−κΔ})²`
for κ-MP2 and `1 − e^{−σΔ²}` for σ²-MP2 (Shee et al. 2021), with
`method.mp2.kappa` (default `1.1` Eh⁻¹) and `method.mp2.sigma` (default `0.4`
Eh⁻²), written back. They run where MP2 runs as a single point: RHF on a
closed shell, UHF on an open one, dense or — with `engine.fock = "df"`, as
for MP2; there is no `RI-` method name — fitted over the matched RI set, with
`method.frozen_core`. `energy.correlation` is the variant's total; the
`correlation` block keeps the components before any coefficient
(`same_spin`, `opposite_spin`) and adds `correlation.variant` (`name`,
`opposite_spin_coefficient`, `same_spin_coefficient`, `kappa` or `sigma`,
for a regularised variant `conventional`, the conventional MP2 components of
the same pair sum, and `method_error`, what the budget says of the variant's
method error). The budget's method term is the library's heuristic —
half the variant's own correlation energy — under a source that says the
full-CI calibration of conventional MP2 is **not** applied to a variant. The
door is a positive list: `task.prop = "energy"`, the members of `method` and
`engine` that route reads, and nothing else. Refused by name: frozen natural
orbitals, a basis-set ladder, the accuracy contract, every derivative,
counterpoise, an environment, a dispersion correction, the ECP, X2C, periodic
and retained-interaction routes, and `method.mp2` on any other method. On
water in 6-31G the correlation energies are MP2 `−0.128851`, κ-MP2
`−0.121837` and σ²-MP2 `−0.125495` Eh, and `kappa = 1e6` recovers MP2 to
`1e-12` Eh (`tests/tests/mp2_variant_jobs.rs`).

```json
{ "mol": { "geom": "O 0 0 0\nH 0 0 0.97", "mult": 2 },
  "method": { "method": "kappa-MP2", "basis": "cc-pVDZ",
              "mp2": { "kappa": 1.1 }, "frozen_core": "conventional" },
  "engine": { "fock": "df" } }
```

## Coupled cluster

Canonical `CCSD` and `CCSD(T)`: the routes, the open-shell and ROHF
references, the truncations and composites built on them, and the
combinations refused. The pair-natural-orbital methods have the next
section to themselves.

### CCSD and CCSD(T): what runs and what the result carries

**Coupled cluster: what runs, and what is refused.** `CCSD` and `CCSD(T)`
(`crates/qemicore-corr/src/cc/`, wired in
`crates/qemicore-workflow/src/coupled_cluster.rs`) compute the energy of an
isolated molecule on a closed-shell RHF reference (or an open-shell one,
below), over the dense exact two-electron integrals or over three-index
factors. There is no analytic coupled-cluster gradient, response or relaxed
density. On the dense route canonical `CCSD` and `CCSD(T)` are differentiated
numerically, as total energies — `task.prop` `gradient`, `optimize`,
`saddle`, `irc` and `frequencies`
([§ Numerical derivatives of correlated energies](15-geometry-optimization.md#correlated-energies)) —
and `dipole` and `polarizability` are finite-field derivatives of the same
energy
([§ Numerical derivatives and field properties of multireference energies](15-geometry-optimization.md#multireference-energies-and-field-properties)).
What follows describes the single-point energy.

- **Size.** On the dense route at most 128 correlated orbitals (basis
  functions less the frozen core), checked before the SCF; above it the job
  is refused `UNSUPPORTED` naming the ceiling and the factorised routes.
- **Factorised routes** (`qemicore_corr::cc::factorized`; canonical `CCSD`
  and `CCSD(T)`, and the PNO methods through `pno::domain` as described
  below; `CCSD` with `task.prop = "excitations"` runs singlet EOM-CCSD on
  both, see the excited states below). `engine.fock = "df"` runs a density-fitted SCF and
  fits the correlation integrals over `engine.auxiliary_correlation` (absent,
  the RI set matched to the orbital basis; none vendored is a refusal, as for
  RI-MP2). `engine.cholesky_threshold` (with `engine.fock` unset, `"dense"`
  or `"direct"`; at most `1e-2` Eh) runs the exact SCF and decomposes the
  integrals — integral-directly when the SCF kept no array, so that with
  `"direct"` nothing `nbf⁴` exists at any point. Neither route forms the
  `v⁴` block. The mean field is the SCF's own on both: its canonical orbitals
  and orbital energies, with only the fluctuation potential from the factors;
  the reference energy the method returns, `Σ (h_kk + ε_k)`, is held against
  the SCF's electronic energy to `1e-6` Eh. The size ceiling is the
  factorised methods' own storage against 2³² bytes, which depends on the
  occupied–virtual split and the number of vectors, not on an orbital count:
  ethane in cc-pVTZ (142 correlated orbitals) plans on both routes. A fit's
  vector count is known before the SCF; a decomposition's rank is not, so a
  Cholesky job is refused before its SCF only for what no rank could fit,
  planned at eight vectors a basis function — a planning figure the plan
  says it assumes — and admitted by the method at the rank found. The
  result's `coupled_cluster.factorization` block states the kind, the
  vectors, the Cholesky residual or the auxiliary basis, the mean field, the
  two Cholesky bounds (on integrals, and on the energy functional at fixed
  amplitudes — not on the converged energy) and the budgeted error with its
  label: a **heuristic**, one term of `unc`. `engine.fock = "direct"` without
  a threshold, both factorisations together, and
  `engine.auxiliary_correlation` without `"df"` are refused by name.
- **Frozen core.** `method.frozen_core` is supported and resolved exactly as
  for MP2.
- **Convergence.** The method's own defaults (energy `1e-9` Eh, amplitude
  residual `1e-7` Eh, 100 iterations, DIIS over 8 vectors); they are not job
  settings. Amplitudes that do not converge are a `NUMERIC` error carrying the
  iteration history, never a number.
- **Result.** The `coupled_cluster` block ([The output format (`result.json`)](03-running.md#the-output-format-resultjson)):
  the MP2, CCSD and `(T)` energies, the T1 diagnostic and its threshold, the
  iteration count and final residual, the orbital counts and the largest
  amplitudes. The second-order `correlation` block is absent on a
  coupled-cluster result: its members are MP2 quantities.
- **T1 diagnostic.** Above `0.02` the result carries a `CC_T1_DIAGNOSTIC`
  warning and status `warn`; the energy is still reported.
- **Error budget.** The method's own heuristic terms, labelled `heuristic` and
  uncalibrated: a tenth of the correlation energy for CCSD, a fifth of the
  `(T)` correction for CCSD(T), and the amplitude convergence residue. They
  describe the distance from the exact answer *in the basis used*; no
  basis-set term is included, as for every single-basis job.
- **Plan.** `qemicore plan` prices the storage and reports the time as an
  explicit unknown (`not_yet`) with the `o²v⁴` per-iteration and `o³v⁴` `(T)`
  scaling; it is never priced as the Hartree–Fock job underneath.

### Open-shell coupled cluster

**Open shells.** `CCSD` and `CCSD(T)` at `mol.mult` above one run unrestricted
(UCCSD, UCCSD(T), `qemicore_corr::cc::unrestricted`) on the UHF determinant the
job converges for the open shell — the one unrestricted MP2 runs on. A closed
shell reaches the route only by name (`method.reference = "uhf"`, below):
without it `mol.mult = 1` runs the closed-shell method on RHF. The
determinant's energy as the method recomputes it is held against the
UHF electronic energy to `1e-6` Eh. Over the dense integrals at most 96
correlated orbitals of each spin (refused from the count before the SCF), and
one frozen-core count for both spins, at most the β occupation. The
`coupled_cluster` block gains `open_shell`: the reference (`"UHF"`), both
spins' correlated occupied and virtual counts (the enclosing
`active_occupied`/`virtuals` are the α ones), `s_squared_reference`,
`s_squared_exact` and `s_squared_projected` — the last the projected value
`⟨Φ|S² e^T|Φ⟩`, stated as not the expectation value — and, for `(T)`, the
correction by spin case (`aaa`, `aab`, `abb`, `bbb`). It also carries
`brillouin_violation`, the largest `|f_ia|` of either spin in Hartree (zero
for UHF), and `off_diagonal_fock`, the largest off-diagonal element of the
occupied and virtual blocks of either Fock matrix. A reference whose
`⟨S²⟩` exceeds `S(S+1)` by more than `0.1` warns `CC_SPIN_CONTAMINATION`
(beside the SCF's own `SPIN_CONTAMINATION`).

#### The UHF determinant of a closed shell

*`method.reference = "uhf"` (2026-11-26).* On an `MP2`, `CCSD` or `CCSD(T)`
job with `mol.mult = 1` the member converges UHF in place of RHF and runs
unrestricted MP2, UCCSD or UCCSD(T) on it — the open-shell methods with equal
numbers of electrons in the two spins. It is for a closed shell whose
restricted solution is unstable: a stretched bond, a singlet diradical.

The engine does not break spin symmetry unasked. A UHF started from a
restricted guess stays on the restricted determinant; `engine.stability.mode
= "follow"` moves it to the lower one (`SCF_FOLLOWED_INSTABILITY`,
`SPIN_CONTAMINATION` and, for coupled cluster, `CC_SPIN_CONTAMINATION` say
so, and `diag.s_squared` gives the contamination). Without it the job warns
`SCF_UNSTABLE` and its energy is the closed-shell method's.

| Check | Result |
|---|---|
| Water, 6-31G: UHF-referenced MP2, CCSD, CCSD(T) against the RHF-referenced jobs, dense, from Cholesky vectors (`1e-10`), fitted (cc-pVDZ) and with a frozen core | within `4e-10` Eh (gate `1e-8`) |
| H₂ at 2.5 Å, 6-31G: UCCSD on the broken-symmetry UHF (0.14 Eh below RHF, `⟨S²⟩` 0.98) against closed-shell CCSD on RHF — both exact for two electrons | `1e-12` Eh (gate `1e-9`) |
| Stretched water (`⟨S²⟩` 1.76) and LiH at 3.6 Å, 6-31G: UHF, UMP2, UCCSD and UCCSD(T) against PySCF 2.13.1 on the same determinant | within `7e-9` Eh (gate `5e-8`) |

It is a **single-point energy on one basis set**, dense or from factors,
with `method.frozen_core`, the SCF controls and `engine.stability`. Refused
by name: every other `task.prop`, a basis-set ladder, frozen natural
orbitals, natural auxiliary functions, the focal-point composite, an
environment, a dispersion correction, counterpoise, the accuracy contract
and the density analyses; every other method, the ROHF-referenced and
pair-natural-orbital ones included; an open shell, which already runs on
UHF; and any value but `"uhf"`. The member is written back in lower case
and is part of the job's identity; `plan.rationale` states it. Perturbative
triples on a strongly contaminated determinant are not a remedy for a
multireference problem: the result says how contaminated it is and the
choice stays the user's.

#### Open-shell energies from factors

*From factors (2026-11-17).* The open-shell energies also run on the two
factorised routes the closed shell has — `engine.fock = "df"` (a fitted UHF,
correlation integrals over `engine.auxiliary_correlation`) and
`engine.cholesky_threshold` (the exact UHF, dense or `engine.fock =
"direct"`, then pivoted Cholesky vectors) — through
`qemicore_corr::cc::unrestricted::factorized::{ccsd, triples}`. The mean
field is the SCF's own, as on the closed shell: the UHF orbitals asserted
canonical with the UHF orbital energies. The ceiling is the factorised
methods' own `workspace_bytes` against `cc::factorized::MAX_WORKSPACE_BYTES`,
not the 96 orbitals of the dense form, and the result carries
`coupled_cluster.factorization` beside `open_shell`. Measured in the method's
own tests: within `3e-16` Eh of the dense unrestricted methods on factors
that reproduce the integrals and within `5e-11` Eh of PySCF; on NH₂/cc-pVTZ
the admitted CCSD memory fell from 457 to 58 MiB, CCSD took 1.94 s dense and
3.08 s factorised (**about 1.6 times slower per iteration, about 8 times less
memory**) and `(T)` 1.09 s dense and 0.35 s factorised (**about 3 times
faster**). The energy only: a derivative or a finite-field property, frozen
natural orbitals, natural auxiliary functions, a basis-set ladder and a focal
point are refused from factors by name.

#### ROHF references

*ROHF references (2026-11-17).* `method.method = "ROHF-CCSD"` or
`"ROHF-CCSD(T)"` runs the same unrestricted equations on the restricted
open-shell determinant: each spin's occupied and virtual orbitals rotated
until that spin's Fock matrix is diagonal in both blocks
(`cc::unrestricted::semicanonical`), the amplitudes solved in them at the
same frozen-core count, and `(T)` with the term the remaining
occupied–virtual Fock block calls for (`triples::run_semicanonical`).
**ROHF-(T) here is the semicanonical scheme of Watts, Gauss and Bartlett
(1993). It differs from PySCF's default ROHF-based `(T)`, which does not
semicanonicalise, by up to `3e-6` Eh on the test molecules**; given the
semicanonical orbitals PySCF's kernel agrees to `1e-10` Eh. It is unrestricted
spin-orbital coupled cluster on an ROHF determinant, not a spin-restricted or
spin-adapted variant. The result's `coupled_cluster.method` is the ROHF name,
`open_shell.reference` is `"ROHF"` (its `⟨S²⟩` the spin-pure value) and
`open_shell.semicanonical` records the largest off-diagonal Fock element
before the rotation (`off_diagonal_before`, Hartree), what the Fock matrices
were built from (`mean_field`) and a `statement` of the scheme. On the
fitted route the mean field is both spin Fock matrices rebuilt from the ROHF
densities over the SCF's own fit; on the Cholesky route it is built from the
vectors, so the calculation is coupled cluster of the factorised Hamiltonian
and its reference energy differs from the exact SCF's by the decomposition's
error — reported as `reference_energy_deviation` and held to `1e-6 + N²·δ`
Eh for `N` electrons at threshold `δ`. Asserting canonical orbital energies
would be wrong for ROHF. The energy only, in one basis; refused by name: a
closed shell (name `CCSD`), every other property, the truncations, ladders
and focal point, EOM-CCSD, and `engine.rohf_convention` — a control of the
X2C and retained-interaction ROHF spectra that selects no reference here;
the semicanonical energies do not depend on a convention.

```json
{ "mol": { "geom": "O 0 0 0\nH 0 0 0.97", "mult": 2 },
  "method": { "method": "ROHF-CCSD(T)", "basis": "cc-pVDZ" },
  "engine": { "fock": "df" } }
```

#### What is still refused for an open shell

Still refused for an open shell, by name: `PNO-CCSD`/`PNO-CCSD(T)`,
EOM-CCSD, `engine.fock = "direct"` without `engine.cholesky_threshold`,
`method.naf_threshold`, and `engine.rohf_convention`
(`tests/tests/{open_shell_cc_jobs,open_shell_factorised_cc_jobs,rohf_cc_jobs}.rs`).

### Frozen natural orbitals

**Frozen natural orbitals.** `method.fno_threshold` on `CCSD` or `CCSD(T)`
(`task.prop = "energy"`) runs the amplitude equations and `(T)` in a truncated
virtual space (`qemicore_corr::cc::frozen_natural`): MP2 in the full virtual
space, the virtual block of its unrelaxed density diagonalised, the natural
orbitals whose spin-summed occupation is at or above the threshold kept (at
least one) and made semicanonical — the Fock operator rotated into the kept
space and diagonalised there, so `(T)` has the canonical reference it needs —
and then the ordinary method in that space. The second-order difference
`E_MP2(full) − E_MP2(kept)` is added to the correlation energy. Until
2026-11-15 this was refused with the words "its second-order correction does
not carry over to a coupled-cluster energy". As a statement about exactness
that stands — the correction is exact for MP2, an estimate for coupled
cluster, and nothing corrects `(T)` — and the job reports it that way instead
of refusing: `coupled_cluster.frozen_natural` carries the threshold, the
virtuals before and kept (`virtuals`, `kept`; `virtuals_beta`, `kept_beta` on
an open shell), the occupation discarded (`discarded_occupation`),
`mp2_full`, `mp2_truncated`, the `correction`, the `uncorrected_correlation`
and the `error_estimate` with its `error_basis` (a heuristic) and
`error_label`; the enclosing block's `virtuals`, `mp2_correlation`,
`ccsd_correlation`, `triples_correction` and amplitude lists are the kept
space's, and `energy.correlation` is their sum plus the correction, to the
bit. The budget gains one `active_space` term labelled **heuristic**: the
correction's own magnitude (`ERROR_FRACTION = 1.0`), a scale observed on the
test molecules and not a bound — where MP2's own truncation carries a
`Bound` term, because for MP2 the correction is the residual.

It runs on a closed shell over the dense array, `engine.fock = "df"` and
`engine.cholesky_threshold`, and on an open shell (UHF) over the dense array,
where each spin has its own natural orbitals, a spin's density is doubled
before the threshold is compared (so a closed shell keeps the same orbitals
either way), and both spins keep one orbital count — the unrestricted solver
takes one — so one spin may keep more than the threshold asks. Measured
against the canonical CCSD(T) energy (Eh; uncorrected in parentheses; the job
equals the library call to the bit, `tests/tests/fno_cc_jobs.rs`, and the
table is `crates/qemicore-corr/tests/fno_cc.rs`):

| molecule | threshold | kept / virtuals | corrected error (uncorrected) | \|corrected\| / \|ΔMP2\| |
|---|---|---|---|---|
| water/cc-pVDZ, frozen core | 1e-2 | 4 / 19 | +7.7e-3 (+9.6e-2) | 0.09 |
| | 3e-3 | 9 / 19 | +5.4e-3 (+2.7e-2) | 0.25 |
| | 1e-3 | 11 / 19 | +2.3e-3 (+1.6e-2) | 0.18 |
| | 1e-4 | 17 / 19 | +1.3e-5 (+5.2e-4) | 0.03 |
| HF/cc-pVDZ, frozen core | 1e-2 | 3 / 14 | +4.0e-3 (+1.2e-1) | 0.04 |
| | 1e-3 | 9 / 14 | +2.3e-3 (+1.2e-2) | 0.24 |
| | 1e-4 | 13 / 14 | +5.2e-5 (+1.7e-4) | 0.45 |
| ammonia/6-31G | 1e-2 | 4 / 10 | +3.5e-3 (+2.5e-2) | 0.16 |
| | 1e-3 | 7 / 10 | +1.1e-3 (+4.1e-3) | 0.36 |
| water/6-31G | 1e-3 | 6 / 8 | +1.2e-3 (+3.5e-3) | 0.53 |
| HF/6-31G | 1e-2 | 3 / 6 | +1.2e-4 (+4.1e-2) | 0.003 |
| | 3e-3 | 4 / 6 | +1.0e-3 (+6.0e-3) | 0.21 |
| | 1e-3 | 5 / 6 | +3.2e-4 (+9.0e-4) | 0.55 |
| OH/cc-pVDZ, frozen core (UCCSD(T)) | 1e-2 | 3 / 14 (α) | +8.6e-3 (+9.1e-2) | 0.11 |
| | 1e-3 | 9 / 14 | +1.8e-3 (+1.0e-2) | 0.20 |
| | 1e-4 | 13 / 14 | +4.4e-5 (+1.6e-4) | 0.37 |
| water/cc-pVTZ, frozen core, `df` | 1e-5 | 51 / 53 | −2.1e-5 | 0.26 |
| | 5e-5 | 38 / 53 | −4.8e-4 | 0.19 |
| | 1e-4 | 32 / 53 | −6.1e-4 | 0.12 |

Read plainly: the uncorrected error falls monotonically with the threshold on
every molecule; the correction lowers the error at every threshold measured;
the corrected error is *not* monotone in general (HF/6-31G, where three of six
virtuals kept leave `1e-4` Eh and four leave `1e-3`); in an unpolarised basis
with all electrons correlated the correction recovers barely half of the
truncation error; and in cc-pVTZ it overshoots — the corrected energy lies
below the canonical one. A threshold below every occupation keeps every
virtual and gives the canonical energy to the amplitude convergence (`1e-12`
Eh measured on water/6-31G), not to the bit: the kept orbitals are the
canonical ones rotated and rotated back. Cost, measured once on water/cc-pVTZ
with a frozen core over cc-pVTZ-RIFIT (58 functions, 141 vectors; optimised
build, 14 threads, a laptop under other load, three repetitions, preparation
included): canonical DF-CCSD(T) 0.24 s; threshold `1e-5` 0.22 s, `5e-5`
0.13 s, `1e-4` 0.10 s; dense 0.30 s against 0.16 s at `5e-5`. The problem is
too small for the fourth-power gain to show ((53/38)⁴ = 3.8, measured 1.9).
Results are bitwise independent of the thread count.

#### Natural auxiliary functions

`method.naf_threshold` adds **natural auxiliary functions** on the fitted
route (closed shell, `engine.fock = "df"`, with `method.fno_threshold`):
`W_PQ = Σ_{p≥q} B^P_pq B^Q_pq` over every pair of the correlated occupied and
kept virtual orbitals is diagonalised, the functions with eigenvalue at or
above the threshold (Hartree) are kept, and the factors are rotated onto
them. The second-order correction covers this truncation too
(`frozen_natural.auxiliary`: `vectors`, `kept`, `largest_discarded`,
`mp2_all_vectors`, its part of the `correction` and of the `error_estimate`),
but it does not track the error — its auxiliary part changes sign between
thresholds — so the functions carry a heuristic of their own, `5e-3` of the
largest dropped eigenvalue per correlated occupied orbital. Measured on top
of a `1e-4` orbital threshold, water/cc-pVDZ over cc-pVDZ-RIFIT (84
functions), thresholds `1e-4`, `1e-3`, `1e-2`, `5e-2`: 80, 74, 58, 34 kept;
corrected error −3.3e-7, −2.3e-6, +1.6e-5, −1.0e-4 Eh (uncorrected +3.5e-7,
+1.2e-5, −5.0e-5, −1.0e-4); HF/cc-pVDZ (70 functions): 66, 61, 45, 28 kept,
corrected −3.7e-7, −3.9e-6, +9.0e-6, +4.7e-4 Eh. On water/cc-pVTZ a `5e-2`
threshold keeps 73 of 141 functions and moves the `5e-5` energy by a further
−2.0e-4 Eh for no measurable time at that size. The functions are chosen from
all orbital pairs, not from occupied–virtual pairs alone, which suffice for
MP2 and lose 3e-2 Eh of a coupled-cluster energy.

#### Admission and refusals

Admission: the retained count is known only when the MP2 density has been
diagonalised. A dense or open-shell job is held to the canonical ceilings at
the full orbital count; a factorised job is refused before its SCF only for
what no retained count could fit (the preparation in the full virtual space,
the methods with one virtual kept), and the methods admit their own
reservations at the count found. `qemicore plan` prices the full virtual
count and says it is an upper bound. Refused with `method.fno_threshold`, by
name: `PNO-CCSD`/`PNO-CCSD(T)`, every `task.prop` but `energy`, a basis-set
ladder, `method.focal_point` and the ECP routes; `method.naf_threshold`
without it, without `engine.fock = "df"` (a Cholesky decomposition is
shortened by its own threshold), or on an open shell. Not implemented: a
cumulative-occupation or percentage criterion, an extrapolation in the
threshold, natural auxiliary functions for open shells, gradients.

### Coupled-cluster basis-set ladders

**Basis-set ladders.** A bracketed basis (`cc-pV[DT]Z`, `[TQ]`, `[DTQ]`) on
`CCSD` or `CCSD(T)` runs the method in every rung and extrapolates as an MP2
ladder does: the correlation energy by the `X⁻³` two-point form over the two
largest rungs, the Hartree–Fock energy from the largest rung with its last
increment as residual, a third rung supplying a measured disagreement
([The error budget, and what is measured](21-accuracy-contract.md#the-error-budget-and-what-is-measured)). Until 2026-11-15 this
was refused because "the ladder's lower rungs run Hartree-Fock and MP2 only,
so no coupled-cluster correlation energy exists to extrapolate"; the lower
rungs now run the coupled-cluster method itself, through the job's own entry
points, and each rung is the single-basis job's energy to the bit — so the
extrapolated numbers are the formula on those jobs to the bit
(`tests/tests/cc_ladder_jobs.rs`: H₂ CCSD, LiH CCSD(T) dense and fitted,
linear H₃ UCCSD(T), H₂ over three rungs). `energy.total`, `energy.scf` and
`energy.correlation` are the extrapolated values; the `coupled_cluster` block
describes the largest rung; the budget gains the heuristic `basis` term. On a
closed shell over the dense array or `engine.fock = "df"` (each rung over its
own matched RI set), on an open shell over the dense array. Refused, by
name: `engine.cholesky_threshold`, the PNO methods, `method.fno_threshold`,
`method.focal_point` and every `task.prop` but `energy`. The lower rungs run
without stability analysis, diagnostics or warnings, as an MP2 ladder's do.

### The focal-point composite

**The focal-point composite.** `method.focal_point = {"basis": …}` on `CCSD`
or `CCSD(T)` (`crates/qemicore-workflow/src/focal_point.rs`): the job is the
coupled-cluster calculation in `method.basis`, the small basis, and a second
calculation — an ordinary MP2 job in the basis set or ladder named — supplies
the rest:

```text
E ≈ E_HF(large) + E_MP2corr(large or CBS) + [E_CCcorr(small) − E_MP2corr(small)]
```

`energy.total` is the composite, `energy.scf` the larger basis's Hartree–Fock
energy, and the `coupled_cluster.focal_point` block itemises every piece
(`method`, `high_level_basis` — the job's own — and `low_level_basis` with
its `rungs`; `reference_energy`, `mp2_correlation`, `high_level_correlation`,
`high_level_mp2_correlation`, `increment`, `correlation`, `total`,
`high_level_total` — what the job would have reported alone — and
`low_level_run_id`, the MP2 job's identity; `basis`, `statement` and
`not_estimated`, what the composite's budget leaves out); the composite is
their sum as
written, to the bit, and each piece is the corresponding ordinary job's
number to the bit (`tests/tests/focal_point_jobs.rs`). It is labelled a
**heuristic**: it assumes the coupled-cluster-minus-MP2 increment converges
with the basis set faster than either correlation energy (the additivity of
focal-point analysis; East and Allen 1993, Császár, Allen and Schaefer 1998 —
neither opened for this work, so the convention is unverified against them).
Nothing in the job measures that assumption, and the budget says so: the
coupled-cluster job's terms and the MP2 job's (except its method term, and
with a ladder its `basis` term, which describes the MP2 limit only) are
there, and the increment's basis-set incompleteness is in `unc.omitted` by
name — so the budget has no total. Measured against the energy the composite
stands for, the coupled-cluster energy in the larger basis computed directly
(Eh):

| molecule | route | CC/cc-pVDZ − direct | composite − direct |
|---|---|---|---|
| LiH, CCSD(T), all electrons | dense | +2.19e-2 | +2.42e-3 |
| water, CCSD(T), frozen core | dense | +9.11e-2 | +9.6e-4 |
| water, CCSD(T), frozen core | `df` | +9.12e-2 | +1.0e-3 |

("direct" is CCSD(T)/cc-pVTZ; the composite is CCSD(T)/cc-pVDZ with
MP2/cc-pVTZ.) For water the composite with the MP2/cc-pV[DT]Z ladder differs
from the CCSD(T)/cc-pV[DT]Z ladder by +1.4e-3 Eh (dense) and
+1.4e-3 Eh (`df`). The LiH row is the limitation to read: with the
core correlated in a valence basis the increment is not converged in cc-pVDZ.
Runs on a closed shell over the dense array or `engine.fock = "df"` (each
part over the RI set matched to its own basis) and on an open shell over the
dense array; the plan is the larger of the two parts' needs. Refused, by
name: the PNO methods, every `task.prop` but `energy`,
`engine.cholesky_threshold`, an explicit `engine.auxiliary_correlation`,
`method.fno_threshold`, a ladder in `method.basis`, a low-level basis whose
largest rung is the job's own, and the member on any method that is not
`CCSD` or `CCSD(T)`. Not implemented: more than one increment, core–valence
or relativistic terms, any derivative.

### The density-based basis-set correction

**The density-based basis-set correction.** `method.basis_correction` on a
closed-shell `MP2`, `CCSD` or `CCSD(T)` energy over the dense integrals adds
a density-functional estimate of the basis-set incompleteness, and CABS
singles where an auxiliary basis resolves, to `energy.total`; it is opt-in,
its budget terms are heuristic, and it is refused beside the composite, the
truncations and ladders above
([the density-based basis-set correction](17-correlation.md#density-based-basis-set-correction-methodbasis_correction)).

### Coupled-cluster combinations that are refused

Every other combination is refused `UNSUPPORTED` in a message that names
coupled cluster, before any calculation and before a run id exists: for an
open shell, everything the unrestricted route above lacks; any `task.prop`
other than `energy`, `excitations` on `CCSD`, and the numerical derivatives
and finite-field properties just named (which the factorised routes, the
ROHF and PNO methods, the truncations, ladders and the composite do not
take); `engine.fock = "direct"`
with no `engine.cholesky_threshold`, `engine.fock = "df"` together with one,
and `engine.auxiliary_correlation` without `"df"` (see the factorised routes
above); the combinations of `method.fno_threshold`, `method.naf_threshold`, a
basis-set ladder and `method.focal_point` outside the lists just given;
`method.functional` or `method.xc`;
`method.ecp`, `method.nuclei` and the ECP and X2C routes; a `cell` or a crystal
format; `engine.interaction`; `task.counterpoise`; `task.split_calibration`;
`task.active_space` and the resource controls; and every density analysis or
export (`task.charges`, `localize`, `irreps`, `bond_orders`, `multipoles`,
`cubes`, `molden`, the RESP, Bader and iterative-Hirshfeld requests), which
would describe the Hartree–Fock reference under a coupled-cluster level. A
`task.target` never selects a coupled-cluster method, and one pinned beside a
target is `INVALID_INPUT` like any pinned method.

## Pair-natural-orbital coupled cluster

### PNO routes, thresholds and the result

**Pair-natural-orbital coupled cluster.** `PNO-CCSD` and `PNO-CCSD(T)`
(`qemicore_corr::cc::pno::domain`, wired in
`crates/qemicore-workflow/src/coupled_cluster.rs`) run on the factorised
routes only — `engine.fock = "df"` or `engine.cholesky_threshold` — under
every other condition and refusal of the canonical methods above. On the
dense route they are refused `UNSUPPORTED`, the hint naming the two
factorised routes and canonical `CCSD(T)`. *Changed 2026-11-18:* the
dense-integral model these names ran before (pair natural orbitals in the
whole virtual space, at canonical cost) was removed as dominated by the
domain model, with the dense route and the convergence series
`method.pno.convergence` it alone offered; a job that named neither
`method.pno.domains` nor a factorisation must now name a factorisation, and
a factorised job without `method.pno.domains` runs the domain model at its
default thresholds, which are written back (its run id moved). The optional block `method.pno`
carries `preset` (`loose`, `normal` — the default — or `tight`, also
spelled `LoosePNO`, `NormalPNO`, `TightPNO`), `cut_pno`,
`cut_pairs`, `cut_tno` (read by `triples = "t0"` or `"t1"` only),
`localization` (`boys`, the default, `pipek-mezey` or `none`), `triples`
(`canonical`, the default, `t0` or `t1`, on `PNO-CCSD(T)` only),
`domains` and `extrapolation` (below). The canonical document carries
the thresholds that ran as numbers, the domain thresholds among them, and no
preset name. The result extends the
`coupled_cluster` block with `pno`: the thresholds as used, strong and weak
pair counts, the pair natural orbitals kept per strong pair, `ΔE_PNO`, and a
truncation account whose every line says whether its uncertainty is `exact`,
`measured` or `heuristic`. With `cut_pno = cut_pairs = 0` and canonical
triples the energy is the canonical one, with complete domains
(`domains.cut_mulliken = 0`; an unnamed `cut_distant` follows `cut_pairs`
down). The pair spaces live in domains (below) and the
iterative `(T1)` exists, but the PNO correction, the fitting domains and the
weak-pair triples follow native rules — which is why the DLPNO names are
refused rather than aliased (the hint says "domains (Mulliken or
differential overlap), local fitting and (T1) exist; the PNO correction,
fitting domains and weak-pair triples follow native rules, so numbers differ
from ORCA's by about its own truncation error"). Local MP2 in the domains
is reported in every PNO result (`coupled_cluster.pno.domains.domain_mp2_correlation`;
no full-space MP2 is computed, so `coupled_cluster.mp2_correlation` is
absent) and is not a job of its own.

### Iterative triples

*Iterative triples, `(T1)`.* `triples = "t1"` runs
`qemicore_corr::cc::pno::Triples::IterativeTno` on both factorised routes
and both fits: the triple natural orbitals of `(T0)`, with the
off-diagonal occupied Fock elements that couple the triples solved by a
Jacobi–DIIS iteration, the `(T)` energy functional then evaluated on the
solved amplitudes — equal to canonical `(T)` at zero thresholds whatever the
localisation. `cut_tno` truncates its triple natural orbitals as for `t0`
and is written back for both. The result's `coupled_cluster.pno.triples`
reports `mode = "t1"`, `semicanonical` (the `(T0)` first iterate in the same
triple natural orbitals, in Hartree, so the correction minus it is what the
occupied coupling adds) and `iterations` (the amplitude updates), and carries
no `approximation` statement — that statement is attached to `t0` only. The
truncation account adds a heuristic triples line at a positive `cut_tno`. The
plan prices the method's own up-front workspace for the mode; the storage of
the coupled triples is admitted by the method once the triple spaces are
known. There is no method name `PNO-CCSD(T1)`: the triples mode is a member
of `method.pno`, as `t0` is.

```json
{"mol": {"geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
 "method": {"method": "PNO-CCSD(T)", "basis": "STO-3G", "frozen_core": 1,
            "pno": {"localization": "pipek-mezey", "triples": "t1", "cut_tno": 1e-8}},
 "engine": {"cholesky_threshold": 1e-6}}
```

### PNO on factors

*PNO on factors.* With `engine.fock = "df"` or `engine.cholesky_threshold` —
the same two routes canonical CCSD(T) takes (above) — a PNO job runs
`qemicore_corr::cc::pno::domain` on the factors and the SCF's own
canonical orbitals and orbital energies, forming no four-index array. Its
preparation is admitted (`domain::workspace_bytes`, or
`local_fit_workspace_bytes` for a local fit) against 2³² bytes before the
SCF, not by the dense 128-orbital ceiling, and its pair spaces by the method
once the domains are built: the plan's memory figure is the preparation's
price, not a ceiling the run is held to. The result carries
`coupled_cluster.factorization` and a factorisation term labelled heuristic
beside the method, truncation and numeric terms. The work is counted, not
timed (`coupled_cluster.pno.domains.work`).

```json
{ "mol": { "geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587" },
  "method": { "method": "PNO-CCSD(T)", "basis": "cc-pVDZ", "frozen_core": "conventional",
              "pno": { "preset": "tight", "localization": "pipek-mezey" } },
  "engine": { "fock": "df" } }
```

### Domains and local fitting

*Domains and local fitting.* Every PNO job runs the domain-based model,
`qemicore_corr::cc::pno::domain`, and the optional block
`method.pno.domains` sets its thresholds and its fit: each localised orbital's domain is the atoms
on which its Mulliken population reaches `cut_mulliken` (`T_CutMKN`, default
`1e-3`, in `[0, 1)`) — or, with `criterion = "differential_overlap"`, the
atoms of its largest differential overlaps (below); a pair's natural orbitals are built in the orthonormal
projected atomic orbitals of its domain (`cut_orthogonal`, `T_CutOrth`,
default `1e-7`, in `(0, 1e-2]`); a pair whose domains share no atom and whose
dipole estimate is below `cut_distant` (`T_CutDistant`, default `1e-6` Eh or
`cut_pairs` where that is smaller, at most `cut_pairs`) enters with the estimate alone; and the projected CCSD
residual reads only what the sparse maps admit. `fit = "global"` (the
default) runs `domain::run` on the route's factors; `fit = "local"` — the
fitted route only — computes the raw three-centre integrals over
`engine.auxiliary_correlation` and runs `domain::run_local_fit`, every
residual, pair and triple fitted in its own fitting domain; there no global
factor exists, so the triples are `(T0)` by default and `triples =
"canonical"` is refused by name. `measure_full_space = true` measures the
domain error against the whole virtual space instead of by the local probe.
The job supplies the atom of every basis function and the dipole integrals.
Every control that ran is written back as a number, so the defaults spelled
out are the same job. The result's `coupled_cluster.pno` states the domain
model in `model` and gains `domains`: the thresholds as used, the fit (and
the auxiliary basis of a local one), `distant_pairs` and their summed
estimate, `domain_mp2_correlation`, `orbital_domains` (atom indices per
orbital) and `work` — multiply-adds counted by the kernels (preparation,
fitting contexts, domains, local MP2, one and all CCSD evaluations, triples,
and one canonical particle ladder for comparison), identical on any machine
and thread count, with the PAO, natural-orbital, touching-orbital and
fitting-atom sizes and the number of fitting `contexts`. The truncation
account gains `distant pairs` and `domains` lines; the domain line is a
second-order probe, never applied. `coupled_cluster.mp2_correlation` is
absent: no full-space MP2 is computed. The plan prices the method's
preparation beside the factors or the raw integrals (and canonical `(T)`'s
dense amplitudes); the pair spaces are admitted by the method once the
domains are built. Refused by name: the block on the dense route, `fit =
"local"` on a Cholesky route, and canonical `(T)` with a local fit. What is
neglected — the Coulomb potential of distant singles, exchange between
orbitals whose domains share no atom, and the parts of orbitals outside a
fitting domain — is stated in `model` and not separately accounted.

```json
{ "mol": { "geom": "H 0 0 0\nH 0 0 0.74\nH 12 0 0\nH 12 0 0.74" },
  "method": { "method": "PNO-CCSD(T)", "basis": "cc-pVDZ",
              "pno": { "domains": { "fit": "local", "cut_mulliken": 1e-3 } } },
  "engine": { "fock": "df" } }
```

### The domain criterion

*Domain criterion.* `method.pno.domains.criterion` is `"mulliken"` (the
default, as above) or `"differential_overlap"`: an atom joins a localised
orbital's domain when the differential overlap `DOI(φ_i, μ̃) = (∫ φ_i² μ̃²)^{1/2}`
of the orbital with a normalised projected atomic orbital on that atom
reaches `cut_differential_overlap` (`T_CutDO`). The integral is a quadrature
on the molecular DFT grid at its medium settings (60 radial shells, angular
degree 29, pruned; `qemicore_dft::grid::MolecularGrid`) with the basis values
on it, which the job builds and hands to
`domain::run_with_criterion` or `domain::run_local_fit_with_criterion`; a
grid that integrates a normalised orbital or PAO more than `1e-2` from one is
refused by the method. Domains stay whole atoms, and the fitting domains
follow the PAO domains, so the domains are not claimed equal to ORCA's at the
same threshold. The grid's atomic data cover H–Ar: the criterion is refused
for a heavier element, before the SCF. Each threshold is read by one
criterion only and refused by field under the other (`cut_mulliken` with the
differential overlap, `cut_differential_overlap` with Mulliken). The
canonical document names the criterion only when it is the differential
overlap, so a job under the default criterion has the run id it had before
the member existed. The result's `coupled_cluster.pno.domains` gains
`criterion`: `kind`, `cut`, `smallest_included` (the smallest score of an atom
kept), `largest_excluded` (the largest score of an atom left out — with the
previous, how far the threshold sits from the nearest decision),
`grid_points` and `norm_deviation` (zero for Mulliken populations); its
`cut_mulliken` is absent under the differential overlap. The plan prices the
grid and the basis values on it — at most the pruned point count times
`48 + 8·nbf` bytes — beside the method's preparation; the criterion's own
pass over the grid is admitted by the method.

```json
{ "mol": { "geom": "H 0 0 0\nH 0 0 0.74\nH 12 0 0\nH 12 0 0.74" },
  "method": { "method": "PNO-CCSD(T)", "basis": "cc-pVDZ",
              "pno": { "domains": { "criterion": "differential_overlap" } } },
  "engine": { "fock": "df" } }
```

### Named threshold sets

*Named sets and `cut_differential_overlap`.* `method.pno.preset` accepts the
published names `"LoosePNO"`, `"NormalPNO"` and `"TightPNO"` beside `loose`,
`normal` and `tight` (case-insensitive). A set gives `cut_pno` and
`cut_pairs` (`PnoSettings::preset`) and, under the differential-overlap
criterion, `cut_differential_overlap`
(`domain::default_cut_differential_overlap`: `2e-2`, `1e-2`, `5e-3`); only the
numbers are taken from the published sets. `T_CutMKN` keeps its one native
default under every set and is read by the Mulliken criterion only. An
explicit threshold — `cut_pno`, `cut_pairs` or `cut_differential_overlap`
(finite, not negative; zero puts every atom in every domain) — overrides the
set's, and the canonical document carries the resolved numbers and no set
name, so `"TightPNO"` and `"tight"` are one job.

```json
{ "mol": { "geom": "H 0 0 0\nH 0 0 0.74\nH 12 0 0\nH 12 0 0.74" },
  "method": { "method": "PNO-CCSD(T)", "basis": "cc-pVDZ",
              "pno": { "preset": "TightPNO",
                       "domains": { "criterion": "differential_overlap",
                                    "cut_differential_overlap": 4e-3, "fit": "local" } } },
  "engine": { "fock": "df" } }
```

### Extrapolation in the PNO threshold

**PNO extrapolation: `method.pno.extrapolation`.** `PNO-CCSD` and
`PNO-CCSD(T)` run at two `T_CutPNO` values and continue the correlation
energy past the tighter one, `E = E_loose + F (E_tight − E_loose)`, the CCSD
part and the triples correction separately (Altun, Neese and Bistoni 2020;
`qemicore_corr::cc::pno::extrapolation`). The block's presence enables it;
`cut_pno_loose` (default `1e-6`), `cut_pno_tight` (`1e-7`) and `factor`
(`1.5`, in `[0, 2]`) are written back, and no `cut_pno` is written beside
them. With the block `method.pno.cut_pno` is **not read and is refused when
given**; a `preset` still sets `cut_pairs` and the
domain thresholds for both points. It runs on both factorised routes, with
either domain fit (the dense route went with the dense-integral model on
2026-11-18; the two points share nothing). `coupled_cluster.ccsd_correlation`,
`triples_correction` and `energy.correlation` are the extrapolated ones;
`coupled_cluster.pno.extrapolation` lists both component calculations, the
extrapolated CCSD and (T), the factor, the steps beyond the tighter
calculation (`ccsd_step`, `triples_step`) and a heuristic `uncertainty` (the
size of that step); the rest
of the `pno` block is the tighter calculation's. The budget is the tighter
calculation's own with one heuristic term for the step and one numeric term
for the convergence residue the combination amplifies.

**Measured, and the advice that follows.** Measured with the dense-integral
model of the same thresholds (removed 2026-11-18) and not re-measured on the
domain model: on the molecules small enough to
have a canonical answer (water, ammonia, hydrogen
fluoride in double-ζ bases) the published `F = 1.5` **overshoots**: the
extrapolated energy was closer to canonical CCSD(T) than the tighter
calculation alone on only **4 of 16** points. The cost is about two tight
calculations. **On small systems prefer the tighter calculation**; the
regime the factor was fitted for (large molecules, where the truncation error
falls by about a third per decade) was not reached by any test here.

```json
{ "mol": { "geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587" },
  "method": { "method": "PNO-CCSD(T)", "basis": "cc-pVDZ", "frozen_core": "conventional",
              "pno": { "extrapolation": { "cut_pno_loose": 1e-6, "cut_pno_tight": 1e-7 } } },
  "engine": { "fock": "df" } }
```

## Multireference methods

**Multireference methods: what runs, and what is refused.** `CASSCF`,
`NEVPT2`, `CASPT2` and `SCI` (`crates/qemicore-corr/src/{casscf,mrpt,sci}.rs`,
wired in `crates/qemicore-workflow/src/multireference.rs`) compute the
energy of an isolated molecule, over the dense exact two-electron
integrals (or three-index factors, below), in the active space `task.active_space` names — the block resource
estimates read, resolved by the same four rules (`window`, `natural`, `avas`,
`entropy`; [`TaskSpec`](03-running.md#taskspec)). A fifth rule, `uno`, is read by an
all-electron closed-shell `CASSCF` energy alone
([§ Active space by UHF natural orbitals](17-correlation.md#active-space-by-uhf-natural-orbitals-taskactive_spaceselection--uno)).

### Active space, reference, sizes and the result

- **Active space.** `CASSCF`, `NEVPT2` and `CASPT2` require
  `task.active_space`; without it the job is `INVALID_INPUT` on that field,
  naming the method. `SCI` accepts it, or without it takes every orbital above
  the frozen core. The block's `diagnostic` and `construction` members belong
  to resource estimates and are refused here.
- **Reference and sector.** The starting orbitals are the job's own
  Hartree–Fock ones: RHF for `mol.mult = 1`, ROHF otherwise. The sector is the
  high-spin one of the requested multiplicity — `N_α − N_β = mult − 1` over
  the active electrons, every singly occupied ROHF orbital active — and a
  count the multiplicity cannot make (an odd number of electrons left beside
  the open shells) is `INVALID_INPUT` on `task.active_space`. An open shell
  is offered with the `window` selection only: the other three read MP2
  natural orbitals or project the occupied space of a closed-shell reference,
  and `uno` is refused on `mol.mult > 1`.
- **Which state.** The methods solve for the *lowest state of the sector*, and
  a sector fixes the spin projection, not the total spin. A singlet job on a
  molecule whose triplet lies lower returns the triplet's `M_S = 0` component.
  The result carries `⟨S²⟩` beside the value the multiplicity implies, and a
  difference above `0.1` — the figure applied to UHF spin contamination — is a
  `MULTIREFERENCE_SPIN_STATE` warning and status `warn`. That is the job
  without `method.multireference.states`. With `states` the orbitals are
  optimised for the weighted average (`weights`) of that many lowest states
  of the job's multiplicity, `target` names the state `energy.total`
  reports, and `multistate` couples the states of a `NEVPT2` or `CASPT2`
  job ([`MethodSpec`](03-running.md#methodspec); "Multi-state CASPT2, partially contracted
  QD-NEVPT2 and contracted NEVPT2 intermediates" in [MP2, integral factorization and active spaces](17-correlation.md#mp2-integral-factorization-and-active-spaces)).
- **Frozen core.** `method.frozen_core` freezes the lowest canonical
  orbitals: never rotated by CASSCF, never excited from by NEVPT2 or CASPT2.
  It is offered with the `window` selection only (the other rules rotate the
  orbitals, and their lowest columns are not the core). For `SCI` without an
  active space it sets the core; with one it is refused, since the space
  already fixes the core.
- **Controls.** One optional block, `method.multireference`
  ([`MethodSpec`](03-running.md#methodspec)). A member the named method does not read is
  `INVALID_INPUT` naming it; the members it does read are resolved against
  the methods' own defaults and written back, so the run id records what ran.
  NEVPT2's `contraction` defaults to `sc`: the strongly contracted energy has
  no threshold of its own, is evaluated in every case and is the cheapest;
  `pc` and `uc` are listed beside it when asked for. CASPT2's `shift`,
  `ipea_shift` and `regularizer` are absent by default: every CASPT2 number
  of a job that names none is the unmodified theory at IPEA = 0, which the
  result states (`perturbation.ipea_shift: 0.0`); see **CASPT2 options**
  below.
- **Size.** CASSCF: at most 128 orbitals and 2048 orbital rotations on the
  dense route. The active sector is solved by one of two configuration
  solvers, chosen by `method.multireference.ci_solver`. `"dense"` builds the
  sector matrix and diagonalises it completely: at most 4096 determinants.
  `"direct"` iterates on products of the Hamiltonian with vectors — a
  string-driven product (same-spin parts as sparse matrices over the
  occupation strings of one spin, the mixed-spin part from the strings'
  single-excitation lists) inside a block Davidson iteration converged to a
  residual norm of `1e-10` (at most 300 iterations; not converging is a
  `NUMERIC` error carrying the residuals) — with the densities and `⟨S²⟩`
  contracted from the same string tables, and is bounded by memory, not by
  a determinant count: its admission is
  `8·D·(8·roots + 2) + string tables + 24·m⁴` bytes for `D` determinants in
  `m` active orbitals (`roots` is 1, or one more than the states of an
  average), which is 0.07 GiB for CAS(12,12), 0.92 GiB for CAS(14,14),
  3.2 GiB for CAS(16,15) and 12.6 GiB for CAS(16,16) with one root. **These
  are the formula's figures; no calculation of that size has been run, and
  no timing is claimed.** `"auto"`, which is what runs when the member is
  absent, is the dense solver up to 4096 determinants — every result it
  gave before the direct solver existed is the same bits — and the direct
  one above. The two solve one problem and agree to the direct solver's
  convergence (measured on the test systems: CASSCF energies within
  `2e-13` Eh); a state average on the direct solver returns the same
  states of the job's multiplicity, found by penalising `S²` and measuring
  `⟨S²⟩` of every root. The member is written into the canonical document
  only when it names `"dense"` or `"direct"`; an `ECP-CASCI` job, which
  reads no control, follows `"auto"`. In the library the choice is
  `qemicore_corr::casci::Solver`, an argument of `casci::lowest_with` and its
  companions and the `ci` member of `casscf::Settings`; every entry point
  without it, and `casscf::Settings::default()`, is the dense solver with
  its ceiling, as before. On a factorised route
  (below) the orbital Hessian is applied to vectors and never stored, so
  neither the 128-orbital nor the 2048-rotation ceiling applies: the job is
  admitted by the factorised CASSCF's own `workspace_bytes` against 2³²
  bytes, which charges the Hessian-vector products' workspace and the
  configuration solver's (so a factorised CASSCF above 4096 determinants
  runs the direct solver inside that ceiling). **NEVPT2 and CASPT2 stay at
  4096 determinants** whatever solves their CASSCF: their perturbers are
  explicit vectors over the active sectors with up to two electrons added
  or removed, each under the dense ceiling, and a larger reference space is
  refused before the SCF, by name. NEVPT2 and CASPT2 have **no orbital
  ceiling of their own below CASSCF's**: by default both are evaluated by
  determinant algebra in the active space alone, with the core and external
  labels carried by the integrals (the *factored* evaluation), and their
  storage — `nevpt2::workspace_bytes`, `caspt2::workspace_bytes` — is admitted
  against the memory budget and priced in the plan. CASPT2's first-order
  equations are then solved by conjugate gradients to a relative residual of
  `1e-10` (at most 400 iterations; not converging is a `NUMERIC` error
  carrying the residual history, with a level shift, a larger active space,
  NEVPT2 and the frame evaluation named under `remediation`), and only the
  smallest coupled denominator is found, so at most one is listed.
  `method.multireference.evaluation = "frame"` asks for the reference
  implementation over determinants of every orbital instead: at most **32
  orbitals in all**, 2²⁴ first-order amplitudes and, for CASPT2, 4096
  internally contracted functions. The member is written into the canonical
  document only when given; `multireference.perturbation.evaluation` reports
  what ran on every CASPT2 result (with `solver`: unknowns, iterations,
  residual, tolerance) and on a NEVPT2 result whose job named one. The same
  determinant ceiling holds for every sector with up to two electrons added or
  removed. SCI: at most 32 active orbitals; `max_determinants` (default
  65 536, ceiling 262 144) and `max_external` are refusals, never
  truncations. Each ceiling the request fixes is refused before the SCF, by
  `qemicore plan` and by the run alike; an AVAS or entropy space is sized by
  the converged reference (and a `uno` space by its UHF determinant), and
  its ceilings are refused then, after the SCF.
- **Result.** The `multireference` block
  ([The output format (`result.json`)](03-running.md#the-output-format-resultjson)). `energy.total` is the method
  requested, and `multireference.reported` says which line that is. For
  `SCI` it is `E_var + E_PT2` — the number the method's own error term
  brackets, and not variational unless `E_PT2` is zero — with the variational
  energy in the block. The second-order `correlation` block is absent.
- **Warnings.** `CASPT2_INTRUDER` (a coupled denominator under `0.1` Eh,
  reported unshifted; a level shift does not hide it) and
  `NEVPT2_SMALL_DENOMINATOR` (the same threshold, over every contraction
  evaluated); `SCI_STATES_BELOW` (the selection met states below the one it
  returned, which its starting determinant does not overlap);
  `MULTIREFERENCE_SPIN_STATE` (above). Each sets status `warn` and carries a
  named alternative under `remediation`. The natural occupations are
  reported and not judged: no rule for a space that is too small or too
  large is applied.
- **Error budget.** The SCF's own terms followed by the method's, unchanged:
  for CASSCF an orbital-convergence term and an *omission* — the correlation
  outside the active space is not estimated, so the budget has no total —
  for NEVPT2 and CASPT2 a heuristic quarter of the second-order energy, for
  SCI the magnitude of `E_PT2`. All are labelled `heuristic` and
  uncalibrated; none is a bound.
- **Reference check.** The reference determinant's energy is recomputed from
  the active-space Hamiltonian the method starts in and compared with the
  SCF's (`multireference.reference_energy_deviation`); above `1e-6` Eh the
  job fails `INTERNAL`.
- **Integral symmetry.** In a basis with diffuse functions the integral
  transformation's rounding leaves the permutation images of an integral
  unequal by more than the configuration solver's `1e-12` (relative to the
  largest element), and such a job used to be refused. The job layer now
  builds its starting Hamiltonian with `active::hamiltonian_symmetric`, and
  CASSCF settles its own: when — and only when — every difference is within
  the derived rounding bound of the transformation, the array is replaced by
  the mean of its images. The result then carries
  `multireference.integral_symmetry` (per array: the defect found, whether it
  was symmetrised, the fraction of the bound reached; and whether the CASSCF
  solver itself read symmetrised integrals) and the warning
  `MULTIREFERENCE_INTEGRALS_SYMMETRISED`. A job in which nothing was replaced
  carries neither, and is the document it was. An asymmetry beyond the bound
  is still refused by the solver, by name.
- **Plan.** `qemicore plan` prices the methods' own reservations
  (`casscf::workspace_bytes`, and the perturbation theory's) beside the dense
  integrals and reports the time as an explicit unknown (`not_yet`) with the
  scaling stated. Two things are *not* in the memory figure and the plan says
  so: an AVAS, entropy or `uno` space, whose size the run decides (nor is
  the `uno` rule's UHF determinant and its stability analyses), and the
  selected space of an SCI, which the method admits as it grows.

### Worked multireference requests

Worked requests. CASSCF(4,4) on water, the two bonds and their antibonds by
the window rule:

```json
{ "mol": { "geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587" },
  "method": { "method": "CASSCF", "basis": "STO-3G" },
  "task": { "active_space": { "electrons": 4, "orbitals": 4 } } }
```

NEVPT2 on the same state, partially contracted, and CASPT2 with an imaginary
shift (each also lists the CASSCF energy, and NEVPT2 the strongly contracted
one, in `multireference.baseline`):

```json
{ "mol": { "geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587" },
  "method": { "method": "NEVPT2", "basis": "STO-3G",
              "multireference": { "contraction": "pc" } },
  "task": { "active_space": { "electrons": 4, "orbitals": 4 } } }
```

```json
{ "mol": { "geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587" },
  "method": { "method": "CASPT2", "basis": "STO-3G",
              "multireference": { "shift": { "kind": "imaginary", "value": 0.2 } } },
  "task": { "active_space": { "electrons": 4, "orbitals": 4 } } }
```

Selected CI over every orbital above the 1s core, with a tighter threshold
than the default `1e-4` Eh:

```json
{ "mol": { "geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587" },
  "method": { "method": "SCI", "basis": "STO-3G", "frozen_core": "conventional",
              "multireference": { "epsilon1": 1e-5, "criterion": "heat-bath" } } }
```

An open shell — triplet dioxygen in its two π* orbitals, from ROHF orbitals in
the `(N_α, N_β) = (2, 0)` sector:

```json
{ "mol": { "geom": "O 0 0 0\nO 0 0 1.2075", "mult": 3 },
  "method": { "method": "CASSCF", "basis": "STO-3G" },
  "task": { "active_space": { "electrons": 2, "orbitals": 2 } } }
```

Measured through jobs (`tests/tests/multireference_jobs.rs`, water in STO-3G
with both bonds at twice their length, against full CI over all 441
determinants): the error is `0.327` Eh for RHF, `0.107` for MP2, `1.1e-3` for
CASSCF(4,4), `4.1e-4` for SC-NEVPT2 and `4.6e-5` for CASPT2.

### CASPT2 options

**CASPT2 options: the IPEA shift and regularisers of the diagonal
denominators.** Two optional members of `method.multireference`, read by
`CASPT2` and `ECP-CASPT2` (state-specific, and each state of a state average)
through every evaluation and integral route, and refused by name on `NEVPT2`
(QD-NEVPT2 included), `CASSCF`, `SCI` and `MC-PDFT`
(`qemicore_corr::mrpt::caspt2`, `Settings::ipea` and `Regulariser`):

- `ipea_shift` — the IPEA shift of the zeroth-order Hamiltonian (Ghigo,
  Malmqvist and Roos 2004), in Hartree, zero or positive. **There is no named
  default**: absent, or `0`, is the unmodified Hamiltonian and is not written
  into the canonical document, so no existing run id moves; the published
  value is `0.25`. The shift is part of `H_0`, so the energy has nothing to
  correct back, and — unlike everything else in this CASPT2 — the shifted
  energy is not invariant to a rotation among active orbitals with degenerate
  Fock eigenvalues.
- `regularizer = { "kind": …, "value": ε }` with `ε > 0` in Hartree, each
  replacing every diagonal denominator `Δ` in the equations solved:
  `"imaginary_diagonal"`, `Δ + ε²/Δ` (the imaginary shift in the form
  block-diagonalising programs apply it); `"sigma1"`, `Δ / (1 − e^{−|Δ|/ε})`;
  `"sigma2"`, `Δ / (1 − e^{−Δ²/ε²})` (Battaglia, Fransén, Fdez. Galván and
  Lindh 2022). The energy reported is the Hylleraas functional of the operator
  *without* the regulariser at the amplitudes found — the corrected energy.

The existing `shift = { "kind": "real" | "imaginary" }` keeps its meaning: a
shift of the whole coupled operator, corrected back to first order;
`"imaginary"` there is another number than `"imaginary_diagonal"` and the two
coincide only where the label-moving part of `H_0` vanishes. A `regularizer`
together with a `shift` is `INVALID_INPUT`, and `shift.kind = "ipea"` stays the
refusal it was. The result states what ran: `multireference.reported` (for
example `"CASPT2 (IPEA shift 0.25, sigma-2 0.1)"`),
`perturbation.ipea_shift`, `perturbation.regularizer = {kind, value}` and,
with a shift or a regulariser, `perturbation.uncorrected = {correction,
total}` — the second-order energy of the modified equations before its
correction, beside the corrected one the job reports (per state, in
`perturbation.states[].uncorrected`, on a state average).

**What was and was not verified.** Each option agrees with an independent
dense implementation in the correlation crate to about `1e-16` Eh, on both
evaluations (`crates/qemicore-corr/tests/mrpt_caspt2_options.rs`), and a job
is the library call to the bit (`tests/tests/caspt2_option_jobs.rs`). **No
cross-program reference number has been compared.** The IPEA definition
follows OpenMolcas's conventions as read from its source; until a number from
another program is on record, treat the IPEA-shifted and regularised energies
as an *unverified convention*, not as numbers known to match another code. At
the customary `ε = 0.1` Eh the `σ` regularisers change a well-behaved
calculation by less than its rounding (water, four electrons in four
orbitals, STO-3G: no bit moves), which is their design.

```json
{ "mol": { "geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587" },
  "method": { "method": "CASPT2", "basis": "cc-pVDZ",
              "multireference": { "ipea_shift": 0.25,
                                  "regularizer": { "kind": "sigma2", "value": 0.1 } } },
  "task": { "active_space": { "electrons": 4, "orbitals": 4 } } }
```

### MC-PDFT

**MC-PDFT: `method.method = "MC-PDFT"`.** Multiconfiguration pair-density
functional theory on the CASSCF a `CASSCF` job runs
(`crates/qemicore-workflow/src/mcpdft.rs` over `qemicore_dft::mcpdft`): the
kinetic, nuclear-attraction and classical Coulomb energies of the CASSCF
density, plus an *on-top* functional of the density and the on-top pair
density in place of everything else of the two-electron energy.
`method.multireference.on_top` names the functional and is required — `tPBE`,
`tBLYP`, `tSVWN` (translated), `ftPBE`, `ftBLYP`, `ftSVWN` (fully translated)
or `tPBE0`, which mixes a quarter of the CASSCF energy in;
`method.multireference.pdft_lambda` in `[0, 1]` is that fraction, `E = λ
E_CASSCF + (1 − λ) E_PDFT`. The canonical document carries the functional's
own name and the `λ` that ran, so `tPBE0` and `tPBE` with `pdft_lambda =
0.25` are one job. Everything else is the CASSCF's: `task.active_space`,
`method.frozen_core`, and `energy_tolerance`, `gradient_tolerance`,
`max_iterations`, `ci_solver`, `states`, `weights` and `target` of
`method.multireference`. `engine.grid` is the on-top quadrature, resolved and
written back as for a Kohn–Sham job.

A state-averaged reference is evaluated **one state at a time, each from its
own one- and two-particle densities in the shared orbitals** — never the
averaged densities — and the states do not interact through the functional.
`energy.total` is the state's energy, the target's, or the weighted average;
`multireference.pdft` lists per state `energy`, `excitation_energy`,
`energy_pdft`, `energy_casscf`, `on_top_energy`, `classical_energy` and
`grid_electrons`, with `functional`, `on_top`, `lambda`, the `grid` and
`not_estimated`, what the error budget leaves out, in words.

Limits, stated plainly. **Energies only**: there is no on-top potential, so
nothing differentiates the pair-density energy — gradients, optimisations,
frequencies, dipoles and every other property are refused by a positive list,
with factorised and integral-direct integrals, environments, ECP, X2C, cells,
ladders, the contract, a functional or dispersion correction beside the
method, and exports. No selected-CI reference. **No multi-state treatment**:
`CMS-PDFT`, `XMS-PDFT`, `L-PDFT` and `MS-PDFT` are refused by name. `tLDA` is
refused as ambiguous between programs (Slater exchange alone in one, with a
VWN fit in another); this build's local functional is `tSVWN`. **The grid
matters more than for Kohn–Sham DFT**: a translated functional has a kink
where `4Π/ρ²` crosses one — 2–4e-6 Eh was left on the `fine` grid for an
excited state of a state average — and the fully translated GGAs scatter by
1e-5 to 1e-4 Eh between grids on stretched bonds and open-shell singlets; a
linear molecule lying on the z axis is the worst case for both, because the
angular rule is a product rule about z. The budget names the on-top
quadrature and the functional's own error as not estimated. Against
`pyscf.mcpdft` (PySCF 2.13.0; `crates/qemicore-corr/tests/fixtures/MCPDFT.md`)
on a grid past `fine`: translated functionals on H₂ and LiH with two
electrons in two orbitals within `2e-7` Eh, and each state of a two-singlet
average of LiH within `6e-7` Eh (`tests/tests/mcpdft_jobs.rs`). No benchmark
set has been run.

```json
{ "mol": { "geom": "Li 0 0 0\nH 0.76 0.95 1.02" },
  "method": { "method": "MC-PDFT", "basis": "cc-pVDZ",
              "multireference": { "on_top": "tPBE", "states": 2, "target": 1 } },
  "task": { "active_space": { "electrons": 2, "orbitals": 2 } },
  "engine": { "grid": { "preset": "fine" } } }
```

### Factorised routes and refused combinations

Every other combination with a multireference method is refused `UNSUPPORTED`
in a message that names the method, before any calculation and before a run
id exists, in the same words from `run`, `plan` and the canonical-spec
resolver: any `task.prop` other than `energy`, the numerical derivatives
(`gradient`, `optimize`, `saddle`, `irc`, `frequencies`) and the finite-field
`dipole` and `polarizability` of `CASSCF`, `NEVPT2` and `CASPT2`
([§ Numerical derivatives and field properties of multireference energies](15-geometry-optimization.md#multireference-energies-and-field-properties)); `task.target` or `task.budget`
(the accuracy contract has no multireference rung) — all four methods also
run from three-index factors, with `engine.fock = "df"` (a density-fitted SCF
and a Hamiltonian fitted over the same Coulomb-and-exchange set,
`engine.auxiliary_correlation` naming an optional second set for the
perturbation theory's labelled integrals) or `engine.cholesky_threshold` (with
`engine.fock` unset, `"dense"` or `"direct"`), and are refused only `"direct"`
with no threshold, both factorisations at once, a correlation-fitting set as
`engine.auxiliary` (by name), `engine.auxiliary_correlation` on `CASSCF` or
`SCI` (neither runs a perturbation theory; `INVALID_INPUT`), the `frame`
evaluation and the `natural` and `entropy` selections on a factorised route,
and a fit with more functions than the basis has symmetric products. A
factorised `SCI` (`qemicore_corr::sci::factorized`) keeps the reference's
orbitals, assembles the core's mean field and the active Hamiltonian from the
factors — nothing four-index but the `m⁴` active block — and runs the dense
route's selection on it; its 32-active-orbital ceiling is enforced before the
SCF, its storage (`hamiltonian_workspace_bytes`, then the selection's own) is
admitted against the memory budget, the reference determinant is held to the
SCF's energy in the factorised Hamiltonian first, `--fcidump` writes the
factorised active Hamiltonian, and `multireference.factorization` states the
factors and their heuristic term. The method cannot tell a correlation-fitting
set from a Coulomb-and-exchange one, which is why the job refuses one named as
`engine.auxiliary`. Measured through the job layer: water CAS(4,4)/STO-3G with
Cholesky vectors at `1e-11` Eh gives the dense job's energy to `1e-9` Eh; `method.fno_threshold`; a basis-set ladder; `method.functional` or
`method.xc`; `method.solvent`, `method.dielectric`, `method.cavity` and an
`embedding` block; `method.ecp`, `method.nuclei` and the ECP and X2C routes; a
`cell` or a crystal format; `engine.interaction`; `task.counterpoise`;
`task.split_calibration`; the resource controls (`task.encoding`, `spectral`,
`sparsity`, `dynamics`); and every density analysis of the reference
(`task.charges`, `localize`, `irreps`, `bond_orders`, `multipoles`, the RESP,
Bader and iterative-Hirshfeld requests). `task.molden` and `task.cubes` are
read on a dense CASSCF, NEVPT2 or CASPT2 energy and write the job's
own orbitals — the active ones natural, with their occupations
([Orbitals of a multireference job](17-correlation.md#orbitals-of-a-multireference-job-taskmolden-taskcubes)) —
and are refused on selected CI, on the factorised routes and beside a
derivative.
Conversely `method.multireference` on any other method is `INVALID_INPUT`.

## Excited states

**Excited states: `task.prop = "excitations"`.** The level of theory is the
job's `method` (wired in `crates/qemicore-workflow/src/excitations.rs`):
`HF`/`RHF` gives CIS, or TDHF with `approximation = "full"`; the same with
`method.functional` or `method.xc` gives TDA or TDDFT; `CCSD` gives EOM-CCSD.
The optional block `task.excitations` carries `roots` (per spin), `spin`
(`singlet`, the default, `triplet` or `both`), `approximation` (`tda`, the
default, or `full`; refused on EOM-CCSD), `tolerance`, `max_iterations` and
`spectrum` (`shape`, `fwhm_ev`, `start_ev`, `end_ev`, `points`, all required);
every member the level reads is resolved and written back, so it is in the
run id. `energy.total` stays the ground state's energy and the `excitations`
block carries the states: energy in Eh and eV, wavelength, oscillator
strength (absent for a spin-forbidden state), transition moments in the
length gauge, residual and leading orbital pairs. Closed shell, isolated
molecule, all-electron only; linear response runs over dense or
integral-direct integrals (a density-fitted response is refused), EOM-CCSD
over dense integrals with at most 64 correlated orbitals, or from three-index
factors. With `engine.fock = "df"` or `engine.cholesky_threshold` an EOM-CCSD
job runs the factorised CCSD of the coupled-cluster routes above — the same
reference, factors and SCF mean field — and then singlet EOM-CCSD on its
amplitudes (`qemicore_corr::cc::eom::factorized`), forming no four-index
array; it is admitted by that method's own storage against 2³² bytes (refused
before the SCF only for what no vector count could fit), not by the 64-orbital
ceiling. That route computes singlet excitation energies, eigenvectors,
singles weights and `r0` only: triplets (`spin = "triplet"` or `"both"`) and a
`spectrum` — whose oscillator strengths need the left eigenvectors and the Λ
equations — are refused `UNSUPPORTED` by name, with two patches: singlet
energies on the route, or the dense route. Its states carry no oscillator
strength, `excitations.integrals` is `"df"` or `"cholesky"`, each state's
budget carries a factorisation term labelled heuristic (for Cholesky factors
CCSD's correlation-energy scale applied to the excitation energy; for a fit
`3e-4` Eh per atom), and the block's `factorization` record states the
factors, that term, the workspace admitted and what is not computed;
`coupled_cluster.factorization` describes the ground state's. Measured
through the job layer: on water/STO-3G with Cholesky vectors at `1e-11` Eh the
singlet excitation energies equal the dense EOM-CCSD ones to `2e-14` Eh. The
methods' own
error statements are passed through: *not estimated* for the linear-response
methods, and for EOM-CCSD a per-state heuristic labelled as one. A
full-response job on an unstable reference fails with `SCF_UNSTABLE`; a
Tamm–Dancoff job on the same reference runs and warns
`TDA_NONPOSITIVE_ROOT`.

**Symmetry labels.** `task.irreps = true` on a CIS, TDHF, TDA or TDDFT job
labels each state with the irrep of its spatial part in the molecule's largest
abelian subgroup: `excitations.symmetry_group` names the group and each
state's `symmetry` the irrep. In an abelian group a state transforms as the
product of the irreps of any occupied–virtual pair that carries it, so the
label is that product for the pairs the state lists in `contributions`, when
they agree; `"?"` when they do not or an orbital has no label, which is what a
degenerate pair of a non-abelian molecule gives. The orbitals labelled are the
response's own (it re-diagonalises the occupied and virtual blocks), by the
quadrature of [Orbital symmetry labels](18-properties.md#orbital-symmetry-labels-taskirreps).
A triplet has the label of its spatial part. Held to the dipole selection
rules, which no labelling enters: formaldehyde's lowest singlet is the dark
¹A₂ n→π*, every A₂ state has zero oscillator strength and no bright state is
A₂; in ethylene every gerade state is dark and every bright state ungerade,
for CIS and for PBE0 alike. An EOM-CCSD state is labelled from its
amplitudes: its singles `i → a` and its doubles `ij → ab` all transform as
one irrep in an abelian group, so the label is the common product over every
amplitude the state lists above `1e-3` (of a right eigenvector normalised to
one), on the dense route and from factors alike; `"?"` when they disagree or
an orbital has no label, as for the canonical orbitals of a degenerate set.
Formaldehyde's EOM-CCSD states obey the same rule — the lowest singlet is
¹A₂ and dark — and the Cholesky route's states carry the dense route's
labels. `qemicore capabilities` lists every refusal under
`excitations.unsupported`.

## Exchange–correlation functionals

Two routes exist. A hand-composed `xc` block **always wins** over a named
`functional`, and naming both is a `FUNCTIONAL_OVERRIDDEN` warning rather than
an error — a caller who wrote out coefficients meant them.

### Named functionals

Named functionals (`execute.rs::select_functional`, matched after
`to_ascii_uppercase`):

| Name(s) accepted | Rust type | What it is |
|---|---|---|
| `SVWN`, `LDA`, `LSDA` | `lda::Svwn` | Slater exchange + VWN5 correlation |
| `PW92` | `lda::Pw92Correlation` | **correlation only** — no exchange term at all |
| `PBE` | `pbe::Pbe` | |
| `PBE0` | `pbe::Pbe0` | |
| `B3LYP` | `b3lyp::B3lyp` | reported by the functional as `B3LYP-VWN5` |
| `BLYP` | `Mixture::new("BLYP", 0.0, &[(1.0, "b88"), (1.0, "lyp")])` | built as a mixture, not a dedicated type |
| `SCAN` | `scan::Scan` | meta-GGA, no exact exchange; reads the kinetic-energy density. Energy, gradient, optimize (below) |
| `r2SCAN`, `r2SCANh`, `r2SCAN0`, `r2SCAN50` (case-insensitive; written back under these spellings) | `r2scan::{R2scan, R2scanh, R2scan0, R2scan50}` | r²SCAN and its global hybrids with 10, 25 and 50 per cent exact exchange. Routed as SCAN is, with a floor of `(150, 29)` (below) |
| `wB97M-V` (also `wB97MV`, `ωB97M-V`, `ωB97MV`; written back as `wB97M-V`) | `wb97m_v::Wb97mV` | range-separated hybrid meta-GGA with VV10 nonlocal correlation. Energy only (below) |
| `wB97X-V` (also `wB97XV`, `ωB97X-V`, `ωB97XV`) | `wb97x_v::Wb97xV` | range-separated hybrid GGA with VV10 (Mardirossian and Head-Gordon 2014). Routed exactly as ωB97M-V is. Energy only (below) |
| `wB97X-D4` (also `ωB97X-D4`) | `wb97x_v::Wb97xD4` | ωB97X-V's exchange and correlation with VV10 **replaced by DFT-D4** (Najibi and Goerigk 2020) — not the 2008 ωB97X with D4. Energy only; D4 added by the name (below) |
| `B97M-V` (also `B97MV`) | `b97m_v::B97mV` | meta-GGA with VV10 and no exact exchange (Mardirossian and Head-Gordon 2015). Energy only (below) |
| `B97M-D4` | `b97m_v::B97mD4` | B97M-V's meta-GGA with VV10 replaced by DFT-D4 (Najibi and Goerigk 2020). Energy, gradient, optimize; D4 added by the name (below) |

Anything else is `UNSUPPORTED`; the hint lists `SVWN, PBE, PBE0, B3LYP, BLYP,
SCAN, r2SCAN, r2SCANh, r2SCAN0, r2SCAN50, wB97M-V, wB97X-V, wB97X-D4, B97M-V,
B97M-D4`, the double hybrids and the `xc` block.

### SCAN, the r²SCAN family and ωB97M-V

**SCAN and ωB97M-V** run on their own route
(`crates/qemicore-workflow/src/mean_field.rs`), with `method.method` `HF`,
`RHF` or `UHF`, each job bit-identical to the direct library call. Both have
a **quadrature floor** measured for them: SCAN 350 radial shells at angular
degree 29, ωB97M-V 75 at degree 29. No named grid level reaches SCAN's
(`coarse` is 35/17, `medium` 60/29, `fine` 90/41), so a job that names no
`engine.grid` runs on the floor, raised to the default grid wherever the
default is finer, and that grid is written into the canonical document and
the run id; a grid the job *does* name below the floor is `INVALID_INPUT`
naming the floor and the spelling `engine.grid = {radial, angular_degree}`
that reaches it. `diag.mean_field.xc_grid` reports the grid that ran, its
point count and the floor.

- **SCAN** — `task.prop` `energy`, `gradient` (analytic on a closed shell,
  finite differences of the energy otherwise, as for every functional) and
  `optimize`; and on a restricted closed shell `frequencies`, `saddle` and
  `irc` from a **semi-numerical Hessian** — central differences of the
  analytic gradient at `engine.hessian_step` (5e-3 bohr), 6N gradients,
  stated by the `SEMI_NUMERICAL_HESSIAN` warning
  ([Numerical gradients](15-geometry-optimization.md#numerical-gradients)); IR intensities
  only by differences of the dipole (`engine.ir_response =
  "finite-difference"` with `engine.ir_step`). D3(BJ) and D4 have rows for
  it. Refused by name: every property that needs a response kernel
  (anharmonic, polarizabilities, excitations, analytic IR, Raman,
  `engine.hessian_response = "analytic"`) and `engine.response`; the
  semi-numerical Hessian on an unrestricted reference (the open-shell
  gradient's quadrature residual, 1.1e-4 Ha/bohr across the OH radical's
  bond, would be differenced into it); `task.target` and
  `task.budget`; X2C, ECP, retained-interaction and Gaussian periodic jobs;
  a solvent or charges; ROHF; `engine.exchange` and `engine.screening`. A
  plane-wave cell job takes SCAN separately ([Plane-wave DFT jobs](08-periodic-methods.md#plane-wave-dft-jobs)).
- **The r²SCAN family** — `r2SCAN` (Furness et al. 2020) and its global
  hybrids `r2SCANh`, `r2SCAN0` and `r2SCAN50` (Bursch et al. 2022), routed
  **exactly as SCAN is**: `energy`, `gradient` and `optimize`, restricted or
  unrestricted; `frequencies`, `saddle` and `irc` on a restricted closed
  shell from the semi-numerical Hessian; D3(BJ), D3(BJ)-ATM and D4 with each
  member's own vendored row; and every refusal above, with the member's name
  in the message. Its floor is **150 radial shells at degree 29**, because the
  named grids leave `3e-4` Eh (`medium`) and `4e-5` Eh (`fine`) on water in
  6-31G; an absent `engine.grid` resolves to the floor and is written back, a
  grid named below it is `INVALID_INPUT`. Pointwise the functional agrees
  with libxc 7.0.0 to `2e-13` (derivatives `5e-12`), and self-consistent
  energies with PySCF to `3e-7` Eh on water in 6-31G
  (`crates/qemicore-dft/tests/r2scan_scf.rs`); a job is the direct library
  call to the bit and its analytic gradient the finite difference of its
  energy (`tests/tests/r2scan_jobs.rs`). Not offered: ROHF, X2C, ECP,
  solvation, Gaussian and plane-wave cells (the plane-wave engine runs SCAN
  alone and refuses the family by name), and the stability analysis, which
  has no kernel for a meta-GGA. No benchmark set has been run.
- **ωB97M-V** — `task.prop = "energy"` only, restricted or unrestricted,
  with `engine.fock` `dense` or `direct` (unset: dense up to the size where
  every job's default becomes a fit, direct above). Its constants — `ω` =
  0.3 bohr⁻¹, short- and long-range exact exchange 0.15 and 1.0, VV10
  `b` = 6.0 and `C` = 0.01 — are written back into `method.range_separated`
  with the grid of the nonlocal double sum (`nonlocal_grid`, default 75/29,
  pruned), so the run id records them; `nonlocal_grid` is the one member a
  job may set, and a constant that differs from the functional's is refused
  as another functional under this one's name. `diag.mean_field` reports the
  exact-exchange and semilocal energies, the VV10 energy with its parameters
  and grid, and the deviation of the driver's energy from the functional
  re-assembled at its density. Refused: every other property (no gradient,
  Hessian or response), `engine.fock = "df"`, `engine.exchange`,
  `engine.screening`, Cholesky and correlation-fitting controls, the
  contract and ladders, X2C, ECP, retained-interaction and periodic jobs, an
  environment, ROHF and correlated methods, a dispersion correction, the
  orbital analyses `task.localize` and `task.irreps`, and a RESP ensemble.
  The density analyses and exports of the converged state run as on the
  native route, from the same code (below). The quadrature
  of both parts, the Schwarz screening of both operators and the method error
  are listed as omitted, not estimated. No published ωB97M-V total energy was
  available to compare against. The job keeps the normal second-order
  default; in the method's own tests `engine.second_order.mode = "always"`
  converged in 10 to 11 iterations where DIIS took 30 to 70.

```json
{ "mol": { "geom": "Ar 0 0 0\nAr 0 0 3.8" },
  "method": { "method": "RHF", "functional": "wB97M-V", "basis": "6-31G*" } }
```

### ωB97X-V, ωB97X-D4, B97M-V and B97M-D4

**The B97 family of the 2026-11 round: ωB97X-V, ωB97X-D4, B97M-V, B97M-D4**
(`qemicore_dft::functional::{wb97x_v, b97m_v}`, `qemicore_dft::nonlocal_xc`;
job tests `tests/tests/b97_family_jobs.rs`). Each job is the direct library
call to the bit. The semilocal parts agree with libxc 7.0.0 pointwise to
`1.3e-11`, and self-consistent energies with PySCF 2.13 to `2e-7` Eh on
converged grids (`crates/qemicore-dft/tests/b97_family_scf.rs`). No benchmark
set has been run with any of the four.

- **ωB97X-V** — routed **exactly as ωB97M-V is**: the range-separated driver
  (`range_separated::run_molecular`), `task.prop = "energy"` only, restricted
  or unrestricted, `engine.fock` `dense` or `direct`. Its own constants — `ω`
  = 0.3 bohr⁻¹, short- and long-range exact exchange 0.167 and 1.0, VV10 `b`
  = 6.0 and `C` = 0.01 — are written back into `method.range_separated` with
  the nonlocal grid; a constant that differs is refused by field. It is a
  GGA, so its semilocal grid has no floor. Refused: everything ωB97M-V is
  refused (gradients, Hessians, response and excited states, `engine.fock =
  "df"`, `engine.exchange`, `engine.screening`, ECP, X2C, cells, an
  environment, ROHF, correlated methods), and `method.dispersion`, which the
  library refuses for a functional that carries VV10. No stability analysis
  is run in any mode.
- **ωB97X-D4** — the same driver with **no nonlocal term**, and DFT-D4 on the
  `wb97x` damping row added after the SCF. **This is the functional of Najibi
  and Goerigk (2020): ωB97X-V's exchange and correlation with VV10 replaced
  by D4. It is not the 2008 ωB97X of Chai and Head-Gordon with D4 added,
  which is what PySCF runs under `wb97x-d4`**, nor ωB97X-D3. The name carries
  the model: `method.dispersion` resolves to `"d4"` and is written back, so
  the job with it spelled out is the same job; `d3bj` and `d3bj-atm` are
  refused by name. `energy.scf` is the self-consistent energy without D4,
  `energy.total` adds it, and the `dispersion` block records the row; the
  level label is `wB97X-D4/<basis>`, with no `+D4` suffix.
  `method.range_separated` is written back without VV10 members, and a VV10
  member or a `nonlocal_grid` on the job is refused. The damping row is
  dftd4 v4.3.0's and was not checked against the paper's supporting
  information.
- **B97M-V** — the semilocal quadrature and the VV10 double sum as one Fock
  contribution (`NonlocalXcContribution`) to the native restricted and
  unrestricted drivers, on whatever `engine.fock` builds the Coulomb matrix
  with (`dense`, `direct` or `df`). `task.prop = "energy"` only: VV10 has no
  nuclear gradient in this build and the functional no response kernel.
  Floor **75 radial shells at degree 29** — the named level `fine` (90/41)
  reaches it, `coarse` and `medium` do not. The VV10 constants and the
  nonlocal grid (default 75/29, pruned) are written back into
  `method.nonlocal_correlation = {vv10_b, vv10_c, grid}`; `grid` is the one
  member a job may set. `diag.mean_field` reports the grid with its floor and
  the VV10 energy at the converged density. Refused: every other property,
  ROHF, ECP, X2C, cells, an environment, `engine.exchange`,
  `engine.screening`, Cholesky and correlation-fitting controls, the
  contract, ladders and `method.dispersion`.
- **B97M-D4** — the meta-GGA through the ordinary Kohn–Sham path, as SCAN
  runs, on the same (75, 29) floor, with D4 on the `b97m` row added by the
  name as for ωB97X-D4. `task.prop` `energy`, `gradient` (analytic on a
  closed shell, the D4 gradient added) and `optimize`. Refused: what SCAN is
  refused, and also `frequencies`, `saddle` and `irc` — a Hessian differenced
  from its gradients was never measured for it — and any dispersion model
  but `d4`.

Two statements apply to the ωB97X pair. **The uniform-gas correlation is PW92
with the constants the 1992 paper prints** (libxc's `LDA_C_PW`), following
libxc's `HYB_GGA_XC_WB97X_V`; the functional's paper does not say which
constant set its authors used, so this is an *unverified convention* (with
the other set the energy density differs by about `1e-5` of the correlation
energy). **An unrestricted radical on the range-separated driver can need 80
to 150 SCF iterations** with the default DIIS — pre-existing behaviour, the
same for ωB97M-V. The job layer does not raise `engine.max_iterations` for
one functional: a run that exhausts it fails with the ordinary `SCF_NO_CONV`;
raise the limit or set `engine.second_order.mode = "always"`.

```json
{ "mol": { "geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587" },
  "method": { "method": "RHF", "functional": "wB97X-D4", "basis": "6-31G*" } }
```

### Composable functionals

Composable functionals: `method.xc` takes an exact-exchange fraction and a list
of `[coefficient, component]` pairs. The component registry is
`crates/qemicore-dft/src/functional/mixture.rs::COMPONENTS`, thirteen names:

```
slater  b88  b88-gradient  pbe-x  pbe-x-gradient  vwn5  vwn-rpa  pw92  lyp
pbe-c  pz81  p86  p86-gradient
```

`Mixture::new` rejects a non-finite coefficient, an unknown component name
(`INVALID_INPUT` on `method.xc.terms`, and the message prints the whole
vocabulary), and an `exact` fraction outside $[0,1]$ (`INVALID_INPUT` on
`method.xc.exact`). Full detail, including why negative coefficients are
permitted, is in [Composable hybrids (`functional/mixture.rs`)](13-dft.md#composable-hybrids-functionalmixturers).

The `-gradient` variants exist because hybrids mix local exchange and its
gradient correction at *different* coefficients. B3LYP uses 0.80 and 0.72, so a
registry offering only the combined functionals could not express B3LYP at all.
The two forms are separately named because "reaching for `b88` where
`b88-gradient` was meant is the easiest mistake to make here and produces a
plausible number." Written out, B3LYP is

$$
E_{xc} = 0.20\,E_x^{\text{exact}} + 0.80\,E_x^{\text{Slater}}
       + 0.72\,\Delta E_x^{\text{B88}} + 0.19\,E_c^{\text{VWN5}}
       + 0.81\,E_c^{\text{LYP}}
$$

and the test `execute.rs::a_composed_functional_reproduces_the_named_one` asserts
the composed form matches the built-in `B3lyp` to better than `1e-10` Ha —
*exactly*, not approximately, so the two paths cannot drift apart.

### Double hybrids

**Double hybrids (energies).** `method.functional` naming one of `B2PLYP`,
`B2PLYP-D3BJ`, `B2PLYP-D4`, `DSD-BLYP-D3BJ`, `revDSD-BLYP-D3BJ`,
`revDSD-BLYP-D4`, `DSD-PBEP86-D3BJ`, `revDSD-PBEP86-D3BJ`, `revDSD-PBEP86-D4`,
`revDOD-PBEP86-D3BJ` or `revDOD-PBEP86-D4` on `method.method` HF, RHF or UHF
(`crates/qemicore-workflow/src/double_hybrid.rs`; definitions in
`qemicore_dft::functional::double_hybrid`). The dispersion model is part of
the name, because the D3(BJ) and D4 refits have different mixing coefficients;
a DSD name without it is refused. Three steps: the Kohn–Sham cycle with the
definition's own mixture (`c_X` exact exchange, `1 − c_X` semilocal exchange,
`c_C` semilocal correlation; RKS on a closed shell, UKS otherwise); the
second-order doubles energy on the Kohn–Sham orbitals and orbital energies
with its opposite- and same-spin parts scaled by `(c_O, c_S)` — no singles
term — dense, or fitted with `engine.fock = "df"`; and the definition's own
D3(BJ) or D4 term with the definition's parameters (none for `B2PLYP`), never
a row looked up by name. `energy.scf` is the Kohn–Sham step, `energy.correlation`
the scaled second-order energy, `energy.total` the sum;
`correlation.double_hybrid` itemises `functional`, `exact_exchange`,
`semilocal_correlation` (the scale of the semilocal correlation in the
self-consistent step), `scf`, the coefficients (`opposite_spin_coefficient`,
`same_spin_coefficient`), the two scaled terms (`opposite_spin`,
`same_spin`), `dispersion`, `total`, `frozen_core`, the `conventions` of the
published parameters, their `source` and `singles` (always `false`), beside the unscaled components and
`correlation.variant`, and the `dispersion` block describes the definition's
term. The perturbative step freezes the job's `method.frozen_core` — none
unless named; the revDSD and revDOD parameters were fitted with inner shells
frozen, so a comparison with published numbers asks for `"conventional"`, and
the result repeats the convention. The budget names the functional's own
error as not estimated; conventional MP2's calibration is not applied.

Only the plain single point is offered, by a positive list over the request:
the orbitals of a double hybrid do not minimise its energy, so gradients,
optimisations, Hessians, TDDFT and response properties, certify mode,
environments, ECP, X2C, cells, embedding, counterpoise, ladders, the contract
and orbital or density exports are refused by name, as is `method.dispersion`
beside the functional (a conflict). `engine.stability` acts on the Kohn–Sham
step. Against PySCF 2.13.0 on its level-9 grid (water and the hydroxyl radical
in 6-31G; `tests/fixtures/double-hybrid`), with qemicore on 120 radial shells
at degree 41: Kohn–Sham energies within `2.5e-7` Eh (`1e-9` for the BLYP-based
functionals), both second-order components within `5e-9` Eh. The fixture has
no dispersion term.

```json
{ "mol": { "geom": "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692" },
  "method": { "method": "RHF", "functional": "revDSD-PBEP86-D4",
              "basis": "cc-pVDZ", "frozen_core": "conventional" },
  "engine": { "fock": "df", "grid": { "preset": "fine" } } }
```

### Density-corrected DFT

**Density-corrected DFT (HF-DFT): `method.density = "hf"`.** The functional
named in `method.functional` evaluated on the converged **Hartree–Fock**
density instead of its own self-consistent one
(`crates/qemicore-workflow/src/density_corrected.rs` over
`qemicore_dft::density_corrected`). The job converges Hartree–Fock (RHF on a
closed shell, UHF otherwise) over the dense integrals, takes the
exact-exchange energy of that density from one exchange build over the same
integrals, integrates the functional on `engine.grid` (a meta-GGA keeps its
floor) and reports `E = E_HF + E_xc[P_HF] + (a − 1) E_x^exact[P_HF]`;
`method.dispersion` is added afterwards as on any Kohn–Sham job.
`"self-consistent"` is the default and is the member left out, so no
existing run id moves. `energy.scf` is the Hartree–Fock energy,
`energy.total` the functional on its density (plus dispersion), the level
reads `HF-PBE/<basis>`, and `diag.mean_field.density_corrected` itemises
`energy_hf`, `energy_on_hf_density`, `xc_energy`, `exact_exchange_energy`,
the `grid` and its electron count.

`method.density_sensitivity = true` (default `false`; one extra
self-consistent SVWN cycle, its stability analysis off) adds the **density
sensitivity** of Sim, Song and Burke (2018), `S = |E[n_LDA] − E[n_HF]|`, with
the functional's energy on the SVWN density formed the same way
(`sensitivity_hartree` and `sensitivity_kcal_per_mol` under
`diag.mean_field.density_corrected.sensitivity`), and the flag
`sensitive` for `S` above their 2 kcal/mol cutoff — the case in which the
Hartree–Fock density is the published recommendation. The job switches
nothing by itself: it evaluates what it was asked and reports the flag.

Limits, stated plainly. The energy is **not variational** in the density it
is evaluated on, so its gradient is not the Kohn–Sham expression: gradients,
optimisations, frequencies and every response property are refused by a
positive list. Also refused by name: range-separated and
nonlocal-correlation functionals (`wB97M-V`), double hybrids, a composed
`method.xc`, ROHF and correlated methods, `engine.fock = "df"` or `"direct"`
(the exchange energy is taken through the route the cycle used and only the
dense one is wired, so the default Fock build of such a job is dense at every
size), solvation and charges, ECP, X2C, cells, ladders, the contract and
exports; `density_sensitivity` without `density = "hf"` is `INVALID_INPUT`.
**The error budget is honest about what it lacks**: the functional's
quadrature on the Hartree–Fock density and the functional's own error on a
density it did not converge are named as not estimated, and the sensitivity
is a diagnostic of when the choice of density matters, not an error bar. Its
cutoff is a heuristic established on small molecules and chemical energy
differences; `S` of a total energy grows with the system, and nothing here
rescales it. Where Hartree–Fock's own density is poor — spin-contaminated
radicals, multireference cases — the correction does harm, and nothing here
detects that. Against PySCF's fixed-density energies (`energy_tot(dm=…)`,
water in 6-31G with PBE, PBE0, r²SCAN and r²SCAN0, and its cation) the
library agrees to `2e-7` Eh for water and `5e-7` Eh for the cation
(`crates/qemicore-dft/tests/density_corrected.rs`); a job is the
library recipe to the bit (`tests/tests/density_corrected_jobs.rs`). No
benchmark set of density-sensitive reactions has been run.

```json
{ "mol": { "geom": "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692" },
  "method": { "method": "RHF", "functional": "PBE0", "basis": "cc-pVDZ",
              "density": "hf", "density_sensitivity": true, "dispersion": "d4" } }
```

### Restrictions and grid defaults

DFT restrictions actually in the code:

* **ROHF + a functional is ROKS: the energy, its gradient and an
  optimisation on it** (`crates/qemicore-workflow/src/roks.rs`). The
  restricted open-shell driver
  takes the exchange–correlation term into its two spin operators — the exact
  exchange scaled by the functional's fraction, the energy and the two spin
  potentials evaluated as the unrestricted driver evaluates them — and combines
  them into the one effective operator its orbitals diagonalise. The energy is
  the unrestricted Kohn–Sham functional of a determinant whose two spins share
  their orbitals: never below the UKS energy, and the RKS energy on a closed
  shell. Against PySCF's `dft.ROKS` (6-31G, grid level 6): OH with B3LYP-G to
  `4e-8` Eh; OH with PBE0, triplet O₂ and CH₃ with PBE to `3–6e-6`, the offset
  this engine's RKS and UKS energies have for those two functionals. With a
  functional the driver uses neither the second-order step nor the stability
  analysis, both built on the Hartree–Fock kernel; it converges by DIIS and,
  when that stalls, takes up a level shift of 0.3 Eh — the hydroxyl radical
  with a pure functional swaps its two π orbitals between doubly and singly
  occupied every iteration otherwise. The meta-GGAs with a quadrature floor —
  SCAN, r²SCAN and its hybrids — are ordinary exchange–correlation terms and
  run the same way: against PySCF, r²SCAN to `2e-5` Eh, SCAN to `1e-4`, the
  offset this engine's UKS SCAN energy has against the same library on the
  same molecule (the functional's quadrature, not the driver). The
  **gradient** is the restricted open-shell assembly on the Kohn–Sham spin
  operators — the exact exchange scaled in the operators and in the
  two-electron derivative, the shared-orbital multiplier
  `C sym(Fα n_α + Fβ n_β) Cᵀ` with its closed–open cross terms — with the
  functional's own quadrature gradient added
  (`grad::analytic::restricted_open::gradient_with_term`). Against PySCF's
  ROKS gradients with the grid response on (triplet O₂ with PBE, NH₂ with
  B3LYP-G, CH₃ with PBE0): `3e-6` Eh/Bohr; against central differences of
  the ROKS energy (`task.step`), `2e-7` for a GGA, a hybrid and r²SCAN. A
  radical with a degenerate, partly filled level (OH) is the exception for
  central differences only: its two π orientations differ by microhartrees
  in the quadrature, which a difference of energies magnifies and the
  analytic gradient does not see. An optimisation walks that gradient. In an
  environment — a solvent or external charges — ROKS, like ROHF, is a
  single-point energy. Refused by what was asked for, at plan time: every
  `task.prop` but `energy`, `gradient` and `optimize`, a basis-set ladder or
  an accuracy target, and `engine.second_order.mode = "always"`. A
  range-separated functional, VV10, a dispersion correction (B97M-D4
  included) and an initial-guess provider stay refused with an ROHF
  reference by their own doors.
* RKS and UKS both work: `FockDensity` is spin-general from the start
  (`crates/qemicore-scf/src/fock.rs`), and `contribution.rs::spin_densities`
  halves a restricted (spin-summed) density into two spin densities. See
  [Limitations and validity domain](13-dft.md#limitations-and-validity-domain); open-shell DFT is tested end
  to end in `tests/tests/dft_open_shell.rs`.
* **Stability analysis is declined outright when a functional is present**
  ([Stability analysis of Kohn–Sham solutions](12-stability.md#stability-analysis-of-kohnsham-solutions)).
* The Newton (second-order) rescue carries no exchange–correlation kernel,
  except on the paired valence ECP-UKS route, whose sampled integrator supplies
  one ([The exact-exchange fraction in the response operator](12-stability.md#the-exact-exchange-fraction-in-the-response-operator)).

Grid defaults come from `crates/qemicore-dft/src/grid/mod.rs`; a job that names
no `engine.grid` uses `GridSettings::default()`, which is `medium()`. The presets, their measured
accuracy and the pruning rule are [Grid assembly, presets and pruning (`grid/mod.rs`)](13-dft.md#grid-assembly-presets-and-pruning-gridmodrs).

## Fock-build options, certify mode and analyses on the mean-field route

Controls of the self-consistent field that the original text files beside
the functionals because they run on the same job route. The methods behind
them are described in [SCF](11-scf.md), [Stability](12-stability.md) and
[DFT](13-dft.md).

### Seminumerical exchange, density screening and other builds

**Seminumerical exchange and density-screened direct builds** (the same
route). `engine.exchange = "seminumerical"` builds the exact-exchange matrix
by chain-of-spheres quadrature (`qemicore_dft::cosx`) beside whatever
`engine.fock` builds the Coulomb matrix with — `dense` or `direct` for an
exact J, `df` for a fitted one, which is the RIJCOSX combination with the
fit's own error term — for an HF, RHF or UHF single-point energy, or one with
a hybrid functional (PBE0, B3LYP, a composed `xc` with exact exchange). Its
controls, all written back on such a job only: `exchange_grid` (native level
1–5, default 2; this build's own rules, not another program's presets),
`exchange_fitting` (`overlap`, the default, applied symmetrically to all four
indices so the matrix is the exact derivative of the energy, or `none`) and
`exchange_grid_check` (default the next finer level, 3). The converged
exchange energy is re-evaluated at the check level and the change, scaled by
the exact-exchange fraction, is a numeric term of the budget — a
measurement, not a bound: in the method's tests it was at least the observed
error in 7 of 10 runs and 0.5 to 0.8 of it in the other three.
`diag.mean_field.exchange` reports it. `engine.screening = "density"` with
`engine.fock = "direct"` screens the integral-direct build against the
density blocks it reads, for HF, RHF, UHF, RKS or UKS single-point energies
with a functional that is neither a meta-GGA nor range-separated;
`engine.screening_threshold` (default `1e-10` Eh) is written back, a
threshold that skips nothing reproduces the unscreened direct build bit for
bit, and `diag.mean_field.screening` reports quartets tested, evaluated and
digested and the energy bound — a bound on the reported energy against the
unscreened functional at the converged density, loose by hundreds to
thousands of times the observed error. Both are energy-only, and each
refuses the other, a meta-GGA, ωB97M-V, the contract and ladders, X2C, ECP,
retained-interaction and periodic jobs, an environment, ROHF and correlated
methods, `task.localize`, `task.irreps` and a RESP ensemble.
`engine.coulomb = "split"` with `engine.fock = "df"` builds the fitted Coulomb
matrix without the stored three-index tensor, for a closed-shell Kohn–Sham
single-point energy with a functional without exact exchange: a memory
route, not a speed route (see "The split Coulomb build" in [MP2, integral factorization and active spaces](17-correlation.md#mp2-integral-factorization-and-active-spaces)).
`engine.cosx` (a block, possibly empty) beside `engine.exchange =
"seminumerical"` takes the RI-J + COSX route of
`qemicore_scf::provider::rijcosx` instead: a fitted Coulomb matrix beside
seminumerical exchange with a batched or per-point kernel and a grid
schedule (iterations on one exchange grid level, the reported energy on a
finer one; `2→4` when the block names none). It is **about ten times slower
than the dense or RI-JK route at the size it was timed** and is not a
default of anything (see "The RI-J + COSX route" in [MP2, integral factorization and active spaces](17-correlation.md#mp2-integral-factorization-and-active-spaces)); without the
block the member is the job it was. `engine.grid_scheme = "lebedev"` builds
the exchange-correlation quadrature from Lebedev spheres on uniform radial
shells, for Kohn–Sham single-point energies with a functional validated on
it: more accurate at a named level, on more points, **not cheaper**, and not
the default (see "The Lebedev grid scheme" in [Grid assembly, presets and pruning (`grid/mod.rs`)](13-dft.md#grid-assembly-presets-and-pruning-gridmodrs)).
`engine.eri_kernel = "matrix"` evaluates the four-centre Coulomb integrals
of the stored and the integral-direct Fock build with the matrix-form
kernel, for single-point energies: the same integrals to rounding, about
`1.7` times faster on one core at the size it was timed, **still slower
than libcint**, and not the default (see "The matrix-form integral kernel"
in [MP2, integral factorization and active spaces](17-correlation.md#mp2-integral-factorization-and-active-spaces)).

```json
{ "mol": { "geom": "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692" },
  "method": { "method": "RHF", "functional": "B3LYP", "basis": "cc-pVDZ" },
  "engine": { "fock": "df", "exchange": "seminumerical", "exchange_grid": 3 } }
```

Measured through jobs on water/6-31G (2026-10-14;
`tests/tests/mean_field_route_jobs.rs` asserts the documented bracket of
100 µEh per atom) the seminumerical exchange is off the exact one by
`−3.2e-5` Eh (RHF), `−6.2e-6` (B3LYP) and `−6.9e-5` (RIJCOSX); a screened
job at τ = `1e-300` equals the plain direct job bit for bit. No speedup is
claimed for either, and the plan's memory is an upper bound from grid point
counts with the cost an explicit unknown.

### Certify mode

**Certify mode.** `engine.certify = {}` on a UHF or UKS single-point energy
(`method = "UHF"`, or `"HF"` on an open shell, with or without a functional)
replaces the ordinary solve with `qemicore_scf::certify::unrestricted`: after
convergence it analyses the real orbital Hessian, follows a saddle downhill
with the trust-region Newton descent, and, when the softest eigenvalue is
below `soft_threshold` (`multi_start = "when-soft"`, the default) or always
(`"always"`), restarts from `starts` (default 4) seeded random rotations of
every orbital of both spins, largest element `perturbation` (default 0.05
rad), keeping the lowest solution. It is the stability analysis and its
follow: it reads `engine.stability`'s threshold, Davidson limits,
`max_follows` and `follow_step`, and supersedes its mode and classes (real
rotations only). `diag.mean_field.certify` reports the lowest Hessian Ritz
values, whether the solve converged and the state is a minimum to its
evidence, the gradient norm, every solution with its energy and `⟨S²⟩`, the
distinct count, follows and failed restarts, and `linearized_error`,
`½ gᵀH⁻¹g` (soft modes exact, orbital-energy-difference diagonal elsewhere),
which also enters the budget as a heuristic numeric term — a linearization,
not a bound; it underestimated 2–3× on CH₂ in the method's tests. Triplet O₂
in STO-3G: the ordinary solve stops on a saddle, certify mode reaches the
minimum 1.2e-3 Eh lower. The controls are written back in full; absence keeps
the ordinary job and its identity. Cost: one SCF per follow and per restart
on top of the ordinary one, which the plan does not yet count. Refused on
every other job (another task, a restricted reference, a meta-GGA,
range-separated or nonlocal functional, any `task`, `method` or `engine`
member it does not read, distributed workers, providers).

### Density analyses on these routes

**Density analyses on these three routes.** The converged state of an
ωB97M-V, seminumerical-exchange or density-screened job is a density matrix
and a set of orbitals in the job's own basis, and every analysis that reads
only those runs on it through the native route's code: `task.bond_orders`
(Mayer and Wiberg–Löwdin), every `task.charges` scheme — `hirshfeld`, `cm5`,
`hirshfeld-i`, `becke`, `bader`, `chelpg`, `mk`, `resp` and `resp-two-stage`
with its constraint requests — with `task.charge_grid`, `task.hirshfeld_i`,
`task.bader` and `task.bader_convergence`, `task.multipoles`, `task.cubes`,
`task.molden` (`--molden`) and `task.fchk` (`--fchk`). What is not offered is
what reads more than the state: derivatives and response (the energy-only
rule above), a RESP ensemble (it converges further geometries through the
native Fock build), localisation and irreducible-representation analysis of
the orbitals, counterpoise and the active-space, encoding, spectral, sparsity
and dynamics requests. A density-screened job at a threshold that skips
nothing reports the integral-direct job's bond orders and Hirshfeld charges
bit for bit (`tests/tests/mean_field_route_jobs.rs`).

Cross-checked on 2026-10-30 against PySCF 2.13.1's own ωB97M-V density for
water (O 0 0 0.117, H 0 ±0.757 −0.467 Å) in cc-pVDZ, PySCF on grid level 5
with VV10 on level 3, qemicore on 99 radial shells at degree 41: the energies
are −76.38911271 and −76.38911262 Eh; the Mayer O–H index 1.0358493 and
1.0358494, H–H 0.0079503 in both; the Mulliken oxygen charge −0.2516783 and
−0.2516773. Hirshfeld charges were compared through a reimplementation on
PySCF's spherically averaged fractional-occupation HF atoms: oxygen −0.3537
here against −0.3340 there, an offset of 0.020 e that the native HF route
shows identically (−0.3706 against −0.3509), so it is the two
implementations' reference atoms and grids, not this route; the change from
HF to ωB97M-V agrees to 1e-5 e (+0.01692 against +0.01691). The Löwdin–Wiberg
index is not compared across programs: it depends on how a basis's
contractions are represented, and differs by the same amount on the native
route.

## Empirical dispersion

**Empirical dispersion: `method.dispersion`.** `"d3bj"` (two-body DFT-D3
with Becke–Johnson damping, the vendored row's `s9 = 0`), `"d3bj-atm"` (the
same row with the upstream Axilrod–Teller–Muto three-body term) or `"d4"`
(DFT-D4 with its fitted three-body term, its EEQ charges summing to
`mol.charge`), from `qemicore_dft::dispersion::{d3, d4}` (wired in
`crates/qemicore-workflow/src/dispersion.rs`). Every reference table,
damping row and charge parameter is vendored under `data/dispersion/` from
simple-dftd3 v1.6.0, dftd4 v4.3.0 (LGPL-3.0), multicharge v0.5.0 and
mctc-lib v0.6.1, with licences, commits and BLAKE3 hashes in
`data/dispersion/manifest.json`. It is offered on an RHF, UHF, RKS or UKS
job — `method.method` `HF`, `RHF` or `UHF` with `method.functional` =
`PBE`, `PBE0`, `B3LYP` (or `B3LYP-G`), `BLYP`, `SCAN` or a member of the
r²SCAN family (`r2SCAN`, `r2SCANh`, `r2SCAN0`, `r2SCAN50`), or with no
functional for Hartree–Fock (the methods a vendored damping row exists
for: simple-dftd3 and dftd4 `parameters.toml` rows `pbe`, `pbe0`, `b3lyp`,
`blyp`, `scan` and `hf`; the BLYP and HF D3(BJ) rows are Grimme, Ehrlich
and Goerigk's 2011 fits, the D4 rows Caldeweyher et al.'s 2019) — for
`task.prop` = `"energy"`, `"gradient"`, `"optimize"`, `"frequencies"`,
`"saddle"`, `"irc"`, `"neb"` or `"anharmonic"`, at most 1000 atoms. A
correction is a function of the nuclear positions (and for D4 of the total
charge) alone, so it is added after the SCF, never inside it:
`energy.total = energy.scf + dispersion.energy` exactly, the SCF part
unchanged to the bit; the analytic dispersion gradient is added to the SCF
gradient at every geometry — every optimisation, saddle, IRC and band
cycle included (a numerical gradient, `task.step`, differences corrected
energies).

### The dispersion Hessian

*The Hessian.* A frequency, saddle, IRC or anharmonic job on the
finite-difference route differences corrected gradients, so its curvature
is the corrected surface's to the stencil's own error. On the analytic
route (`engine.hessian_response = "analytic"`) the dispersion Hessian is
added to the CPKS/CPHF electronic Hessian, and the dispersion gradient to
its gradient, before the normal modes are found; that Hessian is central
differences of the analytic dispersion gradient at `1e-4` Bohr
(`qemicore_dft::dispersion::hessian`), whose disagreement with a Richardson
extrapolation is at most `3.6e-11` Eh/Bohr² on water, the water dimer and
benzene. Frequencies, normal modes, zero-point energy, thermochemistry and
IR intensities therefore describe the corrected surface. On B3LYP/def2-SVP
water (`tests/tests/dispersion_combinations.rs`) D3(BJ) shifts the three
fundamentals by +0.0235, −0.0541 and −0.0764 cm⁻¹ on both routes (the
shifts agree to `2e-5` cm⁻¹, the corrected wavenumbers to `0.07` cm⁻¹, the
finite-difference route's own error), and PySCF 2.13 — its analytic B3LYP
Hessian plus the D3(BJ) Hessian by its own central-difference procedure —
gives the same shifts to `1e-4` cm⁻¹. The dispersion Hessian itself matches
that PySCF procedure to `3.5e-12` Eh/Bohr².

### Dispersion in an environment

*In an environment.* With C-PCM, COSMO or SMD, or point or Gaussian
charges, the correction is added to the energy converged in the
environment (`energy.scf`) and, where the environment has a gradient
(Hartree–Fock in C-PCM, COSMO or charges), its gradient to the environment
gradient — the convention of Gaussian, ORCA and Q-Chem: the D3/D4 energy
depends on the nuclear positions alone and does not couple to the reaction
field or to external charges, which are not atoms and have no dispersion
partners (the gradient on the charges is unchanged). The `solvation`
block's energies stay SCF energies and its free energy is unchanged, the
correction being the same in both phases at one geometry. The block's
`environment` member states this.

### The dispersion result block

The `dispersion` block names the `model`, the damping row
(`parameters_label`, `parameters`: `s6`, `s8`, `a1`, `a2` in Bohr, `s9`,
`alp`), the `energy` with its `two_body` and `three_body` parts, the
coordination numbers, D4's `charges` and `total_charge`, the vendored `data`
files with their hashes, `gradient_added`, `hessian` (on a second-derivative
job: how the correction entered the Hessian) and `environment` (in an
environment: the convention above). The level gains `+D3BJ`, `+D3BJ-ATM`
or `+D4`. The error budget names the correction's own error (its fit to
reference interaction energies) as not estimated.

```json
{ "mol": { "geom": "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692" },
  "method": { "method": "RHF", "functional": "B3LYP", "basis": "6-31G*", "dispersion": "d4" },
  "task": { "prop": "optimize" } }
```

### Dispersion validation and refusals

Validation is the library's, against the upstream projects' own test values:
D4 reproduces dftd4's 42-atom SCAN-D4 reference to `4e-14` Eh and its
gradient to `6e-16`; D3(BJ) agrees with simple-dftd3's reference files to
`4e-7` relative, a residual traced to those older files and not removed;
gradients equal finite differences to `1e-10`. The BLYP and HF rows (and
PBE as a control) reproduce dftd3 1.4.0 and dftd4 4.2.0, which load the
rows from their own compiled tables, on the S22 water dimer and benzene
(`crates/qemicore-dft/tests/dispersion_crosscheck.rs`). Two functionals
carry D4 in their name — `wB97X-D4` and `B97M-D4`, the D4 refits of the VV10
functionals: on them `method.dispersion` resolves to `"d4"` on the
functional's own row without being asked and is written back, another model
is refused, and the level label takes no `+D4` suffix
([Exchange–correlation functionals](#exchangecorrelation-functionals)). Refused by name:
ωB97M-V, ωB97X-V and B97M-V (the VV10 term already carries nonlocal
correlation) and every
functional without a vendored row — the local SVWN/LDA among them, for
which no D3(BJ) or D4 row was ever published; a composed `method.xc`; a
response, polarizability, excited-state, dynamics or resource job (none
adds the term); fresh torsional scans (`engine.thermo.rotor_scans`) and
isotopologue spectra (`engine.isotope_spectrum`), which converge
references and report energies of their own; a cell; the accuracy
contract (`task.target`, `task.budget`, `task.learned`) and basis-set
ladders; correlated and multireference methods (MP2-D3 rows exist in the
literature but are not the density-functional ones vendored here) and
ROHF; the ECP, X2C, retained-interaction, fragmentation and answer routes,
and `engine.cholesky_threshold`. A range-separated Kohn–Sham gradient in an
environment and an analytic environment Hessian stay refused by the
environment's own door.

### Explicit damping parameters

**Explicit damping parameters: `method.dispersion_parameters`.** `{s6, s8,
a1, a2, s9}`, each optional (`a2` in Bohr), beside `method.dispersion`. All of
`s6`, `s8`, `a1` and `a2` stand alone: no row is read, the block's
`parameters_label` is `custom`, and a functional without a vendored row (SVWN
among them) or a composed `method.xc` can be corrected. Fewer are laid over
the functional's row, which must exist; the label is `<row>+override`. `s9`
left out is the row's — for a complete override `0` with `d3bj`, the upstream
scale with `d3bj-atm`, `1` with `d4`. The override is resolved in the one
place a job's parameters are (`dispersion::resolve`), so it reaches the
energy, the gradient and both Hessian routes, and it is part of the run id; an
empty block is the job without it. Refused: the block without
`method.dispersion` (`INVALID_INPUT`), a value that is negative or not finite,
and a partial override on a functional with no row.

```json
{ "mol": { "geom": "O 0 0 0.117\nH 0 0.757 -0.467\nH 0 -0.757 -0.467" },
  "method": { "method": "RHF", "functional": "PBE", "basis": "6-31G*",
              "dispersion": "d3bj",
              "dispersion_parameters": { "s6": 1.0, "s8": 0.7875, "a1": 0.4289, "a2": 4.4407 } },
  "task": { "prop": "gradient" } }
```

## Basis sets

**Twenty-two basis sets, through krypton.** STO-3G, 3-21G, 6-31G, 6-31G\*,
6-31G\*\*, 6-311G\*\*, 6-311++G\*\*, cc-pVDZ, cc-pVTZ, aug-cc-pVDZ,
aug-cc-pVTZ, cc-pVQZ, cc-pV5Z (H–Ar), def2-SVP, def2-TZVP, def2-TZVPP and
def2-QZVP as orbital sets, and cc-pV[DTQ5]Z-RIFIT and def2-universal-JKFIT as
auxiliary sets, each
vendored from the Basis Set Exchange; the table in
[The vendored basis library](06-molecules-and-basis.md#the-vendored-basis-library) gives each one's elements. Anything else,
or an element a set does not cover, is `UNSUPPORTED` — never a silent
substitution.

`crates/qemicore-basis/src/library.rs::BasisSet::build` folds the requested name
with `trim().to_ascii_lowercase().replace(['-','_',' ','(',')',','], "")` and
looks it up in the `VENDORED` registry. The folding removes everything that
varies between publications and input decks and **keeps `*`**, which is the only
thing distinguishing `6-31G` from `6-31G*`; folding it away would hand a user
polarization functions they did not ask for. Each registry row carries a list of
accepted spellings, so `6-31G*` and `6-31G(d)` both resolve, and a separate
published name for help text and error messages.

The data is not in the source. Each row names a `.qbas` file under `data/basis`,
compiled in with `include_str!` and **parsed and hash-verified on every call** —
not cached, so `build` stays a pure function of its arguments with no shared
state a job could observe. The cost is a parse and a blake3 over a few kilobytes
against an SCF, which is not measurable.

The inline STO-3G constants are still in `library.rs`, but they are no longer a
source: `sto3g_inline` exists only as a second, independent transcription for
the loader's tests to check the vendored file against. See
[The `.qbas` basis-file format](06-molecules-and-basis.md#the-qbas-basis-file-format) for what that check found.

The element table (`crates/qemicore-mol/src/element.rs`) is an 87-entry array
covering H–Rn (`MAX_Z = 86`), so an element beyond radon fails at
the *element* layer with `INVALID_INPUT` before the basis is even consulted.

## Environment models: implicit solvent and charge embedding

**Environment models: implicit solvent and point-charge embedding.** The
models of `crates/qemicore-solv` — C-PCM and COSMO, SMD, and
external point or Gaussian charges — are wired in
`crates/qemicore-workflow/src/environment.rs`. They compute a single-point
energy (`task.prop = "energy"`) of an isolated molecule at the
self-consistent-field level — `HF`, `RHF` or `UHF`, with or without a
functional — with the environment's term added to the Fock matrix, and its
analytic nuclear gradient (Hartree–Fock or Kohn–Sham, every model; see
*Gradients* below and *Gradients in a continuum beyond Hartree–Fock*), a
geometry optimisation and a Hessian of gradients on it, and C-PCM or COSMO
excitations (*Excitations in a continuum*). A
Kohn–Sham job hands the driver the sum of the exchange–correlation term and
the environment's (`qemicore_solv::sum::Sum`).

**MP2 in an environment (the PTE scheme).** `method.method = "MP2"` with a
solvent or with external charges runs as a single-point energy. MP2 reads the
reference's orbitals and orbital energies and nothing else, so on a
Hartree–Fock field converged in the environment its correlation energy is that
of the solvated (or embedded) orbitals, with the reference's reaction field
held fixed: the correlated density does not polarise the continuum, and no
second, relaxed field (PTED) is iterated. `energy.scf` is the reference's
energy in the environment, to the bit that of the Hartree–Fock job;
`energy.total` adds the correlation energy; `solvation.energy_reported` reads
`solvated_correlated`, and every energy of the solvation block — the
solvated and gas-phase ones, the electrostatic free energy — stays the
reference's. The solvation energy at the MP2 level is the difference of this
job and a gas-phase MP2 job. Water in C-PCM at 6-31G: `E_corr` is −0.128154 Eh
against −0.128853 in the gas phase, so the PTE solvation energy is −12.56 mEh
where the Hartree–Fock one is −13.26. The job's correlation energy is the
closed-shell MP2 sum written out from the four-index integrals over the
orbitals of a directly converged solvated field, to `1e-10` Eh. No gradient of
this energy is assembled.

**Coupled cluster in an environment.** `CCSD` and `CCSD(T)` energies — on a
closed shell, on the UHF determinant of an open shell and on the ROHF one
(`ROHF-CCSD`, `ROHF-CCSD(T)`), over the dense integrals or from factors — and
`PNO-CCSD` and `PNO-CCSD(T)` run in a solvent or in external charges in the
same scheme. Coupled cluster does not read orbital energies: it
builds its Fock operator from a one-electron Hamiltonian and the integrals, so
the environment's Fock term at the converged density is added to that
Hamiltonian (`coupled_cluster::ReferenceField`). The operator is then the one
the reference's orbitals diagonalise — the Brillouin condition holds and `(T)`
sees a canonical reference — and the field is held fixed. The method's own
check of the reference energy it recomputes against the SCF's is kept, with
the difference between `Tr(P V)` and the term's energy accounted for: it
passes to `1e-13` Eh, where the gas-phase Hamiltonian would be off by the
reaction-field energy. The MP2 energy the method reports on its way equals the
MP2 sum on the solvated orbitals above (`1e-9`), and the correlation energy
that of the library's CCSD called on a directly converged field with the
term's potential in its core Hamiltonian (`1e-8`). Water in C-PCM at 6-31G:
CCSD `E_corr` −0.134497 Eh against −0.135398 in the gas phase, `(T)` −0.000918.
Every other route carries the same field. The open-shell equations take the
one potential into the Hamiltonian the two spins share: on the hydroxyl
radical the reference check passes on the UHF and on the ROHF determinant,
the MP2 energy the UHF-referenced method reports on its way is the energy of
the MP2 job in the same field (`1e-9`), and the two references give one CCSD
total energy to microhartrees while the field moves either by millihartrees.
The factorised closed-shell and UHF routes and the pair-natural-orbital
methods take the SCF's own orbital energies as their mean field, which are
the solvated reference's; the ROHF routes build theirs from the Hamiltonian
with the field in it. From Cholesky vectors at `1e-10` the job is the dense
job to `1e-8` Eh on all three references; on the density-fitted route and for
PNO-CCSD(T) the solvent shifts the energy as it shifts the dense CCSD(T)
energy, to `5e-6`. A Cholesky factorisation beside an environment is admitted
for a coupled-cluster job only. Refused, naming the environment:
`method.fno_threshold`, `method.focal_point`, every `task.prop` but `energy`,
and so EOM-CCSD.

**A restricted open-shell reference in an environment.** `ROHF`, with or
without a functional, converges its energy in a solvent or in external
charges: the driver takes the environment's term into its two spin operators
as it takes a functional's. On a closed shell it reaches the RHF energy in
the same field; on a radical it lies above the UHF energy by the spin
polarisation; the gas-phase energy of the solvation block is the gas-phase
ROHF (or ROKS) energy. Its gradient is assembled for the gas-phase operator
and is refused in an environment.

### Solvent, cavity, charges and what the job reports

- **Implicit solvent.** `method.solvent = "cpcm"` or `"cosmo"` (`"C-PCM"` is
  accepted; case and blanks are ignored; the canonical document says `cpcm` or
  `cosmo`) with **`method.dielectric`, the solvent's static dielectric
  constant, as a number, or `method.solvent_name`**, a solvent of the
  Minnesota Solvent Descriptor Database by name or alias (179 solvents, 86
  aliases; `qemicore_solv::solvents`; water at SMD's 78.36), whose dielectric
  constant is written back beside the name — a different number beside a
  name is `INVALID_INPUT` naming `method.dielectric`. A model with neither is
  `INVALID_INPUT` naming `method.dielectric`, and `"solvent": "water"` is
  `INVALID_INPUT` naming `method.solvent` (the field names the model). The scale
  factor is $f(\varepsilon)=(\varepsilon-1)/\varepsilon$ for C-PCM and
  $(\varepsilon-1)/(\varepsilon+\tfrac12)$ for COSMO; $\varepsilon = 1$ is
  vacuum and reproduces the gas-phase energy to the bit. `"smd"` names the
  third model, which does carry a solvent table for water; it is described
  after the worked examples below.
- **The table of potential integrals, or none.** The reaction field reads
  `⟨μ|1/|r − r_k||ν⟩` at its `K` surface elements twice an SCF iteration. By
  default they are stored, `K·n(n+1)/2` numbers for `n` functions: 0.46 GB
  for caffeine in def2-SVP (1877 elements, 246 functions) and 27 GB for four
  of them. `method.continuum.potentials = "direct"` stores none and
  evaluates them in each contraction (`qemicore_ints::site_potential`), the
  same integrals summed in another order: the energy agrees with the stored
  job's to rounding (1e-10 Eh asserted) and not to the bit, which is why the
  request chooses and the run id records it, and the memory ceiling never
  does. Energies only, and not beside a certificate, a conductor surface, an
  outlying-charge correction, the residual correction, the element fallback
  or SMD18's radii, whose assemblies read the table.
- **What it costs.** Caffeine at B3LYP/def2-SVP in water on 12 threads,
  where the gas-phase job takes 6.3 s and holds 0.47 GB:

  | model | time | resident | planned |
  |---|---|---|---|
  | C-PCM | 11.3 s | 0.96 GB | 0.98 GB |
  | COSMO | 11.3 s | 0.95 GB | 0.98 GB |
  | SMD (IEF-PCM) | 12.9 s | 1.09 GB | 1.11 GB |
  | SMD (C-PCM electrostatics) | 11.5 s | 0.99 GB | |
  | C-PCM, `potentials = "direct"` | 13.6 s | 0.50 GB | 0.53 GB |
  | SMD, `potentials = "direct"` | 15.2 s | 0.60 GB | |

  The job is its two fields: the continuum's takes 20 iterations from the
  gas phase's orbitals where the gas phase takes 23 from the guess, each at
  the gas phase's price and a contraction of the table. With a functional
  the two terms reach the driver as one sum, which forwards the functional's
  warm-up with the reaction field beside it (`Sum::forwarding_warmup`,
  [SCF warm-up](11-scf.md)); without that every iteration of the solvated
  field runs the functional on its own grid (12.7 s for the C-PCM job). The
  surface factorisations — the Cholesky factor of the surface Coulomb
  matrix, the LU factor of IEF-PCM's — and the table's two contractions are
  shared out among the threads with every entry computed by the serial
  sweep's expression in its order, so they are that sweep's to the bit at
  any thread count (`qemicore_solv::linear`).
- **Cavity.** `method.cavity = { "radius_scale": 1.2, "frequency": 4 }` (the
  defaults): Bondi van der Waals spheres (Mantina for Be, B, Al; H–Ar only —
  a heavier element is refused, not given a guessed radius) scaled by
  `radius_scale`, each carrying an icosahedral rule of $10\nu^2+2$ points at
  frequency $\nu$ (1–16), switched off smoothly where spheres overlap. At most
  4096 surface elements; a larger surface is refused at plan time. Both
  members are resolved and written back, so the run id records the cavity.
- **What the job runs, and which number is the energy.** Two self-consistent
  fields, in the continuum and in the gas phase, at the same level, geometry
  and settings. A closed-shell or unrestricted single point converges the
  gas phase first, from the configured guess, and starts the field in the
  continuum from its orbitals, both on one preparation of the integrals; the
  gas-phase numbers are the gas-phase job's to the bit, and
  `diag.iterations`, the continuum field's, is the shorter count. (A
  restricted open shell, a job with a guess provider and one on another
  integral kernel converge the continuum's field from the guess and the gas
  phase after it, as every job did until 2026-12-03.) **`energy.total` and `energy.scf` are the energy in solvent**,
  reaction-field energy included; the `solvation` block carries both totals
  (`energy_solvated`, `energy_gas`), their difference
  `free_energy_electrostatic`, the reaction-field energy alone, the cavity's
  area, volume and element count, the surface-charge sum against Gauss's law
  (`gauss_defect`; no outlying-charge correction is applied), and
  `non_electrostatic: "excluded"`. C-PCM and COSMO define no cavitation,
  dispersion or repulsion term, so the free energy reported is the
  electrostatic part only and is not comparable with experiment without them.
- **Point-charge embedding.** A top-level `embedding` block: `unit` —
  `"angstrom"` (as `mol.geom`) or `"bohr"` (as the `qemicore.embedding/1`
  contract of `qemicore_solv::embedding`), **required**, because the two
  conventions that meet here disagree and neither is assumed — and `charges`,
  a list of `{ "position": [x, y, z], "charge": q }`, at most 4096. The
  charges polarise the molecule and are not polarised by it.
  `energy.total` and `energy.scf` include the molecule–charge interaction;
  the `embedding` block splits it into `electronic` and `nuclear`, states
  `charge_self_energy: "excluded"` (the charges' mutual Coulomb energy is in
  no number), and carries the molecule's `potential`, `field` and
  `forces_on_charges` at every charge, in Bohr, Hartree and elementary
  charges whatever unit the request used. `energy.nuclear` is the molecule's
  own nuclear repulsion in both models.
- **Gaussian charges.** A charge with an `exponent` ζ (inverse square Bohr,
  whatever the block's `unit`) is the smeared charge
  $q(\zeta/\pi)^{3/2}e^{-\zeta|\mathbf r-\mathbf r_0|^2}$
  (`qemicore_solv::embedding::run_gaussian`). Either every charge of a block
  has one or none has; a non-positive or non-finite exponent is
  `INVALID_INPUT` naming the charge. The level says `gaussian-charges` in
  place of `point-charges`, and the reply at the charges is the same block.
- **Gradients.** `task.prop = "gradient"` or `"optimize"` on an `HF`, `RHF`
  or `UHF` job in C-PCM, COSMO or charges runs `qemicore_solv::gradient::run`:
  the Hartree–Fock gradient on the density converged in the environment plus
  the environment term's explicit derivative — reaction field, nuclei,
  spheres moving with their atoms and the surface-matrix derivative for the
  continuum; the one-electron term for the charges. The cavity and reaction
  field, or the embedding term, are rebuilt at every geometry an
  optimisation visits. For charges, `gradient.charges` adds `dE/dR` of each
  charge's position (Hartree/Bohr, in the request's order). The library's
  continuum gradient matches central differences of the solvated SCF energy
  to `2.4e-7` Eh/bohr on H₂O, H₂O⁺, H₂ and H₂⁺, and ε = 1 gives the
  gas-phase gradient to the bit; through the job layer a C-PCM gradient
  equals the library call bit for bit and central differences of energy jobs
  to `1e-6` (`tests/tests/solvation_jobs.rs`). The gradient is taken on a
  field it converges for itself from the configured guess, as an
  optimisation's is at every geometry, where the job's reported energy is
  the field's that followed the gas phase: one state converged twice, equal
  to the threshold (to the bit until 2026-12-03, when both ran one path).
  `"frequencies"`, `"saddle"`
  and `"irc"` run on the same references and models (not SMD) from a
  **semi-numerical Hessian**: central differences of this analytic gradient
  at `engine.hessian_step`, the cavity or embedding term rebuilt at each
  displaced geometry; the thermochemistry is the solute's RRHO terms on the
  solvated surface. No IR or Raman intensities (the dipole and polarizability
  derivatives carry no environment term) and no analytic Hessian. Refused by
  name with them: `engine.ir_response`, `engine.ir_step`, `engine.raman_*`,
  `engine.hessian_response = "analytic"`
  ([Numerical gradients](15-geometry-optimization.md#numerical-gradients)). Refused by name: a
  range-separated functional (LDA, GGA and global-hybrid Kohn–Sham gradients
  in an environment are assembled, as is the SMD gradient; see "Gradients in
  a continuum beyond Hartree–Fock" below) and `task.step` (a numerical gradient
  would difference the gas-phase energy). **A density-fitted reference is
  differentiated as the fitted energy** — `engine.fock = "df"` named, or the
  default above 120 functions — with three- and two-centre derivative
  integrals over the auxiliary set the field converged on
  ([the gradient of a density-fitted reference](16-derivatives.md#the-gradient-of-a-density-fitted-reference)),
  Hartree–Fock and Kohn–Sham alike. Until 2026-12-04 the Kohn–Sham assembly
  contracted the fitted density with the exact four-centre derivatives, the
  gradient of neither energy, and a named fitted reference was refused while
  the default resolved to one: ferrocene at PBE0/def2-SVP in C-PCM was
  1.4e-5 Eh/bohr from the differences of the job's own energies and is
  2e-8 now, and one gradient's two-electron term there costs 2.7 s where
  the exact derivatives cost 35.
- **Carried SCF starts.** Every geometry of an optimisation and every
  displaced geometry of a frequency job is a field converged from the
  configured guess unless the job says otherwise. `engine.opt.scf_start =
  "previous"` starts each evaluation of an optimisation or saddle search
  from the occupied orbitals of the geometry evaluated before, and
  `engine.hessian = { "seeded": true }` starts a frequency job's displaced
  fields from those of the field converged at the reference geometry (in an
  environment the block reads `seeded` alone); both go through the guided
  driver's never-worse check and fall back to the guess. The converged state
  is the same to the SCF threshold. Ferrocene at PBE0+D3(BJ)/def2-SVP in
  C-PCM (acetonitrile), 12 threads: a field from the guess stalls in DIIS
  and finishes under the second-order solver, 28 iterations and 16 s; from
  the geometry before, 2 s. With the fitted gradient above, its
  optimisation (10 cycles) takes 150 s where it took 521, to the same
  energy within 1e-8 Eh, and its frequency job (126 displaced gradients)
  1503 s where each displaced gradient took 43 s (91 min, extrapolated from
  the first six). Peak resident memory: 0.91 GB and 1.31 GB, where the
  exact-derivative route held 0.80 and 1.14 GB.
- **Level.** `plan.level` names the environment in its method part —
  `RHF+C-PCM/6-31G`, `PBE+COSMO/6-31G`, `UHF+point-charges/STO-3G`, and
  `+SMD`, `+SMD(C-PCM)` and `+gaussian-charges` for the other models — so a
  store query by method does not mix a solvated energy with a gas-phase one.
- **Stability analysis and second order.** The drivers decline the stability
  analysis whenever a Fock contribution is present, so an environment job
  resolves `engine.stability.mode` to `"off"` (and records it in its
  identity), `diag.stability` is absent, and a job that asks for `"check"` or
  `"follow"` is refused. The second-order solver stays available; its Hessian
  omits the environment's response, which changes the rate of convergence and
  not the converged energy (measured on water/6-31G in C-PCM: Newton steps
  from the second iteration reach the DIIS energy to `3e-14` Eh).
- **Fock builds.** Dense, direct and density-fitted builds all carry the
  term. Measured on the same job: the fitted solvation free energy is
  `4e-8` Eh from the dense one.
- **Error budget.** A solvated energy's budget names one omission — the
  cavity quadrature's error at the chosen frequency — and therefore reports
  no total. An embedded energy's budget is the field's own.
- **Density analyses.** Populations, the dipole, multipoles, cubes and molden
  are computed from the density and orbitals converged in the environment:
  they describe the polarised solute. The surface charges and the external
  charges themselves are in none of them — an electrostatic-potential cube or
  fit is of the molecule alone.
- **Plan.** `qemicore plan` adds the continuum's tables — $8K^2 + 8K\,n(n+1)/2$
  bytes for $K$ surface elements and $n$ basis functions, with $K$ counted by
  building the cavity — or the embedding's one matrix ($8n^2$), and reports
  the time as an explicit unknown (`not_yet`) that says what runs beyond the
  one field the cost model prices.

### Environment combinations that are refused

Every other combination is refused `UNSUPPORTED` in a message that names the
model (`implicit solvent (C-PCM)`, `implicit solvent (COSMO)`,
`implicit solvent (SMD)`, `point-charge embedding`, `Gaussian-charge
embedding`), before any calculation and before a run id exists, by `run`,
`plan` and the resolver in the same words: the two environments together
(their sum would not polarise the continuum by the charges); any `task.prop`
other than the energy, its derivatives and (in C-PCM or COSMO) excitations —
and a derivative with a range-separated functional or `task.step` (no other
derivative or response of either term is wired); `MP2`, `CCSD` and
`CCSD(T)`; `ROHF` (its driver takes no Fock contribution); the ECP and X2C
routes, `method.ecp` and `method.nuclei`; a `cell` or a crystal format;
`engine.interaction`; `task.counterpoise`; `task.target` and `task.budget`; a
basis-set ladder; `task.split_calibration`, `task.active_space`, `encoding`,
`spectral`, `sparsity`, `dynamics`; `task.resp_ensemble`; `task.irreps` (the
environment does not have the molecule's point group); `engine.stability`
with any mode but `"off"`; and `engine.cholesky_threshold`.

### Worked examples: water in C-PCM and in point charges

*Worked example: water in water.* The request

```json
{
  "mol": { "geom": "O 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\nH 0.000000 -0.757200 -0.469200" },
  "method": { "method": "RHF", "basis": "6-31G", "solvent": "cpcm", "dielectric": 78.39 }
}
```

run with `qemicore run -r water.json -o water.out.json --report water.md` has
run id `3fd3e2ff`, level `RHF+C-PCM/6-31G`, and reports (debug build,
2026-10-13):

| quantity | value |
|---|---:|
| `energy.total` = `energy.scf` = `solvation.energy_solvated` | `-75.9972693113` Eh |
| `solvation.energy_gas` (12 iterations) | `-75.9839744657` Eh |
| `solvation.free_energy_electrostatic` | `-0.0132948456` Eh (`-8.343` kcal/mol) |
| `solvation.reaction_field_energy` | `-0.0144381786` Eh |
| cavity (radii × 1.2, frequency 4) | 348 elements, `173.9702` Bohr², `207.6831` Bohr³ |
| `solvation.surface_charge` / `ideal_surface_charge` / `gauss_defect` | `-0.002255` / `0` / `-0.002255` e |
| `solvation.non_electrostatic` | `"excluded"` |

The same molecule embedded in three external charges,

```json
{
  "mol": { "geom": "O 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\nH 0.000000 -0.757200 -0.469200" },
  "method": { "method": "RHF", "basis": "6-31G" },
  "embedding": {
    "unit": "angstrom",
    "charges": [
      { "position": [0.0, 0.0, 3.0], "charge": -0.834 },
      { "position": [0.0, 0.757, 3.586], "charge": 0.417 },
      { "position": [0.0, -0.757, 3.586], "charge": 0.417 }
    ]
  }
}
```

has run id `1ca62d67`, level `RHF+point-charges/6-31G`, total energy
`-75.9745234919` Eh, of which `embedding.interaction` is `0.0092662168` Eh
(electrons `0.2773762192`, nuclei `-0.2681100025`), and reports a potential
of `-0.0317224592` Eh/e and a force of `(0, 0, 0.0093536055)` Eh/Bohr on the
first charge. The validation of both models is in
`crates/qemicore-solv/tests/`; what the job layer adds is held in
`tests/tests/solvation_jobs.rs` and `tests/tests/embedding_jobs.rs`.

### SMD

**SMD: `method.solvent = "smd"`.** The universal solvation model of Marenich,
Cramer and Truhlar (J. Phys. Chem. B 113, 6378 (2009)), typed from the paper
and its Supporting Information, each constant with its table or equation
(`qemicore_solv::smd`). Its bulk electrostatics are solved in IEF-PCM, the
paper's own (`method.smd_electrostatics = "iefpcm"`, the default), or in
C-PCM on request (`"cpcm"`), on spheres of SMD's intrinsic Coulomb radii,
unscaled; to them it adds the CDS term `G_CDS` from the paper's atomic and
molecular surface tensions over solvent-accessible areas (sphere radius
Bondi's plus 0.4 Å, computed by exact arc unions). The solvent is named or
described, one or the other:

- `method.smd_solvent = "water"`, or any solvent of the Minnesota Solvent
  Descriptor Database by name or alias (`"acetonitrile"`, `"DMSO"`,
  `"octanol"`): water at ε = 78.36 unless `method.dielectric` overrides it,
  every other solvent as its seven tabulated descriptors (written back as the
  table's name; `method.dielectric` beside a non-water name is refused). An
  unknown name is `UNSUPPORTED`.
- `method.smd = { dielectric, refractive_index, acidity, basicity,
  surface_tension, aromatic_carbon_fraction, halogen_fraction }` — all seven
  required, none defaulted; `surface_tension` in cal mol⁻¹ Å⁻²
  (1 dyn/cm = 1.43932). `method.dielectric` beside it is refused.

It runs `HF`, `RHF` and `UHF`, with or without a functional (RKS, UKS), for
`task.prop = "energy"` and its derivatives (see "Gradients in a continuum
beyond Hartree–Fock" below). As for C-PCM the field is converged twice, in
solvent and in the gas phase. **`energy.total` is the solvated SCF energy,
reaction field included and `G_CDS` not**; `solvation.non_electrostatic` is
`"separate"`, and `solvation.smd` carries the solvent (`water` or
`descriptors`, with the descriptors as given), the electrostatic solver and
a sentence on how it deviates from the paper's protocol, `ΔG_EP`
(`free_energy_electrostatic`, equal to the block's own), `cds`, `ΔG_S =
ΔG_EP + G_CDS` (`free_energy_solvation`, 1 mol/L in both phases), the
molecular surface tension, the total area and per atom the CDS radius, area,
surface tension and energy. `method.cavity.frequency` is read;
`method.cavity.radius_scale` is refused (the radii are SMD's). The level
reads `RHF+SMD/6-31G*` or `PBE+SMD(C-PCM)/6-31G*`. The plan admits the
IEF-PCM matrices (at most 2048 surface elements on that solver; a larger
cavity is refused at plan time with the patch to lower the frequency or
switch to `"cpcm"`).

```json
{ "mol": { "geom": "O 0.000000 0.000000 0.117300\nH 0.000000 0.757200 -0.469200\nH 0.000000 -0.757200 -0.469200" },
  "method": { "method": "RHF", "basis": "6-31G*", "solvent": "smd", "smd_solvent": "water" } }
```

A solvent other than water, by its descriptors, with C-PCM electrostatics:

```json
{ "method": { "method": "UHF", "basis": "6-31G*", "solvent": "smd",
              "smd_electrostatics": "cpcm",
              "smd": { "dielectric": 2.0, "refractive_index": 1.4, "acidity": 0.0,
                       "basicity": 0.1, "surface_tension": 38.0,
                       "aromatic_carbon_fraction": 0.5, "halogen_fraction": 0.0 } } }
```

Stated deviations from the paper: a smooth icosahedral cavity rather than
GEPOL, and no outlying-charge correction. Measured in
`crates/qemicore-solv/tests/smd.rs` (printed, not asserted) at
SMD/IEF-PCM/HF/6-31G* on typed, unoptimised geometries against the
Supporting Information's experimental free energies: H₂ 1.76 against 2.33,
H₂O −9.31 against −6.31, NH₃ −4.12 against −4.29, CH₄ 2.29 against 2.00,
CH₃OH −5.51 against −5.11, H₂S −1.57 against −0.70 kcal/mol (mean signed
error −0.73; the paper's own HF/6-31G* class mean for comparable solutes is
−1.38). Refused by name: elements outside SMD's table at plan time (unless
`method.continuum.elements = "fallback"`); a property other
than the energy and its derivatives (gradients below); SMD18 radii
(`method.smd_radii = "smd18"`) with a surface-solver or diagonal control;
an SMD control on a job that does not name SMD; and SMD as
`answer.solvation_model`, which takes C-PCM or COSMO with a dielectric
constant. Everything refused for C-PCM above is refused for SMD too.

### Gradients in a continuum beyond Hartree–Fock

**Gradients in a continuum beyond Hartree–Fock.** A Kohn–Sham gradient,
optimisation or Hessian of gradients in C-PCM, COSMO or point charges is
`qemicore_solv::gradient::run_kohn_sham`: the field converged with the sum
of the functional's and the environment's terms, the exchange–correlation
derivative on the job's grid, the environment's explicit derivative (only a
range-separated functional is refused). SMD now differentiates too
(`gradient::run` with `Environment::Smd`: the reaction field's derivative
plus the exact CDS area derivative); an SMD derivative job walks on
`E_SCF + G_CDS` and uses `environment::SMD_GRADIENT_SLICES` (20 000) area
slices for every energy and gradient it evaluates, so the energy is the
function the gradient differentiates (the energy-only default of 2000 slices
is unchanged). Water PBE/C-PCM and RHF/SMD in STO-3G: analytic against
central differences of the job's own energies to 3e-8 Eh/bohr
(`tests/tests/solvation_gradient_jobs.rs`). SMD18 radii differentiate too:
the model `smd::run_with_table` builds carries its CDS radii, and
`Smd::gradient` differentiates `G_CDS` on them
(`smd::cds_gradient_with_radii`); CH₃Br HF/STO-3G in water, analytic
against central differences of `E_SCF + G_CDS` to 1.7e-7 Eh/bohr on three
components (`tests/tests/smd18_jobs.rs`). The certificate of an SMD18 job
is `sensitivity::Model::SmdTable`: bromine's and iodine's radius parameters
are filed under the `smd18` table, every other element's under `smd`, so
they are shared by id with SMD (2009) species.

### Continuum controls

**Continuum controls: `method.continuum`.** Opt-in, each member written back
only when not its default, so a job without the block keeps its run id.
`solver = "automatic"` is the dense path to the bit below the dense ceilings
and the matrix-free Krylov solver above (to 200 000 elements, where the dense
path refused); `"krylov"` is iterative at every size; `solvation.solver`
reports its iterations, residual and first-order energy error.
`ief_diagonal = "self_field"` (SMD with IEF-PCM) takes Lange and Herbert's
self-field diagonal instead of the row sum. `elements = "fallback"` gives an
SMD energy for an element outside the table (1.2 × van der Waals Coulomb
radius, vdW + 0.4 Å CDS radius, no surface tension; `solvation.smd.fallback_atoms`),
and its gradient, optimisation and Hessian of gradients: `Smd::gradient` on the
radii the model was built with, BH₃ HF/STO-3G in water against central
differences of `E_SCF + G_CDS` to 1.4e-7 Eh/bohr on all twelve components
(`tests/tests/smd_fallback_gradient_jobs.rs`).
`outlying = "renormalise"` reports the outlying-charge correction beside the
uncorrected energy (`solvation.outlying`), never in it. `certificate`
evaluates `qemicore_solv::sensitivity::run` on the converged density —
every radius parameter's derivative and signed effect, `∂ΔG/∂ε`, and the
first-order σ under a stated heuristic (5 % per tabulated radius, 16 % per
fallback radius) — reported as `solvation.certificate` and added to the
budget as a heuristic method term only when asked (water C-PCM/STO-3G:
σ = 0.37 kcal/mol). `conductor` converges one more field in the conductor
limit on the job's cavity and reports its σ-profile (`solvation.conductor`);
with `export_cosmo` the TURBOMOLE-layout `.cosmo` text travels beside the
result (`Exports::cosmo`; `qemicore run --cosmo <file>` sets the member and
writes the file) and the job bypasses the store
(`tests/tests/solvation_certificate_jobs.rs`).

### COSMO-SAC

**COSMO-SAC: `method.continuum.conductor.cosmosac`.** On a conductor-limit
job of a neutral solute, `cosmosac = {variant ("sac2010" | "sac2002"),
parameters ("published" | "refit_rhf_631g"), temperature (298.15 K),
sigma_scale_relative (0.1), bond_tolerance (1.2), min_segment_area (0 Å²),
log_p (false), mixture {components [{name, geom?, format?}], x},
vapour_pressure (Pa), solvent_molar_volume (cm³/mol)}` (written back
resolved; at least one of `log_p` and `mixture`) runs
`qemicore_solv::cosmosac` on the job's conductor surface and on every other
component's, each converged at the job's own level and cavity: a component
without `geom` is a vendored PubChem conformer of
`data/solvation/cosmosac/logp-set.xyz` by name (water, 1-octanol, methanol,
ethanol, acetone, benzene, …), and `log_p` uses its water and 1-octanol
(Lang's wet-octanol composition and molar volumes). Component surfaces are
memoised per process by level. `solvation.conductor.cosmosac` reports each
component's area and conductor energy, the mixture's `ln γ` (combinatorial
and residual parts), `log P` with the held-out benchmark RMSE of the
constants (0.53 published, 0.46 refit, measured at RHF/6-31G on the default
cavity; `benchmark_level_matches` says whether the job ran there), and,
with an **experimental** vapour pressure, the Ben-Naim solvation free energy
`RT ln(γ∞ p_vap V_S/RT)` into the mixture (solute at `x = 0`, with
`solvent_molar_volume`) or, without one, into water. Every number carries
its level-transfer spread (σ scaled by `1 ∓ δ`), and the result a
`COSMOSAC_LEVEL_TRANSFER` warning: the published constants were fitted to
DMol3 VWN-BP/DNP surfaces, not the job's. No energy or budget term changes.
Refused: a charged solute, a range-separated functional, an empty request,
the refit with `sac2002`, a vapour pressure without a solvent at infinite
dilution (`tests/tests/cosmosac_jobs.rs`; water in methanol, with `log P`,
at HF/STO-3G on a frequency-2 cavity: 11 s in debug). The plan's cost text
names the further component fields.

### The learned SMD correction

**Learned SMD correction: `method.continuum.correction`.** `correction =
{model}` (`"freesolv-smd-rhf-631gs-water/1"`, the default and only model;
written back resolved) applies the vendored Gaussian-process residual model
of `data/solvation/delta-gp/` (`qemicore_uq::learned::residual`, trained on
FreeSolv hydration free energies, split-conformal intervals calibrated on
held-out functional-group families: held-out MAE 1.28 → 0.70 kcal/mol) to the
job's own SMD calculation: `qemicore_solv::residual_features` reads the
solvated and the gas-phase densities the job already converges (no further
field), and `solvation.corrected` reports `value` with `lower`, `upper` and
`coverage` (0.90), `applied`, `correction`, `gp_sigma`, the `domain` checks,
the 25 `features` and a calibrated method `error_term` for the corrected
solvation free energy. Outside the model's domain (an element it never saw,
a feature out of range, outside the calibration envelope) the correction is
withheld: `value` is SMD's own `ΔG_S`, with the base model's interval and an
out-of-domain status. `energy.total`, `solvation.smd` and the job's budget
are unchanged; the error term replaces SMD's method error for this quantity
only. The model is valid at its stamp only, so the job must be that stamp:
an RHF/6-31G* energy (dense or direct Fock build; the correction's default
is dense at every size, never the fitted default above 120 functions) of a neutral closed-shell solute in SMD water at ε = 78.36,
IEF-PCM, SMD's radii, cavity frequency 4, the default area slices, `solver =
"automatic"` with the default iterative settings and the row-sum diagonal,
and this engine version; anything else is refused by name, at the plan and
the run alike. Methane, ammonia and H₂S at their FreeSolv structures:
SMD 2.28, −4.20, −1.60 → corrected 2.01, −4.93, −0.91 kcal/mol (experiment
2.00, −4.29, −0.70), ±1.2 kcal/mol at 90 %; silane is out of domain (silicon
unseen) (`tests/tests/solvation_correction_jobs.rs`, under 10 s in debug).
Not offered on `pka`/`redox` answers, whose computed species take C-PCM or
COSMO, not SMD.

### Molecular SCCS

**Molecular SCCS: `method.continuum.sccs`.** The plane-wave engine's
self-consistent continuum as a molecular continuum
(`qemicore_solv::sccs::molecular`): a dielectric switched by the molecule's
all-electron density on a uniform box, a free-space generalised Poisson
solve and the quantum surface and volume terms, as a Fock contribution
(summed with the functional's for Kohn–Sham). It replaces `method.solvent`,
which is refused beside it, as is every other member of `method.continuum`.
`preset` `"water"` (the `fitg03+β` set, ε₀ = 78.3, the default) or
`"electrostatic"`; `permittivity`, `rho_min`, `rho_max`,
`surface_tension_dyn_cm`, `pressure_gpa` override it; `grid` {`spacing_bohr`
0.25, `margin_bohr` 7}; `tolerance` (1e-13 Hartree). Written back fully
resolved. RHF, UHF, RKS and UKS energies only: the field is converged in the
continuum and in the gas phase, and the `solvation` block (`model = "sccs"`)
carries `solvation.sccs` (electrostatic, cavitation, pressure–volume and
total terms, surface, volume, the solve's `poisson_error`, iterations,
polarisation and solute charge, outlying electrons, face density, the box);
the sphere-cavity fields (`radius_scale`, `frequency`, `surface_elements`)
are zero and `non_electrostatic` is `"included"`. The budget carries the
solve's estimate as a heuristic numeric term and names the box quadrature
and the model form as omitted; no parameter posterior is reported, because
none from the joint fit is vendored. Refused by name: a gradient, Hessian,
excitation or any other property; a charged solute on a grid coarser than
0.15 Bohr (the library measured an ion's switching layer as unresolved
above it); point charges beside it; a box above 2²¹ points (plan time).
What it costs is its sites: every SCF iteration evaluates the density's
potential at each point of the box where the dielectric is not vacuum, its
field at the points where the dielectric varies, and the Fock matrix's sum
over both — the potential and the field from one Hermite Coulomb table a
point (`site_potential::potentials_and_fields`), the Fock matrix from the
integrals and their analytic site derivatives together
(`weighted_field_matrix`), so that the Fock term is the exact derivative of
the grid energy (1.2e-7 relative against a five-point difference; until
2026-12-03 the field integrals were a central difference at two sites 1e-3
Bohr apart). Caffeine at B3LYP/def2-SVP on the default box (120 × 108 × 81,
367,991 points in the dielectric) on 12 threads: 632 s at
`engine.convergence = 1e-6`, 14 iterations of some 41 s, 1.55 GB resident
and 1.56 GB planned, against 11 s for C-PCM. **Ask for
`engine.convergence = 1e-6`** on a molecule of that size: at the default
1e-8 the warm-started solve's residual leaves the energy wandering by
3e-11 Hartree from the fifteenth iteration and the job ends `SCF_NO_CONV`
at sixty (measured on caffeine; unchanged by the above, and every SCCS test
of the repository asks for 1e-6).
Water in RHF/STO-3G on a 0.5 Bohr box with a 6 Bohr margin: ΔG −0.00668
Hartree (E_el −0.01029, cavitation +0.00547, pressure–volume −0.00242)
(`tests/tests/sccs_continuum_jobs.rs`, about 140 s in debug for the job
and the direct calls; the converged-grid value of the library is −5.86
kcal/mol for water in aug-cc-pVTZ against −6.06 from the plane-wave engine).

### Excitations in a continuum

**Excitations in a continuum.** An excitation job (CIS, TDA, TDHF, TDDFT)
with `method.solvent = "cpcm"` or `"cosmo"` converges its ground state in
the static continuum and runs `qemicore_dft::tddft::solvent::run` with the
optical (`ε∞ = method.optical_dielectric`, or the named solvent's `n²`) and
static responses of `qemicore_solv::nonequilibrium`. Each state's `energy`
is the zeroth-order one (frozen ground-state field); `states[].solvent`
carries `Q∞`, `Qs`, the ptSS/cLR absorption, equilibrium and emission
energies, the reorganisation energy and the matched linear-response energy
(`task.excitations.solvent_kernel`: `nonequilibrium` default, `equilibrium`,
`none`); `states[].budget` the residuals and the |ptSS − LR| heuristic. The
difference density is the unrelaxed one. SMD, charges and EOM-CCSD in a
continuum are refused (`tests/tests/solvated_excitation_jobs.rs`).

## Anharmonic vibrations

**Anharmonic vibrations: `task.prop = "anharmonic"`**
(`qemicore_opt::anharmonic`, wired in
`crates/qemicore-workflow/src/anharmonic.rs`). At the geometry given, which
must be stationary (largest gradient component under `4.5e-4` Eh/bohr,
checked on one gradient before anything else; the job does not optimise):
the finite-difference Hessian of a `frequencies` job, then the quartic force
field by differences of the **analytic** gradient along its normal modes —
`2M² + 2M + 1` gradients for `M` modes, evaluated one after another — then
VPT2, the Watson Hamiltonian's ground-state VSCF and the VCI in its modals,
and the qubit cost of that same Hamiltonian. Controls, all resolved and
written back, in `engine.anharmonic`: `step` (0.05, dimensionless normal
coordinate), `levels` (8 per mode), `vci.{max_total_quanta (4),
max_excited_modes, states (8)}`, `resonance_threshold` (1 cm⁻¹), `encoding`
(`unary`, `binary`, `both`). The `anharmonic` block carries the force
field's diagnostics and constants (every unique non-zero one up to 512 of an
order; above that the 512 of largest magnitude, with the counts of all), what
the Hamiltonian omits in the methods' own words (Coriolis coupling, Watson
pseudopotential, four-mode quartics, terms beyond quartic), the VPT2 `x_ij`,
fundamentals, zero-point energy and resonances, the VSCF energy, the VCI
states with their leading configurations and the convergence sequence, and a
`bosonic` sub-block — qubits, Pauli terms, one-norm in cm⁻¹ and rotations per
Trotter step for each encoding, marked `constructed` or `upper_bound` —
which is a count for the vibrational problem and shares nothing with the
electronic `resource` block. Refused by name: a level with no analytic
gradient (MP2, coupled cluster, multireference, fitted ROHF) and `task.step`
— the force field would be finite differences of finite differences — linear
polyatomics, exactly degenerate modes, more than 64 modes, basis-set ladders,
and the cell, retained-interaction, ECP and X2C routes. No `freq` or `thermo`
block is written; vibronic (Duschinsky/Franck–Condon) factors between two
ground states are the `[vibronic]` graph template
([Workflow graphs, reaction networks and the barrier workflow: `graph`](04-commands.md#workflow-graphs-reaction-networks-and-the-barrier-workflow-graph)),
not a property of this job.

### Resonances and four-mode quartics

*Resonances and four-mode quartics.* Two further controls of
`engine.anharmonic`, each absent unless asked:

- `gvpt2 = { treatment, max_detuning, two_level_threshold }` runs
  second-order perturbation theory with its Fermi resonances treated
  (`qemicore_opt::anharmonic::gvpt2`) and reports it as `anharmonic.gvpt2`
  beside plain `anharmonic.vpt2`: the candidates inside the detuning window
  (`|ω_i + ω_j − ω_k|` up to `max_detuning`, default 200 cm⁻¹) with their
  coupling, detuning and two-level error `|W⁴/Δ³|`; those above
  `two_level_threshold` (default 1 cm⁻¹) are treated by `flag`ging,
  `deperturbed` constants, or `variational` polyads of up to 64 states (the
  default), and every fundamental is listed with its polyad and weights.
  Flag-only output equals VPT2 to the bit. Darling–Dennison resonances and
  second-order polyad couplings are treated by `engine.anharmonic.resonances`
  (see "Anharmonic intensities, resonances, partitions and hybrid levels" in
  [the manual's index](../qemicore-manual.md)). When asked, every member is written back into the canonical document.
- `four_mode_quartic = true` also determines the quartic constants with four
  distinct indices, from `8·C(M,3)` further gradients, for at most 12 modes;
  written into the canonical document only when true. Without it they remain
  on the result's omitted list.

The two together, on a job whose `mol.geom` is already a minimum of its level
(the stationarity check above still applies):

```json
{ "task": { "prop": "anharmonic" },
  "engine": { "anharmonic": { "four_mode_quartic": true,
                              "gvpt2": { "treatment": "deperturbed",
                                         "max_detuning": 150.0 } } } }
```

## Answers: rates, equilibria, pKa and redox potentials

**Answers, not energies: `task.prop = "rate"`, `"equilibrium"`, `"pka"`,
`"redox"`** (`qemicore_opt::answers`, `qemicore_uq::propagate`, wired in
`crates/qemicore-workflow/src/answers.rs`). An answer job is post-processing:
it runs no electronic structure and reads no store. Its top-level `answer`
block carries one record per species — `label`, `temperature`, exactly one of
`pressure` (Pa) and `molarity` (mol/L), `electronic_energy`,
`zero_point_energy`, `enthalpy_correction`, `gibbs_correction`, `entropy`,
optional `symmetry_number`, the error `terms` on its free energy and any
`omitted` contributions — so the run id is a hash of the numbers the answer
was computed from. `qemicore answer-species --db <store> --run <id> --label
<name> [--role <role>] [--coefficient <n>]` prints a record filled from a
stored `frequencies` result (its run id kept as provenance); a run id the
store does not hold is `INVALID_INPUT` naming it. `mol.geom` must be empty
and `method`/`engine` unset: everything an answer job does not read is
refused by name.

### The four answers

- **`rate`**: species of role `reactant`, `saddle` (with
  `imaginary_wavenumber`, cm⁻¹, negative) and optionally `product`;
  `answer.molecularity` (1, 2 or 3, and equal to the reactant records);
  `answer.tunnelling` = `none` (default), `wigner` or `eckart` (needs the
  products); optional `answer.path_degeneracy`. Reports `k` (s⁻¹;
  L mol⁻¹ s⁻¹ with cm³ molecule⁻¹ s⁻¹ beside it; or, termolecular,
  L² mol⁻² s⁻¹ with the standard-state factor `(c°)⁻²`), ΔG‡, ΔH‡, ΔS‡,
  the barriers, κ and the Arrhenius `E_a` and `A` (`E_a = ΔH‡ + 3RT` for a
  termolecular gas-phase rate).
- **`equilibrium`**: each species with a non-zero `coefficient`; reports `K`,
  `K_c`, `K_p` when every species is a gas, ΔH°, ΔS° and the van 't Hoff
  slope. Species may be computed from structures (below).
- **`pka`**: `acid` and `base`, each with a `solvation` free energy
  (`convention` = `fixed_concentration`, or `gas_to_solution` with `pressure`
  and `molarity`), and either `answer.proton` (its gas-phase `pressure` and
  its solvation free energy; no default for either) or `answer.reference_pka`
  with `reference_acid` and `reference_base`.
- **`redox`**: `oxidized` and `reduced` with solvation, `answer.electrons`,
  `answer.electron_convention` (`ion`, `boltzmann`, `fermi-dirac`) and
  `answer.reference_electrode` (label, absolute potential in volts, the
  convention it was derived under); all required.

### Intervals, shared error sources and targets

The interval is the inputs' error terms carried *through the relation*:
exactly for the linear ones (pKa, potential), by the interval's endpoints for
a rate and an equilibrium constant — so those intervals are asymmetric, and
±1 kcal/mol on a barrier is a factor of 5.41 either way at 298.15 K. Terms
that carry one id are one source, on whatever species: a term's id is the one
given, else the species' own, unless its kind is listed in
`answer.error_sharing`, when every species' term of that kind is one source
and cancels or adds as the relation dictates. The result's `answer` block
states the value with both sides of its interval and its units, the weakest
confidence basis among the inputs, the route, the standard state, the
governing free energy, every source's share with the dominant one named, and
the relation's parts; `energy` is `null` and `unc` is the budget of the
governing free energy. `task.target` is read in the answer's units (`"factor
of 2 in k(298.15 K)"`, `"0.5 pKa"`, `"30 mV"`): the result says whether the
supplied budget meets it and how far each source must come down
(`answer.target`, warning `ANSWER_TARGET_NOT_MET`); nothing is recomputed,
and a target in another answer's units is `INVALID_INPUT`. A temperature
named in the target is accepted within 0.5 K of the answer's —
`"factor of 2 in k(298 K)"` resolves against a 298.15 K rate — and
`answer.target.temperature_match` says so; further away it is refused.
`answer.target.contract` sets the tolerance against the accuracy contract's
ladder: every rung, cheapest first, as one heuristic method source on the
governing free energy (the energy equivalent of a pKa or potential, so the
reference values count) replacing the species' own method terms, the other
sources kept, with the verdict `met` (the cheapest rung that meets it),
`not_met` (with the term that stops the climb) or `incomplete` (an omission
in the budget). For a potential or a relative pKa the target is assessed on
the answer's energy equivalent with the reference electrode's (or reference
acid's) literature range counted in it, and `answer.target.dominant` names
the dominant source, met or not — so a redox job whose species carry no
error and whose electrode is the named SHE reference below misses ±100 mV on
the electrode alone and meets ±200 mV. Without `answer.climb` (below) the
species are not re-run at the rung the verdict names.

### Species from structures

*Species from structures* (`pka`, `redox`, `equilibrium`). `answer.computed[]`
gives a species as `label`, `role` (pKa and redox) or a non-zero integer
`coefficient` (equilibrium, negative for a reactant), `mol`, `method`,
optional `engine` (not `engine.thermo`), `temperature` (default 298.15 K)
and `pressure` (default 101325 Pa). On a `pka` or `redox` job
`answer.solvation_model` (`solvent` = `cpcm` or `cosmo`, `dielectric`,
optional `cavity` and `continuum`; SMD is refused here) is then required; on an
`equilibrium` job it is refused, the species being gas-phase. Each entry
runs an `optimize` job, a `frequencies` job at the optimised structure and,
for pKa and redox, a continuum `energy` job there, as ordinary jobs whose run
ids are on the result (`answer.species[].computed`); its solvation free
energy is the single point's `energy_solvated − energy_gas` at fixed
concentration, and the cycle brings each species from its gas pressure to
1 mol/L (`RT ln 24.46` from one atmosphere at 298.15 K). The answer equals
the same relation over records filled by hand from those jobs, to the bit.
The continuum model's error, the non-electrostatic terms and (at a pinned SCF
level) the method error are named omissions, so such an answer has no
interval until they are estimated. A `rate` with computed species is refused:
its saddle would need a saddle search this route does not run.

### Certified solvation in an answer

*Certified solvation in an answer.* `answer.solvation_model.continuum`
takes `method.continuum`'s controls for every species' single point. With
`certificate`, each species' radius parameters replace the certificate's
summed term in its solvation free energy as signed sources (`terms[].effect`,
the parameter's `∂ΔG/∂p · σ_p`) under the parameter's own id
(`solvation/vdw-x1.2/radius/N`), which species computed with the same model
share: a radius common to acid and base enters the pKa once, with the
difference of their effects, so it cancels as far as their sensitivities
agree. Distinct parameters are independent — set `answer.combination =
"quadrature"` (HCN → CN⁻, RHF/STO-3G, C-PCM: the C and N radii contribute
1.15 and 0.99 pKa units). Each species' `computed.certificate_sigma` is its
own σ.

### Explicit solvation shells

*Explicit solvation shells: `answer.computed[i].explicit_shell`.* On a
`pka` or `redox` job, a species with `explicit_shell = {max_waters (2, at
most 3), candidates (1), seed (0), cycle ("midpoint" | "monomer" |
"cluster"), extrapolation ("last_increment" | "geometric"), ensemble
("lowest" | "boltzmann"), solvent_molarity (55.34)}` (written back
resolved) takes its solvation free energy from the cluster–continuum cycles
(`qemicore_opt::cluster_continuum`): the solute, one water, the clusters
`A·Wₙ` placed in the SCF electrostatic potential of the solute (its
continuum single point's field reconverged, nuclei less
`qemicore_ints::esp::electron_potential`) and (for
`n ≥ 2`) the water clusters `Wₙ` each run `optimize`, `frequencies` and
`energy` in the answer's continuum — a solution-phase geometry protocol, the
record's gas-phase energy the single point's at that geometry — and the
cycles' estimate, with their model-form and `n`-convergence terms, becomes
the species' solvation free energy (`computed.cluster_continuum`). Water
and its clusters are computed once per job and level. A candidate that does
not reach a minimum is dropped with a warning. Refused on an equilibrium and
with `answer.climb` (`tests/tests/cluster_continuum_jobs.rs`; F⁻ with one
water at RHF/STO-3G: 50 s in debug).

### Climbing the species

*Climbing the species: `answer.climb = true`.* With `task.target` set and
every species in `answer.computed`, an answer whose target the first
evaluation does not meet under the contract is climbed under the
**one-level rule**: one level of the ladder is chosen for the whole
relation, every species' energy is re-run at it, and that level's claim on
a relative energy is taken **once**.

The claim is a measured interval of reaction energies at one level — the
benchmark's hydrogenation energies, up to ten molecules a reaction — so the
cancellation between species is already in it. Two things follow. The
tolerance is not split: each species' single point carries `task.target =
T`, the relation's own tolerance, not a share of it. And the species are
not left to choose their own levels: each single point carries `task.level`
([The accuracy contract](21-accuracy-contract.md#a-named-level-tasklevel)), so one relation never mixes levels, where nothing
cancels.

The level is the cheapest, by the summed cost prediction, that every
species is eligible for and whose claim — the widest over the species' spin
classes — is within `T`. The record takes the single point's energy, terms
and omissions, the thermal corrections staying the frequencies job's, and
the relation is evaluated again. The target is **met under the contract**
when every species ran at that one level and the claim plus `Σ|ν_i| ×` each
run's own terms is within `T`. When the runs' own terms push it past, every
species is re-run together at the next level that would hold, and
`answer.climb.abandoned` names the levels left; when there is none, the
answer at the last level stands, marked not met. `answer.climb` carries the
rule, the level, the verdict before and after (`level`, or `levels` when a
relation's species ran at more than one) and each species' run.

Until 2026-11-29 the tolerance was split `T/Σ|ν_i|` between the species and
each was handed to the job-level contract alone. That bounded the error by
the triangle inequality with no cancellation assumed, which asked of each
species what was only ever measured of their difference: a four-species
relation could not be met below four times the narrowest claim, and its
species could land on different levels. Measured on 76 reaction energies of
two sets that are not vendored (2026-11-27, a harness outside the tree):
with every species at one level the claimed intervals held for 71 to 75 of
76; with levels left to each species, between 28 and 41 of the 76
reactions mixed levels and the errors reached hundreds of kcal/mol. A
network's climb follows the same rule, with targets that share a species
run at one level together ([Workflow graphs, reaction networks and the barrier workflow: `graph`](04-commands.md#workflow-graphs-reaction-networks-and-the-barrier-workflow-graph)).

What the claim does not cover is said on each species' result and is not
changed by the rule: the benchmark's reactions are between closed-shell
main-group molecules at fixed geometries, so a barrier, a free energy in
solution, or a reaction of radicals at a level measured on closed shells is
outside it. The climbed equilibrium equals one assembled by hand from
hand-run optimisation, frequency and single-point jobs with the level
named, to the bit (`tests/tests/answer_solvation_jobs.rs`). Refused at the
door: no `task.target`; supplied records, alone or beside computed species;
and pKa and redox, because C-PCM and COSMO are refused with the contract's
correlated rungs — in the continuum's own words, with no fallback. When no
level claims the tolerance for every species, each is named with that
refusal and the narrowest claim there is, and the first answer stands; a
species whose single point is refused or fails is named, and the answer is
the first pass's or, when a level had been run in full, that level's.
Absent or `false`, nothing is re-run and the run id is unchanged; the
single points are run, not looked up in a store.

```json
{ "mol": { "geom": "" },
  "task": { "prop": "equilibrium", "target": "factor of 10 in K" },
  "answer": {
    "climb": true,
    "computed": [
      { "label": "H2",  "coefficient": -1, "mol": { "geom": "H 0 0 0\nH 0 0 0.74" },
        "method": { "method": "RHF", "basis": "STO-3G" } },
      { "label": "Li2", "coefficient": -1, "mol": { "geom": "Li 0 0 0\nLi 0 0 2.70" },
        "method": { "method": "RHF", "basis": "STO-3G" } },
      { "label": "LiH", "coefficient": 2,  "mol": { "geom": "Li 0 0 0\nH 0 0 1.51" },
        "method": { "method": "RHF", "basis": "STO-3G" } }
    ] } }
```

### Named references

*Named references.* `answer.proton_reference = "tissandier1998"`: the
proton's solvation free energy −265.9 kcal/mol, 1 M → 1 M (Tissandier et al.,
J. Phys. Chem. A 102, 7787 (1998), adopted by Kelly, Cramer and Truhlar, J.
Phys. Chem. B 110, 16066 (2006)), with their stated uncertainty of no less
than 2 kcal/mol as a ±2 kcal/mol term. `answer.electrode_reference =
"she-kelly2006"`: the hydrogen electrode at 4.28 V absolute (Kelly et al.
2006, electron by Boltzmann statistics), term −0.087 V (the proton's
2 kcal/mol over F) / +0.16 V (to the 4.44 V real potential, Trasatti, Pure
Appl. Chem. 58, 955 (1986)). Each is written out as `proton` or
`reference_electrode` in the canonical document and refused beside it.

### Uncertainty of the transmission coefficient

*κ's uncertainty.* `imaginary_wavenumber_terms` on the saddle (cm⁻¹) are
carried into the Wigner or Eckart κ by re-evaluating it at each end, as a
source on `ΔG‡ − k_BT ln κ`. For Eckart tunnelling every error term on a
record that fixes the forward or reverse barrier is carried the same way
(`qemicore_opt::answers::transmission`): each source moves ΔG‡ and both
Eckart barriers together and becomes one source on `ΔG‡ − k_BT ln κ`,
re-evaluated exactly at both ends; a source along which that effective
barrier is not monotone is refused. The result then carries
`answer.rate.kappa_interval` and the forward and reverse barrier intervals.
On a saddle term κ partly offsets the exponential, so the carried interval
is narrower than one with κ held fixed. The interaction of two sources inside
κ is not represented, and every free-energy source is read as an
electronic-energy error. With nothing to carry, κ is held fixed and
`answer.rate.transmission_uncertainty` says so (a `frequencies` job reports
no wavenumber error, so a record filled from one carries none); such a job
keeps the bits it had.

### Limits of the answer jobs

Limits: molecularity one to three; rates with computed species are refused;
the climb is offered for computed equilibria only; computed species and
their single points run uncached; no published rate is reproduced; no
certified bound.

## Exports

Files a job can write beside its result: the active-space Hamiltonian, the
property operators over the same orbitals, and a formatted checkpoint.

### The active-space Hamiltonian as an FCIDUMP

**Exporting the active-space Hamiltonian (`task.fcidump`, `run --fcidump`).**
A multireference job, and a dense closed-shell `task.prop = "resource"`
estimate with `task.active_space`, can write the Hamiltonian it used as an
FCIDUMP — the file `qemicore circuit`, `prepare`, `estimate` and `solve` take
as `--hamiltonian` ([Quantum documents](04-commands.md#quantum-documents)).
For CASSCF, NEVPT2 and CASPT2 the file is in the optimised CASSCF orbitals
(the two perturbation theories write the same bytes as the CASSCF job on that
space); for SCI and for a resource estimate it is in the reference's own
orbitals. The convention: `NORB` is the active orbital count, `NELEC` the
active electrons, `MS2 = N_α − N_β` of the sector, `ISYM = 1` with no
`ORBSYM`, and the `0 0 0 0` record is the folded core's electronic energy
**plus the nuclear repulsion** — so the lowest eigenvalue of the file in its
sector is a total energy, the job's own for a CASSCF job. The chain, as typed
(`casscf.json` here is a CASSCF(2,2) job on H₂ in STO-3G, the case
`cli/qemicore-cli/tests/fcidump.rs` runs):

```sh
qemicore run -r casscf.json -o casscf.out.json --fcidump h2.fcidump
qemicore prepare --hamiltonian h2.fcidump --state ci --source casci \
                 --write-state state.json --output prepare.json
qemicore solve --hamiltonian h2.fcidump --state-file state.json \
               --method krylov --dimension 2 --step 0.7 --output solve.json
```

`prepare.json`'s `data.state.source.energy` is `casscf.out.json`'s
`energy.total` to `1e-10` Eh, and `solve.json`'s `data.solution.energy` to
`1e-8` (that test; `tests/tests/fcidump_export.rs` holds the same for water,
for an open shell and for a resource estimate's dump). Like `task.molden`, the request is part of
the run id and the path is not; a document that sets `task.fcidump` without
the flag is `INVALID_INPUT` on `--fcidump`; an export job bypasses the result
store and cannot be cache-audited; and a job with no active-space Hamiltonian
— any other method, a resource estimate over every orbital or with
`engine.cholesky_threshold`, an ECP, X2C, retained-interaction or periodic job
— is refused `UNSUPPORTED` naming `task.fcidump`.

### Property operators

**Exporting property operators (`task.operators`, `run --operators`).** The
same jobs write, beside the dump, the document `qemicore.active-operators/1`
of `qemicore_props::operators`: each property as one observable over the
active orbitals of that dump, with the frozen core's expectation and the
nuclear term in its `constant`. `task.operators = {"families": [...],
"origin": [x, y, z], "units": "atomic" | "debye"}` names the families — any
of `electrons`, `spin_z`, `dipole`, `quadrupole`, `mulliken`, `lowdin`; the
last two give a population, a charge and a spin population per atom — the
origin of the moments in bohr (absent: the centre of nuclear charge) and
their units. `--operators <file>` names the file and, for a document with no
block, asks for `electrons`, `spin_z`, `dipole`, `mulliken` and `lowdin`,
written into the request before it is hashed. The file records the hash of
the orbitals it is written in and the hash of the FCIDUMP text of the same
job; `qemicore estimate --properties` refuses a file that records none, so
**the export requires `task.fcidump`** and is refused `UNSUPPORTED`
("task.operators without task.fcidump") without it. It is refused by name on
a periodic, retained-interaction, ECP, X2C or environment (solvent or point
charge) job and on a `UHF` reference: the operators are written for one set
of restricted, all-electron, non-relativistic spatial orbitals. For a CASSCF,
NEVPT2 or CASPT2 job the orbitals are the optimised ones, as the dump's are.
`tests/tests/property_readout_jobs.rs` holds the chain: for water/STO-3G
CASSCF(4,4) the exact readout of the exported operators on the CASCI state
of the exported dump is the dipole and the Mulliken and Löwdin charges of the
CASSCF density, built in the test from a direct `casscf::run` (frozen core
plus natural orbitals) and the classical property modules, to `2e-7`.

### A formatted checkpoint

**Exporting a formatted checkpoint (`task.fchk`, `run --fchk`).** A
single-point energy of an all-electron `HF`, `RHF` or `UHF` job, with or
without a functional, writes its orbitals as a Gaussian formatted checkpoint
file through `qemicore_interop::fchk`: atoms and coordinates in bohr, charge,
multiplicity, the basis, the total energy, and orbital energies and
coefficients — one alpha block for a restricted closed shell, alpha and beta
for an unrestricted reference. Shells and coefficients cross into the
format's own function order and signs by that module's `shell_from_native`
and `function_map`; `tests/tests/fchk_export_jobs.rs` rebuilds the basis from
the text of a written file and holds $C^\mathsf{T} S C = 1$ in it to `5e-7`
for Cartesian `d` shells (6-31G*) and pure ones (cc-pVDZ), restricted and
unrestricted. Refused `UNSUPPORTED` naming `task.fchk`: ROHF, every correlated
or multireference method, any property but the energy, a basis-set ladder, an
accuracy contract, and periodic, retained-interaction, ECP and X2C jobs. A
basis with a `g` shell is refused before the SCF in the writer's own words.
The total SCF density is not written (the writer has no entry for it), and no
file was compared with one Gaussian wrote.

## Properties reported

`task.prop` is one of the properties `qemicore capabilities` lists (energy,
gradient, polarizability, hyperpolarizability, optimize, saddle, frequencies,
irc, neb, resource, dynamics, excitations, anharmonic; the cell properties
bands, dos, downfold, phonons, dielectric; the answers rate, equilibrium, pka,
redox; and dipole, qdet, crossover, dmft, nmr, hyperfine, gshift, soc, gw and
md); anything else is `UNSUPPORTED`. `task.target` engages the accuracy contract, which picks
the cheapest ladder level whose calibrated error meets it, and `task.budget`
caps that choice by predicted wall time ([Running a job](03-running.md).x below, and the `TARGET_UNREACHABLE`
row of the error table).

What a successful run reports:

| Quantity | Where in `result.json` | Availability |
|---|---|---|
| Total energy (Ha) | `energy.total` | always |
| SCF energy | `energy.scf` | always; the reference energy when a correlated method ran |
| Nuclear repulsion | `energy.nuclear` | always |
| Correlation energy | `energy.correlation` | MP2 jobs, CCSD and CCSD(T) jobs (the total correlation energy of the method requested), and extrapolated jobs whose ladder carried one |
| HOMO / LUMO (Ha) | `diag.homo`, `diag.lumo` | when the orbital space contains them |
| Iterations, residual, converged | `diag.*` | always |
| $\langle S^2\rangle$ and its pure-state value | `diag.s_squared`, `diag.s_squared_exact` | UHF and ROHF only |
| What stability analysis computed | `diag.stability` | when it ran: not for a job with a functional, and not when switched off |
| Error budget | `unc` | always; the terms depend on what ran ([The output format (`result.json`)](03-running.md#the-output-format-resultjson)) |
| Molecular formula | `formula` | always |
| Level, rationale, contract accounting | `plan` | always; `plan.contract` when `task.target` asked |
| Mulliken and Löwdin charges | `props.mulliken`, `props.lowdin` | every converged job |
| Spin populations | `props.spin` | open-shell references |
| Dipole, traceless quadrupole, octupole and hexadecapole | `props.dipole`, `props.quadrupole`, `props.octupole`, `props.hexadecapole` | converged all-electron density diagnostics, about the centre of nuclear charge; omitted if unavailable |
| Static polarizability | `polarizability` | Six field SCFs by default; native HF/RKS/UKS coupled response via `engine.response = "analytic"` |
| Static first hyperpolarizability | `hyperpolarizability` | `task.prop = "hyperpolarizability"`; 19 native SCF dipoles, finite field only |
| Charges fitted to the electrostatic potential | `props.esp` | when `task.charges` asked |
| Cube files (density, orbitals, potential) | written to `--cube-dir` | when `task.cubes` asked |
| The wavefunction, molden format | written to `--molden` | when `task.molden` or the flag asked |
| Localized occupied orbitals | `props.localized` | when `task.localize` asked |
| Nuclear gradient | `gradient` | gradient, optimize, saddle, frequencies, irc and neb jobs |
| Correlation detail | `correlation` | MP2 jobs: frozen core, spin components, smallest denominator, the frozen-natural-orbital block; `no_pairs: true`, written only when set, when there was no pair of electrons to correlate (every occupied orbital frozen, or one active electron), in which case the denominator belongs to no pair and `MP2_SMALL_GAP` is not raised |
| Second-order variant | `correlation.variant`, `correlation.double_hybrid` | `SCS-MP2`, `SOS-MP2`, `kappa-MP2`, `sigma2-MP2` and double-hybrid jobs: the variant's `name`, coefficients, strength and (regularised) `conventional` components; for a double hybrid every term of the energy, the coefficients, the frozen core and the conventions of the published parameters. Absent from a conventional MP2 result |
| Coupled-cluster detail | `coupled_cluster` | CCSD and CCSD(T) jobs, which carry no `correlation` block: `method`, `frozen_core`, `active_occupied`, `virtuals`, `mp2_correlation` (absent unless the reference is canonical Hartree–Fock, and on every PNO job), `ccsd_correlation`, `triples_correction` (CCSD(T) only), `t1_diagnostic` and `t1_threshold`, `iterations`, `residual_norm`, `reference_energy_deviation` (the reference determinant's energy recomputed by the coupled-cluster code against the SCF's; above `1e-6` Eh the job fails `INTERNAL`), `largest_singles` and `largest_doubles` (zero-based orbital indices in energy order). Sub-blocks, each present only on the job that asks for it and described in [The method table](#the-method-table): `open_shell` (UHF and ROHF references), `factorization` (fitted and Cholesky routes), `frozen_natural` (`method.fno_threshold`, with `auxiliary` for `method.naf_threshold`), `focal_point` (`method.focal_point`), `pno` (the PNO methods, with `pno.extrapolation` for `method.pno.extrapolation`). Absent, key and all, from every other result |
| Multireference detail | `multireference` | CASSCF, NEVPT2, CASPT2 and SCI jobs, which carry no `correlation` block: `method`; `reported` (which energy `energy.total` is: `"CASSCF"`, `"SC-NEVPT2"`, `"PC-NEVPT2"`, `"uncontracted NEVPT2"`, `"CASPT2"`, `"CASPT2 (real shift 0.3)"`, `"SCI E_var + E_PT2"`); `space` (`electrons`, `orbitals`, `core_orbitals`, `frozen_core`, `selection` — the rule, or `"full"` for an SCI with no `task.active_space` — and the sector `alpha`, `beta`); `spin_squared_expected`; `reference_energy_deviation` (above `1e-6` Eh the job fails `INTERNAL`); `casscf` (absent for SCI: `energy_total` and its three components `energy_core`, `energy_active`, `energy_nuclear`, `iterations`, `gradient_norm`, `lowest_curvature`, `rotations`, `natural_occupations`, `spin_squared`, up to five `leading_determinants` as `{occupation, coefficient}`, one character per active orbital: `2`, `a`, `b`, `0`); `baseline` (NEVPT2 and CASPT2: CASSCF first, then each theory evaluated — `method`, `total`, `correction`, and per theory the eight `classes`, `smallest_denominator`, `reference_weight`); `perturbation` (`contraction` for NEVPT2; `shift` `{kind, value}`, `ipea_shift` (zero unless the job named one), `regularizer` `{kind, value}` and, with a shift or a regulariser, `uncorrected` `{correction, total}` for CASPT2; `small_denominator_threshold`; CASPT2's `small_denominators`); `pdft` (MC-PDFT: `functional`, `on_top`, `lambda`, `grid`, `not_estimated`, and per state `energy`, `excitation_energy`, `energy_pdft`, `energy_casscf`, `on_top_energy`, `classical_energy`, `grid_electrons`); `selected_ci` (SCI: `criterion`, `epsilon1`, `epsilon2`, `energy_variational`, `energy_pt2`, `energy_total`, `dimensions` per selection iteration, `sector_dimension`, `complete`, `external_determinants`, `smallest_denominator`, `spin_squared`, `natural_occupations`, `residual_norm`, `states_below`, `leading_determinants`). Opt-in blocks, each described with its member in [MP2, integral factorization and active spaces](17-correlation.md#mp2-integral-factorization-and-active-spaces): `perturbation.multistate` (multi-state CASPT2), `casscf.selected` (CASSCF on a selected wavefunction), `uno` (the UHF natural-orbital rule), and the selected-CI options' additions to `selected_ci`. Every energy in it is a total energy with the nuclear repulsion included, except `correction`, `energy_pt2` and the two electronic components. Absent, key and all, from every other result |
| The active-space Hamiltonian, FCIDUMP | written to `--fcidump` | when `task.fcidump` or the flag asked: multireference jobs and dense closed-shell resource estimates with `task.active_space` |
| Property operators over the active orbitals | written to `--operators` | when `task.operators` or the flag asked, on a job that also writes the FCIDUMP; `qemicore.active-operators/1`, with the orbital hash and the hash of that FCIDUMP |
| The orbitals as a formatted checkpoint | written to `--fchk` | when `task.fchk` or the flag asked: single-point HF, RHF and UHF jobs, with or without a functional |
| Implicit-solvent detail | `solvation` | jobs with `method.solvent`: `model`, `dielectric`, `screening_factor`, `radius_scale`, `frequency`, `surface_elements`, `cavity_area`, `cavity_volume`, `energy_reported` (`"solvated"`), `energy_solvated`, `energy_gas`, `gas_iterations`, `gas_residual`, `free_energy_electrostatic`, `reaction_field_energy`, `surface_charge`, `ideal_surface_charge`, `gauss_defect`, `non_electrostatic` (`"excluded"`; `"separate"` for SMD; `"included"` for SCCS); Bohr, Hartree, elementary charges. With `method.continuum.sccs`, `sccs`: `preset`, `rho_min`, `rho_max`, `surface_tension_dyn_cm`, `pressure_gpa`, `electrostatic`, `cavitation`, `pressure_volume`, `total`, `surface`, `volume`, `poisson_error`, `iterations`, `converged`, `polarisation_charge`, `solute_charge`, `outlying_electrons`, `face_density`, `spacing`, `margin`, `dims`, `sites`. SMD adds `smd`: `solvent`, `descriptors`, `electrostatics`, `deviation`, `free_energy_electrostatic`, `cds`, `free_energy_solvation`, `molecular_surface_tension`, `total_area`, `area_slices` and per atom `z`, `radius`, `area`, `surface_tension`, `energy` (Å, cal mol⁻¹ Å⁻² and Hartree, as the paper writes them). With `method.continuum.correction`, `corrected`: `model`, `model_hash`, `base`, `value`, `lower`, `upper`, `coverage`, `applied`, `correction`, `gp_sigma`, `domain` {`in_domain`, `unseen_elements`, `out_of_range`, `variance_fraction`, `threshold`, `reasons`}, `error_term`, `features` (Hartree) |
| Point-charge embedding detail | `embedding` | jobs with an `embedding` block: `schema`, `charges` (count), `total_charge`, `electronic`, `nuclear`, `interaction`, `charge_self_energy` (`"excluded"`), and per charge `potential`, `field`, `forces_on_charges`; Bohr, Hartree, elementary charges. A gradient job in charges adds `gradient.charges` |
| Dispersion correction | `dispersion` | jobs with `method.dispersion`: `model`, `parameters_label`, `parameters`, `energy`, `two_body`, `three_body`, `coordination_numbers`, `charges` and `total_charge` (D4), `data` (file and BLAKE3 hash), `gradient_added` |
| Mean-field route detail | `diag.mean_field` | SCAN, r²SCAN-family, ωB97M-V, seminumerical-exchange and density-screened jobs: the grid that ran, the range separation and VV10 terms, the exchange grid change, the screening ledger; density-corrected jobs (`method.density = "hf"`): `density_corrected` with `functional`, `exact_exchange_fraction`, `energy_hf`, `energy_on_hf_density`, `xc_energy`, `exact_exchange_energy`, `grid`, `grid_electrons` and, when asked, `sensitivity` (`energy_lda`, `energy_on_lda_density`, `sensitivity_hartree`, `sensitivity_kcal_per_mol`, `cutoff_kcal_per_mol`, `sensitive`); certify-mode jobs (`engine.certify`): `certify` with `eigenvalues`, `converged`, `minimum`, `gradient_norm`, `linearized_error`, `solutions` (`energy`, `s_squared`, `iterations`, `start`), `distinct`, `follows`, `multi_start`, `failed_starts`; RI-J + COSX jobs (`engine.cosx`): `rijcosx` with `kernel`, `coulomb`, `auxiliary`, `exact_exchange`, `iterations_level`, `iterations_points`, `final_level`, `statement` and, with a schedule, `schedule` (`points_iterations`, `points_final`, `energy_iterations`, `energy_final`, `exchange_iterations`, `exchange_final`, `change`, `matrix_change`); split Coulomb jobs (`engine.coulomb = "split"`): `coulomb`; Lebedev-scheme jobs (`engine.grid_scheme = "lebedev"`): the scheme on `xc_grid` |
| Quantum-embedding detail | `fragmentation` | jobs with a `fragmentation` block: `scheme`, `solver`, `low_level`, `reference_energy`, `embedding_error_basis`, and one of `dmet` (energy, chemical potential, per-fragment orbitals, bath, electrons and energies), `sie` (the systematically improvable embedding: threshold, reference and correlation energies, and per fragment the bath, the natural orbitals added, the cluster and its share), `projection` (energy, infinite-shift estimate, level-shift correction, low-level terms, orbital split), `region` (the resource job's region and every enlargement step) |
| Density fitting, Cholesky | `fitting`, `factorization` | when those builds ran; `fitting.generated` on a job with a generated fitting set (`engine.auxiliary = "auto"` and its presets) |
| Direct RPA and σ-functionals | `rpa` | `RPA` jobs: `functional`, `reference`, `exchange_energy`, `exchange_source`, `rpa_correlation`, `sigma_correction`, `correlation`, `total`, `quadrature`, `check_quadrature`, `scale`, `quadrature_spread`, `largest_eigenvalue`, `frozen_core`, `interaction`, `rank`, `statement` |
| Basis-set correction | `basis_correction` | jobs with `method.basis_correction`: `kind`, `method`, `on_top`, `density_correction`, `cabs_singles`, `cabs`, `cabs_singles_omitted`, `total`, `uncorrected_total`, `corrected_total`, `mean_mu`, `frozen_core`, `grid`, `grid_electrons`, `uncorrected_points`, `statement` |
| Detected point group | `symmetry` | always |
| Resource estimate, dynamics | `resource`, `dynamics` | those properties; `resource.symmetry_shift` on a resource job with `task.symmetry_shift = "particle_number"` |
| Optimization, frequencies, thermochemistry, path, band | `opt`, `freq`, `thermo`, `irc`, `neb` | those properties |
| Warnings, and the way through each | `warnings`, `remediation` | whenever there is one ([The output format (`result.json`)](03-running.md#the-output-format-resultjson)) |

RHF deliberately reports **no** $\langle S^2\rangle$: "a closed-shell singlet is
spin-pure by construction; reporting a computed zero would imply it had been
measured." ROHF reports the exact value for both fields, so a consumer can *see*
that ROHF carries no contamination rather than having to know it.

The reference numbers this build has been checked against are consolidated in
[Reference values and the tolerance policy](22-validation.md#reference-values-and-the-tolerance-policy) rather than repeated here.
