# Correlation methods

This chapter covers what a job sets to go beyond the mean field, and the
engine options that were documented beside those methods: MP2 and its
factorizations, the direct RPA and σ-functionals (`method.method = "RPA"`),
the density-based basis-set correction (`method.basis_correction`), the
multireference options of `method.multireference` and `task.active_space`,
quantum embedding (`fragmentation`, `cell.qdet`), and four opt-in members of
`engine` that change how integrals and Fock matrices are built
(`engine.auxiliary = "auto"`, `engine.coulomb`, `engine.cosx`,
`engine.eri_kernel`). The libraries are `qemicore-corr`, `qemicore-embed` and
`qemicore-ints`; the job layer is `qemicore-workflow`.

Read the first section for MP2, frozen core and the active-space selection
rules, which the later sections assume. Resource estimates built on an active
space, including the enclosures that the selected-space correction feeds, are
in [Resource estimation](20-resource-estimation.md); the mean-field routes
the engine options modify are in [SCF](11-scf.md) and
[Integrals](09-integrals.md).

**Contents**

- [MP2, integral factorization and active spaces](#mp2-integral-factorization-and-active-spaces)
  - [MP2, frozen core and RI-MP2](#mp2-frozen-core-and-ri-mp2)
  - [Cholesky factorization of the two-electron integrals](#cholesky-factorization-of-the-two-electron-integrals)
  - [Frozen natural orbitals](#frozen-natural-orbitals)
  - [Active-space selection rules](#active-space-selection-rules)
- [Direct RPA and σ-functionals (`method.method = "RPA"`)](#direct-rpa-and-σ-functionals-methodmethod--rpa)
- [Density-based basis-set correction (`method.basis_correction`)](#density-based-basis-set-correction-methodbasis_correction)
- [Multireference options](#multireference-options)
  - [Multi-state CASPT2, partially contracted QD-NEVPT2 and contracted NEVPT2 intermediates](#multi-state-caspt2-partially-contracted-qd-nevpt2-and-contracted-nevpt2-intermediates)
  - [Selected-CI options (`method.multireference.pt2_batch`, `pt2_tail`, `spin_closure`, `extrapolate`)](#selected-ci-options-methodmultireferencept2_batch-pt2_tail-spin_closure-extrapolate)
  - [CASSCF on a selected wavefunction (`method.multireference.selected`)](#casscf-on-a-selected-wavefunction-methodmultireferenceselected)
  - [Active space by UHF natural orbitals (`task.active_space.selection = "uno"`)](#active-space-by-uhf-natural-orbitals-taskactive_spaceselection--uno)
  - [Selected-space correction on resource jobs (`task.active_space.diagnostic`)](#selected-space-correction-on-resource-jobs-taskactive_spacediagnostic)
  - [Strongly contracted correction on fixed orbitals (Rust API)](#strongly-contracted-correction-on-fixed-orbitals-rust-api)
- [Quantum embedding jobs (`fragmentation`)](#quantum-embedding-jobs-fragmentation)
  - [Routes, low level and solver](#routes-low-level-and-solver)
  - [Self-consistent DMET, bath truncation and local orbitals](#self-consistent-dmet-bath-truncation-and-local-orbitals)
  - [Concentric-localisation virtuals (`fragmentation.virtual_shells`)](#concentric-localisation-virtuals-fragmentationvirtual_shells)
  - [Systematically improvable embedding (`fragmentation.bath_natural_orbital_threshold`)](#systematically-improvable-embedding-fragmentationbath_natural_orbital_threshold)
  - [Open-shell DMET](#open-shell-dmet)
  - [The resource hand-off](#the-resource-hand-off)
  - [Error budget, refusals and plan](#error-budget-refusals-and-plan)
- [Quantum defect embedding options (`cell.qdet.double_counting`, `head`, `spin_flips`)](#quantum-defect-embedding-options-cellqdetdouble_counting-head-spin_flips)
- [Integral and Fock-build engine options](#integral-and-fock-build-engine-options)
  - [Automatic auxiliary sets (`engine.auxiliary = "auto"`)](#automatic-auxiliary-sets-engineauxiliary--auto)
  - [The split Coulomb build (`engine.coulomb = "split"`)](#the-split-coulomb-build-enginecoulomb--split)
  - [The RI-J + COSX route (`engine.cosx`)](#the-ri-j--cosx-route-enginecosx)
  - [The matrix-form integral kernel (`engine.eri_kernel`)](#the-matrix-form-integral-kernel-engineeri_kernel)

## MP2, integral factorization and active spaces

### MP2, frozen core and RI-MP2

**MP2** (`qemicore-corr`, `method.method = "MP2"`) runs closed-shell on an RHF
reference and unrestricted on a UHF one. The transformation is the reusable
half: `ao2mo` stages the `(ia|jb)` block in `O(N⁵)`, checked against a direct
`O(N⁸)` evaluation and bitwise across thread counts. The closed-shell
correlation energy agrees with PySCF to `8.0e-12` Ha **on each spin component
separately**, which is the check that matters — the total is blind to an error
that moves correlation from one component into the other.

`method.frozen_core` takes `"none"` (the default, matching PySCF and psi4),
`"conventional"`, or a count; the count that ran is on `correlation.frozen_core`,
because two calculations differing in it are not comparable.

**RI-MP2** follows the Fock build: a job whose two-electron integrals are
density-fitted fits the correlation integrals too, over the matched `cc-pVXZ-RIFIT`
set rather than the JK set, and the result records both fits. The fit's error is
budgeted at `1e-4` Ha per atom and measured well inside it — `4.0e-5` on water
and `9.3e-5` on water/cc-pVQZ, with the rest of the table and the timings in
[Density-fitted and integral-direct Fock builds](11-scf.md#density-fitted-and-integral-direct-fock-builds).

### Cholesky factorization of the two-electron integrals

**A Cholesky factorization** (`engine.cholesky_threshold`) of the two-electron
integrals, `(μν|λσ) ≈ Σ_P L^P_μν L^P_λσ`, is reported under `factorization` with
its rank and a bound on every integral's error — the largest remaining
diagonal, by Cauchy–Schwarz on a positive semi-definite residual. The bound is
exact arithmetic's: the code clamps the running diagonal at zero and works in
ordinary f64, and does not certify the positive-semidefinite premise, so it is
not an enclosure of the stored factors (see the method card). On
a dense Fock build the array that was built anyway is decomposed; on a
`direct` or `df` build the factorization is **integral-direct**: the diagonal
comes from each shell pair's diagonal quartet and every pivot column from its
shell pair's quartets, Schwarz-screened as the dense assembly is, so nothing
`n⁴` is ever held. Water in cc-pVDZ, whose array is 2.65 MB, is refused dense
under a 2 MiB ceiling and factorizes direct under the same one, to the same
rank, the same pairs and the same bound.

### Frozen natural orbitals

**Frozen natural orbitals** (`method.fno_threshold`) diagonalise the virtual
block of the unrelaxed MP2 density, drop the naturals below the threshold,
semicanonicalise what is left and run MP2 again in the smaller space. What is
reported is the truncated energy plus `correlation.fno`, which carries the
`threshold`, the counts (`kept`, `discarded`), the discarded occupation
(`discarded_occupation`), the full-space energy (`full_correlation`) and the
`correction` between them — computed exactly, because the full-space MP2 is what the density
came from, and entered in the budget as a `Bound` term. On water in 6-31G a
threshold of `1e-3` keeps six virtuals of eight for `−1.7` mHa; `1e-2` keeps
four for `−12` mHa.

### Active-space selection rules

**Active spaces** (`task.active_space`, resource and dynamics jobs) come in
four selections. `window` takes the canonical orbitals nearest the Fermi level,
which is what CAS(n, m) means. `natural` diagonalises the unrelaxed MP2 density
and takes the occupied naturals correlation empties most and the virtual ones it
fills most. `avas` projects onto atomic orbitals you name —
`atomic_orbitals: ["O p"]`, an element or a 1-based atom number and a shell
letter — and takes every orbital whose overlap with that span exceeds
`threshold` (0.2 by default); the electron and orbital counts follow from the
projection rather than from the caller, so they must be absent. Water's oxygen
`p` shell gives six electrons in four orbitals at projections 1.00, 0.87, 0.78
and 0.22. A bare letter names every shell of that angular momentum the working
basis has on the atom, so the space grows with the basis: `"N p"` on N₂ is
(8e, 12o) in cc-pVDZ, the 2p shell and the polarising one. A letter with its
principal number — `["N 2p"]`, `["Fe 3d"]`, `["O 2p", "H 1s"]` — names a shell
of the STO-3G minimal set instead, which is the published method's reference
(Sayfutyarova, Sun, Chan and Knizia 2017): the projector is
`S_{:,A} S_{AA}⁻¹ S_{A,:}` with `A` those minimal functions, from one overlap
over the union of the two bases, and the space is the same in every working
basis. N₂ `"N 2p"` is (8e, 7o) in 6-31G and in cc-pVDZ, water `"O 2p"` (6e, 3o)
in cc-pVDZ — the spaces PySCF's `avas.avas(..., minao="sto-3g")` chooses. The
minimal set lists an atom's shells in aufbau order, so its k-th shell of
angular momentum l is n = l + k; a shell it does not have (`"O 3d"`) is refused
with the shells the atom has there. A job takes one kind of label; the form
with a principal number is read on the all-electron molecular routes and
needs STO-3G to cover every atom (hydrogen to krypton). `entropy` is Stein and Reiher's rule (2016) on the MP2 natural
orbitals: every orbital whose single-orbital entropy reaches `threshold` (0.1
by default) times the largest is active, and the counts follow. The entropy is
the occupation-number approximation — one orbital's four configurations
weighted as an uncorrelated pair of spins at `p = n/2` would weight them — not
the DMRG entropy the rule was written for, and the block says so by reporting
each active orbital's value beside its occupation. A fifth rule, `uno`, is
read by a `CASSCF` energy job only and refused on a resource or dynamics
estimate ([§ Active space by UHF natural orbitals](#active-space-by-uhf-natural-orbitals-taskactive_spaceselection--uno)).

## Direct RPA and σ-functionals (`method.method = "RPA"`)

*Added 2026-11-17. Library: `qemicore_corr::rpa` (its card has the method);
job layer: `crates/qemicore-workflow/src/rpa.rs`; tests:
`tests/tests/rpa_jobs.rs`.*

An RPA job is its reference's energy job plus a correlation energy. The same
document with `method.method = "RHF"` runs through the ordinary route
unchanged — Hartree–Fock without `method.functional`, Kohn–Sham with it — and
the reference is then reconverged with that job's resolved settings and handed
to `rpa::run`:

$$E = E^{\mathrm{HF}}[\{\phi\}] + E_c,\qquad
E_c^{\mathrm{RPA}} = \frac{1}{2\pi}\int_0^\infty d\nu\;
\mathrm{Tr}\big[\ln(1-\Pi(i\nu)) + \Pi(i\nu)\big].$$

A **σ-functional** keeps the eigenvalues $\sigma$ of $-\Pi$ and adds a fitted
spline correction $-\frac{1}{2\pi}\int \sum_\sigma H(\sigma)$. It is selected
with `method.rpa.sigma`, by the published set, and **the parametrisation run
is the one published for the job's functional**: `sigma = "S1"` on a PBE0 job
is σ(S1)@PBE0. A set that was not published for the job's functional, a full
label naming another functional (`"W1@PBE0"` on a PBE job) and any set on a
Hartree–Fock reference are refused; a σ-functional is never run on orbitals
it was not fitted for.

**The exchange energy.** $E^{\mathrm{HF}}[\{\phi\}]$ is the Hartree–Fock
energy functional on the reference orbitals. For a Hartree–Fock reference it
is the SCF energy. For a Kohn–Sham reference it is evaluated over **the dense
two-electron integrals the SCF itself ran on**, not over the correlation fit
of the response: the library's `hartree_fock_energy` over a correlation-fitting
set lies about `1.1e-3` Ha below the exact value on water (`8.1e-5` Ha on H2
in cc-pVDZ, measured by the job test). `rpa.exchange_source` says which was
used.

| `method.rpa` member | Default | Meaning |
|---|---|---|
| `sigma` | absent (direct RPA) | `"P1"`, `"W1"`, `"S1"`, `"S2"`, or `"<set>@<functional>"`; written back as the set |
| `quadrature` | `50` | Gauss–Legendre points on the imaginary axis (4 to 1000) |
| `scale` | `2.5` | $x_0$ of $\nu = x_0(1+t)/(1-t)$, Hartree |
| `frozen_core` | `0` | lowest orbitals left out of the response |
| `interaction` | `"ri"` when a RIFIT set matched to the basis is vendored, else `"cholesky"` | the three-index interaction of the response |
| `auxiliary` | the matched RIFIT set | with `interaction = "ri"` only |
| `cholesky_threshold` | `1e-10` | with `interaction = "cholesky"` only |

Every member is resolved and written back; the run id is the content hash of
the reference job's canonical document with the method and the block.

**The result.** `energy.scf` is the reference's SCF energy, `energy.correlation`
the method's correlation energy and `energy.total` the sum above — on a
Kohn–Sham reference that is *not* `energy.scf + energy.correlation`. The `rpa`
block itemises it: `functional`, `reference`, `exchange_energy`,
`exchange_source`, `rpa_correlation`, `sigma_correction`, `correlation`,
`total`, `quadrature`, `check_quadrature`, `scale`, `quadrature_spread`,
`largest_eigenvalue`, `frozen_core`, `interaction`, `rank`, `statement`. The
reference functional's method term is dropped from `unc` and the method's own
terms (method, the frequency-rule spread, the fit) are added; orbital-basis
incompleteness is named as not estimated.

| Refused | How |
|---|---|
| open shells | `UNSUPPORTED`, "open shell" |
| every property but the energy | `UNSUPPORTED`, naming `task.prop` |
| a σ set not published for the job's functional, a label for another functional, any set on Hartree–Fock | `UNSUPPORTED`, naming `method.rpa.sigma` |
| meta-GGA, range-separated, nonlocal and double-hybrid functionals; `method.xc` | `UNSUPPORTED` (the TPSS parametrisation is therefore not reachable) |
| `engine.fock = "df"` or `"direct"`, `engine.cholesky_threshold`, ECP, X2C, cells, solvent, embedding, fragmentation, `method.frozen_core`, `method.dispersion`, ladders, the contract | `UNSUPPORTED`, naming the member |
| `method.rpa` on any other method | `INVALID_INPUT`, `method.rpa` |

**What was measured, and what was not.** The direct RPA agrees with PySCF's to
`1.6e-10` Ha on the library's fixtures (He, H2, LiH, water in cc-pVDZ); through
a job, H2 in cc-pVDZ agrees to `3e-12` Ha on Hartree–Fock orbitals and `8e-10`
Ha on PBE orbitals. **The σ-functionals have no external-program validation**:
they are the published splines on the published rule (50 points, scale 2.5 Ha),
checked against an independent evaluation of the same formulas only. Their
frequency integral converges slowly — a spread of `1.8e-5` Ha between 50 and 34
points on water — so the rule is in effect part of the functional.

## Density-based basis-set correction (`method.basis_correction`)

*Added 2026-11-17. Library: `qemicore_corr::dbbsc`; job layer:
`crates/qemicore-workflow/src/basis_correction.rs`; tests:
`tests/tests/basis_correction_jobs.rs`.*

An opt-in additive correction on a closed-shell `MP2`, `CCSD` or `CCSD(T)`
energy over the dense integrals:

$$E \approx E^{B}_{\text{method}} + \bar E^{B}[n_{\mathrm{HF}}] + E_S,\qquad
\bar E^{B} = \int \frac{e_c^{\mathrm{PBE}}(n_\alpha,n_\beta,\nabla n)}{1+\beta\,\mu(\mathbf r)^3}\,d\mathbf r .$$

$\mu(\mathbf r)$ is the range-separation parameter the basis itself implies at
each point (Loos, Pradines, Scemama, Toulouse and Giner), and $E_S$ the CABS
singles correction of the Hartree–Fock energy. The job is its correlated
energy job (the same document without the block) plus the correction on the
reconverged RHF density; `energy.total` is the correlated total plus the
correction, and `energy.scf`, `energy.correlation` and the correlated blocks
are that job's. The frozen core of the correction is the correlated method's
(`method.frozen_core`), never a second setting.

| `method.basis_correction` member | Default | Meaning |
|---|---|---|
| `kind` | `"dbbsc"` | the only correction |
| `on_top` | `"ueg"` | `"ueg"` (PBE-UEG) or `"extrapolated"` (PBE-OT) |
| `cabs_singles` | on when an auxiliary basis resolves | `false` leaves them out; `true` without an auxiliary basis is refused |
| `ri_basis` | the RIFIT set matched to `method.basis`, as MP2-F12 | the auxiliary basis of the CABS singles |
| `cabs_threshold` | `1e-8` | with the CABS singles only |
| `grid` | the `fine` preset | quadrature of the density correction; on `medium` the correction of LiH in cc-pVDZ moves by `1.7e-6` Ha |

An empty block takes every default; the block is written back resolved. Where
no auxiliary basis exists (no RI set matched to the orbital basis and none
named) the correction is the density part alone and
`basis_correction.cabs_singles_omitted` says why. The result block:
`kind`, `method`, `on_top`, `density_correction`, `cabs_singles`, `cabs`,
`cabs_singles_omitted`, `total`, `uncorrected_total`, `corrected_total`,
`mean_mu`, `frozen_core`, `grid`, `grid_electrons`, `uncorrected_points`,
`statement`; the report renders it.

| Refused | How |
|---|---|
| every method but `MP2`, `CCSD`, `CCSD(T)` (named MP2 variants, `ROHF-CCSD`, `PNO-CCSD`, …) | `UNSUPPORTED` |
| open shells | `UNSUPPORTED`: the CABS singles are closed shell and the density part of a radical was not measured through a job |
| effective core potentials | `UNSUPPORTED`: the sources say nothing about pseudo-valence densities |
| `engine.fock = "df"`/`"direct"`, `engine.auxiliary*`, `engine.cholesky_threshold` | `UNSUPPORTED`: the correction reads the dense integrals |
| every property but the energy; `method.fno_threshold`, `naf_threshold`, `focal_point`, ladders, cells, X2C, solvent, embedding, the contract | `UNSUPPORTED`, naming the member (`method.pno` on a canonical method is coupled cluster's own `INVALID_INPUT`) |

**Measured (library, not reproduced by the job tests):** the error of He in
cc-pVDZ falls from `+16.1` to `+4.1` mEh and of H2 in cc-pVTZ from `+2.1` to
`+0.05` mEh. **The external check is only an independent evaluation of the
same equations**, not a third-party program. The budget terms are heuristic: a
fifth of the density correction, a tenth of the CABS singles.

## Multireference options

Opt-in members of `method.multireference` and `task.active_space` on
`CASSCF`, `NEVPT2`, `CASPT2` and `SCI` jobs, followed by the strongly
contracted correction that a resource job can request as its active-space
diagnostic and the library call behind it.

### Whether the optimisation kept its starting space (`multireference.casscf.start_retained`)

A CASSCF is started from orbitals — a window, a pick, a rule's — and the
optimisation is free to leave them. `multireference.casscf.start_retained`
gives, for each active orbital the job **started** from (in the order of that
space), the fraction of it inside the optimised active space,
`Σ_u ⟨φ_t(start)|φ_u(optimised)⟩²`. A rotation among the active orbitals
leaves every value at one. A canonical virtual orbital is a poor first guess
at a correlating one and is routinely replaced in part: the six-orbital window
of N₂ in cc-pVDZ keeps `0.51 1.00 1.00 0.85 0.85 0.17`. A value near zero says
the converged space no longer holds the orbital, and `ACTIVE_SPACE_MOVED`
warns under one tenth. It does so on a textbook input: water's four-orbital
window (HOMO−1 to LUMO+1, 6-31G) holds the out-of-plane lone pair, which has no
partner of its symmetry among the four, and the optimisation puts it in the
core and takes the other O–H bonding orbital instead — `0.64 0.00 0.47 0.52`,
the zero exact by symmetry. N₂ started on a **pick** of the σ pair (orbitals 5 and
10) converges to the π pair, at the energy of the π window to the last digit:
both fractions are `0.00`, and the warning says so where a result used to name
the picked orbitals and nothing else. The orbitals a job ended in are what
`task.molden` and `task.cubes` write (next section). Not reported on the
factorised routes or for a selected wavefunction.

### Orbitals of a multireference job (`task.molden`, `task.cubes`)

`task.molden` and `task.cubes` on a CASSCF, NEVPT2 or CASPT2 energy
write the job's **own** orbitals, not the Hartree–Fock reference's: the doubly
occupied core orbitals as the optimisation left them (occupation 2), the
**natural orbitals of the active space** by descending occupation with their
occupation numbers, and the external orbitals (occupation 0). One set, in that
order; `mo:<n>` names the n-th of it, so the active orbitals are numbers
`core + 1` to `core + m` with both counts in `multireference.space`. The result
carries the same list as its orbital table, `orbitals.reference = "natural"`,
whose `homo` is the last orbital holding one electron or more.

The density cube is the density of those orbitals and occupations, the
spin-density cube the alpha-minus-beta density of the active wavefunction, and
`esp` the potential of that density and the nuclei. NEVPT2 and CASPT2 correct
the energy and do not relax the orbitals: they export the CASSCF's. A state
average exports the natural orbitals of the averaged density, which is the one
the orbitals were optimised for.

A wavefunction of several configurations has no orbital energies. The energy
written for each orbital is `⟨p| h + J[D] − ½K[D] |p⟩`, the diagonal of the
mean-field Fock operator of the job's density `D` in the exported orbitals. For
a space its electrons fill they are the Hartree–Fock orbital energies; otherwise
they are not eigenvalues — the core and external orbitals are not rotated to
diagonalise the operator — and order the orbitals only roughly.

Checked: a CAS(2,1) job on water gives the RHF job's orbital energies to
`1e-7` Eh; on stretched H₂ in CAS(2,2) the density cube equals
`n₁φ₁² + n₂φ₂²` voxel by voxel with `n = 1.843, 0.157` (a reference density
would be `2φ₁²`); a triplet's spin density is its density; a second run writes
the same bytes.

Refused by the member asked for: selected CI and a CASSCF on a selected
wavefunction, which build no natural orbitals of a complete space; every
`task.prop` but `energy`; the factorised routes (`engine.fock = "df"`,
`engine.cholesky_threshold`), which hold no four-index array to build the
operator from; and the cube names `homo`, `lumo` and the spin-labelled ones,
which do not say which orbital of a fractionally occupied set is meant. The
population, localisation and multipole analyses stay refused: they are still
only built from the reference.

### Multi-state CASPT2, partially contracted QD-NEVPT2 and contracted NEVPT2 intermediates

*Added 2026-11-17. Library: `qemicore_corr::mrpt::{run_multistate,
run_quasidegenerate_contracted}`, `nevpt2::Intermediates` (cards:
`caspt2.card.json`, `nevpt2.card.json`); job layer:
`crates/qemicore-workflow/src/multireference.rs`; tests:
`tests/tests/multistate_option_jobs.rs`.*

Three opt-in members of `method.multireference`. Each is absent from the
canonical document unless it changes the calculation, so no existing run id
moves; all three are **all-electron, dense-route** controls, refused on the
`ECP-` forms and on the fitted and Cholesky routes.

| Member | Read by | Values | Default | Written back |
|---|---|---|---|---|
| `multistate` | `CASPT2` with `states` ≥ 2 | `"ms"`, `"xms"`, `"xdw"` | absent: each state corrected on its own | when given |
| `multistate_exponent` | `CASPT2` with `multistate = "xdw"` | ζ ≥ 0, finite, in Eh⁻² | `50` (Battaglia and Lindh 2020) | with `"xdw"`, the value that ran |
| `multistate` + `contraction` | `NEVPT2` with `states` | `"qd"` with `"sc"` or `"pc"` | `"sc"`: the QD-NEVPT2 that existed, same bits and run ids | as before |
| `intermediates` | `NEVPT2`, strongly contracted, factored evaluation | `"explicit"`, `"contracted"` | `"explicit"` | only when `"contracted"` |

**Multi-state CASPT2 (`multistate = "ms" | "xms" | "xdw"`).** The states of the
state average are coupled through the second-order effective Hamiltonian

$$H_{\alpha\beta} = \langle\alpha|H|\beta\rangle + \langle\alpha|H|\Psi_1^{\beta}\rangle ,$$

each reference `|β⟩` with its own first-order function in the functions
contracted on that reference alone. `"ms"` takes the CAS eigenstates with
state-specific Fock operators (its diagonal is the state-specific CASPT2 of
each state, to the bit); `"xms"` takes the equal-weight state-averaged Fock
operator and the references that diagonalise it inside the model space;
`"xdw"` takes those references with Fock operators of dynamically weighted
densities, `ω ∝ exp(−ζ Δ²)`. `energy.total` is the weighted average of the
multi-state energies, or the `target` state's; `multireference.reported` is the
library's label (`"XDW-CASPT2 (exponent 50)"`, with the shifts appended).
`multireference.perturbation.multistate` carries `method`, `variant`,
`exponent`, `cas_energies`, `rotation` (references over the CAS states),
`weights` (`xdw`), `diagonal` (each reference's CASPT2 total),
`effective_hamiltonian`, `asymmetry`, `energies` and `mixing`, and the report
prints them. `perturbation.states` stays each CAS state's own CASPT2.

Three things to know before using a number:

- **The evaluation is the determinant frame, always** — the library couples
  the states through explicit first-order functions, which the factored
  evaluation does not hold. The frame's ceilings apply (32 orbitals in all,
  4096 internally contracted functions), `evaluation = "frame"` is written into the
  canonical document, and `evaluation = "factored"` is refused.
- **`H` is not symmetric, and what is diagonalised is `½(H + Hᵀ)`.** That
  symmetrisation is this implementation's choice (the one its QD-NEVPT2
  makes), not a property of the theory; other programs make other choices.
  The largest `|H_αβ − H_βα|` before it is reported as `asymmetry`, so a case
  where the choice matters is visible. On LiH/STO-3G, two singlets in (2e,
  2o), it is `1.7e-5` Eh (`ms`), `8.3e-4` (`xms`) and `9.3e-4` (`xdw`); with a
  third state, which has an intruder (warned), it is `0.16` Eh and the
  energies should not be used.
- **No cross-program reference exists.** The three variants were validated
  against an independent dense implementation in the correlation crate and
  against their invariances (`xms` and `xdw` do not depend on the basis the
  model space is given in; `xdw` runs from `xms` at ζ = 0 to state-specific
  Fock operators as ζ → ∞) — `crates/qemicore-corr/tests/mrpt_multistate.rs`.
  No number from OpenMolcas, BAGEL or any other program has been compared.

**QD-NEVPT2 with `contraction = "pc"`.** The existing `multistate = "qd"` now
also couples the states through their partially contracted first-order
functions; the diagonal of the effective Hamiltonian is then each state's
PC-NEVPT2 total and `perturbation.quasidegenerate.method` reads
`"QD-NEVPT2 (partially contracted, Van Vleck)"`. Without `contraction`, or
with `"sc"`, the job is the strongly contracted one it was. Validated against
an independent dense evaluation only (`mrpt_quasidegenerate.rs`); the ORCA
comparison on record covers the strongly contracted form.

**Contracted intermediates (`intermediates = "contracted"`).** The factored
SC-NEVPT2 holds the families of the classes V(−1) and V(+1) as their overlap
and Hamiltonian matrices, contracted from the reference's own sector, instead
of as vectors over a sector with one electron more or fewer. Stated plainly:
**only two of the eight classes use the contracted intermediates**; the
other six are evaluated as before. **The active-space ceiling is not
lifted** — the remaining classes still set it. **It is slower than the
explicit evaluation at small active spaces**, where the vectors it avoids are
cheap. And **the working equations are this build's own derivation**, held to
the explicit evaluation (which agrees with PySCF) rather than taken from a
publication; directions under a relative overlap eigenvalue of `1e-10` are
left out. The result records `perturbation.intermediates = "contracted"`.

| Request | Outcome | Names |
|---|---|---|
| `multistate = "ms" \| "xms" \| "xdw"` without `states`, or with `states = 1` | `INVALID_INPUT` | `method.multireference.multistate`, `.states` |
| `ipea_shift` with `"xms"` or `"xdw"` (accepted with `"ms"`) | `INVALID_INPUT` | `method.multireference.ipea_shift` |
| `evaluation = "factored"` with a multi-state treatment | `INVALID_INPUT` | `method.multireference.evaluation` |
| `multistate_exponent` without `"xdw"`, negative or not finite | `INVALID_INPUT` | `method.multireference.multistate_exponent` |
| a multi-state treatment with any `task.prop` but `"energy"` (with or without `target`) | `UNSUPPORTED` | `task.prop` and the member |
| a multi-state treatment, `"qd"` with `"pc"`, or `intermediates = "contracted"` on a fitted or Cholesky route, or on an `ECP-` method | `INVALID_INPUT` | the member |
| `"xms"` or `"xdw"` on a model space in which two eigenvalues of the state-averaged Fock operator lie within `1e-8` Eh (a degenerate pair: the rotated references are not defined) | `UNSUPPORTED`, from the run | `method.multireference.multistate` |
| `"qd"` with `contraction = "uc"`; `"qd"` on `CASPT2`; `"ms"`, `"xms"`, `"xdw"` on `NEVPT2` | `INVALID_INPUT` | `method.multireference.multistate` |
| `intermediates = "contracted"` with `contraction = "pc"` or `"uc"`, `evaluation = "frame"`, `multistate = "qd"`, or any `task.prop` but `"energy"` | `INVALID_INPUT` | `method.multireference.intermediates` |

```json
{ "mol": { "geom": "Li 0 0 0\nH 0 0 1.5955" },
  "method": { "method": "CASPT2", "basis": "STO-3G", "frozen_core": "none",
              "multireference": { "states": 2, "multistate": "xms" } },
  "task": { "active_space": { "electrons": 2, "orbitals": 2 } } }
```

**The UNO active-space rule.** `qemicore_corr::active::uno` (the
natural orbitals of a UHF density, the `[0.02, 1.98]` window, and a gate on
any selection among natural orbitals) was library-only when the three
members above were wired. It is now `task.active_space.selection = "uno"`
on an all-electron closed-shell `CASSCF` energy, which converges the
symmetry-broken UHF determinant itself
([§ Active space by UHF natural orbitals](#active-space-by-uhf-natural-orbitals-taskactive_spaceselection--uno)).
It is refused on `NEVPT2` and `CASPT2`, so no job of this section reads it;
their selection rules are chosen from a closed-shell RHF reference through
the one interface an injected selector shares (`ActiveSpaceSelector`; the
learned selector that also used it was removed on 2026-11-18), and an open
shell is offered the window only.

### Selected-CI options (`method.multireference.pt2_batch`, `pt2_tail`, `spin_closure`, `extrapolate`)

*Added 2026-11-18. Library: `qemicore_corr::sci::{run_with, Options,
Semistochastic, Tail, extrapolated}` (card: `sci.card.json`);
tests: `tests/tests/sci_option_jobs.rs`,
`crates/qemicore-corr/tests/sci_upgrades.rs`. A fifth control,
`connections = "pairs"` (the pairwise search of the selected-space
Hamiltonian, kept at first as a diagnostic fallback), was removed the same
day as dominated by the string index, which builds the same matrix to the
bit; the member is an unknown field.*

Four opt-in controls of an `SCI` job on dense integrals. A job that names
none of them runs the calculation it always ran, with the run id and the
bits it always had; each is written into the canonical document only when
named, and what each did is nested in `multireference.selected_ci`.

| Member | Type | Default | What it does | Reported |
|---|---|---|---|---|
| `pt2_batch` | count ≥ 1 | absent ⇒ every external determinant held at once | evaluates the perturbative stage in batches of at most that many external determinants, one expansion of the selected space per batch; memory bounded by the batch and not by `max_external`, which then does not limit that stage. **The energy is the unbatched one to the bit** | `pt2.batch`, `pt2.batches`, `pt2.passes`; the plan's memory counts the batch (`sci::workspace_bytes_with`) |
| `pt2_tail` | `{epsilon_deterministic, draws, samples, seed?}` | absent ⇒ nothing is sampled | semistochastic $E_\text{PT2}$ (Sharma, Holmes, Jeanmairet, Alavi and Umrigar): the sum screened at `epsilon_deterministic` ≥ `epsilon2` deterministically, the remainder down to `epsilon2` from `samples` ≥ 2 seeded samples of `draws` ≥ 2 determinants each | `pt2.tail`: `deterministic`, `correction`, `standard_error`, `seed`, `samples`, `draws`, `epsilon_deterministic`, `largest_sample`; one standard error is a term of the budget |
| `spin_closure` | bool | absent ⇒ `false` | with every determinant that enters the space, every determinant of its spatial configuration: the state is a spin eigenfunction to the accuracy of the diagonalisation. The partners count towards `max_determinants` | `spin_closure.closure_determinants` |
| `extrapolate` | list of 2 to 64 distinct `ε₁` ≥ 0, Eh | absent | beside the job's own calculation, one calculation at each threshold; $E_\text{var} + E_\text{PT2}$ fitted linearly in $E_\text{PT2}$ and read at zero (Holmes, Umrigar and Sharma) | `extrapolation`: `energy` (the intercept), `slope`, `rungs`, `corrections`, `residuals`, `residual_rms`, `residual_max`, `distance`, `note` |

**The sampled tail is never a default.** It is the one sampled quantity of a
deterministic method, so it runs only when `pt2_tail` is given. Its seed is
`pt2_tail.seed`, or the job's `rng_seed` when the block names none; the seed
that ran is written into the canonical document, so the run id pins it, and
the same seed gives the same bits on any number of threads. `energy_pt2` and
`energy.total` then carry a statistical error of one `standard_error`, which
is reported, is a heuristic term of the budget with the seed and the sample
count, and is stated in the report. Water STO-3G in its (8e, 6o) window at
`ε₁ = 3e-2`, `ε_d = 1e-3`, 40 samples of 8, seed 11: deterministic part
`−1.1518e-3` Eh, tail `−1.6e-4 ± 7.4e-5` Eh, against the deterministic
`−1.2194e-3`. **The efficiency of the sampling was not measured**: no
timing against the deterministic sum exists and none is claimed. What the
library did measure is that the sampled energies of N₂/STO-3G and H₂O/6-31G
stay within about two standard errors of the deterministic one over the
seeds tried.

**The extrapolation is weak on small systems.** The line assumes the total is
linear in the correction, which holds over the last part of the approach to
full CI on spaces of millions of determinants. On H₂O and N₂ in STO-3G the
correction overshoots along the ladder and the intercept, while closer to
full CI than the best variational energy, was **no closer than the best
rung's own PT2-corrected energy** (the library's measurement); through a job
on the 225-determinant window above, the intercept lies `4.7e-7` Eh above the
best rung with a residual rms of `2.3e-6` Eh. So `energy.total` stays the
job's own $E_\text{var} + E_\text{PT2}$ and the intercept is a labelled
diagnostic; with two rungs the residuals are zero by construction and say
nothing. A ladder of sampled corrections is refused, as the library refuses
it: the statistical error of each rung would not be propagated.

**What the string search bought.** The selected-space Hamiltonian is built
through the α and β strings of the space, `2` to `3` times faster than by the
pairwise search it replaced (removed 2026-11-18), which was **under 10 % of a
whole run at the small sizes measured**; it **saves no memory**. Batches
bound the memory of the perturbative stage and cost one expansion per batch
(11 batches and 21 expansions for 43 external determinants at a batch of 5).
Spin closure on the window at `ε₁ = 5e-3` adds 4 partners to 35 selected
determinants and takes $\langle S^2\rangle$ from `8.7e-6` to `3.6e-19`.

**Heat-bath CASSCF is not an option of an `SCI` job.** An `SCI` job keeps
the reference's orbitals. Since 2026-11-22 the orbital optimisation on a
selected wavefunction is an opt-in of a `CASSCF` job,
`method.multireference.selected` (the next section), validated up to four
electrons in four orbitals only.

Refused, each `INVALID_INPUT` naming the member: any of the four on `CASSCF`,
`NEVPT2`, `CASPT2` or `MC-PDFT`; any of them on a factorised selected CI
(`engine.fock = "df"` or `engine.cholesky_threshold`), whose library entry
point takes no options; `pt2_batch = 0`; an `epsilon_deterministic` below
`epsilon2`, `draws` or `samples` below 2 or above the library's ceilings;
a ladder with fewer than 2 or more than 64
thresholds, a negative or a repeated one; and `extrapolate` together with
`pt2_tail`. A derivative of a selected-CI energy is refused as before. The
heat-bath comparison at equal dimension in the diagnostics of a
sample-based diagonalisation (`solve`, [Quantum documents](04-commands.md#quantum-documents)) runs the method at its
defaults and takes none of these.

```json
{"mol": {"geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
 "method": {"method": "SCI", "basis": "STO-3G",
            "multireference": {"epsilon1": 1e-3, "pt2_batch": 100000,
                               "spin_closure": true,
                               "extrapolate": [3e-2, 1e-2, 3e-3, 1e-3]}},
 "task": {"active_space": {"electrons": 8, "orbitals": 6}}}
```

### CASSCF on a selected wavefunction (`method.multireference.selected`)

*Added 2026-11-22. Library: `qemicore_corr::casscf::{run_selected,
Selection, SelectedCasscf, selected_workspace_bytes}` (card:
`casscf.card.json`); tests: `tests/tests/selected_casscf_jobs.rs`,
`crates/qemicore-corr/tests/casscf_selected.rs`.*

A `CASSCF` job with the block `method.multireference.selected` optimises
its orbitals for the variational state of a selected configuration
interaction in the active space (heat-bath CASSCF) instead of the complete
active space's. The determinant space is selected at the current orbitals,
the orbitals are converged with that list frozen — every evaluation
diagonalises the active Hamiltonian in exactly the list, so the energy is a
smooth function of the orbitals with an exact gradient — and the space is
selected again at the converged orbitals, until the selection adds nothing.
While the list is not the whole sector, rotations between pairs of active
orbitals are parameters too. The block's presence is the request: an empty
block runs the defaults, and the block is written back whole.

| Member | Type | Default | What it is |
|---|---|---|---|
| `epsilon1` | Eh ≥ 0 | `1e-4` | the selection threshold; `0` selects the whole sector, which is the complete active space |
| `epsilon2` | Eh ≥ 0 | `1e-8` | the screen of the second-order sum evaluated once on the converged orbitals |
| `criterion` | string | `"heat-bath"` | or `"perturbative"`, as on an `SCI` job |
| `max_determinants` | count | 65 536 | largest selected space; passing it is an error, not a truncation |
| `max_external` | count | 4 194 304 | external determinants the second-order stage may hold at once |
| `max_selections` | count ≥ 1 | 20 | determinant spaces before the space is declared not to have settled (a `NUMERIC` error carrying every space) |
| `spin_closure` | bool | `true` | close every space under spin flips, so the state is a spin eigenfunction; `true` is this route's default and **not** an `SCI` job's |
| `perturbative` | bool | `true` | evaluate the Epstein–Nesbet correction on the converged orbitals; the orbitals and `E_var` are the same bits either way |

**What `energy.total` is.** It is `E_var`, the variational energy of the
selected space with the nuclear repulsion: the quantity the orbitals
minimise, the one the library's budget is of, and an upper bound to the
complete-active-space CASSCF energy in the same window.
`multireference.reported` says `CASSCF E_var (selected wavefunction)`. The
second-order correction `E_PT2` and `E_var + E_PT2` are in
`multireference.casscf.selected.pt2`, **a post-correction**: it is not in
the total and the orbitals are not stationary for it. This is deliberately
**not** an `SCI` job's convention, whose total is `E_var + E_PT2`: the
corrected energy is not variational (on the test system it falls `1.6e-6`
Eh below the exact CASSCF energy where `E_var` stands `1.7e-5` above), and
the budget's selection term is the magnitude of `E_PT2` as an uncalibrated
stand-in for the error of `E_var`.

**What the result carries**, nested in `multireference.casscf.selected`:
the criterion and thresholds that ran; `dimension` of the final space
against `sector_dimension` and `complete`; `reselections`;
`active_rotations`; `residual_norm` of the final diagonalisation; `cycles`,
one per determinant space (`dimension`, `added`, `rotations`,
`energy_selected`, `energy_converged`, `iterations`); and `pt2`
(`energy_pt2`, `energy_total`, `external_determinants`,
`smallest_denominator`) when the correction was evaluated. The members of
`multireference.casscf` beside it are the selected state's: `energy_total`
is `E_var`, and `rotations` counts the active–active ones. The plan's
memory figure is `casscf::selected_workspace_bytes` at the selection's
ceilings.

Measured through jobs, water in 6-31G with four electrons in four orbitals
(36 determinants): `ε₁ = 0` gives the ordinary CASSCF job's energy within
`2e-13` Eh; `ε₁ = 1e-2` keeps 16 determinants, is `casscf::run_selected` on
the job's reference to the bit, and stands `1.74e-5` Eh above the exact
CASSCF energy with `E_PT2 = −1.90e-5` Eh; the quasi-Newton optimiser reaches
the same energy within `5e-13` Eh in 29 macro-iterations against the
default's 43.

**Limits, stated plainly.**

- **Validated only up to four electrons in four orbitals.** The method is
  for active spaces too large for a complete expansion, and its behaviour
  at those sizes is **untested** in this build: every test, in the library
  and through a job, is a sector of at most 36 determinants.
- **No external reference.** Every comparison is against this build's own
  complete-active-space CASSCF, selected CI and finite differences.
- **The determinant spaces are nested.** Each selection starts from the
  previous list, so the final space may hold determinants a fresh selection
  at the final orbitals would not have chosen. It satisfies the criterion —
  no determinant outside it passes — and is not the space a selection from
  one determinant at those orbitals would build.
- **No multi-start and no relaxed-curvature check** on this route. The
  result is a stationary point of `E_var` for the space reached from the
  starting orbitals and determinants; local minima are not searched for.
- **Dense integrals only**, one state, closed shells, the window of the
  reference's own orbitals, the energy alone.

**Refused**, naming `method.multireference.selected`: with
`method.multireference.states` (selected CI finds one state); with
`optimizer = "second-order"` (its response equations are solved over the
complete sector; `"quasi-newton"` and the default are admitted); on
`engine.fock = "df"` and `engine.cholesky_threshold`; on the `ECP-` and
X2C methods; on an open shell; with a selection rule other than the window;
with any `task.prop` but `energy`; with `task.fcidump` or `task.operators`.
The block on `NEVPT2`, `CASPT2`, `MC-PDFT` or `SCI` is `INVALID_INPUT`: a
perturbation theory or a pair-density functional on top needs the dense
reference of a complete space. The sampled tail (`pt2_tail`) is a member of
`SCI` jobs and stays refused on `CASSCF`.

```json
{"mol": {"geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
 "method": {"method": "CASSCF", "basis": "6-31G",
            "multireference": {"selected": {"epsilon1": 1e-2}}},
 "task": {"active_space": {"electrons": 4, "orbitals": 4}}}
```

### Active space by UHF natural orbitals (`task.active_space.selection = "uno"`)

*Added 2026-11-22. Library: `qemicore_corr::active::uno::{uhf_natural_orbitals,
by_uno, selection_gate, UNO_OCCUPATION}`; job layer:
`qemicore_workflow::multireference` (`admit_uno`, `select_uno`); tests:
`tests/tests/uno_selection_jobs.rs`.*

A `CASSCF` job whose active space names `"selection": "uno"` lets a
symmetry-broken unrestricted Hartree–Fock determinant choose the space
(Pulay and Hamilton 1988; Keller, Boguslawski, Janowski, Reiher and Pulay
2015). After the job's restricted reference, a UHF determinant is converged
with **the job's own SCF settings** and the stability analysis set to
`follow` whatever `engine.stability.mode` says (its threshold, classes,
`max_follows` and `follow_step` are the job's). Both spins start from one
guess, so the determinant leaves the restricted solution only along an
instability the analysis finds. The charge density `P_α + P_β` of that
determinant is diagonalised, and every natural orbital whose occupation lies
in `[threshold, 2 − threshold]` is active; those above are the doubly
occupied core, those below are left empty. `threshold` is
`task.active_space.threshold`, `0.02` when absent (the published window
`[0.02, 1.98]`), and is written into the canonical document. `electrons`
and `orbitals` must be absent: the rule decides them, the sector is the
singlet one of the electrons the core leaves, and the CASSCF ceilings are
applied to the space found. It is opt-in: a job that does not name the rule
has the plan, the result and the run id it had before the rule existed.

**The reference check is a different one, and says so.** For every other
rule `multireference.reference_energy_deviation` is `|E_det − E_SCF|`: the
SCF determinant's energy recomputed in the active-space Hamiltonian. Natural
orbitals of a symmetry-broken UHF density mix the occupied and virtual
orbitals of the restricted reference, so the SCF determinant does not exist
in them. For this rule the determinant checked is the one the CASSCF starts
from — the core and the most occupied half of the active natural orbitals,
doubly occupied — and the deviation is its energy in the active-space
Hamiltonian against the same determinant's energy contracted directly from
the atomic-orbital integrals (`Σ D (h + ½J − ¼K)`), held to the same
`1e-6` Eh. That energy is `multireference.uno.determinant_energy`; it lies
*above* `energy.scf`. `energy.scf` and `energy.correlation` keep their
meaning: the job's RHF energy and the total less it.

**Result.** `multireference.space.selection` is `"uno"`, and the block
`multireference.uno` (absent, key and all, from every other job) holds
`threshold`; `occupations` (every natural occupation, descending);
`uhf_energy`, `uhf_spin_squared`, `uhf_iterations`, `stability_follows` and
`stability_lowest_eigenvalue` of the UHF determinant; `determinant_energy`;
`excluded_electrons` (`Σ min(n, 2 − n)` over the orbitals left out) and
`least_active` (the smallest distance from 0 or 2 among the active
occupations), the figures of the library's selection gate; and
`casci_energy`, the CASCI energy in the natural orbitals before CASSCF moved
them. `multireference.selected_space` is not written: it records the pool
of the `natural` and `entropy` rules (the learned selector once retrained on
it was removed on 2026-11-18; the member is kept), and these orbitals are
not that pool.

**No symmetry breaking, no space.** When the UHF determinant keeps spin
symmetry no orbital is fractionally occupied and the job fails with
`NUMERIC`, naming the member, ⟨S²⟩, `E(UHF) − E(RHF)`, the lowest stability
eigenvalue and the follows taken. It is never run in a substituted window.
Water at its equilibrium geometry in 6-31G is refused this way (the
restricted solution is stable). So is H2 at 2.0 Å in STO-3G, for a different
reason: the restricted solution is unstable there (lowest eigenvalue −0.80)
and the existing stability follow of `qemicore_scf::uhf` returns to it
three times in that two-function basis; the message says the instability
was not escaped. The same molecule in 6-31G breaks symmetry and runs.

Measured through jobs, 6-31G, default threshold (energies in Eh):

| system | space found | natural occupations of the active orbitals | UHF ⟨S²⟩ | E(RHF) | E(UHF) | starting determinant | CASCI in the UNOs | CASSCF | check |
|---|---|---|---|---|---|---|---|---|---|
| H4 chain, 1.8 Å | (4e,4o), no core | 1.616, 1.267, 0.733, 0.384 | 1.549 | −1.89753428 | −2.01714030 | −1.88079709 | −2.05047163 | −2.05140455 | 4.4e-16 |
| LiH, 3.2 Å | (2e,2o), 1 core | 1.319, 0.681 | 0.898 | −7.89701435 | −7.93319904 | −7.86966651 | −7.94138134 | −7.94334606 | 7.1e-15 |
| H2O, both O–H 1.78 Å | (4e,4o), 3 core | 1.466, 1.371, 0.629, 0.534 | 1.648 | −75.64152545 | −75.78432886 | −75.62228361 | −75.82848272 | −75.83011548 | 1.1e-13 |

In each case the job is the library's `by_uno` and `casscf::run` on the same
determinant to the bit. **The rule did not give a better energy than a
window of the same size**: on all three systems the `window` and `natural`
jobs with the electron and orbital counts the rule found converge to the
same CASSCF energy within `2e-13` Eh. What the rule supplied is the size of
the space — four, two and four electrons, with the lithium core and the
three doubly occupied orbitals of water left out at occupations within
`8e-4` of full — not better orbitals.

**Limits, stated plainly.**

- **Validated up to four electrons in four orbitals**, on three small
  molecules, against this build's own library and its other rules. There
  is no external reference.
- **Closed shells only.** The library rule reads any UHF determinant, and an
  open shell is the case the criterion is most useful for; the job layer's
  starting-determinant check and sector are written for a singlet and the
  open-shell route was not run, so `mol.mult > 1` is refused.
- **CASSCF energy only.** `NEVPT2`, `CASPT2`, `MC-PDFT` and `SCI` from
  these orbitals, the derivatives, the exports, state averaging, a selected
  wavefunction, the factorised routes, the matrix integral kernel, ECP and
  X2C were not run and are refused by the member's name.
- **The UHF is an extra SCF** with stability analyses after it, on the
  default integral kernel, and is **not in the plan's** memory or time
  figures. It rebuilds the two-electron integrals the reference kept.
- **Which broken-symmetry solution is found is the follow's.** The
  determinant is the one the stability follow reaches from the restricted
  solution with the job's `follow_step`; another UHF solution would give
  other occupations, and nothing searches for the lowest.
- **The threshold is a convention.** `0.02` and `0.01` are both in use; an
  occupation near the threshold makes the size of the space depend on it,
  which is why the derivatives are refused.

```json
{"mol": {"geom": "O 0 0 0\nH 0 1.4 1.1\nH 0 -1.4 1.1"},
 "method": {"method": "CASSCF", "basis": "6-31G"},
 "task": {"active_space": {"selection": "uno"}}}
```

### Selected-space correction on resource jobs (`task.active_space.diagnostic`)

The budget this diagnostic feeds is described in
[Resource estimation](20-resource-estimation.md).

Add `diagnostic = "nevpt2"` to `task.active_space` on a pinned closed-shell
HF/RHF/MP2 `resource` job (the `active_correction` capability also lists the
paired ECP-RHF/RKS and native X2C-RHF/RKS resource jobs). The existing `window`, `natural`, `avas` and `entropy`
selection controls still select the orbitals. Omission or explicit `"mp2"`
retains the previous default identity and canonical-window heuristic.

The new `resource.active_space.correction` block reports native fixed-orbital
SC-NEVPT2 in the actual selected **full-space** orbital frame. Dense jobs use
their actual integrals; direct-factor and retained-interaction jobs use their
actual ordered full-space factors, without source substitution or refitting.
For automatic retained-provider families, the reported correction follows the
winning candidate in the family's canonical frame.
It precedes core folding, active-factor recompression and encoding replacements.
The signed correction includes reference-inactive excitations. Diagnostic
reference/total energies are electronic (scalar zero, no nuclear repulsion);
they do not replace the classical `energy` fields or an encoded energy offset.

Each resource/encoding budget uses exactly one `ActiveSpace` term: the absolute
correction as an uncalibrated `Heuristic`. The legacy `correlation_outside`
value is still reported with its original canonical-window MP2 meaning, but
is not also added. Neither diagnostic certifies active-space truncation error.
The 32-orbital cap of the selected frame and the determinant ceiling apply
(since 2026-11-18 the ceiling also binds the active sectors with up to two
electrons added or removed, and the first-order-support limit is gone); factor inputs
explicitly reconstruct `n^4`. In an ordinary factorized job, streaming describes
resource encoding only: the correction still materializes the full selected-frame
MO tensor. Its model names that distinction and the chosen SC-NEVPT2 term;
cached opt-in reports retaining the old no-array/MP2-budget claims are recomputed.
Plans include conservative AO transform/retained
storage and the maximum admissible dynamic-selection native workspace. Timing
is `NotYet`; no SCF-only cost is presented as the diagnostic's total cost.

Dynamics/non-resource jobs, nonrestricted references, DFT functionals on the all-electron route and
accuracy/time contracts refuse this option. Native numerical/size/admission
failures propagate without MP2 fallback. Cache reuse requires the requested
report and one matching term in every budget; retained providers additionally
undergo complete native replay. Freshness checks alone do not authenticate
scientific values. The nine targeted workflows, 438 workflow-unit, 105 retained-
interaction, 22 family and five standalone CLI cases pass with their scoped
strict/documentation gates. The final publication rebuild and all five refreshed
standalone CLI cases also pass, alongside strict lint and warnings-denied
documentation. The root `active_correction` capability reports
`verification_in_progress = false` within the declared limits. This is bounded
native consistency, not a
physical accuracy, calibrated-error or general production-domain claim.

### Strongly contracted correction on fixed orbitals (Rust API)

*Changed 2026-11-18.* The earlier implementation this section described,
`qemicore_corr::nevpt2` (`run`, `factorized::run`, `workspace_bytes`,
`support_bound`; explicit perturber vectors, 32 orbitals, a first-order
support bound of 131072), was removed as dominated by the general NEVPT2 of
[MP2, integral factorization and active spaces](#mp2-integral-factorization-and-active-spaces), `qemicore_corr::mrpt::nevpt2`, which every
`NEVPT2` job already ran. The fixed-orbital CASCI-based strongly contracted
correction of the opt-in `task.active_space.diagnostic` integration above is
now

```rust
use qemicore_corr::mrpt::{self, nevpt2};
let found = nevpt2::run(
    ctx,
    &mrpt::Reference { hamiltonian: &full, space: &space, sector },
    &nevpt2::Settings::default(), // strongly contracted, factored evaluation
)?;
```

with the same input conventions as before: `full` holds **full-space** real
one- and two-electron integrals in an orthonormal orbital basis (chemists'
order `((p*n+q)*n+r)*n+s`), not AO integrals or an already core-folded CAS
Hamiltonian; `space.core` and `space.active` are disjoint, strictly ascending
full-space indices with the complement external; `space.electrons` and
`casci::Sector { alpha, beta }` count active electrons only; inactive
orbitals are doubly occupied in the reference and may be excited in the
correction. `full.core_energy` is a scalar offset counted once in the
reference and total energy; nuclear repulsion is not added automatically.

`Nevpt2Result` carries the reference energy, the strongly contracted variant
(`correction`, `total`, the correction by class, `smallest_denominator`), the
number of perturbers with a nonzero norm, the projected reference residual and
a rotation. It lists no per-group norms, gaps or orbital labels: the removed
`Correction::perturbers` list has no counterpart.

For a provider that holds orbital-pair factors,
`mrpt::hamiltonian_from_pair_factors(ctx, one_body, factors, scalar)` rebuilds
the dense `n^4` frame from the actual supplied factors in their order (no
refit, no source substitution) for the same call; it checks the array against
the memory budget and does not reserve it. This is not a factorised NEVPT2
solver (`mrpt::factorized` is, for AO-basis factors with a stated origin).

Limits: `nevpt2::workspace_bytes(n, space, sector, settings)` is the
shape-only admission, and depends on the size of the thread pool it is called
in; `nevpt2::workspace_bytes_for_workers(.., workers)` is the same figure for
a stated worker count, which the workflow's plans use at 256 workers so that
a plan recorded in a result is the same bytes on any pool. The factored evaluation has no first-order-support ceiling and no
32-orbital ceiling of its own; `casci::MAX_DETERMINANTS` (4096) binds the
reference sector **and every active sector with up to two electrons added or
removed**, so a few partitions the earlier code admitted are refused (two
electrons in twelve active orbitals: the (2,2) sector has 4356 determinants),
and partitions only its support bound refused are admitted.
The workflow's diagnostic keeps a 32-orbital cap on the selected frame as its
own policy, since it holds the frame's `n^4` integrals. Energies agree with
the removed implementation to roundoff (held at `1e-11` Eh until the removal),
not to the bit.

This API does not optimize orbitals, certify total spin or a unique reference
root, provide gradients, or supply a calibrated/rigorous active-space error
bound.

The shared Rust report type
`qemicore_common::schema::active_correction::ActiveCorrectionInfo` can retain a
compact correction summary with its actual dense/factor input, input-frame
partition, active spin counts, energies, residual, `perturber_count` (the
strongly contracted perturbers with a nonzero norm) and `minimum_gap_ha` (the
smallest gap over the perturbers whose squared norm exceeds `1e-20` of the
total; absent when nothing couples). Its convention is
`native-fixed-orbital-sc-nevpt2/2` since 2026-11-18; a stored `/1` report
fails validation and is recomputed. Its
`validate()` checks current wire conventions and internal consistency; it does
not authenticate scientific values or bind a cached report to a request.
`qemicore_resource::budget::correlated_active_space(&info)` converts that summary
to an `ActiveSpace` term labelled `Heuristic`, with the absolute correction as
its symmetric magnitude and no calibrated coverage. It includes reference-
inactive excitations and is distinct from the canonical-window MP2 proxy.
These shared APIs now pass their six integration cases, 92 resource-unit and
114 common-unit cases, strict lint and documentation. The workflow integration
above has separate verification gates. Callers composing budgets must choose one active-space diagnostic per
budget; adding both helpers would double-count the diagnostic.

## Quantum embedding jobs (`fragmentation`)

### Routes, low level and solver

The `qemicore_embed` library — one-shot molecular DMET, projection-based
wavefunction-in-DFT (or -in-HF) embedding, and the fragment → active space →
quantum region pipeline — is reached from a job by the top-level
`fragmentation` block (`crates/qemicore-workflow/src/fragmentation.rs`). It is
**not** the `embedding` block, which is electrostatic (external point
charges). The job runs the closed-shell low-level SCF with the integrals
kept, hands the determinant and the dense `n⁴` integrals to the library, and
reports what it returned. Atoms are numbered from one, in `mol.geom` order.

| Request | Route | `energy.total` |
|---|---|---|
| `task.prop = "energy"`, `scheme = "dmet"`, `fragments` | `qemicore_embed::dmet::run_with` over a partition of the molecule; solvers `mean-field`, `casci` (default), `ccsd` | the DMET energy |
| the same with `self_consistent = true` | `qemicore_embed::sc_dmet::run_with`; solvers `casci` (default) and `mean-field` | the self-consistent DMET energy, at the last solve |
| the same on an open shell (`mol.mult` above 1, `method.method = "HF"` or `"UHF"`) | `qemicore_embed::udmet::run_with`, one-shot unrestricted DMET on the job's UHF determinant; solvers `mean-field` (UHF), `casci` (default), `ccsd` (UCCSD) | the unrestricted DMET energy |
| the closed-shell one-shot job with `bath_natural_orbital_threshold` | `qemicore_embed::sie::run_with`, the systematically improvable embedding; solvers `mp2`, `ccsd` (default), `ccsd(t)` | the reference energy plus the fragments' correlation energies (`fragmentation.sie`) |
| `task.prop = "energy"`, `scheme = "projection"`, `atoms` | `qemicore_embed::projection::run` on the subsystem; solvers `mean-field`, `mp2`, `casci`, `ccsd`, `ccsd(t)` (default) | the energy at the level shift used (default `1e6` Eh, range `[1e2, 1e8]`); the first-order infinite-shift estimate is `fragmentation.projection.energy_shift_corrected` |
| the same with `virtual_shells` | `qemicore_embed::projection::run_concentric`: the correlated solver sees the first shells of a concentric localisation of the subsystem's virtuals | the energy in the truncated virtual space; `fragmentation.projection.virtual_truncation` says what was retained |
| `task.prop = "resource"`, either scheme, `atoms` or a nested `sequence`, optional `window` | `qemicore_embed::pipeline::run`; the last step's region is the Hamiltonian of the estimate; solvers as projection, `mp2` the default | the low-level SCF energy, as on every resource job |

The low level is `method.method = "HF"` or `"RHF"` (`"HF"` or `"UHF"` for
an open-shell DMET energy); `method.functional` or
`method.xc` gives a Kohn–Sham low level for `scheme = "projection"` only (the
same exchange-correlation object and grid the SCF converged with is handed to
the embedding). DMET reads a Hartree–Fock determinant only. The high level is
`fragmentation.solver`, never `method.method`. The canonical document writes
the solver, `bath_threshold` (DMET, default `1e-6`) and `level_shift`
(projection) back, and sorts every atom set, so a default spelled out and a
default left out are one run id.

### Self-consistent DMET, bath truncation and local orbitals

**Self-consistent DMET, bath truncation and intrinsic orbitals** (DMET energy
jobs only). `self_consistent = true` fits a correlation potential until the
low-level determinant reproduces the clusters' densities:
`correlation_potential` `"full"` (default) or `"diagonal"`; `potential_fit`
`"fragment"` (the job default, which measured best — the library's
`ScDmetSettings` default is `"fragment+bath"`) or `"fragment+bath"`;
`potential_convergence` (default `1e-6` Eh, range `(0, 1e-3]`);
`max_iterations` (default 40, range `[1, 1000]`). A loop that does not
converge is refused with `SCF_NO_CONV`, never returned. The result's
`fragmentation.dmet.self_consistent` carries every solve (`history`), the last
`fit_residual` and `potential_change`, and the first solve's
`one_shot_energy`. `bath_truncation` (default `0`, range `[0, 0.1]`) discards
bath orbitals whose singular value lies above `bath_threshold` and at or below
it; the fragments then report `truncated_singular_values` and
`discarded_weight`. `local_orbitals = "iao"` (default `"lowdin"`) builds the
fragments from intrinsic atomic orbitals against the vendored STO-3G, not the
MINAO of the original construction, and above a minimal basis completes each
atom's space by this code's own construction; the job says so in the warning
`DMET_INTRINSIC_ORBITALS_STO3G` and the result in
`fragmentation.dmet.local_orbitals`. `local_orbitals = "meta_lowdin"`
(closed or open shell) orthogonalises core, valence and outer functions in
three stages (Sun and Chan, J. Chem. Theory Comput. 10, 3784 (2014)), the
split read from the vendored STO-3G's shell counts, H to Ar, **without** the
published atomic-natural-orbital pre-orthogonalisation (no ANO basis is
vendored), and warns `DMET_META_LOWDIN_NO_ANO`. **Identity:** because the block's older
defaults are written into the canonical document, these members are written
only when they change something — `bath_truncation` when not zero,
`local_orbitals` when not `"lowdin"`, `self_consistent` (with its four settings
spelled out) when `true` — so every job without them keeps its run id.

### Concentric-localisation virtuals (`fragmentation.virtual_shells`)

**Concentric-localisation virtuals: `fragmentation.virtual_shells`**
(projection energy jobs; 2026-11-17). The correlated method of a projection
embedding otherwise sees every virtual orbital of the molecule. With
`virtual_shells = n` (at least 1) the virtual space is rebuilt as shells that
grow outwards from the subsystem's atoms (Claudino and Mayhall) and only the
first `n` are handed to the solver, counted from the zeroth: `1` is the
projection of the virtuals onto the subsystem's basis functions alone, `2`
adds one Fock-coupled shell. `virtual_shell_threshold` (default `1e-10`,
range `(0, 1e-2]`) is the singular value at or below which a direction is the
kernel; it is read with `virtual_shells` only and written back with it.
Absent, the job is `projection::run` and the job it was, run id and bits.
The result's `fragmentation.projection.virtual_truncation` reports
`shells_requested`, `shell_sizes`, `retained` of `total`,
`environment_orbitals_removed`, `decoupled_remainder`, `threshold` and
`complete`, and the plan's memory adds
`projection::concentric_workspace_bytes`. Limits, stated plainly: the
environment's level-shifted orbitals are removed from the correlated space,
so with every shell kept the energy differs from the untruncated job's by
their contribution, of order `1/level_shift`; the coupling of each new shell
to the last shell only, and the treatment of a kernel no shell couples to,
follow the Q-Chem manual's account — the JCTC article was not read
(*unverified convention*). Measured: one H₂ of four with CCSD(T) is `2.2e-4`
Eh from the untruncated embedding with one shell and `7e-7` Eh with two.
Refused: `scheme = "dmet"`, a resource estimate, the `mean-field` solver,
zero shells, and a threshold without `virtual_shells`.

### Systematically improvable embedding (`fragmentation.bath_natural_orbital_threshold`)

**Systematically improvable embedding:
`fragmentation.bath_natural_orbital_threshold`** (closed-shell one-shot DMET
energy jobs; 2026-11-17). DMET gives each fragment its Schmidt bath and
nothing else. With the threshold `η` in `[0, 1]` the bath grows
(Nusspickel and Booth; `qemicore_embed::sie`): the environment's MP2 bath
natural orbitals whose spin-summed occupation (virtual) or depletion from
two (occupied) exceeds `η` join the cluster, the solver's amplitudes are
projected onto the fragment in the correlation-energy expression, and
`energy.total` is the Hartree–Fock energy plus the fragments' shares. `η = 0`
keeps the whole environment: the solver's own energy on the molecule, with a
zero embedding term in the budget. Solvers `mp2`, `ccsd` (default) and
`ccsd(t)`; Löwdin orbitals; `plan.level` is `SIE[<solver>-in-HF]/<basis>`.
`fragmentation.sie` carries the threshold
(`bath_natural_orbital_threshold`), `energy_total`,
`reference_electronic_energy`, the correlation and `(T)` energies
(`correlation_energy`, `triples_energy`), `local_orbitals`,
`brillouin_violation` (the largest occupied–virtual Fock element of the
reference), whether every cluster is the whole molecule (`complete`), a
`statement`, and per fragment (`fragments[]`) its `atoms` and `orbitals`,
the DMET bath (`dmet_bath_orbitals`), the natural orbitals added
(`occupied_bath_natural_orbitals`, `virtual_bath_natural_orbitals`), the
cluster's occupied and virtual counts (`cluster_occupied`,
`cluster_virtual`), what was frozen and discarded (`frozen_occupied`,
`discarded_virtual`) with the largest depletion and occupation left outside
(`largest_discarded_depletion`, `largest_discarded_occupation`), its share
(`correlation_energy`, with `triples_energy`), the solver's correlation
energy of the whole cluster before projection and without `(T)`
(`cluster_correlation_energy`) and the cluster's `t1_diagnostic`. **What it
does not establish**, repeated on the
result: the partition of the `(T)` energy over fragments is this code's own
convention and was not verified against the published SIE+CCSD(T); no
independent SIE reference energy was reproduced — only the full-system limit
is held; **the CCSD error is not monotone in the threshold** (H₈/6-31G:
`6.9e-2` Eh with the DMET bath alone, `2.7e-3` at `1e-4`, `−4.6e-5` at
`1e-6`, `1e-14` at `0`), so one threshold does not bound its own error and
the job warns `EMBEDDING_ERROR_UNESTIMATED`; and it was validated on tiny
molecules only. Refused, by name: `self_consistent = true`,
`bath_truncation`, `local_orbitals` other than `lowdin`, an open shell
(unrestricted DMET), the `mean-field` and `casci` solvers, `scheme =
"projection"` and a resource estimate. Periodic DMET and QDET are other
routes and do not read the member.

```json
{"mol": {"geom": "H 0 0 0\nH 0 0 0.9\nH 0 0 1.8\nH 0 0 2.7\nH 0 0 3.6\nH 0 0 4.5\n"},
 "method": {"method": "RHF", "basis": "6-31G"},
 "fragmentation": {"scheme": "dmet", "fragments": [[1, 2], [3, 4], [5, 6]],
                   "solver": "ccsd(t)", "bath_natural_orbital_threshold": 1e-4}}
```

### Open-shell DMET

**Open shells.** A DMET energy of an open shell runs unrestricted DMET
(`qemicore_embed::udmet`): a Schmidt bath per spin from each spin's own
density (the convention of Zheng and Chan, Phys. Rev. B 93, 035126 (2016)),
one cluster Hamiltonian over spin orbitals, democratic partitioning and one
chemical potential. The result says `fragmentation.dmet.reference = "uhf"`
and gives per-spin counts on every fragment. One fragment holding the
molecule returns UHF, full CI and UCCSD to `1e-9`, a closed shell equals
restricted DMET to `1e-10`, and swapping the spins moves nothing; each job
equals the library call bit for bit. Measured, not asserted: against full CI
on H₃, triplet H₄ and H₅ chains in STO-3G the error is `2.5e-3` to
`2.5e-2` Eh, larger than closed-shell DMET's, and bigger fragments do not
reliably help. UCCSD needs equal α and β clusters (H₄⁺ in two fragments is
refused by the library, on the result). Refused by name for an open shell:
projection embedding and the resource pipeline, ROHF, `self_consistent`,
`bath_truncation`, `local_orbitals = "iao"`, and the `mp2` and `ccsd(t)`
solvers.

```json
{"mol": {"geom": "H 0 0 0\nH 0 0 0.9\nH 0 0 1.8\nH 0 0 2.7\nH 0 0 3.6\n", "mult": 2},
 "method": {"method": "UHF", "basis": "sto-3g"},
 "fragmentation": {"scheme": "dmet", "fragments": [[1, 2], [3, 4, 5]],
                   "solver": "casci", "local_orbitals": "meta_lowdin"}}
```

### The resource hand-off

**The resource hand-off.** The region's one- and two-body terms go through
the dense qubitization model an ordinary `task.active_space` resource job
uses (`λ` from `qemicore_resource::hamiltonian::lambda`, `π·λ/(2ε)` queries,
the default surface code), with `task.precision` resolved as there. The
budget's active-space part is the window's MP2 heuristic when the region was
cut, and named as absent (every region orbital is active) when it was not;
its basis part is named as omitted; and the pipeline's `ε_embedding` is a
term of the budget when there is one — a zero bound when the last region is
the whole molecule, the energy change between the last two steps of a
`sequence` in a Hartree–Fock environment with a correlated solver (a
heuristic, not a bound) — and named as omitted otherwise.
`resource.active_space` is absent: the region is described in
`fragmentation.region`. `--fcidump` (`task.fcidump`) writes the region's
Hamiltonian; its core-energy record is the region's frozen-core energy plus
its classical energy (nuclear repulsion and, for projection, the low-level
environment terms), so the lowest eigenvalue of the dump in its sector is
the region's total energy. No factorization, encodings or property operators
are offered.

### Error budget, refusals and plan

**Errors.** An energy job's budget (`unc`) is the low-level SCF's plus the
embedding term where a theorem fixes it — a zero bound when the region is the
whole molecule, or DMET with the mean-field solver — and otherwise the
omission `embedding — not estimated: …`, with the warning
`EMBEDDING_ERROR_UNESTIMATED`. The high-level solver's own error is named as
omitted. Measured in the library, not theorems: DMET against full CI on
H6/STO-3G is off by `4e-4` to `6e-3` Eh and not monotonic in fragment size.

**Refused, by name**, with a remediation: open shells outside a one-shot
DMET energy, ROHF; effective core potentials and X2C; a cell; external point charges; a solvent
model; a basis-set ladder; `task.target` and `task.budget`; every
`task.prop` but `energy` and `resource`; every export but a resource job's
FCIDUMP; `task.active_space` (use `fragmentation.window`); every task,
method and engine control the route does not read (the check is an
allow-list: SCF convergence, guess, level shift, DIIS, stability, second
order, grid, and `engine.fock = "dense"`); DMET on a Kohn–Sham reference; DMET
with `mp2` or `ccsd(t)` (without `bath_natural_orbital_threshold`);
self-consistent DMET with `ccsd`, `ccsd(t)` or
`mp2`; `self_consistent` with `scheme = "projection"` or `task.prop =
"resource"`; `bath_truncation` and `local_orbitals` on projection embedding
or a resource job (the pipeline takes neither); `virtual_shells` outside a
projection energy and `bath_natural_orbital_threshold` outside a closed-shell
one-shot DMET energy (each above); a self-consistency member
without `self_consistent = true`; every new member out of its range. Not
implemented: open shells beyond one-shot DMET, density-fitted or direct
integrals.

**Plan.** Memory is the `8 n⁴` dense integrals, the SCF workspace, the
scheme's own workspace function (`dmet::workspace_bytes`,
`sc_dmet::workspace_bytes`, `projection::workspace_bytes`,
`pipeline::workspace_bytes`, plus `fragment::intrinsic_workspace_bytes` for
intrinsic orbitals) and, for a
resource job, one more `n⁴` for the region; the run refuses at the same
figure before its SCF. Cost is `not_yet`.

```json
{"mol": {"geom": "H 0 0 0\nH 0 0 0.9\nH 0 0 1.8\nH 0 0 2.7\n"},
 "method": {"method": "RHF", "basis": "sto-3g"},
 "fragmentation": {"scheme": "dmet", "fragments": [[1, 2], [3, 4]], "solver": "casci"}}
```

## Quantum defect embedding options (`cell.qdet.double_counting`, `head`, `spin_flips`)

*Added 2026-11-17. Library: `qemicore_embed::qdet_pw::{from_ground_with,
Options}`, `qemicore_embed::qdet_dc` (cards: `qdet.card.json`,
`qdet_pw.card.json`); job layer:
`crates/qemicore-workflow/src/periodic/plane_wave/defect.rs`; tests:
`tests/tests/qdet_option_jobs.rs`. **Research track.***

`task.prop = "qdet"` on a plane-wave cell embeds one point defect of a
supercell (`cell.qdet.defect`): the Kohn–Sham ground state at Γ, the
orbitals localised on the defect as the active space, and the bare and
screened effective Hamiltonians solved for their lowest states. Three
members of `cell.qdet` are new; each is written into the canonical document
only when it differs from its default, so every existing defect job keeps
its run id and its result to the bit.

| `cell.qdet` member | Values | Default | Needs | Result |
|---|---|---|---|---|
| `double_counting` | `"hartree_fock"`, `"exact_g0w0"` | `"hartree_fock"` | `"exact_g0w0"`: `screening = "crpa"` | `plane_wave.qdet.screened.double_counting`, `.exact` = `{quasiparticles[] {orbital, reference_ha, exchange_ha, potential_ha, correlation_ha, energy_ha, weight}, smallest_weight, pole_distance_ha, lowest_excitation_ha, transitions, hartree_fock_difference_ha, potential_ha, hartree_ha, exchange_ha, correlation_ha}` |
| `head` | `"bare"`, `"screened"` | `"bare"` | `"screened"`: `screening = "crpa"` or `"rpa"` | `plane_wave.qdet.head` = `{tensor, without_local_fields, principal, xi_ha, xi_screened_ha, cutoff_ha, transitions}` |
| `spin_flips` | `k ≥ 0` | `0` | at most the active pairs and the empty active orbitals | `spin_sectors[]` of `bare` and `screened`: `{alpha, beta, solver, states[] with ⟨S²⟩, solver_errors[]}` (the error terms that solver stated) for `S_z = 1, …, k` |

- **`double_counting = "exact_g0w0"`** replaces, for the screened
  Hamiltonian only, the Hartree–Fock double counting by the exact one at the
  G₀W₀ level (Sheng, Vorwerk, Govoni and Galli 2022, Eq. 26, made static at
  the quasiparticle energies): the Kohn–Sham Hamiltonian less the ground
  state's own `v_xc` and the Hartree term of the effective interaction, plus
  the G₀W₀ self-energy of the environment. **The self-energy is a closed-form
  sum over the poles of the RPA of the computed bands, not a contour
  deformation**, truncated at the top computed band; the quasiparticle
  weights `Z` and the distance of each quasiparticle energy from the nearest
  pole are reported so that an evaluation close to a pole can be seen.
- **`head = "screened"`** replaces the `G = 0` term of the screened
  interaction, the supercell's Madelung constant ξ, by ξ_ε, the Madelung
  constant of `4π/(q·ε·q)` with ε the static macroscopic dielectric tensor
  of the screening transitions. **The convention is this repository's own**
  (that of its static cRPA); the wings coupling the head to the body are
  dropped. The change is a constant on the diagonal: it moves excitation
  energies through the exchange of the Hartree–Fock double counting, and
  with the exact double counting it moves none.
- **`spin_flips = k`** also solves the sectors `S_z = 1, …, k` of both
  Hamiltonians — the triplets and higher alone, each state with its `⟨S²⟩`,
  excitation energies measured from the lowest `S_z = 0` state.

**What is and is not validated.** A job is the library call to the bit, and
the library holds each piece to an independent evaluation or an identity.
**Nothing here has been validated on a real defect, and no published QDET
number has been reproduced.** On the dense-integral model the library tests
(H₆ in STO-3G) the exact double counting moved the singlet–triplet gap
from `0.2233` to `0.2353` Ha against a full-CI value of `0.1931` Ha — *away*
from the reference. **A spin-polarised ground state
remains refused**, as do the other references the defect job never took
(non-collinear, smeared, DFT+U, slabs, SCAN, hybrids, a k mesh other than Γ).
The dense-integral `qemicore_embed::qdet::run_with_options` has no job path.

| Request | Outcome | Names |
|---|---|---|
| `double_counting = "exact_g0w0"` with `screening = "rpa"` or `"bare"` | `INVALID_INPUT` | `cell.qdet.double_counting` |
| `head = "screened"` with `screening = "bare"` | `INVALID_INPUT` | `cell.qdet.head` |
| an unknown spelling of either | `INVALID_INPUT` | the member |
| more `spin_flips` than the active space the run finds can hold | `INVALID_INPUT`, from the run | `cell.qdet.spin_flips` |
| a quasiparticle equation without a root; more transitions than the library's ceiling | the library's `NUMERIC` / `UNSUPPORTED`, verbatim | — |

```toml
[cell.qdet]
defect = { kind = "vacancy", site = 0, supercell = [2, 2, 2] }
double_counting = "exact_g0w0"
head = "screened"
spin_flips = 1
```

## Integral and Fock-build engine options

Four opt-in members of `engine` for single-point energies. They act on the
mean-field build (and, where stated, on the correlated method that reads its
integrals); each section says what it is offered for and what it refuses.

### Automatic auxiliary sets (`engine.auxiliary = "auto"`)

*Added 2026-11-17. Library: `qemicore_ints::autoaux` (card:
`autoaux.card.json`); job layer: `crates/qemicore-workflow/src/auto_auxiliary.rs`;
tests: `tests/tests/auto_auxiliary_jobs.rs`.*

Wherever a fitted single-point energy names a fitting set, it may name a set
**generated from the orbital basis** instead: a pivoted Cholesky decomposition
of the one-centre product space (Lehtola 2021), optionally pruned and
contracted (Lehtola 2023).

| Value of `engine.auxiliary` / `engine.auxiliary_correlation` | Generated with |
|---|---|
| `"auto"` | the unpruned primitive set, Cholesky threshold `1e-7` |
| `"auto-small"` | `l_inc = 0`, contraction `1e-4` |
| `"auto-large"` | `l_inc = 1`, contraction `1e-5` |
| `"auto-very-large"` | `l_inc = 1`, contraction `1e-6` |

The request is `engine.fock = "df"` with either member (or both) naming one of
the values, on a molecular single-point energy by Hartree–Fock, Kohn–Sham or
MP2. The spelling is the member's canonical value. `fitting.generated` records,
per slot, the generated basis's own name (which states the options and the
orbital basis, e.g. `autoaux(cholesky 1e-7) of cc-pVDZ`), its function count
and per atom the candidates, primitives and shells of each angular momentum.

| Refused | How |
|---|---|
| an orbital basis that leaves an atom without polarization functions (STO-3G, 6-31G) | `UNSUPPORTED`, naming the atom: the measured error stays near 70 μEh per electron, above the fitting allowance |
| `"auto"` on an orbital basis with `g` functions | `UNSUPPORTED`: the unpruned set exceeds the fitting kernel's angular-momentum ceiling; the hint names `"auto-large"` and `"auto-very-large"` |
| every property but the energy; coupled cluster, multireference, excitations and response on fitted integrals; cells, ECP, X2C; solvent, embedding; ladders, the contract | `UNSUPPORTED`, naming the member |
| a generated set without `engine.fock = "df"` | refused as an auxiliary basis without a fitted build always was |

**Measured through the real drivers** (`auto_auxiliary_jobs`, water in
cc-pVDZ, generated set in both slots, against the same jobs on the exact
integrals): `E_HF` differs by `+1.105e-5` Ha and the MP2 correlation energy by
`+2.298e-6` Ha with 251 auxiliary functions; the vendored def2-universal-JKFIT
(113) and cc-pVDZ-RIFIT (84) give `+3.2e-5` and `+4.0e-5` Ha. The presets give
78, 101 and 110 functions and `8.3e-5`, `1.8e-5` and `1.5e-5` Ha on `E_HF`.
The library's own figure is `1.3` μEh per electron unpruned on water in
cc-pVDZ, and **unpolarised bases fail** (76 to 79 μEh per electron). The sets
are for coverage, not speed, and the fitting allowance in the budget is the
vendored sets' and was not recalibrated.

### The split Coulomb build (`engine.coulomb = "split"`)

*Added 2026-11-18. Library: `qemicore_ints::rij::split::SplitRij`
(documented on `rij.card.json`); job layer:
`crates/qemicore-workflow/src/mean_field.rs`; tests:
`tests/tests/split_coulomb_jobs.rs`.*

`engine.fock = "df"` holds the fitted three-index tensor, $N_\text{aux}\,
N(N+1)/2$ doubles, for the length of the SCF. The Coulomb matrix does not
need it: the split build (Split-RI-J, Neese 2003) contracts the three-centre
integrals with the density, and then with the fitting coefficients, as they
are evaluated, and holds a Cholesky factor of the metric, $O(N_\text{aux}^2)$.
It is the same fitted Hamiltonian as the stored tensor — same integrals, same
primitive cutoff and Schwarz threshold, same treatment of a metric with
discarded directions — up to the order of the sums.

| Member | Type | Default | Notes |
|---|---|---|---|
| `engine.coulomb` | `"split"` | absent ⇒ the stored tensor | needs `engine.fock = "df"` stated; written back only when named |
| `engine.second_order.mode` | — | resolves to `"off"` on a split job | the route runs on DIIS alone and the canonical document says so; another mode beside `coulomb` is refused |

**It is a memory route, not a speed route.** Measured in the library
(`examples/split_rij_timing.rs`, cc-pVDZ over def2-universal-JKFIT): at
ethanol size one Coulomb build takes `0.046` s against `0.0016` s for the
stored tensor, about `30` times slower, for `0.5` MB held against `7.0` MB;
projected to 200 basis functions, `3.8` MB against `157` MB. Use it when the
tensor does not fit, never to save time. Through a job, water and LiH in
PBE/cc-pVDZ converge to the stored-tensor energy within `4.3e-13` and `0` Eh
(held below `1e-9`) in the same 14 iterations, with the same bits on one
thread and on four.

**What the plan charges.** `memory.fitted_bytes` is the handle's factor
(`split::held_bytes`: 51 528 bytes for water against 271 200 for the tensor)
and the peak is the larger of the handle's construction and the handle
beside one build's scratch (`split::build_peak_bytes`,
`split::coulomb_scratch_bytes`). That scratch is counted at a fixed chunk of
per-task results (about 25 MB), so **for small molecules the plan's
`required_bytes` is larger than the stored-tensor route's** (54 MB against
30 MB for water in cc-pVDZ): the saving appears when the tensor outgrows the
chunk. The result states what was actually held:
`diag.mean_field.coulomb` (`build`, `auxiliary`, `auxiliary_functions`,
`auxiliary_offered`, `metric_solve` — `"cholesky"`, or `"projected"` when the
fit's eigenvalue cut discarded directions — `held_bytes` and
`stored_tensor_bytes`), with `diag.mean_field.interaction` and
`second_order = "off"`; `result.fitting` is the fit's record as the stored
route writes it, and its heuristic term is in the budget. No time is quoted
(`cost.not_yet`).

**Offered for** a closed-shell Kohn–Sham single-point energy
(`method.method = "RHF"` or `"HF"` with a local or GGA functional without
exact exchange) on a vendored Coulomb-fitting set. **Refused**, naming
`engine.coulomb`: Hartree–Fock and every functional with exact exchange — the
route has no exchange matrix, and its interaction refuses every contraction
that would need one instead of returning zeros; meta-GGAs and functionals
with nonlocal correlation or a route of their own; **open shells** (the
unrestricted iteration asks its interaction for both exchange matrices on
every build, even where the functional multiplies them by zero); `engine.fock`
unset, `"dense"` or `"direct"`; `engine.exchange`; `engine.screening`. A
second-order mode other than `"off"` is refused under
`engine.second_order.mode` (a Newton step contracts trial densities with the
exchange). As on every supplied-interaction route, any `task.prop` but
`energy` (the library has no gradient), ECP, X2C, cells, solvent models,
external charges, a ladder, the contract, correlated methods and a generated
auxiliary set are `UNSUPPORTED`, and no stability analysis is run.

```json
{"mol": {"geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
 "method": {"method": "RHF", "functional": "PBE", "basis": "cc-pVDZ"},
 "engine": {"fock": "df", "coulomb": "split"}}
```

### The RI-J + COSX route (`engine.cosx`)

*Added 2026-11-18. Library: `qemicore_scf::provider::rijcosx::{run_rhf,
run_uhf}` over `qemicore_ints::seminumerical_k::{batched, exchange, route}`
(card: `rijcosx.card.json`); job layer:
`crates/qemicore-workflow/src/mean_field.rs`; tests:
`tests/tests/rijcosx_jobs.rs`, and in the library crate
`crates/qemicore-dft/tests/{seminumerical_kernel_parity, rijcosx_levels}.rs`.*

`engine.exchange = "seminumerical"` alone is the route it always was
(`qemicore_dft::cosx::run_molecular`, one grid level and a check level): same
run ids, same bits, same code path. **With an `engine.cosx` block beside it**
the job takes another route: the Coulomb matrix from the density fit and the
exchange matrix from the seminumerical build of
`qemicore_ints::seminumerical_k`, composed into one interaction and handed to
the supplied-interaction drivers, with a choice of kernel and a **grid
schedule** — the SCF converged on one native exchange grid level, and the
exchange energy of the converged density then evaluated on a finer one:

$$E_\text{reported} = E_\text{SCF} + a\,\bigl[E_x^\text{final}(P) - E_x^\text{iterations}(P)\bigr],$$

with $a$ the exact-exchange fraction. No second SCF is run; the orbitals,
the density and the orbital energies are the iteration grid's.

| Member | Values | Default | Notes |
|---|---|---|---|
| `engine.cosx` | a block, possibly `{}` | absent ⇒ the existing route | needs `engine.exchange = "seminumerical"` |
| `engine.cosx.kernel` | `"batched"` \| `"per_point"` | `"batched"` | the two agree to rounding, not bit for bit |
| `engine.cosx.schedule` | `"2-4"` \| `"1-3"` | `"2-4"` when no level is given | resolved into the two levels and not written back; refused beside either |
| `engine.cosx.iterations` | level 1–5 | — | given without `final`: that grid's energy, no final step |
| `engine.cosx.final` | a finer level | — | refused without `iterations`, and when not finer |
| `engine.fock` | `"df"` | **resolves to `"df"`** on such a job, at any size | written back with `engine.auxiliary`; `"dense"` and `"direct"` are refused beside the block |
| `engine.coulomb` | `"split"` | absent ⇒ the stored tensor | closed shells only; the route then runs on DIIS alone, as every split job does |

**It is not a speed route at the size it was timed, and that is the size of
most jobs.** Measured by the method's author, release build, Hartree–Fock on
**ethanol in cc-pVDZ**, whole run: **dense `0.40` s, stored RI-JK `0.44` s;
RI-J + COSX `4.2` s with the batched kernel on one grid, `2.1` s with a
schedule — about ten times slower.** One RI-J + COSX Fock build there costs
about a hundred stored RI-JK builds. The route removes the
$N_\text{aux} N^2$ exchange term and is expected to pay only for larger
molecules and basis sets; **the crossover was not measured.** The **batched
kernel is `2.1` to `2.9` times faster than the per-point kernel** (ethanol,
levels 1 to 4, one thread and all threads), which is why it is the block's
default; the per-point kernel reproduces `qemicore_dft::cosx::Cosx` bit for
bit and is kept for that comparison. On a Hartree–Fock job the default
stability analysis runs on the route and costs tens of general exchange
builds; `engine.stability.mode = "off"` leaves it out.

**Accuracy: measured, not bounded, and not monotone in the level.** SCF
total energy against the dense run with exact J, microhartree per atom, on
levels 1, 2, 3, 4 (the card's table; levels 1 to 3 for water and ammonia are
held by `rijcosx_levels.rs`):

| | water | ammonia | LiH | ethanol |
|---|---|---|---|---|
| Hartree–Fock | `−295.8`, `+11.2`, `+2.4`, `+1.2` | `−378.0`, `+1.1`, `−10.1`, `−1.4` | `+401.1`, `−122.2`, `+56.2`, `+3.1` | `+8.6`, `−20.1`, `+0.6`, `+8.4` |
| B3LYP | `−58.6`, `+2.2`, `+0.4`, `+0.2` | `−72.1`, `+0.1`, `−1.8`, `−0.3` | `+75.5`, `−25.6`, `+11.1`, `+0.8` | `+6.7`, `−3.5`, `−0.0`, `+1.6` |

The error changes sign between levels on every molecule. **Level 2 alone —
the default level of the existing `engine.exchange = "seminumerical"` route —
leaves `−122` μEh per atom on LiH with Hartree–Fock, outside the 100 μEh per
atom fitting allowance** the budget states, **while the schedules ending on
level 3 or 4 stay inside it**; `2→4` was the most accurate schedule measured
(at most `8.6` μEh per atom over the four molecules with exact J) and is the
block's default, `1→3` the cheaper named one. Through jobs, over stored RI-J
and against the dense run, `2→4` stands `−9.5` and `−9.8` μEh per atom for
water (Hartree–Fock, B3LYP) and `−9.4` and `−7.4` for ammonia in cc-pVDZ, in
the same 13 iterations, and `−12.6` for the water cation with unrestricted
Hartree–Fock in 6-31G (21 iterations against 21); those figures include the
Coulomb fit's own error. The two kernels agree within `5e-14` Eh, the split
and the stored Coulomb half within `4e-13` Eh, and one thread and four give
the same bits.

**What is reported.** `diag.mean_field.rijcosx`: `kernel`, `coulomb`
(`"stored RI-J"` or `"split RI-J"`), `auxiliary`, `exact_exchange`,
`iterations_level` and `iterations_points`, `final_level`, a `statement` of
the above, and with a schedule `schedule`: both point counts
(`points_iterations`, `points_final`), both total energies
(`energy_iterations`, `energy_final` — the latter is `energy.total`), both
exchange energies at full exchange (`exchange_iterations`,
`exchange_final`), the signed
`change` between them scaled by the exact-exchange fraction, and
`matrix_change`. `diag.mean_field.interaction` is the provider's own
identity; `result.fitting` is the fit's record. **The budget** carries the
provider's terms — the SCF residue and, with a schedule, the magnitude of
the measured step as a heuristic numeric term: **a measurement of the step
between the two grids at one density, not a bound on the final grid's
error**, which is named among the omitted contributions — and the fit's
heuristic term. No time is quoted (`cost.not_yet` states the measured
slow-down instead).

**Offered for** a single-point energy by Hartree–Fock or a global-hybrid
functional (`method.method` HF, RHF or UHF; PBE0, B3LYP, a composed
`method.xc` with exact exchange), restricted or — on the stored Coulomb half
— unrestricted. **Refused**: every other `task.prop` (the provider refuses
analytic gradients, Hessians and response properties of its states by name)
and every other `task` member; a functional without exact exchange, a
meta-GGA, range-separated hybrids and B97M-V; ROHF and correlated methods;
`engine.fock = "dense"` or `"direct"`; the existing route's three controls
beside the block (its levels are the block's own, it is always
overlap-fitted, and it measures its own step); the split half on an
unrestricted determinant or over a generated auxiliary set; ECP, X2C, cells,
solvent models, point charges, ladders, the contract, `engine.screening`,
`engine.certify` and `engine.grid_scheme`.

```json
{"mol": {"geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
 "method": {"method": "RHF", "functional": "B3LYP", "basis": "cc-pVDZ"},
 "engine": {"exchange": "seminumerical", "cosx": {"schedule": "2-4"}}}
```

### The matrix-form integral kernel (`engine.eri_kernel`)

*Added 2026-11-22. Library: `qemicore_ints::{EriKernel, MdKernelEngine}`,
`MdEngine::with_kernel`, `MdEngine::eri_packed_kernel`,
`Direct::with_kernel` (documented on `mcmurchie_davidson.card.json`); job
layer: `crates/qemicore-workflow/src/eri_kernel.rs`; tests:
`tests/tests/eri_kernel_jobs.rs`.*

The native engine has two kernels for the four-centre Coulomb integrals.
`"scalar"`, the default, walks one primitive quartet at a time and is every
integral this build produced before the member existed, to the bit.
`"matrix"` writes the same McMurchie–Davidson contraction as matrix
products: per shell pair, Hermite expansion matrices with the norms and the
pure transform folded in, and the Hermite Coulomb integrals of a run of
primitive quartets at once over a batched Boys ladder. It evaluates the same
integrals over the same primitive pairs under the same Schwarz bounds and
sums them in another order, so the two agree **to rounding and not to the
bit** (at most `2.3e-15` apart on the cases measured), and a job on it is a
different calculation with its own run id.

**What it is worth, as measured** (the method's own example,
`crates/qemicore-ints/examples/eri_kernel_timing.rs`, on a loaded machine):
the packed four-centre build of alanine dipeptide in cc-pVDZ took `8.49` s
against `14.75` s on one core (`1.74` times faster) and `1.51` s against
`3.44` s on 14 threads (`2.3` times); ethanol `1.9` times, water `1.6`
times. **It is still above libcint's `5.2` s** for the same single-core
build. It is **not the default**. Special kernels for s and p shells and
screening of primitive quartets are **not done**. No timing was taken
through a job: the job tests run a debug build on water and ammonia.

**What it reaches inside a job.** With `engine.eri_kernel = "matrix"` the
job's self-consistent field runs on `MdKernelEngine`: the stored exact
integrals (`engine.fock = "dense"`, the packed array) and the
integral-direct Fock build (`"direct"`) come from the matrix kernel, and
MP2, CCSD, CCSD(T) and CASSCF read the array the field kept. Everything the
kernel does not evaluate stays on the default kernel in the same job:
one-electron integrals, and — on routes this member is refused with —
derivative, three- and two-centre fitting, range-separated, geminal and ECP
integrals. The result's `run.engine` is `native-md-matrix`.

Through jobs (water and ammonia in cc-pVDZ): Hartree–Fock, B3LYP and MP2 on
the stored integrals and PBE on the direct build give the default kernel's
energy within `1e-13` Eh (`1e-10` is what the tests hold) **in the same
number of iterations**, and the same bits on one thread and on four;
CCSD(T) on water in STO-3G, CASSCF(2,2) on H₂ and UHF on OH likewise.

**Offered for** single-point energies of an isolated molecule
(`task.prop = "energy"`): `method.method` HF, RHF, UHF or ROHF, with or
without `method.functional` or `method.xc`, on the stored or the direct
build; MP2, CCSD, CCSD(T) and CASSCF on the stored integrals; with SCF
controls, `engine.grid`, `method.dispersion`, `method.frozen_core`, and for
CASSCF `task.active_space` and `method.multireference`. `"scalar"` is
written as absent, so only a job that names `"matrix"` carries the member.

**Refused**, `UNSUPPORTED` naming `engine.eri_kernel` and the member:

- every other `task.prop`. A gradient, a Hessian or a response property
  would take its derivative integrals from the default kernel beside a
  field converged on the other; the Fock matrices differ at `1e-15`, so the
  mix is acceptable in principle, but it was **not tested** and is refused;
- `engine.fock = "df"`, named or resolved. A fitted build evaluates no
  four-centre integral, so the kernel would change nothing and the job would
  be the default one under another identity. **The default build above 120
  basis functions is the fit**: a job of that size on the matrix kernel must
  name `engine.fock = "dense"` or `"direct"`;
- range-separated hybrids (the kernel evaluates Coulomb values only, and the
  library refuses the direct build of an attenuated operator), B97M-V and
  double hybrids, which run on routes of their own;
- a correlated method on `engine.fock = "direct"`, which stores no integrals
  for it to read;
- every other method (NEVPT2, CASPT2, SCI, MC-PDFT, RPA and the `ECP-` and
  `X2C-` methods among them), cells, solvent and embedding, and every member
  of `engine` outside the SCF controls, `fock`, `grid`, `second_order` and
  `stability`.

**The plan does not count the kernel's own storage.** The matrix form of the
shell pairs is held beside the pair list for the length of the build, and
the library offers no estimate of it before the pairs are built, so
`memory.required_bytes` of a matrix job is the default kernel's figure. The
packed build checks those bytes against the budget itself once it has them
(above the budget's threshold), so an oversized job is refused at run time
and not at plan time.

```json
{"mol": {"geom": "O 0 0 0\nH 0 0.757 0.587\nH 0 -0.757 0.587"},
 "method": {"method": "MP2", "basis": "cc-pVDZ"},
 "engine": {"eri_kernel": "matrix"}}
```
