# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

`0.x` makes no compatibility promise. The `job/0.x`, `result/0.x` and `codes/0.x`
document schemas are versioned independently of this file and of each other —
adding an error code does not imply a result-schema change.

## [Unreleased]

## [0.1.0] — 2026-12-05

First release. The lists below are relative to the untagged baseline at the
end of this file, and name what a user of an earlier build would notice.

### Added

- **`engine.opt.scf_start = "previous"`, and `engine.hessian.seeded` in an
  environment: derivative jobs carry their orbitals** (2026-12-04). Every
  evaluation of an optimization and every displaced geometry of a frequency
  job was an SCF from the configured guess. With `scf_start = "previous"`
  each evaluation of an `optimize` or `saddle` job starts from the occupied
  orbitals of the geometry evaluated before, in the gas phase and in an
  environment; and a finite-difference frequency job in C-PCM, COSMO or
  external charges now takes `engine.hessian = { "seeded": true }` (the one
  member of the block an environment reads), its displaced fields starting
  from the field converged in the environment at the reference geometry.
  Both go through the guided driver (never-worse check, rerun from the
  guess) and reach the plain job's state to the SCF threshold: water at
  PBE/STO-3G optimizes in the same cycles to within 1e-8 Eh and 1e-5 Å, and
  its seeded frequencies in C-PCM are the plain ones within 0.05 cm⁻¹.
  `"guess"` is the default and keeps every run id. Refused by name on a
  finite-difference gradient, `ROHF`, a provider block, an accuracy target
  and the ECP, X2C, interaction and periodic routes.

- **The exact-evolution oracle above ten qubits, in the state's
  particle-number sector** (2026-12-03). `solve` with `unitary: exact` —
  the default of the phase estimations, QCELS, ODMD, the Gaussian filter and
  the real-time Krylov basis — diagonalised the whole `2^n` matrix and so
  stopped at 10 qubits, five orbitals. A fermion Hamiltonian conserves
  `N_α` and `N_β` and a state specification lies in one sector, so above 10
  qubits the block of that sector is diagonalised instead
  (`exact::Spectrum::in_sector`): 400 states for six electrons in six
  orbitals, 4900 for eight in eight, up to 5000. Robust phase estimation of
  N₂ in six orbitals takes 0.07 s; in eight, 52 s and 0.93 GB, and its
  classical default is the CASSCF energy of the dump to `1e-14` Eh.
  `classical.dimension` and `classical.lowest_eigenvalue` are then the
  sector's. A state of several sectors, a larger sector and a Hamiltonian
  that leaves the sector are refused as before.

- **`method.continuum.potentials = "direct"`: a reaction field that keeps no
  table of potential integrals** (2026-12-03). A C-PCM, COSMO or SMD field
  reads `⟨μ|1/|r − r_k||ν⟩` at its `K` surface elements twice an SCF
  iteration and kept them as one table of `K·n(n+1)/2` numbers: 0.46 GB for
  caffeine in def2-SVP (1877 elements, 246 functions), 27 GB for four of
  them, which is where a solvated job's memory went past what a workstation
  holds. With `"direct"` the table is not built and each contraction
  evaluates the integrals (`qemicore_ints::site_potential`): caffeine's
  C-PCM job holds 0.50 GB where it held 0.96 and takes 13.6 s where the
  stored one takes 11.3. The two routes sum the same integrals in different
  orders, so their energies agree to rounding (1e-10 Eh asserted) and not to
  the bit: the request chooses, the canonical document and the run id record
  it, and the memory ceiling never does. `"stored"`, the default, is the job
  as it was. Energies only; refused by name beside a certificate, a
  conductor surface, an outlying-charge correction, the residual correction,
  the element fallback and SMD18's radii, whose assemblies read the table.

- **`engine.irc.corrector`: Gonzalez–Schlegel corrector iterations, on by
  default** (2026-11-30). After each path step's constrained minimum on the
  local quadratic model (the predictor), the solve is repeated about the
  point reached, with the gradient evaluated there and a Bofill-updated
  Hessian, until it moves the point by less than the tolerance: the true
  gradient then lies along the radius from the step's pivot, which is the
  published method's condition. Defaults: 8 iterations, a tolerance of 1e-3
  of the arclength; `{"max_iterations": 0}` takes the predictor alone. One
  gradient per iteration taken; corrector geometries are not trajectory
  points. The result's `irc.corrector` and each endpoint's
  `corrector_evaluations` and `corrector_unconverged` report the controls,
  the gradients spent and the steps left above the tolerance, and
  `IRC_CORRECTOR_UNCONVERGED` warns when there are any. On H₃ at UHF/STO-3G
  the predictor leaves up to 0.59 of the gradient across the radius and the
  corrector 3e-6, for 14 more gradients a branch (see Changed behaviour).

- **`task.level`: the accuracy contract at a named level** (2026-11-29). A
  rung's key beside `task.target` (`MP2/cc-pVTZ`; `CCSD(T)/cc-pVDZ` is the
  composite). The contract selects nothing: it runs that level, reports its
  claim against the target — `met` false before anything runs when the claim
  is over it — and never climbs to another. It is how every species of one
  relative energy is run at one level. The job has the pinned level's run id
  and energy.
- **A coupled-cluster rung in the accuracy contract** (2026-11-27). Above
  `MP2/cc-pV[DT]Z` the ladder has `CCSD(T)/cc-pVDZ` with the MP2 focal-point
  correction to cc-pV[TQ]Z, frozen core, density-fitted, for closed-shell
  jobs. Its claim is its own held-out model against W4-11, measured on the
  91 closed-shell hydrogenation energies at exactly the job the rung writes
  and keyed by the row of the job's elements (2026-11-29): `−2.4/+2.5`
  kcal/mol at nominal 90% for a molecule of hydrogen to neon (65 substrates,
  10 of 11 held out inside) and `−9.4/+10.4` for one whose heaviest element
  is sodium to argon (26, 5 of 5), where the reference rung's is
  `−8.0/+11.3`. The widest residuals are second-row hypervalent molecules,
  and the pooled interval of the first version (`−3.4/+3.5`, 13 of 16)
  overstated the first class and understated the second; it remains for a
  job with an element past argon, marked out of domain. A closed-shell
  target between the class's claim and about 11.3 kcal/mol, refused before,
  now runs the composite, and a miss at `MP2/cc-pV[DT]Z` escalates to it.
  Chemical accuracy is still refused. Not offered to open-shell jobs, to
  jobs that pin another Fock build or frozen core, or past the
  coupled-cluster size ceiling. New tool commands `calibrate --set
  w4-11-composite` and `--set w4-11-composite-rows [--check]`, and a class
  rule `substrate-heaviest-row/1`
  (`qemicore_uq::calibration::row`). An answer job's ladder
  (`answer.target.contract.rungs`) lists the new rung with `method_error`
  and `predicted` null and `met` false: an answer's species carry no spin
  class, and the rung has no figure without one. `method_error` was not
  nullable before, and no rung lacked a figure.
- **MP2, CCSD and CCSD(T) on the UHF determinant of a closed shell**
  (2026-11-26). `method.reference = "uhf"` on a job with `mol.mult = 1`
  converges UHF in place of RHF and runs unrestricted MP2, UCCSD or
  UCCSD(T) on it; with `engine.stability.mode = "follow"` that is the
  broken-symmetry determinant of a stretched bond or a singlet diradical. A
  single-point energy on one basis set, dense, from Cholesky vectors or
  fitted, with a frozen core. On a stable closed shell the energies are the
  closed-shell method's (`4e-10` Eh on water); on stretched water, LiH and
  H₂ they are PySCF's on the same determinant (`7e-9`). The engine does not
  break symmetry unasked: without the stability control the job warns
  `SCF_UNSTABLE` and returns the closed-shell energy. Derivatives,
  truncations, composites, environments and analyses are refused by name.
  A job that does not name the member is unchanged, identity included.
- **Coupled cluster in a solvent or in external charges on every route**
  (2026-11-26). It ran for canonical closed-shell CCSD and CCSD(T) over the
  dense integrals. It now runs on the UHF determinant of an open shell, on
  the ROHF one (`ROHF-CCSD`, `ROHF-CCSD(T)`), from Cholesky vectors or a
  density fit, and for `PNO-CCSD` and `PNO-CCSD(T)`: the reference's field in
  the one-electron Hamiltonian, held fixed (the PTE scheme). From Cholesky
  vectors at `1e-10` the job is the dense job to `1e-8` Eh; on the fitted
  route and for PNO-CCSD(T) the solvent's shift is the dense CCSD(T) job's
  to `5e-6`. Frozen natural orbitals and the focal-point composite stay
  refused in an environment, as does every property but the energy.
- **ROHF and ROKS energies in a solvent or in external charges**
  (2026-11-26). The restricted open-shell driver takes the environment's
  term into its two spin operators. The solvation block's gas-phase energy
  is the gas-phase ROHF or ROKS energy. Gradients stay refused there.
- **ROKS gradients and optimisations, and ROKS with SCAN and r²SCAN**
  (2026-11-26). `ROHF` with a functional computed the energy only. Its
  analytic gradient is the restricted open-shell assembly on the Kohn–Sham
  spin operators with the functional's quadrature gradient added: against
  PySCF's ROKS gradients `3e-6` Eh/Bohr, against central differences of the
  energy `2e-7`. `task.prop = "optimize"` walks it. SCAN, r²SCAN and the
  r²SCAN hybrids run on an ROHF reference (energies against PySCF: r²SCAN
  `2e-5` Eh, SCAN `1e-4`, the functional's own quadrature offset). The
  range-separated and VV10 functionals and a dispersion correction stay
  refused on ROHF, as do frequencies and every response property.
- **EOM-CCSD states carry a symmetry label** (2026-11-26). `task.irreps` on
  an EOM-CCSD job was refused. Each state is now labelled from its singles
  and doubles amplitudes, on the dense route and from factors; a state whose
  amplitudes disagree, as in a degenerate set, reads `"?"`.

### Performance

- **The band gap of a solid: plane-wave jobs take half the time, to the same
  bits, and a band path a third** (2026-12-04). Silica — ideal β-cristobalite
  (6 atoms) and α-quartz (9 atoms) — at PBE, 40 Ha, ten threads:

  | job | before | now |
  |---|---|---|
  | cristobalite, 4×4×4 (8 k points) | 26.5 s, 644 MB | 12.8 s, 642 MB |
  | quartz, 2×2×2 (6 k points) | 60.5 s, 848 MB | 28.2 s, 887 MB |
  | quartz, 3×3×3 (10 k points) | 92.4 s, 1126 MB | 47.6 s, 1203 MB |
  | cristobalite, PBE0, 2×2×2 (8 k points) | 556.7 s, 1481 MB | 258.1 s, 1581 MB |
  | `bands`, cristobalite, 102 path points | 177.6 s, 1085 MB | 64.7 s, 795 MB |
  | `bands`, quartz, 3×3×3 and 39 path points | 201.5 s, 1520 MB | 84.3 s, 1294 MB |

  Every self-consistent energy above is the old one in every bit, with the
  same cycles and the same Hamiltonian applications. Three changes, each
  the same on any thread count. The FFT transforms eight lines at a time
  through the butterflies of one line, so its inner loops vectorise (60³:
  5.3 → 2.1 ms), and `fft::Plan::transform_kept` completes only the lines a
  caller reads — applying a local potential reads the plane-wave sphere
  alone. The dense algebra of a Davidson cycle, serial inside each k point
  while half the threads waited, keeps the rows of the projected matrix
  whose vectors have not changed and forms the Ritz vectors, the residuals
  and the first orthogonalisation sweeps of each new direction on separate
  threads, each the serial loop it was. The quartz cycles hold 4–7% more at
  their peak for it. A band path starts each point from the bands of the
  nearest mesh point (next entry) and drops a point's vectors when its
  eigenvalues are recorded.

- **The fitted gradient reads the fit its SCF made** (2026-12-04). A
  gradient on a density-fitted reference evaluated the three-centre
  integrals and diagonalised the fitting metric a second time, and held its
  own coefficients as one `nbf² × naux` array. A closed-shell reference
  converged for a gradient now keeps the tensor its Fock builds read and
  the metric's inverse root (`ScfSettings::keep_fit`, `RhfResult::fit`,
  `df::FitFactors`), and `df_gradient::two_electron_from_fit` assembles the
  gradient from them a batch of auxiliary functions at a time, the
  coefficients packed. Ferrocene at PBE0+D3(BJ)/def2-SVP in C-PCM, 12
  threads, through Qemica, against the entries below:

  | job | exact derivatives | a fit made again | the SCF's fit |
  |---|---|---|---|
  | optimization, 10 cycles | 521 s, 0.80 GB | 168 s, 1.46 GB | 150 s, 0.91 GB |
  | frequencies, 126 displaced gradients | 43 s a gradient, 1.14 GB | 1703 s, 1.84 GB | 1503 s, 1.31 GB |

  The two-electron term of one gradient there: 35 s, 5 s, 2.7 s. An
  unrestricted reference, and one handed to its gradient without the fit,
  has the fit made again by the same routine, to the same gradient bit for
  bit. Keeping the fit changes no number of the SCF.

- **Optimizations and frequencies in implicit solvent: a third of the time**
  (2026-12-04). Ferrocene at PBE0+D3(BJ)/def2-SVP in C-PCM (acetonitrile; 21
  atoms, 221 functions, 1550 surface elements), 12 threads, through Qemica:

  | job | before | now |
  |---|---|---|
  | optimization, 10 cycles | 521 s | 168 s |
  | frequencies, 126 displaced gradients | 43 s a gradient (91 min, extrapolated from the first six) | 13 s a gradient, 1703 s |

  Three things. The Kohn–Sham gradient in an environment differentiates the
  fitted energy with three- and two-centre integrals where it evaluated the
  exact four-centre derivatives (35 s of each 50 s cycle; see *Changed
  behaviour*). The field of each geometry starts from the geometry before
  (`engine.opt.scf_start`, `engine.hessian.seeded`, above) where it started
  from the guess, which on this molecule stalls in DIIS and finishes under
  the second-order solver, 28 iterations and 16 s against 2 s. And the sum of
  the functional and the reaction field forwards the functional's warm-up in
  the gradient's field as it does in the single point's
  (`environment::summed`), so its iterations run on the coarse grid: 0.12 s
  where they took 0.25 s. The optimization reaches the same energy within
  1e-8 Eh in the same ten cycles. Peak resident memory is higher, 1.46 GB
  for the optimization and 1.84 GB for the frequency job where the
  exact-derivative route held 0.80 and 1.14 GB: the fitted gradient's
  coefficients are one `nbf² × naux` array (next entry).

- **The fitted two-electron gradient holds a third of the memory**
  (2026-12-04). `df_gradient::two_electron` kept `(μν|P)`, the fit
  coefficients and `Z`, each `nbf² × naux`, and collected one `nbf × nbf`
  exchange matrix per auxiliary function from two unblocked products each.
  It now fits the integrals in place a stretch of rows at a time and forms
  `Z` 128 auxiliary functions (whole shells) at a time — the exchange as two
  blocked products a spin — folding each batch into `ζ` and into the
  three-centre term before the next. Ferrocene in def2-SVP (1194 fitting
  functions): the routine's arrays come to 0.62 GB where they came to
  1.4 GB, and a solvated gradient job's peak resident memory is 1.81 GB
  where it was 2.30 GB (the exact-derivative route it replaces there held
  1.10 GB and took 52 s against 35 s). Another order of summation: a fitted gradient
  moves at 1e-12 of itself (3.5e-13 Eh/bohr on that molecule). The unit
  tests against the forward-mode derivative of the fitted energy stand as
  they were.

- **A resource estimate of caffeine finishes, and the quantum commands lose
  their serial loops** (2026-12-03). Found by running every quantum verb and
  simulator on active-space dumps of N₂ (4 to 24 qubits) and the resource
  estimate on caffeine in def2-SVP (260 orbitals), 12 threads.

  | | before | now | result |
  |---|---|---|---|
  | resource estimate, caffeine, every orbital | not finished in 1 h 41 min | 544 s | — |
  | resource estimate, caffeine, 12 electrons in 12 orbitals | not finished in 11 min | 159 s | — |
  | `simulate`, stabilizer, 1000 qubits, 1000 shots | 30.8 s | 1.0 s | same bytes |
  | `simulate`, statevector, 28 qubits, 1000 shots | 6.15 GB | 4.1 GB | same bytes |
  | `solve`, subspace expansion, 12 qubits | 18.0 s | 2.6 s | same bytes |
  | `solve`, Krylov, exact oracle, 10 qubits | 2.2 s | 0.6 s | same bytes |
  | `solve`, Krylov over a product formula, 12 qubits | 62.5 s | 0.04 s | `7e-13` Eh |
  | `solve`, robust phase estimation over a product formula, 12 qubits | 353 s | 82 s | same energy |
  | `circuit`, product formula, 24 qubits | 164 s | 17 s | bound at `4e-9` |

  - *The resource estimate.* Three loops ran on one thread, each over every
    Cholesky vector for every element: the residual column of the
    integral-direct decomposition (`cholesky::decompose_direct`), the
    coefficient norm `λ` of the factorized operator
    (`hamiltonian::lambda_from_vectors`, `n⁴L`) and the MP2 correlation
    outside the active space (`active::factorized::correlation_outside`,
    `o²v²L` twice). Each now takes a stretch of entries, a block of rows or
    a partner `j` a thread and walks the vectors contiguously within it,
    every element still the sum over the vectors in their order and every
    total still added in index order: **the vectors, `λ` and the correlation
    are the same bits**, at every thread count. `λ` holds a wave of up to 128
    rows of the supermatrix where it held one (69 MB for 260 orbitals), and
    the outside correlation a wave of 16 `v²` blocks; both take them only
    when the budget has the room and are the same bits without.
  - *Shots.* A stabilizer state's shots are worked out once
    (`Tableau::shot_sampler`) where each measured every named qubit on a copy
    of the tableau; a statevector's shots keep a running sum every 64
    amplitudes where they kept one an amplitude (a third of the memory of a
    sampled simulation). Both draw the outcomes they drew.
  - *Solvers.* The subspace expansion reads its observables a thread each;
    the exact oracle keeps the states it has evolved; a circuit unitary's
    expectation values come from the states it reaches without its control
    (see Changed behaviour).
  - *Measured and left:* the walk's phase estimation carries its scratch
    register in the simulated state (25 qubits for four electrons in three
    orbitals, 89 s; 29 for four in four); a compiled phase estimation holds
    about 500 bytes a gate, outside the memory ceiling; the matrix-product
    backend and the purified two-particle matrix are bound by serial Jacobi
    solvers. The manual's "What the quantum commands cost" has the figures.

- **An implicit-solvent single point takes two thirds of the time, and the
  SCCS continuum a sixth** (2026-12-03). Found on caffeine at
  B3LYP/def2-SVP in water, 12 threads, where the gas-phase job takes 6.3 s:

  | model | before | after | resident |
  |---|---|---|---|
  | C-PCM | 16.1 s | 11.3 s | 0.96 GB |
  | COSMO | 15.7 s | 11.3 s | 0.95 GB |
  | SMD (IEF-PCM) | 17.5 s | 12.9 s | 1.09 GB |
  | SMD (C-PCM) | 16.0 s | 11.5 s | 0.99 GB |
  | SCCS, `engine.convergence = 1e-6` | 4076 s | 632 s | 1.55 GB |

  Every energy is the one it was to 3e-11 Eh, the gas-phase energy of each
  job to the bit, and no run id changes.
  - *The two fields are a pair.* A solvated job converged its field in the
    continuum from the guess and then the gas phase from the guess again,
    each preparing the integrals: a second density fit of the same molecule
    in the same basis (1.1 s of 16). A closed-shell or unrestricted single
    point now converges the gas phase first and starts the continuum's field
    from its orbitals, on one preparation
    (`guided::rhf_after_reference`, `uhf_after_reference`). The seeded field
    saves one to three iterations of twenty-one, not half of them: the
    reaction field converges its last decades slowly from any start.
  - *The functional's warm-up survives the sum.* A Kohn–Sham job in a
    continuum hands the driver the sum of two terms, and a sum offered no
    warm-up, so every iteration of the solvated field ran the functional on
    its own grid where the gas phase ran most of them on the coarse one
    (1.8 times the gas phase's quadrature time in fewer iterations). For a
    reaction field of surface charges the sum now forwards the functional's
    warm-up with the field beside it (`Sum::forwarding_warmup`): 12.7 s to
    11.3 s on C-PCM. Not for the SCCS continuum, whose every evaluation is
    dearer than the quadrature a warm-up saves.
  - *The surface factorisations share out their work.* The Cholesky factor
    of the surface Coulomb matrix and the LU factor of the IEF-PCM matrix
    were serial sweeps, 0.5 s and 0.4 s at 1877 and 2006 elements and
    growing as the cube. The Cholesky factor is taken a column at a time,
    each row computing its own entry, and the LU elimination a pivot at a
    time, each row below eliminated on its own: every entry by the
    expression, in the order, of the serial sweep, so the factors are that
    sweep's to the bit at any thread count, and the serial sweeps are kept
    in the tests to say so. The two contractions of the stored potential
    table are shared out by output the same way.
  - *A site's potential costs a Hermite Coulomb table.* The potential of
    the density at a site, and the matrix of a set of weighted sites, were
    formed from one block of integrals per shell pair and site: every
    component pair expanded and transformed to the shells' functions at
    every site. The density, or the sites' weights, are now contracted in
    the Hermite basis first, and a site costs each overlapping primitive
    pair its table and a dot product over it
    (`site_potential::potentials`, `weighted_matrix`); a primitive pair
    whose whole contribution is bounded below 1e-20 is not evaluated. The
    same integrals in another order: every consumer's numbers move at
    1e-12 of themselves, and the block route is kept in the tests as the
    oracle.
  - *The SCCS continuum makes two passes over its sites where it made
    five.* An SCCS iteration of caffeine evaluates the vacuum potential at
    367,991 points of its box and took 238 s, 95% of it in three calls: the
    potentials, their gradients at the points where the dielectric varies
    (through the derivative blocks, basis-centre derivatives included, which
    it never read), and the Fock matrix's site sum, in which each such point
    appeared three times — once for its potential and twice displaced, for
    the field integrals by a central difference. The potential and its site
    gradient now come from one table a point
    (`site_potential::potentials_and_fields`), and the Fock matrix sums the
    integrals and their site derivatives together
    (`weighted_field_matrix`): 41 s an iteration.
  - *The plan of a Kohn–Sham single point is what its SCF holds.* See
    Changed behaviour.
  - Not changed: the SCCS field at the default `engine.convergence` of
    1e-8. Its last decades stall on the warm-started solve's residual
    (energies wander by 3e-11 Eh from the fifteenth iteration) and the job
    ends `SCF_NO_CONV` at sixty; every SCCS test of this repository asks for
    1e-6, and so should a job. And the stored potential table is still built
    one engine call a point.

- **A linear-response excitation job takes a third of the time** (2026-12-02).
  Found on caffeine at B3LYP/def2-SVP, five singlets, 12 threads: the
  Tamm–Dancoff job took 494 s and the full response 1043 s, 390 s and 950 s
  of them in the solve, 96% of that the integral-direct Coulomb and exchange
  of the trial densities and each trial vector two passes over the
  integrals. They take 170 s and 313 s; every excitation energy is
  the one it was to 5e-16 Eh, in the same iterations and products, and no
  run id changes.
  - *One density a vector.* `(A+B)κ` took `J` and `K` of the symmetrized
    transition density and `(A−B)κ` the exchange of the antisymmetrized one,
    a pass over the integrals each. Both, and the Tamm–Dancoff `Aκ`, are now
    assembled from `J(P)` and `K(P)` of the unsymmetrized `P = C_v κ C_oᵀ`
    and the transpose of that `K` (`tddft/operator.rs`).
  - *One pass a batch.* The Davidson solvers hand the operator every vector
    that has no image yet — the starting vectors, then an iteration's
    corrections — and the sum rule its three; the integral-direct interaction
    digests a batch of densities against integrals it evaluates once
    (`TwoElectron::build_general_many`, eight densities a pass at most, fewer
    when the budget holds fewer). Two thirds of a pass was evaluating the
    integrals. The screening is the reference's, fixed, and each density has
    accumulators of its own, so a vector's image is what it is alone, bit for
    bit, whatever shares its pass: the cut into passes shows in no number.
    The stored and fitted interactions contract a vector at a time, as
    before, with one exchange where they made two.
  - *A closed shell's kernel response samples one spin.* A response solve
    hands the exchange-correlation kernel the same matrix for both spins of
    the reference and of the direction; that call now takes
    `response_closed`, whose potential is the two-spin route's bit for bit.
    Every closed-shell coupled-perturbed Kohn–Sham consumer has it.
  - *Orbital symmetry labels cost a matrix product.* The overlap of the
    basis with its image under each operation was a loop over the points on
    one thread, 9 s for caffeine and run twice by an excitation job that
    labels its states. It is a product a chunk of points now, on the pool,
    and a molecule of no symmetry is labelled without the quadrature: every
    orbital of the trivial group is `A` and nothing deviates, which is what
    the quadrature said. The reported `deviation` of a symmetric molecule
    moves in its last digits.
  - *A group of accumulators shrinks with the densities of a pass*
    (`direct::group_size`) and is folded a matrix to a thread, each matrix
    taking its tasks in the order it always did: no bit of any build moves.
    The Tamm–Dancoff job holds 0.32 GB resident, the full response
    0.35 GB, where both held 0.24 GB.
  - *The plan of a Kohn–Sham response job carries no table.* It was priced
    with a reference's table of basis values, which neither its SCF nor its
    solve builds: 2.33 GB for caffeine, 0.33 GB now (the quadrature's
    scratch or a kernel response's, the larger), and the job runs under it.
    The other single-reference Kohn–Sham jobs are priced as they were.
  - *The solve reports itself.* Each Rayleigh–Ritz step is a progress event
    under `root/excitations/tda` or `root/excitations/tddft`: the iteration
    and the largest residual of the requested roots.
  - Not changed: the subspace of sixteen vectors a followed root. Thirty-two
    was tried: 270 products where the full response takes 284, and every
    excitation space between the two sizes diagonalized outright. And no
    time is quoted for an excitation job: no seconds-per-build constant has
    been measured for the integral-direct build.

- **A frequency job's displaced geometries, and a polarizability, cost a
  fraction of what they did** (2026-12-01). Found on the frequency job of
  caffeine at B3LYP/def2-SVP (24 atoms, 246 functions, 1242 fitting
  functions, 14 threads): 145 displaced energy-and-gradients at 16 s, 132
  SCFs for the IR intensities, and 132 polarizabilities for the Raman
  activities at 744 s each, 27 hours of the job.
  - *The exchange-correlation response kernel runs on the blocked, screened
    route.* `XcIntegrator::response` and `response_closed` walked a table of
    every basis value at every grid point, `nbf²` operations a point for each
    of the two densities and again for the assembly, and that was 85% of a
    coupled-perturbed Kohn–Sham solve. They now sample both densities and
    form `Φ·Aᵀ` a block of 128 points at a time over the block's significant
    functions, on the layout, the screening threshold and the fold of the SCF
    quadrature, and build no table. The pointwise action is the one it was;
    the two routes agree to 1e-12 of the response (the table route is kept
    in the tests as the oracle). One analytic polarizability of caffeine:
    744 s to 146 s, 2.36 GB resident to 0.50 GB, the tensor the same to
    4e-13 a.u. Every coupled-perturbed Kohn–Sham consumer takes the route:
    polarizabilities, Raman activities, the linear-response and stability
    kernels. Their numbers move at that level; no run id changes.
  - *The symmetric eigensolver above order 32 shares out its three cubic
    stages.* `tred2`'s product and rank-two update, the accumulation of the
    transformations and `tql2`'s plane rotations each walk rows of the work
    matrix and run over the pool, the rotations collected over sweeps so a
    row takes them while it is in cache. Every number is formed by the
    operations the classical routine forms it by, in its order: the result
    is that routine's to the bit at any thread count, and the classical
    routine is kept in the tests to say so. The inverse root of caffeine's
    fitting metric (order 1242), which every fitted SCF and every fitted
    gradient takes: 1.99 s to 0.90 s.
  - *A seeded SCF starts the warm-up at its corrected stage.* A displaced
    SCF started from the reference orbitals (`engine.hessian.seeded`, and a
    dynamics step's carried start) still ran the Hartree–Fock prelude and
    the uncorrected coarse-grid stage of the Kohn–Sham warm-up, which exist
    to get near a solution it started at. It now begins with a refresh, the
    functional's own Fock matrix and the defect correction at the carried
    density, and iterates the corrected stage (`ScfSettings::carried_start`).
    Skipping the warm-up altogether was tried first and was slower: fourteen
    iterations instead of seventeen, but every one of them the functional
    on its own grid, at three times the cheaper evaluation. The converged
    state is the same; the path and the last bits are not, for seeded runs
    alone.
  - *`engine.hessian.seeded` also seeds the dipole SCFs of finite-difference
    IR intensities* (`engine.ir_step`), which follow the Hessian at
    geometries as close to the reference as its own. Caffeine's seeded
    displaced step: 16 s to 14.3 s; its seeded frequency job with
    finite-difference IR intensities, 145 gradients and 132 dipole SCFs,
    runs in 2800 s at 2.5 GB resident.
  - *The gradient asks the budget for a wave of block tables.* The
    exchange-correlation gradient takes its 256-point blocks sixty-four at a
    time and asks for those blocks' derivative tables once
    (`gradient_wave_bytes`), where it asked for each table over the whole
    grid. `gradient_workspace_bytes` is the reference table and that wave,
    and with it the plan of every analytic Kohn–Sham gradient,
    optimization and frequency job falls: caffeine's frequency job from
    9.89 GB to 5.21 GB, its optimization from 7.89 GB to 3.21 GB. No
    result changes (the blocks fold in block order wherever a wave ends).
    The reference table the plans still carry is no longer built by an SCF
    and remains an over-quote.
  - *The ways through `MEM_EXCEEDED` are checked against the plan.* A
    request that is already density-fitted, by its own choice or the
    plan's, is no longer told to fit; a Fock route is offered only if the
    plan with it asks for less, and says so when that is still more than
    the ceiling.

- **The analytic gradient of a Kohn–Sham job, and with it a geometry
  optimization, runs on every core and in a fraction of the memory**
  (2026-11-30). Four causes, found by profiling a B3LYP/def2-SVP optimization
  of caffeine (24 atoms, 246 functions, medium grid, 14 threads) in which one
  energy-and-gradient took 145 s against 8 s for the energy alone, on one
  core:
  - *Becke weight derivatives in closed form.* The grid response
    differentiated the partition by forward-mode dual numbers, one evaluation
    of the whole partition per nuclear coordinate per grid point, each
    re-deriving the inter-centre distances: `O(N³)` a point. All `3N`
    derivatives now come from one `O(N²)` pass (the product rule over the
    cell functions, the owner's row by translational invariance), held in the
    tests to the dual-number route to 1e-13.
  - *The exchange-correlation gradient is summed in fixed blocks of 256
    points, one task a block.* It was a serial loop over the grid. A block
    sums its own points in grid order and the blocks are folded in block
    order, so the result is the same bits at any thread count. Each block
    samples its own derivative tables, where the whole grid's were held at
    once: 6.1 GB to 2.0 GB resident on the job above. What `plan` prices
    and what the budget is asked (`gradient_workspace_bytes`, the whole-grid
    tables) are deliberately unchanged, so no plan and no refusal moves;
    lowering them to the blocks is left to a change of the plan.
  - *`Matrix::matmul` and the tiled reductions no longer dispatch to the
    thread pool for a few hundred nanoseconds of arithmetic.* A dot product
    just over one reduction tile cost a pool dispatch; the product of the
    fitting metric's inverse root with itself (order 1242) made 1.5 million
    of them, 20 s and ten million context switches for a second of
    multiplication. Reductions under 64 tiles now run their tiles on the
    calling thread and a large product shares out its rows; tiles, fold tree
    and every result are bit for bit what they were.
  - *A rejected optimization step shorter than the trust radius is not
    evaluated again.* Halving the radius does not shorten such a step, so
    the retry was the same geometry, converged and differentiated again for
    the same rejection (minimum and saddle searches; the internal-coordinate
    driver already shortened its step). The trajectory is unchanged. A cycle
    now says how many evaluations it made (`Cycle::evaluations`), and the
    ECP, X2C and nuclear-energy searches find their accepted evaluation in
    the journal by that count: for the day between this entry and the next
    they counted one evaluation a rejection and refused a search with such
    a retry as inconsistent (`ecp/optimization`, PbH4 in the def2 suite).

  Energies are bit for bit the same. Gradients move at the 1e-13 Ha/bohr
  level (another summation order and the closed-form weights), and an
  optimization's steps with them: the caffeine optimization takes the same
  16 cycles to an energy 1.2e-10 Ha from the old one, in 373 s on 14
  threads; its energy-and-gradient takes 16 s where it took 145 s, 89 s on
  one thread. No run id changes. (This entry first set the 373 s against
  2682 s, which was the old build on 4 threads and not a like-for-like
  pair. On 4 threads the optimization takes 619 s, and on 14 threads 334 s,
  both measured with the build of 2026-12-01 above.)
- **A gradient job converges its reference once** (2026-11-23). The
  analytic gradient is assembled from the job's own single point instead of
  from a second convergence of the same SCF: restricted and unrestricted
  Hartree–Fock and Kohn–Sham, exact and fitted. Results and run ids are bit
  for bit the same on the jobs compared. Ethanol def2-TZVP HF gradient
  4.87 s to 4.1 s exact, 1.15 s to 0.87 s fitted; a followed UHF
  instability 0.57 s to 0.30 s. With a supplied initial guess or
  `engine.eri_kernel` the gradient is now that of the reported solution
  (the second SCF ignored both) and may move at the level of the SCF
  convergence. ROHF, environments, basis ladders, the Lebedev grid scheme
  and finite-difference gradients are unchanged.
- **A gradient job runs its stability check once** (2026-11-23). Under the
  default `check` the SCF runs the gradient makes after the job's single
  point (one for an analytic gradient, 6N for finite differences) each
  repeated the analysis and nothing read the answer. They no longer do;
  `follow` is unchanged. Results and run ids are bit for bit the same.
  Ethanol def2-TZVP HF gradient: 5.28 s to 4.77 s exact, 1.27 s to 1.16 s
  fitted; water def2-SVP MP2 gradient 0.29 s to 0.20 s.
- **The stability check of a density-fitted Hartree–Fock reference no longer
  costs more than its SCF** (2026-11-23). Fitted integrals now hand the
  closed-shell analysis its orbital blocks `(ai|bj)` and `(ab|ij)`, formed
  from the fitted factors, where every Davidson product used to be a fitted
  exchange build. Whole energy jobs with the default `check`, 14 threads:
  ethanol def2-TZVP 4.86 s to 0.53 s (exact integrals 1.25 s), benzene
  def2-SVP 4.0 s to 0.61 s, ethanol def2-SVP 1.27 s to 0.22 s; the fitted
  ethanol def2-TZVP gradient job 10.0 s to 1.3 s (exact 5.2 s). Energies are
  bit for bit the same; reported stability eigenvalues move in the
  fourteenth digit; classes and product counts are unchanged. Molecules
  whose blocks would exceed both 512 MiB and the fitted factors keep the old
  route, as do fitted UHF and ROHF analyses.
- **The statevector simulator scales with threads** (2026-11-21). On a
  register of more than 16 qubits a circuit's consecutive gates are applied
  as a run to one cache-sized group of amplitudes at a time, groups on
  separate threads, instead of one sweep of the whole register a gate; a
  gate is one parallel region whatever its target; `Swap` is one sweep
  instead of three. On 14 threads of an Apple M4 Pro, 500 random gates take
  0.27 s at 24 qubits (was 2.56 s) and 1.21 s at 26 (was 12.6 s); a
  26-qubit Fourier transform 1.97 s (was 31.3 s). One thread is 1.1 to 1.5
  times faster at 24 and 26 qubits. Every amplitude, outcome and expectation value is bit for
  bit the same. Registers of 16 qubits now run serially (the pool was
  slower there), so `PARALLEL_THRESHOLD_QUBITS` is 17, and
  `statevector::Options` has a new field `local_qubits` (default 16; `0`
  restores one sweep a gate). Against Qiskit Aer 0.17.2 on the same
  circuits: 2.8 to 3.4 times faster on 14 threads for random and layered
  circuits at 20 to 26 qubits, 1.4 to 1.6 times for the Fourier transform.
- **The static Linux executable scales with threads** (2026-11-21). The
  `qemicore` binary built for a `*-linux-musl` target now uses mimalloc
  (a new dependency, MIT, compiled from C) in place of musl's allocator,
  which takes a lock per allocation. Benzene/cc-pVDZ on 14 cores of a 64-bit
  ARM virtual machine: stored-integral HF 7.35 → 2.49 s, density-fitted HF
  16.72 → 12.24 s, B3LYP 9.92 → 6.12 s, MP2 8.93 → 2.57 s; unchanged on one
  thread; every energy and property bit for bit the same. The lock file
  changes, so the release identity does; other targets are built as before.
- **The default stability check of a closed-shell Hartree–Fock run from MO
  blocks** (2026-11-01). When the exact integrals are held (dense or packed),
  `rhf::analyse_stability` forms `(ai|bj)` and `(ab|ij)` once
  (`TwoElectron::response_blocks`, `qemicore-ints/src/repulsion/response.rs`).
  It then answers all four rotation classes by matrix–vector products
  (`soscf::MoRhf`) instead of a pass over the integrals per product. These are the
  same operators summed differently; stability eigenvalues move in the last
  digits. Fitted, direct, UHF and ROHF analyses keep the density route.
  Ethanol/cc-pVDZ on one thread with the default check: HF 1.46 → 0.62 s,
  MP2 1.53 → 0.67 s, at 19 MB more peak memory.

- **Exact two-electron integrals held once per symmetry class** (2026-10-31).
  The default dense Fock build now stores the native engine's integrals
  8-fold packed (`Repulsion::Packed`, `qemicore_ints::PackedEri`) and
  contracts J and K from that form; MP2 transforms the packed integrals
  directly. Unpacking reproduces the old dense array to the bit, and MP2
  on the packed form is bitwise MP2 on the array; SCF energies move in
  the last bits (ethanol HF and MP2: 1.1e-12 Eh). Ethanol/cc-pVDZ on one
  thread: peak memory HF 291 → 62 MB, MP2 330 → 87 MB; the default
  stability check 3.2 → 1.7 s. Consumers that index the full array still
  get it, unpacked on first read.

- **Two-electron integrals 12× faster** (2026-10-31). The
  McMurchie–Davidson engine skips primitives whose contraction coefficient is
  zero (the padding with which generally contracted sets such as cc-pVDZ are
  stored; also in the one-electron kernels), evaluates the shells of one
  generally contracted family together so each primitive quartet's Boys
  ladder and Hermite table serve every member combination, builds pair data
  and ket factor lists once, replays the Hermite recurrence from a per-order
  step list, and keeps the Boys table point-major. The bra contraction weight
  now enters at the bra step, which moves integrals in the last bits (every
  path — dense, packed, per-quartet, dual-number — keeps the same
  association, so they still agree with each other to the bit). Ethanol/
  cc-pVDZ on one thread: integrals 4.77 → 0.38 s.

- **Matrix products and the MP2 transform** (2026-10-31). New deterministic
  GEMM, `qemicore_tensor::gemm` (row-major strided views; `Order::Serial`
  is `reduce::dot_real`'s arithmetic, `Order::Fused` uses `mul_add`;
  parallel over fixed output tiles, the same bits at any thread count; ~48
  GFLOP/s single-thread). The MP2 quarter transforms run on it, bitwise
  unchanged, and no longer hold the `o·v·n²` intermediate.

- **Kohn–Sham quadrature 9× faster, without the basis-value table**
  (2026-10-31). LDA/GGA energies and potentials for the SCF are integrated
  over fixed 128-point blocks with basis values computed on the fly and
  the density and potential formed by `gemm` (`qemicore_dft::xc::blocked`),
  with primitives below `AO_CUTOFF = 1e-15` screened. DFT energies move in
  the last bits (ethanol B3LYP: 2e-13 Eh). Response, London, geometry,
  sampled and meta-GGA (τ) routes keep the table, now built lazily.
  Ethanol/cc-pVDZ B3LYP on one thread: 12.3 s / 500 MB → 1.7 s / 69 MB.

- **Kohn–Sham SCF warm-up** (2026-11-01). A Kohn–Sham term on a grid
  finer than `coarse` first iterates on the coarse grid, then on the coarse
  grid plus a frozen defect correction (the real grid minus the coarse one,
  renewed at refresh densities); convergence is tested only on the real
  grid's own Fock matrix, by the unchanged criterion. RKS only (on a
  degenerate open shell the path chose a different UKS solution). Energies
  move in the last bits (≤2e-12 Eh measured); ethanol/cc-pVDZ B3LYP 1.71 →
  1.11 s, PBE 1.65 → 1.20 s. `ScfSettings::warmup = false` restores the
  plain iteration. A Hartree–Fock prelude was measured and is not used.

- **Where this leaves ethanol/cc-pVDZ against PySCF 2.13 on one core**
  (`tools/perf-bench`, `--stability off`): HF 0.49 s / 60 MB (PySCF 0.54 s
  / 119 MB), MP2 0.55 s / 87 MB (0.59 s / 156 MB), B3LYP 1.72 s / 69 MB
  (1.31 s / 381 MB); with the SCF warm-up, B3LYP 1.11 s / 70 MB.

### Changed behaviour

- **A band path starts from the mesh, and its eigenvalues move within the
  eigensolver tolerance** (2026-12-04). The eigensolver at a path point of a
  plane-wave `bands` job started from seeded random bands. It starts from
  the self-consistent bands of the nearest mesh point, carried onto the
  point's plane waves, each with a tenth of the seeded band added so that
  no state of the path point is missing from the start by symmetry
  (`bands::TRIAL_NOISE`), and it collapses a full search space onto half
  its ceiling (`davidson::Collapse::Half`). Every band still meets the
  tolerance on its own residual (`1e-7` Eh by default); the eigenvalues of
  the two silica paths moved by `1e-13` and `9e-9` Eh. The self-consistent
  cycle keeps the full collapse: the half one took a further 13–34% off the
  cycles above for the same energies to `2e-14` Eh, and doubled the cycles
  of a spin-polarised SCAN cell limited by eigensolver noise (69 → 144).

- **A space group read from rounded coordinates closes** (2026-12-04). The
  closure of a group — every product of two operations must be a listed
  operation — compared translations to `1e-12`, so α-quartz with its thirds
  written to ten digits was refused by `cell.plane_wave.symmetry =
  "space_group"`, by the symmetry search and by every caller of a detected
  group (`symmetry.operations: supplied operations are not closed under
  composition`): two screw operations compose to a translation `3e-11`
  from the third. A product now meets a listed operation within three
  times the site tolerance (each operation carries sites onto sites within
  the tolerance, so a product does within twice it), never less than
  `1e-12`; the identity is still held to `1e-12`. Coordinates rounded past
  the site tolerance carry fewer operations, as before: nothing is
  symmetrised.

- **A Gaussian Kohn–Sham cell job is not refused for its quadrature table**
  (2026-12-04). The values of every Bloch function at every grid point and
  k-point are the largest array of a `GTO-DFT` job — 8.3 GB for
  β-cristobalite in 6-31G on a 2×2×2 mesh, counted at 25.7 GB by the
  admission, which refused the job under a 24 GiB ceiling. When the ceiling
  has no room for the table beside the fitted tensors, every evaluation of
  the functional recomputes the values a batch of points at a time
  (`xc::sample_admitted`, 256 MiB of them) and gives the stored table's
  numbers to the bit: that job takes 28.4 s and 8.9 GB with the table held
  and 35.2 s and 1.2 GB under a 4 GiB ceiling, the same energy in every
  digit; PBE0 with `pair_storage = "unique"` under 6 GiB, 57.1 s and 3.5 GB
  where it took 52.7 s and 11.9 GB. The plan counts the table whole when
  the job fits with it and as one batch otherwise.

- **A fitted gradient differentiates the tensor its SCF read** (2026-12-04).
  It is assembled from the SCF's own fitted tensor and inverse root
  (previous *Performance* entry) where it formed a second fit through the
  explicit inverse metric. Ferrocene at PBE0/def2-SVP in C-PCM: 1.8e-8
  Eh/bohr from Richardson-extrapolated differences of the job's own
  energies on three components, where the second fit was 4.5e-7. Every
  fitted gradient, optimization, saddle search and Hessian of gradients, in
  the gas phase and in an environment, returns different numbers from this
  build on (up to 4.6e-7 Eh/bohr on that molecule; its harmonic wavenumbers
  within 0.9 cm⁻¹ of the build before, at a geometry optimized again).

- **A Kohn–Sham gradient in an environment is the gradient of the fitted
  energy** (2026-12-04). `qemicore_solv::gradient::run_kohn_sham` contracted
  the density of a density-fitted field with the exact four-centre
  derivative integrals — the defect the gas-phase and the Hartree–Fock
  environment gradients lost on 2026-11-23 — and above 120 functions an
  environment job's default reference is fitted. Ferrocene at PBE0/def2-SVP
  in C-PCM: 1.4e-5 Eh/bohr from a Richardson-extrapolated difference of the
  job's own energies on a carbon component, 3e-7 now. Solvated Kohn–Sham
  gradients, optimizations, saddle searches and frequency jobs above the
  fitted threshold return different numbers from this build on; a store
  written before it holds the old ones under the same identity. Jobs on the
  dense or direct build are what they were to the bit.
- **`engine.fock = "df"` is no longer refused on a derivative job in an
  environment** (2026-12-04). The refusal said the analytic expression
  differentiates the exact integrals; it differentiates the integrals the
  field converged on, and the default already resolved to the fitted build
  above 120 functions without being refused. The remediation that patched
  `/engine/fock` to `dense` is gone with it.
- **The gradient's field in a continuum forwards the functional's warm-up**
  (2026-12-04). A Kohn–Sham gradient, optimization or Hessian of gradients
  in C-PCM, COSMO or SMD converges each geometry's field under the same sum
  the single point does (`Sum::forwarding_warmup`). The converged state is
  the same; the path and the last bits are not, so those jobs' numbers move
  at the SCF convergence level. Point charges are left as they were.

- **`solve` over a circuit unitary reads its expectation values from shared
  states, and the commutator bound is summed in parts** (2026-12-03).
  - With `unitary: trotter` or `walk`, `⟨ψ|(U†)^b P U^a|ψ⟩` was the ancilla
    of the Hadamard test's own circuit, simulated from `|ψ⟩` for every word:
    2956 circuits for a three-vector Krylov space of twelve qubits. It is
    now `⟨U^b ψ|P|U^a ψ⟩` from the states the unitary reaches without its
    control, each computed once from the one before. The same number in
    another arithmetic: analytic energies move at rounding (`7e-13` Eh on
    that Krylov space), sampled ones drew the same shots on every case
    tried. The circuit a request exports is the one it was, and the route
    through it stays as `hadamard_test::Engine::simulated_amplitude`.
  - `data.trotter_bound.second_commutator_sum` of `circuit` (and the step
    counts read from it) is added an outer term at a time. One accumulator
    over every triple had lost `6e-11` of the sum for 1081 strings and
    `4e-9` for 3863; the sum moves by that. The first sum is the same bits.
  - A `solve` on more than 10 qubits with the `exact` unitary, refused
    until now, runs on the spectrum of its state's particle-number sector
    when that has at most 5000 states (see Added). Requests it does not
    cover are refused as they were, with a hint that names both ceilings.
  - Shots of a statevector admit 8 bytes for every 64 amplitudes against
    the memory ceiling where they admitted 8 an amplitude, so a sampled
    simulation fits a ceiling a third lower than it did.

- **A solvated single point converges its gas phase first, and a Kohn–Sham
  single point is planned at what its SCF holds** (2026-12-03).
  - *Order and path.* A closed-shell or unrestricted job in C-PCM,
    COSMO, SMD or SCCS reports its gas-phase iterations
    (`root/gas-phase/scf`) before the continuum's (`root/scf`), where it
    reported them after. The gas-phase numbers are the gas-phase job's to
    the bit, as they were. The field in the continuum starts from the
    gas-phase orbitals (and, with a functional in a cavity model, takes the
    functional's warm-up), so `diag.iterations` is another count and the
    solvated energy moves in its last digits (3e-11 Eh on caffeine); the
    run id does not. A restricted open shell, a job with an initial-guess
    provider and one on another integral kernel run as before. So does the
    field an analytic gradient converges for itself (a gradient job's after
    its reported single point, an optimization's at every geometry): from
    the configured guess, under the plain sum. A gradient job's reported
    energy and its gradient were one convergence run twice, equal to the
    bit; they are two convergences of one state now, equal to the threshold.
    A dielectric constant of 1 is still the gas-phase job to the bit, in two
    iterations. Features of the SMD residual correction that are first
    order in the solvated density (the distortion energy) move at 3e-8 of
    themselves against the vendored training records.
  - *SCCS.* The Fock matrix's dependence on the vacuum field is the analytic
    site derivative of the potential integrals where it was a central
    difference at two sites 1e-3 Bohr apart: it is the exact derivative of
    the grid energy now (1.2e-7 relative against a five-point difference at
    the default solve tolerance), where the difference left 2e-7 of the
    field term, a part in 1e5 of the whole derivative. `FIELD_STEP` is gone.
  - *Site potentials.* `qemicore_ints::site_potential::potentials` and
    `weighted_matrix` sum their integrals in the Hermite basis and drop
    primitive pairs bounded below 1e-20: embedding energies, SCCS energies
    and the unstored reaction field move at 1e-12 of themselves.
  - *Plan.* A Kohn–Sham single point on the ordinary contribution was
    planned at its Hartree–Fock plan plus a reference with a table of basis
    values on the whole grid, which its SCF never built (it runs the blocked
    quadrature): 2.49 GB for caffeine in def2-SVP, which held 0.47, and
    65 GB for four of them. It is
    planned at one evaluation's block scratch: 0.50 GB and 33.6 GB. Solvated
    single points follow (2.98 GB to 0.98 GB for caffeine in C-PCM, which
    holds 0.96). The SCCS field, which the old reference quote had been
    covering for, is quoted at what it allocates — the free-space kernels,
    three transforms' arrays, forty-five fields on the box and one wave of
    partial Fock matrices (`sccs::GRID_WAVE`, which now bounds them): 3.20 GB
    to 1.56 GB for caffeine's job, which holds 1.55. Every
    other family — gradients, optimizations, finite-field properties,
    range-separated and nonlocal functionals — is planned as it was.
    `ks_plan_admission` pins the new figure and runs each job at it.

- **Methodology audit fixes** (2026-11-30). A review of every method against
  its published theory; nine places where a label or a formula did not match
  what it named.
  - *MD infrared spectra*: `task.md.ir.quantum_correction = "harmonic"`
    multiplied the line shape by `βħω/(1 − e^{−βħω})` a second time (about
    seventeen-fold too much at 3500 cm⁻¹ and 300 K against a low band). The
    reported line shape, `ω²` times the dipole spectrum, already is the
    harmonic-corrected absorption, so `"harmonic"` now returns the same
    spectrum as `"none"`, at any temperature. Band positions do not move; a
    stored `"harmonic"` spectrum has other relative intensities under the
    same run id.
  - *Plane-wave smearing*: `plane_wave.energies.zero_width` for
    Methfessel–Paxton smearing is `(E + 3F)/4`, the combination that cancels
    its quartic error; it was the cold-smearing `(E + 2F)/3`. `E` and `F`
    are unchanged.
  - *Reaction paths*: the IRC step was the predictor of Gonzalez and
    Schlegel's method (one constrained minimum on the local quadratic model)
    under the method's name. **The corrector is now the default**
    (`engine.irc.corrector`, see Added): a default path is the published
    method's, is not the path computed before, costs more gradients
    (typically two or three more a step where the path bends) and has
    another run id. `engine.irc.corrector = {"max_iterations": 0}` is the
    old path; a result from before has no `irc.corrector`.
  - *Downfolded models*: a model with interactions carries a new typed term
    `one_body.double_counting`, without a number: the Kohn–Sham mean field of
    the model's own electrons is left in the one-body part.
  - *Circuits*: `qemicore_qir::pauli_rotation::emit` refuses a control inside
    the string's support instead of emitting a wrong circuit.
  - *Lattice surgery*: an estimate's model text no longer leaves the scheme's
    "routing and factories are not counted" unqualified beside tiles that
    include both.
  - *Single-site DMFT*: `energy_per_site` is the energy of the band as
    given, `E_kin + U⟨n↑n↓⟩ + mean_level · occupation`; the last term was
    left out. Nothing changes for a band whose mean level is zero (the Bethe
    lattice, nearest-neighbour model lattices); for a downfolded band or a
    supplied level list with a nonzero mean level the number moves by that
    term under the same run id. The stated uncertainty gains a fourth part,
    `|mean_level|` times the impurity's occupation against the lattice's.
    The finite-temperature block reports the same sum.
  - *ROHF canonicalization*: `rohf_convention = "davidson"` now builds the
    set published under Davidson's name — the average on the closed block,
    `F_α` on the open and virtual blocks. It built `F_β`, the average and
    `F_α`, which is no published set. Energies, gradients and observables are
    the same; the orbital energies of a `davidson` result are not, under the
    same run id, and its documents carry `sf-x2c-1e-rohf-davidson/2` and
    `native-model-surface/…/rohf-davidson/2` where they carried `/1`. The
    iterations run on the averaged blocks and Davidson's blocks canonicalize
    the open and virtual spaces at convergence (iterating on them fills an
    open level that falls under a closed one as closed), so the reported
    energies ascend within each space, not across them. `roothaan`, the
    default, is unchanged.
  - *Documentation only*: the Newton path of an ordinary Kohn–Sham run has
    no exchange-correlation kernel in its Hessian; the cRPA card records
    that the published graphene `U00` is not reproduced (+6% to +11%).

- **The reference rung's claim for a closed-shell job is keyed by the row of
  its elements** (2026-11-29). `MP2/cc-pV[DT]Z` claimed `−8.0/+11.3` kcal/mol
  for every closed-shell job, one interval over a population in which the
  second-row molecules are missed by far more (P₄ `+20.8`, SO₃, CCl₂ and S₄
  past ten). It is now `−5.0/+10.3` for a molecule of hydrogen to neon (65
  substrates, 11 of 11 held out inside) and `−20.8/+23.4` for one whose
  heaviest element is sodium to argon (26, 5 of 5), from the same residuals
  (`calibrate --set w4-11-rows [--check]`,
  `data/benchmarks/w4-11-row-classes.json`, rule
  `closed-shell-substrate-heaviest-row/1`). Every rung below composes its
  band with that term, so the whole ladder moves: a second-row closed-shell
  job's claims are about 12 kcal/mol wider at each level (`MP2/cc-pVTZ` 28.0
  where it was 15.9), and a first-row job's about 1 narrower. A second-row
  target between about 10.4 and 23.4 kcal/mol, which ran `MP2/cc-pV[DT]Z`,
  now runs the coupled-cluster composite when the job is eligible and is
  refused when it is not; the same request can resolve to another level, and
  so another run id, than before. Open-shell jobs, closed-shell jobs with an
  element past argon and selections with no job in hand keep the spin-class
  figure. A stored contract with the old term is recomputed under the same
  run id.
- **An answer job's climb runs its relation at one level and takes the
  claim once** (`answer.climb`, 2026-11-29). The tolerance was split
  `T/Σ|ν|` between the species and each was handed to the job-level
  contract alone, so a four-species relation could not be met below four
  times the narrowest claim and its species could land on different levels.
  Now one level is chosen for the relation — the cheapest every species is
  eligible for whose claim, the widest over the species' spin classes, is
  within the tolerance — each species is re-run with `task.target = T` and
  `task.level` naming it, and when the runs' own terms push the relation
  past its tolerance every species climbs together
  (`answer.climb.abandoned`). `answer.climb.species_tolerance` is the
  relation's tolerance and no longer a share; `answer.climb.level` and
  `before`/`after.level` and `.levels` are new; the single points' run ids
  are those of the pinned level. The verdict's `achieved` after a climb is
  `Σ|ν| ×` the runs' own terms as the job-level contract counts them, and
  `claimed` is the one level's claim.
- **A network's climb follows the same one-level rule** (`[network] climb`,
  2026-11-29). Each target's tolerance was split `T/Σ|ν|` between its
  species, a species in several targets took the tightest share, and each
  chose and escalated its own level. Now every target not met under the
  contract forms a group with the targets it shares species with — a
  species has one energy in a network — and the group runs at one level:
  the cheapest every species is eligible for whose claim, taken once per
  target and the widest over that target's species, holds each target's own
  tolerance. Species are re-run with `task.level` and `task.target` the
  tightest tolerance among their targets, each once: when the runs' own
  terms then leave a target past its tolerance it is reported not met at
  that level with the margin, and nothing is run again, so the jobs stay
  within the plan's `climb_jobs`. A target no level of
  its group holds is refused by name (`TARGET_UNREACHABLE` on the reaction;
  its species are no longer listed as refused). In `network.climb`:
  `reactions[].species_tolerance` is the target's tolerance and no longer a
  share; `reactions[].level` is new; `before`/`after`
  carry `level` or `levels`, `claimed` is one level's claim and `achieved`
  the runs' own terms once every species is at a contracted level. On
  H₂ + Li₂ → 2 LiH a tolerance of 41.7 kcal/mol now climbs to RHF/6-31G
  where the split needed four times that; a network that climbed before
  can land on other levels, and so other run ids.
- **A miss at `MP2/cc-pV[DT]Z` escalates to the coupled-cluster composite**
  for a closed-shell job that is eligible for it (2026-11-27), where it was
  delivered marked `TARGET_MISSED`.

- **Stability reports that are not instabilities of the job are notes**
  (2026-11-26). `SCF_UNSTABLE` fired on every ROHF state that differs
  from its UHF one and on any high-spin state with a lower multiplicity
  below it, saying "a non-collinear (GHF) solution lies lower … the
  reported energy is above the true Hartree-Fock minimum"; and on the
  Hartree-Fock reference of a multireference job. Neither is a saddle
  point of what was asked for. An open shell whose only negative class
  is spin-flip now raises the informational `SCF_SPIN_FLIP_LOWER`, and
  the reference of a CASSCF, NEVPT2, CASPT2 or SCI job
  `SCF_REFERENCE_UNSTABLE`; neither sets the status to `warn`. A real,
  spin (restricted closed shell) or complex instability is `SCF_UNSTABLE`
  as before. The eigenvalues in `diag.stability` are unchanged.

- **An IRC direction no longer arrives beside the saddle** (2026-11-25). The
  follower ended a direction when the mass-weighted gradient fell under
  `engine.irc.gradient_threshold`, and tested that right after the first
  step. One short step off a saddle the gradient is still under it, so a
  small `arclength` gave a path of three points a few µEh below the saddle
  with `reached_basin` true on both sides (HCN ⇌ HNC, HF/STO-3G, arclength
  2.13: 70 µEh). A direction now arrives only after its gradient has been
  above the threshold and has fallen back; one that never rises above it
  runs to `max_steps` and is `IRC_INCOMPLETE`. Paths that already left the
  saddle on their first step are unchanged, bit for bit.

- **A structure an optimization left a hair off a line is a linear molecule**
  (2026-11-24). A frequency job on a triatomic bent by `1e-8` to `1e-4` Å
  failed: `INVALID_INPUT` ("a Linear molecule of 3 atoms has 4 vibrational
  modes, got 3") below `1e-6` Å and `INTERNAL` ("the point group C2v implies a
  Nonlinear molecule, but the principal moments of inertia ... say otherwise")
  above it. Three places decided linearity at three tolerances. The vibrational
  analysis and the thermochemistry now share one test
  (`qemicore_opt::project::is_linear`: smallest principal moment at most `1e-8`
  of the largest), so such a structure gets `3N − 5` modes, both components of
  each bend, and the two-axis rotor — the numbers of the exactly linear
  structure. Its symmetry number is the linear molecule's (2 when it maps onto
  itself end over end along its axis at the strict tolerance), not the strict
  group's, which for such a structure can be a spurious `C3h`. This is what a saddle search
  that ends on linear water returns. The result carries the new info warning
  `GEOMETRY_TREATED_AS_LINEAR` when the strict point group is not a linear
  one. Exactly linear and clearly bent structures are bit for bit unchanged,
  and so is the optimizer's own rigid-body projection.
- **The gradient of a density-fitted reference is the gradient of its
  energy** (2026-11-23). A gradient job with `engine.fock = "df"` (and one
  that fell to the fitted build because the stored integrals did not fit in
  memory) contracted the fitted density with the exact four-centre derivative
  integrals, which is the gradient of neither energy: 1.9e-5 Eh/bohr from the
  finite difference of its own energies on water RHF/def2-SVP. It now
  differentiates the fit — three-centre and two-centre derivative integrals
  only (`qemicore_ints::df_gradient`) — and agrees with that finite
  difference to 2e-7. **Every fitted gradient job, optimization, numerical
  Hessian and saddle search returns different numbers than before**, by up to
  a few 1e-5 Eh/bohr in the gradient; identities are unchanged, so a store
  written by an earlier build holds the old numbers. Restricted and
  unrestricted Hartree–Fock and every functional that has a gradient;
  fitted ROHF keeps finite differences. See
  [the gradient of a density-fitted reference](doc/manual/16-derivatives.md#the-gradient-of-a-density-fitted-reference).
- **MD runs on fitted integrals, and no longer repeats a report-only
  stability analysis at every step** (2026-11-23). `task.prop = "md"` with
  `engine.fock = "df"` was refused and now runs on the gradient above.
  Under the default `engine.stability.mode = "check"` each step analysed its
  SCF and nothing read the result; the job's single point still analyses the
  starting structure, and `"follow"` still runs every step. Trajectories and
  identities are unchanged. Methanol in def2-TZVP, 20 steps: Hartree–Fock
  18.5 s exact against 6.7 s fitted, PBE 41.3 against 26.4, B3LYP 41.0
  against 39.3.
- **`qemicore submit` asks the scheduler for cores and memory** (2026-11-21).
  The script it wrote requested one task per node and nothing else, which
  most sites allocate as one core: the run then had one thread. `--cpus N`
  now asks for `N` cores on every node (Slurm `--cpus-per-task`, PBS
  `ncpus`), gives the workers' `srun` the same, and exports
  `RAYON_NUM_THREADS=N`. Without `--cpus` a Slurm job asks for whole nodes
  (`--exclusive`); a PBS submission without it is refused, where it used to
  be written with `ncpus=1`. `--memory-gib N` was passed to the run only; it
  is now also requested from the scheduler, as `N + N/8 + 1` GiB per node
  (`--mem`, `mem=`), and passed to every worker. `qemicore worker` and
  `qemicore-dist-worker` take `--memory-gib`; without it a worker's budget
  still has no ceiling. No result changes. Tested on rendered text, not on a
  cluster.
- **A distributed job waits for a worker that is not listening yet**
  (2026-11-21). The coordinator connected once; a worker still starting
  refused the connection and the job failed. The refusal is now tried again
  until the connect timeout (`engine.worker_timeouts`, 10 s by default). A
  job naming a worker that never listens therefore fails after that timeout
  instead of at once. The scheduler module's documentation said such a
  worker was dropped and its tiles computed locally; it never was.
- **`qemicore submit --worker-port` has no fixed default** (2026-11-21).
  Without the flag the workers listen on 47000 plus the batch job's number
  modulo 1000, so two distributed jobs on one node do not ask for the same
  port. It was 47000 for every job.
- **Stability Davidson iteration cap 40 → 60** (2026-11-01,
  `StabilitySettings::default().max_iterations`). The sextet FeCl ECP-UHF
  example's spin-flip solve needs 43 iterations since the integral kernel's
  last-bit changes. A solve that converged before stops at the same
  iteration with the same result. The canonical `engine.stability` of a job
  that asks for a check now records 60, so such jobs get a new identity.

- **Stockholder plans.** The reference-atom SCFs of `task.charges =
  "hirshfeld" | "cm5" | "hirshfeld-i"` are planned for the dense integrals
  they hold on the current thread pool, not for every shell quartet's kernel
  at once (2026-10-30). Water in cc-pVQZ with CM5 charges planned 24.1e9 bytes
  and was refused at the 4 GiB default; it now plans 1.83e9 against a
  measured 1.69e9 resident. The plan now depends on the worker count
  (`RAYON_NUM_THREADS`), by about 16 MB per worker in that basis.

- **Accuracy contract.** The reference-rung error model is now chosen by
  `mol.mult` (closed-shell or open-shell) before a level is selected. The same
  request text can resolve to another level and so another run id; pinned jobs
  keep their identities. Open-shell targets below 38.3 kcal/mol are refused.
- **Memory admission.** Displaced-Raman jobs, analytic Kohn–Sham
  polarizability jobs and Kohn–Sham single points admit their complete plan at
  entry and return `MEM_EXCEEDED` below it, where direct runs used to proceed
  down to a stage's own need. Planned bytes rise for Kohn–Sham jobs and fall
  for jobs with population analysis. Run ids are unchanged.
- **Plans price more.** Kohn–Sham analytic-gradient families and the
  Hartree–Fock stability analysis are now in `plan.memory.required_bytes`,
  and the all-electron drivers admit the whole stability analysis before the
  starting density is built. Analytic-infrared Kohn–Sham jobs admit a higher
  plan at entry than before.
- **Stability analysis.** The solve follows four roots from more starts and
  diagonalizes a class of at most 48 rotations outright, so such a class is
  `converged` whatever tolerance was asked. `SCF_UNSTABLE` may be raised where
  it was missed, and `follow` may follow a lower mode.
- **Results.** `diag.stability` and `diag.stability.search` are additive
  blocks; a result stored before 2026-10-12 lacks them and differs from a
  fresh computation under `--verify-cache` in `/diag`. `correlation.no_pairs`
  appears only when set, and `MP2_SMALL_GAP` is no longer raised on a sum with
  no pairs.
- **Resource budget.** `resource.budget` refuses a total when it names an
  omission; older stored resource documents recompute.
- **Refusals instead of panics** in the Cholesky, density-fitting and RI entry
  points for empty or over-ceiling inputs.
- **Kohn–Sham Hessians on a coordinate axis.** Gradient-corrected and hybrid
  ECP and X2C Kohn–Sham frequency jobs for a molecule lying along or near a
  coordinate axis were refused (`cphf.directional` / `cphf.open_shell`) and
  now run; a verified ECP search of such a molecule no longer fails after the
  search. No job that ran before changes.

### Added

- **Coupled cluster in a solvent or in external charges** (2026-11-26).
  Canonical `CCSD` and `CCSD(T)` energies of a closed shell over the dense
  integrals were refused with an environment. They run in the PTE scheme
  MP2 does: the environment's Fock term at the converged density is added
  to the one-electron Hamiltonian the method builds its Fock operator
  from, and held fixed. The method's reference-energy check passes to
  `1e-13` Eh in that Hamiltonian; its MP2 energy is the MP2 sum on the
  solvated orbitals (`1e-9`); its correlation energy is the library's on a
  directly converged field (`1e-8`); `(T)` runs. An open shell, the
  factorised routes, a truncation, PNO and ROHF methods, derivatives and
  EOM-CCSD stay refused, naming the environment.

- **Restricted open-shell Kohn–Sham energies** (2026-11-26).
  `method.method = "ROHF"` with a functional was refused ("the ROHF
  driver does not yet take a Fock contribution"). The driver now takes
  the exchange–correlation term into its two spin operators and combines
  them into its effective operator: ROKS, as a single-point energy at one
  basis. Checked against PySCF's `dft.ROKS` (OH/B3LYP-G to `4e-8` Eh;
  PBE and PBE0 cases to `3–6e-6`, the offset RKS and UKS already have for
  those functionals), against the RKS energy on a closed shell, and as an
  upper bound on the UKS energy. No second-order step and no stability
  analysis exist for it; a stalled DIIS takes up a level shift, which
  converges the hydroxyl radical with a pure functional. Its gradient,
  response and basis ladders stay refused, now at plan time.

- **MP2 in a solvent or in external charges** (2026-11-26). An MP2
  single point with `method.solvent` or `embedding` was refused. It now
  runs in the PTE scheme: the correlation energy of the orbitals and
  orbital energies converged in the environment, with the reference's
  reaction field held fixed. `solvation.energy_reported` reads
  `solvated_correlated` and the block's energies stay the reference's.
  Checked against the MP2 sum written out from the four-index integrals
  on a directly converged solvated field (`1e-10` Eh). Its derivatives
  and coupled cluster stay refused.
- **Symmetry labels of excited states** (2026-11-26). `task.irreps` on a
  CIS, TDHF, TDA or TDDFT job was refused. It now labels each state with
  the irrep of its spatial part in the molecule's largest abelian
  subgroup (`excitations.symmetry_group`, each state's `symmetry`): the
  product of the irreps of the orbital pairs the state lists, `"?"` when
  they disagree or an orbital has no label. Held to the dipole selection
  rules: every A2 state of formaldehyde and every gerade state of
  ethylene is dark, and no bright state is either. EOM-CCSD states are
  not labelled.
- **How much of its starting active space a CASSCF kept** (2026-11-26).
  `multireference.casscf.start_retained` gives, for each active orbital
  the optimisation started from, the fraction of it inside the optimised
  active space, and `ACTIVE_SPACE_MOVED` warns when one is essentially
  gone (under 0.1). N2 started on a pick of the sigma pair converges to
  the pi pair at the same energy as the pi window: both fractions are
  zero, where a result used to name the picked orbitals and say nothing.

- **A multireference job exports its own orbitals** (2026-11-25).
  `task.molden` and `task.cubes` on a CASSCF, NEVPT2 or CASPT2
  energy were refused, so the orbitals a job converged to could not be
  looked at. They now write the optimised core and external orbitals and
  the natural orbitals of the active space with their occupation numbers,
  as one set; `density`, `spin-density` and `esp` are of that density, and
  the result's orbital table says `reference = "natural"`. The energy
  written for each orbital is the expectation value of the mean-field
  Fock operator of the job's density — the Hartree–Fock orbital energy
  when the electrons fill the space, tested to `1e-7` Eh, and not an
  eigenvalue otherwise. Refused by name on selected CI, a selected
  wavefunction, the factorised routes, a derivative job, and for the cube
  names `homo` and `lumo`.

- **AVAS on a minimal reference** (2026-11-25). An AVAS label with a
  principal number — `task.active_space.atomic_orbitals: ["N 2p"]`,
  `["Fe 3d"]`, `["O 2p", "H 1s"]` — names a shell of the STO-3G minimal
  set, the reference of the published method, instead of every shell of
  that angular momentum in the working basis. The space is then the same
  in every basis: N₂ `"N 2p"` is (8e, 7o) in 6-31G and in cc-pVDZ, where
  `"N p"` is (8e, 12o) in cc-pVDZ. The spaces are those of PySCF's
  `avas.avas(..., minao="sto-3g")` on four pinned cases. A bare letter
  keeps its meaning and its results, bit for bit. Read on the all-electron
  molecular routes; refused by name on the ECP, X2C, retained-interaction
  and periodic routes, for a shell the minimal set lacks, and when a job
  mixes the two kinds of label.

- **An active space of orbitals named one by one** (2026-11-25).
  `task.active_space.selection = "picked"` with `picked_orbitals`, 1-based
  numbers of the reference's canonical orbitals (the numbering of a `mo:<n>`
  cube), in any order and not necessarily adjacent: `[4, 6]` is HOMO−1 and
  the LUMO of water. Every other occupied orbital is core, so the counts
  follow from the list. The reference's columns are moved into the window's
  pattern and nothing is rotated (`qemicore_corr::active::picked`), so a pick
  that is the window is the window job bit for bit. All-electron closed-shell
  `CASSCF`, `NEVPT2`, `CASPT2` and `SCI` energies of the lowest state on the
  dense integrals; `SCI` computes in the picked orbitals as they are, the
  other three start from them. Refused elsewhere by name: derivatives (a pick
  names orbitals by their place in the energy order, which two orbitals can
  exchange when the nuclei move), open shells, a frozen core, state averages,
  factorised, ECP and X2C routes, exports, resource and dynamics estimates.
  Validated by its own properties (`tests/tests/picked_space.rs`), with no
  external reference program.

- **MD with bonds to hydrogen held fixed** (2026-11-23).
  `task.md.constraints = "h-bonds"` holds every bond between a hydrogen and
  a heavier atom at its starting length (RATTLE), removing the vibrations
  that set the time step; `md.constraints` lists the pairs and each removes
  a degree of freedom. On water and methanol (RHF/def2-SVP, 300 K) a held
  run at 1.5 fs conserves energy as a free run at 0.5 fs does — a third of
  the SCFs for the same simulated time (methanol, 120 fs: 9.1 s against
  25.4 s) — and 3 fs runs where the free molecule is refused. `nve` and
  `bussi`; not Langevin. A constrained ensemble is not the free one and is
  not corrected back. Opt-in; `qemicore_opt::md::Settings` has a new field
  `constraints` (empty by default).
- **An MD sample that finds its own start** (2026-11-23).
  `task.md.equilibration = "auto"` discards the equilibration prefix that
  leaves the most statistically independent frames (Chodera 2016) instead
  of the first fifth; `md.samples.discarded` reports it, and the choice is
  never worth fewer effective samples than the default rule. The trajectory
  is unchanged. Water RHF/STO-3G, 4000 steps: 153 frames kept instead of
  115 from an equilibrium start (32 frames discarded, not 801); from a
  stretched start 1984 discarded and a mean closer to the equilibrium one.
  Opt-in; the default and every existing identity are unchanged.
- **An MD trajectory checked against PySCF** (2026-11-23). From the same
  positions and velocities, water in def2-SVP over 20 steps of 0.5 fs
  follows PySCF 2.13.0's velocity-Verlet trajectory to 9e-9 bohr and 1e-10
  Eh for Hartree–Fock, and to the two quadratures for PBE (5e-5 bohr on the
  default grid, 2e-6 on `fine`). A fixture and a test
  (`tests/fixtures/md-pyscf`, `tests/tests/md_pyscf_reference.rs`); no code
  changed.
- **A basis set adapted to the molecule** (2026-11-21). `method.basis_adapt`
  re-contracts the job's basis set for its molecule before the job runs: the
  same primitives and the same number of functions, with contraction
  coefficients that minimise the molecule's closed-shell Hartree–Fock energy
  (conjugate gradients with an approximate Newton preconditioner read from
  the Fock matrix the gradient needs; one integral-direct Fock build in the
  primitives a step, no four-index array). The job runs in the adapted set
  and reports it under `basis_adaptation`, with the Hartree–Fock energy in
  the published contraction, in the adapted set and in the primitives —
  ordered `primitive ≤ adapted ≤ published` by construction. Measured on H₂O,
  NH₃, HF and CO: 87 to 305 mEh in STO-3G (70 to 97% of the distance to the
  primitives), 33 to 68 mEh in def2-SVP (98 to 99.5%), 4 to 7 mEh in 3-21G
  and 6-31G, 2 to 4 mEh in cc-pVDZ, in 5 to 13 steps and 7 to 15 SCF
  calculations. Hartree–Fock being variational, the adapted set is the more
  accurate one for the total energy: over thirteen molecules its mean
  distance above RHF/cc-pVQZ fell from 108.7 to 58.7 mEh in def2-SVP, 1180.9
  to 1042.4 in STO-3G, 34.3 to 31.3 in cc-pVDZ, and it was at or below the
  published contraction for every molecule in every set. Closed shells only;
  the objective is the Hartree–Fock energy. A difference of energies is not
  bounded that way: on ten small closed-shell reactions against RHF/cc-pVQZ
  the mean
  absolute error of the reaction energy went 2.5 → 1.0 kcal/mol in def2-SVP,
  stayed at 1.4 in cc-pVDZ, 3.4 → 3.6 in 3-21G and 8.5 → 8.6 in 6-31G, and
  rose 12.7 → 16.0 in STO-3G.
- **MD steps may start their SCF from the step before** (2026-11-22).
  `task.md.scf_start = "previous"` starts each step's SCF from the previous
  step's occupied orbitals, re-orthonormalized at the new geometry, on
  analytic RHF and UHF gradients; `md.scf` reports the iterations. Opt-in:
  the default trajectory is unchanged to the bit. Measured: 15–20% fewer SCF
  iterations, no wall-time gain on stored exact integrals, 1.13× on the
  integral-direct build.
- **MD trajectories can be continued and exported** (2026-11-22).
  `task.md.final_state = true` reports where a trajectory ended,
  `task.md.velocities` starts one from given velocities, and the new
  `qemicore trajectory --request <job> --result <result>` writes the
  continuation job (`--continue <file> [--steps n]`) and the stored frames
  as extended XYZ with energies and forces (`--extxyz <file>`). A long run is
  a chain of jobs; there is still no checkpoint during a run.
- **The engine chooses the basis set** (2026-11-22). `method.basis = "auto"`
  takes the first treatment of a fixed, ordered list that the job admits, is
  within the size it is offered at and fits the memory ceiling: for a
  correlated method `cc-pV[TQ]Z`, `cc-pV[DT]Z`, then single sets; for a
  Hartree–Fock or Kohn–Sham method def2-QZVP, def2-TZVP, def2-SVP. The job
  is the job naming the chosen set — same run id, same energy to the bit —
  and the result's `basis_selection` reports what was considered and why,
  with the last increment against the next smaller set for a single set on
  an energy job. `qemicore plan` plans the chosen job. An omitted
  `method.basis` is still STO-3G.
- **A tolerance on the basis-set error** (2026-11-22).
  `method.basis_auto.tolerance` (`"1 mHa"`, `"0.5 kcal/mol"`) with
  `basis = "auto"` runs an energy job in successively larger treatments —
  `cc-pV[DT]Z` then `cc-pV[DTQ]Z` for a correlated energy, def2-SVP, TZVP,
  QZVP for a one-determinant one — and stops at the first whose estimated
  basis-set error is within the tolerance. The estimate is the ladder's own
  residual, or the increment from the set before. A tolerance nothing meets
  ends at the largest treatment with `basis_selection.climb.met = false`.
- **A tighter basis-set error estimate for ladders** (2026-11-22). The climb
  estimates a ladder's error from its rung energies: the last Hartree–Fock
  increment plus a share of the last correlation step — all of it for
  `cc-pV[DT]Z`, the spread between `X⁻³` and `X⁻⁴` (0.267) for `cc-pV[TQ]Z`.
  Held against recorded cc-pV5Z and `[Q5]` energies of seven molecules: at
  or above the error in 17 of 17 cases. On water the smallest tolerance met
  falls 43.8 → 17.9 mEh (MP2), 19.4 → 13.4 (core frozen), 42.4 → 17.7
  (CCSD(T)). The climb now runs cc-pVDZ, `cc-pV[DT]Z`, `cc-pV[TQ]Z`; a
  ladder job's own `unc` basis term is unchanged.
- **cc-pV5Z** (2026-11-22). cc-pV5Z and cc-pV5Z-RIFIT are vendored for H–Ar
  from the Basis Set Exchange (one retrieval; h and i functions), so
  `cc-pV[Q5]Z` and `cc-pV[TQ5]Z` ladders run and a fitted MP2 in cc-pV5Z has
  its auxiliary set. H₂ in the vendored set matches PySCF to 1e-8 Eh. The
  climb to a tolerance goes on to `cc-pV[Q5]Z`: on water the smallest
  tolerance met falls 13.4 → 5.3 mEh (MP2, core frozen) and 17.9 → 7.7
  (all-electron), in 1.9 s. Held against cc-pV6Z energies recorded with ORCA:
  the estimate covers the error in 8 of 8 cases, thinly (1.3×) when the core
  is correlated. Coupled cluster in cc-pV5Z is refused past 200 correlated
  orbitals, so its climb stops at `cc-pV[TQ]Z` on water.
- **The ladder estimate by how the correlation energy converges**
  (2026-11-22). A wider reference (twelve molecules to cc-pV5Z, eleven to
  cc-pV6Z) showed the estimate fell short where convergence is slow — argon
  with the core frozen: 4.1 mEh stated, 4.7 missed — and was ten times too
  wide for first-row molecules with the core frozen. The climb now reads the
  regime from the job. Core frozen and no atom past neon: 0.131 of the last
  correlation step at `cc-pV[Q5]Z` (water 5.3 → 3.4 mEh). An atom past neon,
  or a first-row core correlated: the whole step from `cc-pV[TQ]Z`, none at
  `cc-pV[DT]Z` (water all-electron 7.7 → 17.7 mEh). The core of an atom past
  neon correlated: no estimate, `met` stays false. At or above the error in
  all 50 recorded cases where an estimate is offered.
- **`basis = "auto"` freezes the core** (2026-11-22). An MP2 or
  coupled-cluster job with `basis = "auto"` that names no
  `method.frozen_core` runs with the conventional core frozen and reports the
  count as `basis_selection.frozen_core`; the sets `"auto"` offers have no
  core functions, and a correlated core's basis-set error cannot be
  estimated in them. `frozen_core = "none"` keeps all electrons. A job that
  names its basis set is unchanged. **This changes the energy of `"auto"`
  jobs of the earlier builds of this day**: water MP2 is now the
  frozen-core energy (-76.363197 against -76.406009 Eh at `cc-pV[TQ]Z`).
- **One adapted set for several molecules** (2026-11-22).
  `method.basis_adapt.shared_with` lists other species; one set is adapted
  to the sum of the Hartree–Fock energies of all of them (the species set
  1000 Bohr apart and adapted as one molecule), the job runs on its own
  molecule in it, and `basis_adaptation.shared` reports every species'
  energy. Sharing keeps the cancellation of basis-set error that separately
  adapted sets lose: mean reaction-energy error with adapted exponents 16.7
  → 4.4 kcal/mol in 3-21G, 35.4 → 25.6 in STO-3G, 2.6 → 1.7 in def2-SVP; it
  beats the published set only in def2-SVP (2.5 → 1.1 with coefficients).
  Also measured and recorded in the manual: on MP2 single points of five
  small molecules the `cc-pV[DT]Z` ladder is more accurate (53.5 mEh from
  `cc-pV[TQ]Z` against 76.5 for the best adapted set), faster (0.10 s against
  1.9) and smaller in memory (66 MiB against 557) than any adaptation.
- **A basis set contracted for the correlation energy** (2026-11-22).
  `method.basis_adapt.objective = "mp2"` contracts the job's set to the
  molecule's MP2 natural functions (`qemicore_corr::basis_natural`): the
  unrelaxed MP2 density in the primitives, its on-atom block averaged over
  the atoms of an element and over `m`, diagonalised, the functions of
  largest occupation kept. The lowest in MP2 total energy of that, the
  Hartree–Fock-adapted and the published contraction is kept and reported
  (`basis_adaptation.correlated`). On H₂O, NH₃, HF, CO and N₂ the natural
  contraction lowers the MP2 total energy below the published set's in 25 of
  25 cases — by 5 to 13 mEh in 3-21G, 6-31G and cc-pVDZ, 33 to 69 in
  def2-SVP — where the Hartree–Fock-adapted set raises it in 5. Closed
  shells, at most 120 primitive functions, published exponents.
- **Adapted exponents** (2026-11-21). `method.basis_adapt.exponents = true`
  also moves the exponents of the primitives down the Hartree–Fock energy,
  the coefficients re-optimised after every move (BFGS on the logarithms of
  the exponents, the gradient by central differences at fixed coefficients
  and fixed density, one Fock build a point, the points in parallel;
  exponents of a block kept a factor of 1.05 apart). Beyond the
  coefficient-only result, on H₂O, NH₃, HF and CO: 529 to 1011 mEh in STO-3G,
  216 to 389 in 3-21G, 9 to 19 in 6-31G, 7 to 10 in def2-SVP, 3 to 4 in
  cc-pVDZ. Water in STO-3G reaches −75.826 Eh with seven functions, below the
  published 3-21G (−75.585) with thirteen. Cost: 148 to 582 SCF calculations
  and 1248 to 5600 Fock builds, 0.8 to 19 s on those molecules — a quarter
  of the time of differencing converged energies (2026-11-22). Over
  thirteen molecules the mean distance above RHF/cc-pVQZ falls from 1180.9
  to 245.3 mEh in STO-3G, 530.5 to 209.0 in 3-21G, 85.7 to 69.2 in 6-31G,
  108.7 to 48.1 in def2-SVP and 34.3 to 26.9 in cc-pVDZ. Reaction energies
  do not follow: mean absolute error on ten reactions 12.7 → 35.4 kcal/mol
  in STO-3G, 3.4 → 16.7 in 3-21G, 8.5 → 9.3 in 6-31G, 2.5 → 2.6 in def2-SVP
  and 1.4 → 1.2 in cc-pVDZ — adapted exponents are for one molecule's
  energy, not for a difference between molecules.
- **A basis set by its text** (2026-11-21). `method.basis_definition` gives a
  `.qbas` document that is not vendored — an adapted set — and `method.basis`
  names it by the name its content determines (`adapted-` and sixteen hex
  digits of the content hash). The document is verified as a vendored file
  is. Library: `qemicore_basis::library::{register_derived, derived_name}`.
- **`solve` writes the circuit of its method** (2026-11-21). `export:
  ["qasm3", "qir"]` on a solve request (`qemicore solve --qasm <file>
  --qir <file> [--qir-version 1|2]`) puts `data.circuit` on the result: the
  Hadamard test of one application of the method's base unitary — the
  product formula at the evolution time the method chose, or the
  qubitization walk — with the ancilla measured, as OpenQASM 3 or QIR,
  with its registers. The circuit starts after the preparation of the
  initial state; the deeper circuits of a method repeat its controlled
  block (`solution.cost.max_depth` times in the deepest). The `exact`
  unitary is an oracle with no circuit, and subspace expansion and
  sample-based diagonalisation apply no unitary: an export is refused for
  both, by field. A request that asks for no export, and its result, are
  unchanged. Library: `qemicore_estim::hadamard_test::Engine::circuit`.
- **Cluster use** (2026-11-21), run in containers only (static binary on
  CentOS 7 to Debian 13; Slurm 24.11 with one node; a distributed run
  between two containers), not on a production cluster.
  `qemicore submit` takes several job files as one array job (Slurm
  `--array`, PBS Pro `-J`, Torque `-t`) and a third scheduler, `torque`
  (`-l nodes=N:ppn=C`). `--threads <N>` on any command sizes the thread
  pool. The release workflow builds two more Linux archives: x86-64-v3
  (AVX2 and FMA) and aarch64. CI builds the static Linux binary, runs one
  job with it at two thread counts and runs it inside CentOS 7 and Rocky
  Linux 8 and 9 images (`linux-static`, not yet blocking). The manual has a
  section "Running on a cluster" ([doc/manual/03-running.md](doc/manual/03-running.md)).
- The ωB97M-V, seminumerical-exchange and density-screened routes run the
  density analyses and exports of their converged state (2026-10-30):
  `task.bond_orders`, every `task.charges` scheme (Hirshfeld, CM5,
  Hirshfeld-I, Becke, Bader, CHELPG, MK, RESP) with its controls,
  `task.multipoles`, `task.cubes`, `task.molden` and `task.fchk`, through the
  native route's code. Previously refused as `UNSUPPORTED`. Still refused:
  derivatives and response, a RESP ensemble, `task.localize`, `task.irreps`.
  For ωB97M-V water/cc-pVDZ the Mayer indices match PySCF's density to 2e-7.
- Numerical derivatives of correlated energies, and semi-numerical Hessians
  (2026-10-30). MP2, CCSD and CCSD(T) (closed shell on RHF, open shell on
  UHF; MP2 exact or RI, coupled cluster dense) now run `gradient`,
  `optimize`, `saddle`, `irc` and `frequencies`: central differences of the
  method's total energy (`task.step`, default 1e-3 bohr, 6N energies per
  gradient), and for a Hessian central differences of that gradient
  (`engine.hessian_step`, 6N(6N + 1) energies), stated by the Info warning
  `NUMERICAL_GRADIENT` and priced by `plan`. The ordinary executor used to
  refuse these because its driver differenced only the reference energy;
  it now differences the correlated total, and a test holds the MP2 gradient
  away from the RHF one. Within 1.5e-7 Ha/bohr of PySCF's analytic MP2
  gradient on water/cc-pVDZ, the MP2 minimum within 6e-6 bohr and 0.01°,
  MP2/6-31G wavenumbers within 6e-3 cm⁻¹ of differences of PySCF's analytic
  gradients. SCAN on a restricted closed shell and Hartree–Fock in C-PCM,
  COSMO or external charges gain `frequencies`, `saddle` and `irc` from a
  Hessian of central differences of their analytic gradients (Info warning
  `SEMI_NUMERICAL_HESSIAN`). Still refused, by name: PNO levels and
  frozen natural orbitals, factorised coupled cluster, `neb`, `anharmonic`
  and `md` on these routes, correlated IR/Raman intensities, intensities in
  an environment, analytic IR/Raman/Hessians for SCAN, open-shell SCAN
  Hessians. Capabilities: `numerical_derivatives`.
- `method.functional = "B3LYP-G"` (or `"B3LYPG"`), B3LYP as Gaussian defines
  it, with the RPA-fitted VWN as its local correlation; and `"vwn-rpa"` as a
  `method.xc` component (2026-10-29). `B3LYP` is unchanged and is still the
  VWN5 definition (ORCA's, Turbomole's). The two differ by 37 mEh on
  water/def2-SVP; `B3LYP-G` reproduces PySCF's `B3LYP` to 1e-6 Eh closed
  shell and 2e-8 Eh for an open shell, and both semilocal parts match libxc's
  `B3LYPG` and `B3LYP5` pointwise to 1e-10. D3(BJ) and D4 accept it with the
  one B3LYP row simple-dftd3 and dftd4 use for every variant. New job, new
  run id: nothing that ran before changes.
- Result fields a viewer needs without a second parser (2026-10-28):
  `opt.trajectory`, the start and every accepted cycle's structure with its
  energy and forces, on minimizations, saddle searches and NEB endpoint
  optimizations (not the internal-coordinate driver); `orbitals`, the
  reference's orbital energies, occupations and frontier indices, beside a
  `task.molden`, `task.cubes` or `task.fchk` export of an ordinary
  RHF/UHF/ROHF/RKS/UKS job; and `run.files`, the files the invocation wrote,
  each cube paired with its `task.cubes` entry. All additive. An optimization
  stored before 2026-10-28 lacks `opt.trajectory` and is recomputed rather
  than served.
- Point-charge Ewald sums for slabs (`2d_vacuum`) and wires (`1d_vacuum`), a
  truncation bound for the bulk energy, and `cell.kmesh` diagnostics.
- ECP and X2C routes: static valence polarizability (ECP Hartree–Fock),
  octupole and hexadecapole moments, cube and Molden exports, opt-in SCF
  stability evidence, ROHF window active spaces, and X2C allocation, THC,
  joint and factory-scenario resource options.
- Resource estimates: opt-in per-encoding logical counts with an
  Azure-named export (key names checked against documentation only), factory
  scenarios through the `QecScheme` trait, a basis-incompleteness term for MP2
  ladders.
- Uncertainty: group-level split-conformal estimator, spin-class and
  reference-flag class models on W4-11, a geometry-envelope screen, and
  `calibrate ingest-set` for a benchmark set the user holds.
- Spin-labelled orbital cubes for open-shell references.
- Rust APIs without a job surface: density-fitted RHF forward-AD gradient,
  derivative-order certificates, a complex scalar generic over `Real`, a
  differentiable invariant-subspace split, enclosed s-type AO integrals and an
  enclosed orthonormality correction.


### Removed

- **Dominated methods** (2026-11-18). An audit found thirteen implemented
  methods that another implemented method matches or beats on time, memory
  and accuracy together, and two superseded implementations with one caller
  each. They are gone: code, tests, method cards and job members. There is no
  compatibility alias — a removed job member is an unknown field and the job
  does not parse; cache identities of kept, numerically unchanged routes did
  not move.

  What was removed, and what dominates it:

  1. Selected CI: the pairwise matrix search — the string index (same matrix
     to the bit, 2–3× faster).
  2. Plane waves: zero-width extrapolation over a smearing-width ladder
     (`qemicore_pw::smearing`, library only) — the single-run cold-smearing
     estimate.
  3. Plane-wave mixing: recycled slow modes — the default Pulay–Kerker step.
  4. Plane-wave mixing: periodic Pulay — the same.
  5. Plane-wave mixing: restarted Pulay — the same.
  6. CPKS block solver: seed recycling (`cphf::block::Seeds`, library only) —
     the unseeded solve.
  7. Hindered rotors: the rigid scan-grid refinement driver
     (`thermo::rotor::scan::refinement`, library only) — the joint model-grid
     and spectrum refinement.
  8. Hindered rotors: the relaxed scan-grid refinement driver
     (`scan::relaxed::refinement::run`, library only) — the same.
  9. DMFT: the Fock-space impurity solver `qemicore_wannier::impurity` —
     `active_ed` behind the solver seam (`Bath`, `hybridisation`,
     `MAX_BATH_SITES`, `MAX_FREQUENCIES` moved to `qemicore_wannier::dmft`).
  10. Learned providers: the AI-generated-orbitals research result
      (`research:orbitals-v0`) — the SAD-Fock start.
  11. Learned providers: the learned active-space selector — the
      deterministic selection rules.
  12. Learned providers: the first learned guess (`learned:v1`) — the
      pair-density guess (`learned:v2` then, `learned:v3` now).
  13. Energy readout: the basis-rotation scheme
      (`qemicore_estim::basis_rotation`) — the grouped readout.

  And, each with its one caller re-pointed: the earlier bounded SC-NEVPT2
  (`qemicore_corr::nevpt2`) — `qemicore_corr::mrpt::nevpt2`; the dense-model
  PNO-LCCSD(T) drivers (`cc::pno::{run, factorized::run,
  convergence_series}`) — the PAO-domain model `cc::pno::domain`.

  What a user of an earlier build notices:

  - **Job members that no longer exist** (unknown field, the job does not
    parse): `method.multireference.connections`;
    `cell.plane_wave.mixing.period`, `.restart` and `.recycle`;
    `method.pno.convergence` (the dense-only convergence series, with the
    result's `coupled_cluster.pno.convergence`). The result member
    `multireference.selected_ci.connections` is gone with the first.
  - **Energy readout.** `estimate.energy.scheme.kind = "basis_rotation"` is
    refused; `grouped`, `coefficient_splitting` and `purified_rdm` stay.
  - **Providers.** `task.providers.initial_guess = "learned:v1"` and any
    learned name at `task.providers.active_space` are the ordinary
    unknown-provider refusal (`UNSUPPORTED`). `learned:v2` at the guess
    (replaced by `learned:v3` the same day, next entry) and `learned:v1` at
    the overlap and the planner stayed; the `active_space` site stays for
    injected providers. `qemicore train --provider` takes `guess`,
    `overlap`, `planner` or `all`; `--weights active_space=<file>` is refused.
  - **PNO jobs run the PAO-domain implementation.** `PNO-CCSD` and
    `PNO-CCSD(T)` run `cc::pno::domain` on a factorised route
    (`engine.fock = "df"` or `engine.cholesky_threshold`) whether or not the
    job names `method.pno.domains`; absent, the method's default domain
    thresholds apply and are written back, so a factorised PNO job that named
    no domains has a new run id and a different (domain-model) energy. On the
    dense-integral route these methods are refused `UNSUPPORTED`, the hint
    naming the factorised routes and canonical `CCSD(T)`; the refusal carries
    both as patches, and the patch of a `DLPNO-…` name now also adds
    `engine.cholesky_threshold` where the job names no factorisation.
    `coupled_cluster.mp2_correlation` is absent on every PNO result (no
    full-space MP2 is computed; `coupled_cluster.pno.domains` is always
    present). An unnamed `method.pno.domains.cut_distant` follows a
    `cut_pairs` below its default (`min(1e-6, cut_pairs)`) instead of being
    refused. A PNO plan's memory figure is the method's preparation and is no
    longer a ceiling the run is guaranteed to fit: the pair spaces are
    admitted by the method once the domains are built. The two-point
    extrapolation `method.pno.extrapolation` stays, on the domain routes.
  - **The NEVPT2 resource diagnostic uses the general implementation.**
    `task.active_space.diagnostic = "nevpt2"` (plain, ECP and X2C resource
    jobs) runs `mrpt::nevpt2` (strongly contracted, factored evaluation). Its
    conventions are bumped — `native-fixed-orbital-sc-nevpt2/2`,
    `native-paired-restricted-nevpt2-resource/2`,
    `native-sf-x2c-1e-restricted-nevpt2-resource/2` — so ECP jobs with the
    diagnostic have new run ids; plain and X2C jobs keep theirs, and a stored
    `/1` report is recomputed on reuse. Energies move at roundoff. `perturber_count` is the number of
    strongly contracted perturbers with a nonzero norm and `minimum_gap_ha`
    the smallest gap over perturbers above `1e-20` of the total squared norm.
    The first-order-support limit (`max_support` in `capabilities`) is gone;
    the 4096-determinant ceiling now also binds every active sector with up
    to two electrons added or removed, so a few partitions formerly admitted
    are refused (for example two electrons in twelve active orbitals), and
    partitions the support limit alone refused are admitted. The planned
    memory of such a job changed; it prices the per-worker buffers at a fixed
    256 workers, so that the plan stays the same on any worker count.

- **The pair-density guess `learned:v2`, replaced by `learned:v3`**
  (2026-11-18). The learned SCF starting density was regenerated for any
  angular momentum (d shells, Cartesian and pure), fifteen elements of H–Cl
  (H, Li–F, Na–Cl), five bases (STO-3G, 6-31G, 6-31G*, def2-SVP, cc-pVDZ),
  closed-shell ions and open shells, and its version 2 (s and p shells, six
  elements, STO-3G and 6-31G, neutral closed shells) is gone with no
  compatibility loader.
  - **Names.** `task.providers.initial_guess = "learned:v2"` is the ordinary
    unknown-provider refusal (`UNSUPPORTED`); name `"learned:v3"`. A job
    naming it has a new run id. `qemicore train` writes `v3-local` by
    default and refuses `v2` as a version; a weights file of the old schema
    (`qemicore.ai.pair-density/1`) is refused by name wherever it is read.
  - **The envelope, as measured.** A class of molecule is answered in a
    basis only if, on every held-out case of that class and basis, the guess
    never took more Fock builds than SAD and took fewer on average (one
    plain DIIS loop; 278 neutral, 97 ion and 91–94 open-shell cases per
    basis). Admitted: neutral closed shells in STO-3G, 6-31G, 6-31G* and
    cc-pVDZ (mean Fock builds 10.71 → 9.59, 12.74 → 11.74, 13.62 → 12.48,
    13.68 → 12.41) and closed-shell ions of charge −1 to +1 in 6-31G, 6-31G*,
    def2-SVP and cc-pVDZ (11.78 → 10.78, 12.46 → 11.42, 12.63 → 11.61,
    12.57 → 11.49): 8–10% fewer Fock builds. Refused, so SAD runs as before:
    neutral closed shells in def2-SVP and ions in STO-3G (one held-out case
    above SAD each), open shells in every basis (one to six cases above SAD
    per basis, two starts that did not converge), charged open shells, and
    any molecule with an element, an element pair or a bond length outside
    the training records.
  - **Who notices.** A job that named `learned:v2` for a neutral molecule of
    H, Li, C, N, O, F in STO-3G or 6-31G names `learned:v3` and gets a start
    from other weights (the same converged state, another iteration count).
    The weights file is 3.6 MB against 0.6 MB and holds records, not
    weights: the first learned guess of a process in a basis refits that
    basis from its records (0.06–0.22 s in a release build, once).
    `crates/qemicore-ai/models/README.md` has the benchmark.

## Baseline (untagged)

The first internal build, never released. Its list of gaps is as it stood
then; the 0.1.0 entries above close most of them.

### Engine

- RHF, UHF and ROHF with DIIS, level shifting, second-order Newton with a trust
  region, stability analysis over four rotation classes, and three initial
  guesses (core, GWH, SAD).
- DFT: SVWN, PW92, PBE, PBE0, B3LYP, BLYP, and user-composed hybrids.
- MP2, closed shell, with optional frozen core.
- Native McMurchie–Davidson integrals to `l = 6`, Cartesian and spherical, with
  Schwarz screening.
- Numerical gradients for RHF/UHF/ROHF/DFT.
- Pivoted Cholesky decomposition and density fitting.
- CBS extrapolation over the correlation-consistent ladder.
- Qubitization resource estimation: the Hamiltonian one-norm λ, the QPE query
  count, and a `QecScheme` trait with a surface-code implementation. The Toffoli
  count is refused rather than estimated; see the module docs for why.

### Elements and basis sets

- H through Ar. STO-3G, 6-31G, 6-31G\*, 6-31G\*\*, cc-pVDZ/TZ/QZ, cc-pVDZ-RIFIT,
  vendored from the Basis Set Exchange in a self-verifying format that is
  hash-checked on every load.

### Interface

- `qemicore run` — request in, `result.json` out, with a Markdown report.
- `qemicore campaign --db` — run a SQLite campaign container.
- `qemicore codes` — the published error-code list, also as a versioned JSON
  artifact.
- Job specs in TOML, JSON or SQLite; structures as XYZ, Z-matrix, PDB, SDF or
  mol2.
- JSONL progress on stderr, with opt-in partial results and stage timings.
- Cancellation by signal or by cancel file; a memory budget that refuses rather
  than being killed by the allocator.

### Guarantees

- Bitwise determinism across thread counts, gated in CI from the first commit.
- No system BLAS in the default build.
- Every method module carries a method card, bound to code predicates by a build
  gate; the method reference and the citation registry are generated from those
  cards and re-checked in CI.

### Known gaps

- The libcint backend is a stub; the native engine is the critical path.
- HDF5 output, the provenance recording wrapper, and replay are not implemented.
- Python bindings are a skeleton.
- Analytic gradients, coupled cluster, multireference methods, solvation and
  QM/MM are not in this version.
