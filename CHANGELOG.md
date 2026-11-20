# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

`0.x` makes no compatibility promise. The `job/0.x`, `result/0.x` and `codes/0.x`
document schemas are versioned independently of this file and of each other —
adding an error code does not imply a result-schema change.

## [Unreleased]

The lists below name what a user of an earlier build would notice.

### Performance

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

## [0.1.0]

First tagged version.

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
