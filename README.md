# Qemicore

A computational chemistry and materials engine for the fault-tolerant quantum
computing era, written in Rust. Apache-2.0.

Qemicore runs classical electronic structure (Hartree–Fock through coupled
cluster and multireference perturbation theory, molecular and periodic), and
carries the result on to the quantum side: active-space Hamiltonians,
factorizations, logical and physical resource estimates, circuits, simulators and
estimators. Every result is a versioned JSON document with an error budget and
provenance; every capability that is absent is refused with a published code
rather than approximated silently.

It is an embeddable library as well as a binary:
`qemicore::workflow::execute(&ctx, &spec)` runs a job and returns a result, and
the `qemicore` CLI, the MCP server and the Python module are thin layers over
that call. No external chemistry engine, network service or runtime data download
is needed; vendored, attributed data is compiled into the binary.

## Status

Version 0.1.0; no release has been cut yet. Everything listed under
[What works, and what is refused](#what-works-and-what-is-refused) is tested
and reachable from the CLI or the public API. Each capability has limits, and
they are written beside it; the areas that are only partly there are listed
under [What is still partial](#what-is-still-partial).

## What it computes

- **Mean field.** RHF, UHF, ROHF and Kohn–Sham DFT (LDA, GGA, global hybrids,
  meta-GGAs, range-separated and double hybrids, D3(BJ)/D4 dispersion), with
  DIIS, second-order SCF, level shifting and stability analysis. Fock builds are
  dense, integral-direct or density-fitted.
- **Correlation.** MP2 (exact and RI), CCSD and CCSD(T) (dense, factorized and
  pair-natural-orbital), EOM-CCSD, CASCI, CASSCF (state-specific and
  state-averaged), NEVPT2 and CASPT2, selected CI.
- **Derivatives and paths.** Analytic gradients for HF and DFT; numerical
  gradients for the correlated and multireference methods; geometry
  optimization with constraints, transition-state search, NEB, IRC, harmonic and
  anharmonic frequencies, thermochemistry, rates and equilibria.
- **Properties and environment.** Charges, multipoles, polarizabilities, IR and
  Raman intensities, TDA/TDDFT excitations, cube/molden/fchk export; C-PCM,
  COSMO and SMD solvation; point-charge embedding.
- **Periodic systems.** Plane-wave DFT with norm-conserving pseudopotentials
  (SCF, forces, stress, bands, phonons) and a Gaussian-Bloch route (k-point mean
  field, DF-MP2); Wannier functions, cRPA, DMFT and quantum defect embedding.
- **Quantum side.** Active-space selection, Cholesky/double-factorized/THC
  Hamiltonians, Toffoli and qubit counts with surface-code physical estimates, a
  native program IR and compiler, statevector/stabilizer/MPS simulators, state
  preparation with overlap analysis, RDM estimation, Krylov and sample-based
  subspace solvers, OpenQASM 3 and QIR interchange.
- **Contract and tooling.** `task.target = "<error>"` picks a level of theory
  from a calibrated ladder; a content-hashed result store; workflow graphs; an
  MCP server with guardrails; typed Python models and an ASE calculator.

The limits that matter most:

- **Elements.** All-electron basis sets cover H–Kr (coverage varies by family).
  Rb–La and Hf–Rn run only with the def2 effective core potentials in def2-SVP
  and def2-TZVP. The lanthanides Ce–Lu have no ECP and are refused.
- **Transition metals.** Coverage is bounded. Iron has validated ECP Kohn–Sham
  gradients and moments on one molecule (FeCl²⁺, PBE and B3LYP); general
  transition-metal chemistry is not validated.
- **Correlated derivatives are numerical.** There is no analytic gradient or
  Hessian for MP2, coupled cluster or the multireference methods, with or
  without an ECP.
- **Sizes.** The multireference perturbation theories stop at 32 orbitals and
  4096 determinants per active sector; the statevector simulator at 30 qubits.
- **Relativity.** Spin-free one-electron X2C, and spin–orbit coupling by state
  interaction; no four-component treatment.
- **Hardware.** No job has run on a quantum device; the one vendor adapter is
  tested on local simulators only.

## Documentation

| Document | What it answers |
|---|---|
| [`doc/qemicore-manual.md`](doc/qemicore-manual.md) | How to run it — commands, input and output formats, every method and option, with its validity domain. The index of 22 chapters under [`doc/manual/`](doc/manual/) |
| [`doc/method-reference.md`](doc/method-reference.md) | Per-method reference generated from the method cards beside the source |

The manual's index says where to start. `qemicore capabilities` prints the
machine-readable equivalent for the binary in hand.

## Quickstart

Prerequisites:

- A Rust toolchain installed through `rustup`. The compiler is pinned to 1.97.1
  by `rust-toolchain.toml` and `rustup` fetches it on the first build.
- A C compiler, for the bundled SQLite.
- Patience on the first build: it compiles the whole workspace in release mode
  and takes a long time.

From a fresh clone:

```sh
git clone https://github.com/Qemica-Lab/qemicore.git
cd qemicore
cargo build --release -p qemicore-cli

cat > job.toml <<'EOF'
[mol]
geom = "O 0 0 0\nH 0 -0.757 0.587\nH 0 0.757 0.587"

[method]
method = "RHF"
basis = "6-31G"
EOF

./target/release/qemicore plan --request job.toml       # dry run: run id, level, memory need; computes nothing
./target/release/qemicore run --request job.toml --output result.json --report report.md
./target/release/qemicore run --request doc/examples/water-logical-counts.toml --output resource.json
./target/release/qemicore codes                          # the published error codes and exit codes
./target/release/qemicore capabilities                   # what this binary can do, as JSON
```

Geometries are in ångström unless the job says otherwise. `job.toml` could
equally be JSON. [`doc/examples/`](doc/examples) holds further jobs, and the
second `run` above is one of them: a resource estimate (Toffoli and logical-qubit
counts) for the same molecule.

Progress arrives as JSONL on stderr (`--stream partial` for per-iteration
detail). `result.json` is the only source of truth, and should be read only
after the process exits: the engine removes any existing output before it starts
and writes the new one through a temporary file and a rename, so the file is
absent, complete-and-old or complete-and-new, never truncated.

Further entry points, each described in the manual:

| Command | Purpose |
|---|---|
| `run --store results.qdb` | reuse and record results by content hash; `query --db results.qdb --max-error "1 kcal/mol"` filters them |
| `campaign --db <file>` | run the jobs held in an SQLite container |
| `graph <file>` | workflow graphs and reaction networks |
| `circuit`, `simulate`, `prepare`, `estimate`, `solve`, `cost`, `embed`, `convert` | quantum documents: compile, simulate, prepare states, estimate, interchange |
| `record`, `replay`, `capsule`, `sbom` | bitwise replay of a recorded run, and a CycloneDX SBOM |
| `serve` | the same operations over MCP, on stdio or localhost HTTP, with per-session guardrails |
| `submit`, `jobs` | Slurm, PBS Pro and Torque script generation, job arrays, and queue status (Slurm run on a one-node test cluster; PBS and Torque on text fixtures only) |

The `--request`/`--output` calling convention, the JSONL stream and the
published code list are also the contract a desktop front end uses to drive the
engine.

Python: `bindings/qemicore-py` provides `import qemicore` with `run`, `plan`,
typed models generated from the JSON Schema, and an optional ASE calculator. It
links a Python interpreter, so it is excluded from the default workspace build;
see [Running a job](doc/manual/03-running.md) in the manual.

## How runs end

A caller spawning the binary can act on the outcome without parsing prose.
Verified end to end in `tests/tests/termination.rs`.

| Outcome | Code | Exit | Result file |
|---|---|---:|---|
| Success | — | 0 | written |
| Malformed or inconsistent input | `INVALID_INPUT` | 2 | written, `status: fail` |
| Capability not present | `UNSUPPORTED` | 3 | written |
| SCF or optimization did not converge | `SCF_NO_CONV`, `SCF_UNSTABLE`, `OPT_NO_CONV` | 10 | written, with diagnostics |
| Accuracy target cannot be met | `TARGET_UNREACHABLE` | 11 | written |
| Memory ceiling exceeded | `MEM_EXCEEDED` | 12 | written, refused before the work starts |
| Numerical failure | `NUMERIC` | 20 | written |
| Internal bug (panic) | `INTERNAL` | 70 | written |
| Cannot read input or write output | `IO` | 74 | — |
| Cancelled | `CANCELLED` | 130 | written |

- **A failed job still writes a result file**, panics included: they are caught
  at an unwind barrier and become an ordinary `INTERNAL` result.
- **A failed write fails the run.** The exit code never reports success for a
  file that is not there.
- **Oversized jobs are refused, not killed.** `run` carries a 4 GiB default
  ceiling (`--memory-gib`); a job whose plan exceeds it returns `MEM_EXCEEDED`
  before allocating.
- **Cancellation is a request**, honoured at the next check inside the numerics:
  `SIGINT`/`SIGTERM` on Unix, or `--cancel-file <path>` on every platform
  (Windows has no catchable termination signal). The job unwinds through the
  ordinary error path and writes its result. A second signal exits at once and
  costs the result file; so does a hard kill, where absence of the file is the
  report.

## What works, and what is refused

A summary. The manual and the method reference have the full list, and each
method's card states its validity domain. Nothing in the right-hand column
approximates silently: each is an `UNSUPPORTED` or `INVALID_INPUT` result that
names the reason.

| Works today | Limits and refusals |
|---|---|
| **SCF**: RHF, UHF, ROHF; DIIS, second-order SCF on stall, level shifting; SAD, GWH and core guesses; stability analysis (real, spin, complex, spin-flip classes) with `check` or `follow` | complex and spin-flip instabilities are detected but cannot be followed (orbitals are real and collinear) |
| **Fock builds**: dense, integral-direct (`engine.fock = "direct"`) and density-fitted J/K (`"df"`, the default above 120 basis functions); RI-J with seminumerical exchange; Cholesky vectors with a rank-truncation bound | below 120 functions the dense four-index array is the default; no density-fitting auxiliary set beyond Kr |
| **DFT**: SVWN, PBE, BLYP, PBE0, B3LYP (VWN5), SCAN, r²SCAN, B97M-V, ωB97X-V, ωB97M-V, double hybrids, user-composed hybrids; D3(BJ) and D4 | with an ECP: SVWN, PW92, PBE, PBE0, B3LYP and BLYP only |
| **Basis sets** (vendored from the Basis Set Exchange, hash-verified): STO-3G, 3-21G, 6-31G, 6-31G\*, 6-31G\*\*, 6-311G\*\*, 6-311++G\*\*, cc-pVDZ/TZ/QZ, aug-cc-pVDZ/TZ, def2-SVP/TZVP/TZVPP/QZVP; Cartesian or spherical as each set defines; `l` up to 6 | all-electron through Kr; some families lack some fourth-period elements (see [`data/basis/README.md`](data/basis/README.md)); an unregistered basis/element pair is refused |
| **ECPs**: def2 ECPs with def2-SVP/TZVP for Rb–La and Hf–Rn; LANL2DZ pairs for Na, Cl, Fe. HF and KS energies, analytic gradients, optimization, frequencies, moments, polarizability; MP2, CCSD, CCSD(T), CASSCF, NEVPT2, CASPT2 energies | Ce–Lu refused; correlated ECP derivatives are numerical; iron KS properties are validated on one molecule; no implicit all-electron/ECP substitution (see [`data/ecp/README.md`](data/ecp/README.md)) |
| **Relativity**: spin-free one-electron X2C for HF and KS (energies, gradients, optimization, frequencies, moments); spin–orbit coupling by state interaction over TDA or CASCI states | no two-electron or dipole picture change; point nuclei only |
| **MP2**: closed shell and unrestricted, exact and RI, frozen core; CBS extrapolation over cc-pV[DTQ]Z; MP2-F12 (labelled research) | MP2-F12 is closed shell only, no frozen core |
| **Coupled cluster**: CCSD and CCSD(T), restricted and unrestricted, dense or factorized; pair-natural-orbital CCSD(T) on factorized routes; EOM-CCSD | EOM-CCSD is closed shell, 64 correlated orbitals, no IP/EA variants |
| **Multireference**: CASCI, CASSCF (state-specific and state-averaged), SC/PC NEVPT2, CASPT2 (per state of an average), selected CI | 32 orbitals, 4096 determinants per active sector; no published multireference number is reproduced, agreement is against PySCF on small spaces |
| **Excited states**: CIS, TDA and TDHF/TDDFT singlets and triplets with LDA, GGA and global hybrids; oscillator strengths | closed-shell references only; no velocity gauge; method error not estimated |
| **Gradients**: analytic for HF and DFT; numerical (central differences of the total energy) for MP2, CCSD, CCSD(T), CASSCF, NEVPT2, CASPT2 | no analytic correlated gradient; numerical coupled cluster on the dense route only; PNO levels refused (the surface is not differentiable) |
| **Geometry**: optimization with held bonds, angles and dihedrals; transition-state search; climbing-image NEB with IDPP; IRC; Born–Oppenheimer molecular dynamics as a sampling tool | the saddle search needs a starting guess |
| **Vibrations and thermochemistry**: harmonic frequencies, IR and Raman intensities, isotopes, RRHO/quasi-RRHO, hindered rotors; cubic/quartic force fields, VPT2, VSCF, VCI; TST rates with Wigner/Eckart tunnelling, equilibrium constants, pKa and redox with propagated intervals | no analytic correlated Hessian; no published rate or anharmonic molecule reproduced |
| **Properties**: Mulliken, Löwdin, Becke, Hirshfeld, CM5, Bader and ESP-fitted charges (CHELPG, Merz–Kollman, RESP); multipoles; static polarizability; localized orbitals; point group and orbital irreps; NMR shieldings, EPR g-shifts and hyperfine couplings; cube, molden and fchk files | CM5 and isotope data stop at argon; NMR shieldings need a closed-shell reference; symmetry is detected and reported, integrals are not symmetry-reduced |
| **Solvation and embedding**: C-PCM and COSMO (with gradients and optimization), SMD, external point charges with a data contract for an MM engine; DMET, projection-based WFT-in-DFT, fragment pipelines | solvation refused beyond argon; no SMD gradients; no named non-aqueous SMD solvents; no MM engine of its own |
| **Plane-wave DFT** (`qemicore-pw`): norm-conserving pseudopotentials, LDA/GGA/meta-GGA and global hybrids, DFT+U, collinear and non-collinear spin, smearing, forces, stress, relaxation, bands, DOS, phonons by finite displacement or DFPT, G₀W₀/BSE (research) | pseudopotentials vendored for H–Ar only; no PAW; no published periodic energy reproduced |
| **Gaussian periodic** (`qemicore-gbloch`): lattice-summed integrals, k-point HF and KS, periodic DF-MP2; Ewald sums; CIF and POSCAR import; space-group detection | forces are finite-difference, no stress |
| **Downfolding for solids**: Wannier functions with disentanglement, interpolation, cRPA interactions, DMFT with exact-diagonalisation or quantum Krylov impurity solvers, quantum defect embedding on Γ-only cells | graphene's screened on-site U is not reproduced within tolerance |
| **Resource estimation** (`task.prop = "resource"`): λ, query counts, Toffoli and logical-qubit counts for single/double factorization and THC, surface-code distance, physical qubits and runtime, magic-state factory scenarios, qLDPC memories; active spaces by window, natural orbitals, AVAS or entropy; plane-wave, Bloch-orbital and Hubbard cost models | closed-shell references for most routes; physical costs are model figures, not hardware-certified; first-quantized and Bloch encodings are costed, not built |
| **Quantum stack**: program IR (block encodings, qubitization, Trotter, QPE) lowered to logical circuits; statevector (30 qubits), stabilizer (4096 qubits) and MPS simulators; sum-of-Slaters and MPS state preparation; native DMRG (12 orbitals through the CLI); grouped-Pauli and shadow estimation; Krylov and sample-based diagonalisation; OpenQASM 3, QIR and FCIDUMP | no QSP/QSVT; no noisy simulation; rotation synthesis reaches a few 1e-3; no device run |
| **Accuracy contract**: `task.target` chooses the level and reports each rung's measured error; `task.budget` caps it by a cost model; the second-order ladder's top rung and, above it for closed shells, a CCSD(T) focal-point composite (about 2.5 kcal/mol at nominal 90% for molecules of hydrogen to neon, about 10 with a second-row element) carry held-out error models against W4-11 | intervals are measured on benchmark sets and no job-level coverage is certified; a target below what the ladder reaches returns `TARGET_UNREACHABLE` |
| **Interfaces**: TOML and JSON jobs; XYZ, Z-matrix, PDB, SDF, mol2 input; SQLite campaigns and result store; MCP server; typed Python API and ASE calculator; readers for Gaussian, ORCA and PySCF input decks and for VASP, Quantum ESPRESSO and Wannier90 files | several foreign formats are not verified against a real third-party file; Postgres backend absent |

## Validation

Golden values are compared at the precision of their source, and each test
states its geometry. Those with an external reference:

| Case | Reference | Gate |
|---|---|---|
| H₂/STO-3G RHF, R = 1.4 bohr | `-1.1167143` Eh (Szabo & Ostlund) | 1e-6 Eh |
| Na–Ar atoms, ROHF/STO-3G | NIST CCCBDB Release 22, six decimals | 1e-6 Eh |
| BH/cc-pVQZ RHF (spherical d, f, g) | psi4 fixture | 1e-8 Eh |
| MP2 correlation energy and both spin components | PySCF `mp/test/test_mp2.py` | 1e-9 Eh |

Water in the Pople sets, against regression fixtures from other codes, geometry
and energy taken from the same file:

| Fixture | Basis | Reference | Qemicore | Δ |
|---|---|---|---:|---:|
| psi4 `tests/fci-h2o` | 6-31G | `-75.9853236724` | `-75.9853236653` | 7.1e-9 |
| NWChem `QA/tests/h2o` | 6-31G\* | `-76.0105386159` | `-76.0105386231` | −7.2e-9 |
| psi4 `tests/cisd-sp` | 6-31G\*\* | `-76.0172965553` | `-76.0172965571` | −1.8e-9 |
| pyscf `scf/test/test_h2o.py` | 6-31G | `-75.9839484981` | `-75.9839484911` | 7.0e-9 |

Later capabilities are validated against PySCF 2.13 fed this repository's own
basis numbers, through fixtures recorded once and committed (no test runs
Python). Examples: all-electron K–Kr SCF to 2e-11 Eh; def2
ECP HF energies to 2.2e-12 Eh and gradients to 5.3e-11 Eh/bohr; ECP MP2 to
5e-12 Eh and CCSD/CCSD(T) to 4.5e-10 Eh; state-averaged CASSCF to 5.4e-10 Eh
per state.

What is *not* externally validated is recorded as such in
[`data/golden/provenance.toml`](data/golden/provenance.toml): several first-row
STO-3G energies (Ne, CH₄, HF, H₂O and the B–F atoms) are regression anchors
without a located external source, and the CO and N₂ entries are marked
unvalidated. Cost models for the quantum side are held to their source papers'
tables where one exists; where a number could not be reproduced it is listed
as not reproduced (graphene's cRPA on-site U, below) rather than passed over.

## Rules the build enforces

1. **Layering.** `tests/tests/layering.rs` parses the manifests and rejects any
   dependency edge that does not point downward.
2. **`unsafe` confinement.** The workspace sets `unsafe_code = "forbid"`; only
   `-sys` crates may opt out, and the layering test checks it.
3. **Bitwise determinism.** All floating-point reduction goes through
   `qemicore_tensor::reduce`. Work-stolen sums, atomic float accumulation and
   multithreaded BLAS under the task layer are banned, because each varies with
   thread scheduling. `tests/tests/determinism.rs` compares results bit for bit
   across thread counts.
4. **License policy.** `deny.toml` is the policy for crate dependencies: a
   GPL- or LGPL-licensed crate in the dependency graph fails the build, and so
   does a dependency with a known advisory. It governs crates only; vendored
   data is covered by [`NOTICE`](NOTICE).
5. **Method cards.** Every method module has a `*.card.json` beside its source
   (451 today) stating equations, references, defaults and validity domain.
   `tools/card-check` fails the build on a missing or incomplete card or a
   default that differs from the source; `tools/manual-gen --check` keeps
   `doc/method-reference.md` and the citation registry in step with the cards.

## Layout

```
crates/         the workspace proper, in dependency order
  qemicore-common      errors, units, Ctx, result schemas, provenance, report renderers
  qemicore-tensor      tensors, deterministic reductions, GEMM — the only crate touching BLAS
  qemicore-mol         structure, elements, point-group symmetry, structure I/O
  qemicore-basis       shells, contractions, vendored library, canonical AO ordering
  qemicore-pbc         cells, CIF/POSCAR, space groups, k meshes, FFT-grid plans, Ewald
  qemicore-libcint-sys FFI declaration for libcint; unused (the backend was declined)
  qemicore-ints        IntegralEngine trait, native McMurchie–Davidson engine, screening, density fitting, X2C, ECP
  qemicore-scf         SCF driver, FockContribution trait, RHF/UHF/ROHF, stability analysis
  qemicore-dft         grids, functionals, DFT as a FockContribution, TDA/TDDFT, dispersion
  qemicore-solv        cavities, C-PCM/COSMO/SMD, point-charge embedding
  qemicore-pw          plane-wave DFT: SCF, forces, stress, bands, phonons
  qemicore-gbloch      Gaussian-Bloch periodic mean field and DF-MP2
  qemicore-corr        AO→MO transform, MP2, coupled cluster, CASCI/CASSCF, selected CI, NEVPT2/CASPT2
  qemicore-wannier     Wannier functions, interpolation, cRPA, downfolded models and their solvers
  qemicore-embed       DMET, projection embedding, DMFT, quantum defect embedding
  qemicore-props       population analysis and molecular properties
  qemicore-ops         Pauli algebra, Jordan–Wigner mapping, exact Fock-space matrices
  qemicore-qir         program IR, block encodings, qubitization, Trotter, QPE, passes, lowering
  qemicore-sim         statevector, stabilizer and matrix-product-state simulators
  qemicore-stateprep   sum-of-Slaters and MPS initial states, native DMRG, overlap analysis
  qemicore-estim       RDMs, shadows, phase estimation, Krylov and subspace methods
  qemicore-resource    logical and physical resource estimation, QEC schemes
  qemicore-interop     OpenQASM 3, QIR, FCIDUMP, hardware-result documents, foreign decks and logs
  qemicore-uq          benchmark residuals, calibrated intervals, uncertainty propagation
  qemicore-opt         geometry optimization, Hessians, frequencies, anharmonic analysis, rates
  qemicore-dist        one calculation across worker processes over TCP, independent of worker count
  qemicore-workflow    job execution, settings resolution, planning — the library entry point
  qemicore-ai          learned providers behind the decision traits, native kernel models only
  qemicore             umbrella facade — the one-line dependency
cli/            the `qemicore` binary
bindings/       PyO3 bindings — `import qemicore` (excluded from the default build)
adapters/       vendor adapters as separate Python packages (Qiskit only)
tools/          basis-vendor, pseudo-vendor, calibrate, card-check, manual-gen,
                py-models-gen, surface-bench, perf-bench
tests/          workspace gates and integration tests (`tests/tests/`)
data/           vendored basis sets, ECPs, pseudopotentials, parameters, benchmarks, golden values
doc/            manual, method reference, examples
```

Twenty-nine crates. The integral engine is the native McMurchie–Davidson one;
the trait admits a libcint backend, and none is built.

## Performance

Measured by `tools/perf-bench` against PySCF 2.13 on one thread, whole process,
median of three runs, stability check off to match PySCF. Ethanol/cc-pVDZ
(72 basis functions), recorded 2026-10-31:

| Method | Qemicore | PySCF 2.13 |
|---|---:|---:|
| HF | 0.49 s / 60 MB | 0.54 s / 119 MB |
| B3LYP | 1.72 s / 69 MB | 1.31 s / 381 MB |
| MP2 | 0.55 s / 87 MB | 0.59 s / 156 MB |

A later SCF warm-up brought that B3LYP run to 1.11 s. On alanine dipeptide/cc-pVDZ
(200 basis functions) the picture is mixed: at matched convergence exact HF takes
0.84× and exact B3LYP 0.79× PySCF's time, while the density-fitted HF, the
default route at that size, is still about 4× slower than PySCF's (7.3 s,
384 MB, recorded 2026-11-15). Qemicore's default SCF threshold (1e-8 on the DIIS
error) is tighter than PySCF's default, so unmatched comparisons count more
iterations for Qemicore. [`tools/perf-bench`](tools/perf-bench/README.md)
reproduces the measurement.

Results are bitwise identical across thread counts on every path; that
constraint rules out multithreaded BLAS and is part of the cost.

## Installing on an HPC cluster

One statically linked executable, with no MPI, BLAS, Python or environment
module to load. System requirements, the three ways to install it (release
archive, container build, build on the cluster), which binary to pick, and
how to submit to Slurm, PBS Pro or Torque are in the manual:
[Running on a cluster](doc/manual/03-running.md#running-on-a-cluster), from
[System requirements](doc/manual/03-running.md#system-requirements) and
[Installing on a cluster](doc/manual/03-running.md#installing-on-a-cluster).

## Build and test

```sh
cargo build --release -p qemicore-cli
cargo test -p qemicore-scf               # one crate's tests
cargo test -p qemicore-tests --test golden   # one workspace gate
cargo fmt --all --check
cargo clippy -p qemicore-scf --all-targets
```

The suite is large: about a thousand test targets across the workspace, and
`cargo test --workspace` takes hours on a laptop. Run the tests of the crates
you touched and the workspace gates that cover them (`tests/tests/`), not the
whole suite, unless you mean to. Debug-profile tests of the heavier crates may
need a larger stack (`RUST_MIN_STACK`).

The toolchain is a hard pin, not a floor: the determinism contract makes the
compiler part of the reproducibility envelope. `faer` (pure Rust) is the default
linear-algebra backend for the same reason; OpenBLAS is an opt-in feature that
widens the envelope and is recorded in provenance.

## What is still partial

Twelve areas where part of the capability is there and part is not, and what
is missing in each.

Foundation:

- **Integral backends.** The integral trait, the native engine and the Python
  bindings are there; the libcint backend is a stub and is not built.
- **Structured output.** JSON schemas, the error taxonomy and typed error terms
  are there; HDF5 output does not exist, and decisions are not yet recorded in
  one provenance log at every trait boundary.
- **Front-end contract and release.** The calling convention, progress stream
  and code list are there and the release workflow is written and gated by
  `tests/tests/release.rs`, but no release has been cut; OS-trust signing
  (notarization, Authenticode) is absent.

Molecules to resource estimates:

- **X2C and ECPs.** Transition metals lack validated ECP Kohn–Sham gradients
  and properties beyond one iron molecule, correlated methods on ECP
  references have no analytic derivative, and the lanthanides have no ECP.
- **Uncertainty.** Calibrated intervals exist for the ladder's rungs, but no
  model has certified coverage for a new job, GMTKN55 is not vendored, and
  there is no validated single-reference or geometry classifier.
- **Error budget.** The four terms compose in one budget, but the default
  active-space term is a heuristic that measurably under-covers; the enclosed
  bound that does cover applies only to its finite-input model.

Solids and replay:

- **Downfolding and embedding for solids.** Graphene's cRPA on-site U is not
  reproduced within the 5% tolerance, defect embedding has no plane-wave job
  beyond Γ-only cells, and the disentangled-band cRPA is not built.
- **Replay and the time capsule.** Records, bitwise replay and the SBOM are
  there, but a sample from an earlier release cannot exist until a release is
  cut; cross-platform bitwise identity is not established.

Learned components and hardware:

- **Learned providers.** The decision seams, a learned initial guess and a
  learned planner are there; the guess saves about a tenth of the Fock builds
  and is admitted for closed-shell molecules and ions in some basis sets only.
  There is no learned active-space predictor: one was removed because it never
  beat the deterministic rules.
- **Hardware backends.** Export, a versioned hardware-result document, readout
  mitigation and one Qiskit adapter are there, tested on local simulators; no
  device run, and no Cirq or pytket adapter.
- **Research-grade methods.** MP2-F12 and a learned-basis result exist and are
  labelled research; there is no chemistry foundation model and no quantum
  response property.
- **Agents.** The planner trait and a 16-question tool-surface benchmark are
  there; no LLM agent has been scored on it.

## Known edges

- Stretched geometries (for example N₂ beyond about 2.5 Å) can exhaust the SCF
  iteration limit; the driver reports `SCF_NO_CONV` rather than a number.
  Tracked in `tests/tests/scf_robustness.rs`.
- A complex or spin-flip instability is detected but not repaired, and the
  warning says so.
- Heavily spin-contaminated UHF solutions (CN, NO) carry a warning; their
  energies describe a spin mixture.
- The default stability mode is `check`, not `follow`: following changes the
  energy, and the caller decides.
- Benchmark-set redistribution terms are verified per set before vendoring
  (`data/benchmarks/manifest.toml`).

## License

The code is Apache-2.0; see [`LICENSE`](LICENSE).

Vendored third-party data keeps its own licence. [`NOTICE`](NOTICE) lists
every set, and the source record and upstream licence text sit beside the
data under `data/*/`. Most of it is permissive (BSD-3-Clause, MIT,
Apache-2.0) or attribution-only (CC BY). One set is not: the DFT-D3 and
DFT-D4 reference tables and damping parameters under
[`data/dispersion/`](data/dispersion/README.md) are copied from simple-dftd3
and dftd4 and are **LGPL-3.0-or-later**. The dispersion code is an independent
Rust implementation, but the tables are compiled into the executable as text,
so a binary carries LGPL data: distribute it with `NOTICE` and the licence
texts in `data/dispersion/`, as the release archives do. The tables are plain
text that can be edited and rebuilt from this source.

## Citing

There is no paper yet. Cite this repository and the version you used
([`CITATION.cff`](CITATION.cff)); the version is recorded in every result's
`run` block, and `qemicore sbom` lists the dependencies compiled into the
binary. The references behind each method are in its method card and in
`doc/method-reference.md`.

## Contributing

Issues and pull requests are welcome; [`CONTRIBUTING.md`](CONTRIBUTING.md)
says what a change has to carry (a test, a method card for a new method,
limits stated beside the capability). Report a suspected vulnerability
privately, as [`SECURITY.md`](SECURITY.md) describes.
