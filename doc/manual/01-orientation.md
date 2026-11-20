# Orientation

This chapter says what Qemicore is, fixes the conventions every later chapter
relies on (units, matrix layout, AO ordering, densities, spin labels), shows
how the workspace is layered, and lists what is absent or partial today. Read
the conventions first: the other chapters do not restate them. What the engine
computes is in [Capabilities](02-capabilities.md); how to run it is in
[Running jobs](03-running.md).

**Contents**

- [What Qemicore is](#what-qemicore-is)
- [Conventions used in this manual](#conventions-used-in-this-manual)
- [Architecture and the layering rule](#architecture-and-the-layering-rule)
- [What is not implemented](04-commands.md#what-the-graph-command-does-not-implement)
  - [Capability areas that have no crate of their own](#capability-areas-that-have-no-crate-of-their-own)
  - [Algorithmic limits of what does run](#algorithmic-limits-of-what-does-run)
  - [Implemented but unreachable from the CLI](#implemented-but-unreachable-from-the-cli)
  - [Contract features described but not present](#contract-features-described-but-not-present)
  - [One-line stub files](#one-line-stub-files)
  - [Listed as absent in earlier revisions and now present](#listed-as-absent-in-earlier-revisions-and-now-present)

## What Qemicore is

Qemicore is an Apache-2.0 Rust workspace implementing an electronic-structure
engine, molecular and periodic, with a quantum-computing side built on its
results (active-space Hamiltonians, resource estimates, circuits, simulators).
It began as a single-point energy engine and now also computes gradients,
geometry optimisations, frequencies and properties; what it computes is listed
in [Capabilities](02-capabilities.md). The
workspace declares `version = "0.1.0"`, `edition = "2024"`, `rust-version =
"1.97"` (`Cargo.toml`), and pins the compiler hard at `channel = "1.97.1"`
(`rust-toolchain.toml`) — the pin is deliberate: the determinism contract makes
the compiler part of the reproducibility envelope.

Two workspace-wide rules constrain everything below and are enforced as tests
rather than prose:

* `unsafe_code = "forbid"` in `[workspace.lints.rust]` (`Cargo.toml`). Only
  crates whose name ends in `-sys` may decline the workspace lint table, and
  `tests/tests/layering.rs::only_sys_crates_permit_unsafe` fails the build if
  any other crate does. Today the workspace contains no live `unsafe` at all:
  the one `-sys` crate, `qemicore-libcint-sys`, is a nine-line documentation
  stub.
* The license allowlist in `deny.toml` is the policy — Apache-2.0 (incl. WITH
  LLVM-exception), MIT, MIT-0, BSD-2/3-Clause, ISC, Zlib, Unicode-3.0, MPL-2.0,
  CC0-1.0, Unlicense. `openblas-src` is explicitly in the `[bans] deny` list
  because it widens the determinism envelope.

The runtime dependency graph is correspondingly small. The full third-party set
declared in the workspace `Cargo.toml` is `serde`, `serde_json`, `thiserror`,
`rayon`, `blake3`, `signal-hook`, `rusqlite` (bundled SQLite), `toml` and
`schemars` (plus their transitive crates and build tooling in `Cargo.lock`). **There is no
BLAS, no LAPACK, and no linear-algebra crate.** `qemicore-tensor` declares
`default = ["faer"]` in its `[features]` table, but no `faer` package appears in
the lockfile: the eigensolvers are hand-written in
`crates/qemicore-tensor/src/linalg.rs`, a cyclic Jacobi sweep up to
`JACOBI_MAX_DIM = 32` and Householder tridiagonalisation with implicit-shift QL
above it, both single-threaded in a fixed operation order so that "their
arithmetic sequence depends only on the input matrix — not on thread count, not
on a library's blocking heuristics, not on which LAPACK the machine shipped."
Jacobi converges when
the largest off-diagonal magnitude falls below `JACOBI_TOL = 1e-14`, with a cap
of `JACOBI_MAX_SWEEPS = 100`, and every eigenvector is phase-fixed so the answer
is *canonical*, not merely bit-stable. Matrix multiplication is likewise a
native kernel (`gemm.rs`); no BLAS is linked. See
[`linalg.rs` — eigensolver, orthogonalizer, matrix exponential](05-foundation.md#linalgrs--eigensolver-orthogonalizer-matrix-exponential).

Every result records `determinism: "strong/fp64"` and `engine: "native-md"`
(`crates/qemicore-workflow/src/execute.rs::run_info`); a job that names
`engine.eri_kernel = "matrix"` records `engine: "native-md-matrix"`.

## Conventions used in this manual

These are the conventions the code fixes, stated once so that no later section
has to restate them. Where a section reasserts one it is because that section is
where the convention is *enforced*.

**Units.** Atomic units everywhere internally: energies in **Hartree (Ha)**,
lengths in **Bohr ($a_0$)**, basis-set exponents in Bohr$^{-2}$. Ångström (Å) and
degrees appear at exactly two boundaries — structure file I/O and the
caller-supplied covalent-radius table — and nowhere else
([Geometry and units](06-molecules-and-basis.md#geometry-and-units)). Reports additionally
restate the uncertainty in kcal/mol. The conversion constant is
`BOHR_PER_ANGSTROM = 1.0 / 0.529_177_210_903`, declared once in
`crates/qemicore-common/src/units.rs`.

**Matrix layout.** `Matrix<T>` is **column-major**: element $(i,j)$ lives at
`data[i + j * rows]`. `column(j)` is therefore a contiguous slice with no copy.
The convention is fixed in `qemicore-tensor/src/dense.rs` and nowhere else
([`dense.rs` — the column-major `Matrix`](05-foundation.md#densers--the-column-major-matrix)). Where a kernel wants
row-major access it gathers into a flat scratch `Vec` explicitly and says so.

**Basis functions and AO indices.** $\phi_\mu$ is atomic-orbital basis function
$\mu$; $\langle\mu|\nu\rangle$ abbreviates $\langle\phi_\mu|\phi_\nu\rangle$.
Greek $\mu,\nu,\lambda,\sigma$ are AO indices; $i,j$ are occupied molecular
orbitals; $a,b$ are virtual molecular orbitals. $n_{\text{bf}}$ is the number of
basis functions, $n_s$ the number of shells.

**AO ordering.** Shell order follows atom order (which is input order), then the
library's shell order within an atom. Cartesian components within a shell are
ordered by decreasing power of $x$, then $y$, then $z$. Functions are **Cartesian
or spherical, decided by the basis set**, which records which convention it was
fitted for; pure components run in ascending $m$, from $-l$ to $+l$.
Normalization is applied exactly once, at `Shell::new`. This is
the single convention most likely to silently permute every downstream matrix,
and it is specified in full in [AO ordering](06-molecules-and-basis.md#ao-ordering).

**Two-electron integrals** are written in **chemists' notation**
$(\mu\nu|\lambda\sigma)$ and stored as a flat $n_{\text{bf}}^4$ array addressed
`((i*n + j)*n + k)*n + l`, i.e. row-major over four indices with the last index
fastest.

**Orbitals and orbital energies.** $C$ is the AO→MO coefficient matrix; column
$i$ of $C$ is the $i$-th lowest orbital, and $\varepsilon_i$ is its energy.
Eigenpairs are sorted **ascending** by eigenvalue with the original column index
as tie-break, and each column is phase-fixed (largest-magnitude component made
positive, ties broken toward the lowest index) so the answer is canonical rather
than merely deterministic.

**Densities.** $P$ is an AO-basis density matrix. Three forms occur and they
differ by a factor of two, which is the most common source of a plausible wrong
answer here:

| Symbol | Definition | Used by |
|---|---|---|
| $P$ (restricted, spin-summed) | $P_{\mu\nu} = 2\sum_i^{n_{\text{occ}}} C_{\mu i}C_{\nu i}$ | RHF, and the `Density::Restricted` variant handed to a `FockContribution` |
| $P^\alpha$, $P^\beta$ | $P^\sigma_{\mu\nu} = \sum_i^{n_\sigma} C^\sigma_{\mu i}C^\sigma_{\nu i}$ — **no factor of two** | UHF, ROHF, and the `Density::Unrestricted` variant |
| $P^{\text{tot}}$ | $P^\alpha + P^\beta$ | Coulomb builds, ROHF's convergence measure |

In real space (density-functional theory only) $\rho_\alpha(\mathbf r)$,
$\rho_\beta(\mathbf r)$ are spin densities and $\rho = \rho_\alpha + \rho_\beta$.

**Spin labels.** $\alpha$ and $\beta$ label the two spin channels; a superscript
$\sigma$ ranges over them. $\alpha$ is always the *larger* occupation
($n_\alpha \ge n_\beta$). Multiplicity is $2S+1$ and appears as `mol.mult`.

> **Notation warning — $\sigma$ carries three meanings**, all of them inherited
> from the code and from standard usage, disambiguated by position:
> as a bare Greek index inside an integral it is an **AO index**
> ($(\mu\nu|\lambda\sigma)$); as a superscript on a density, Fock matrix or
> occupation it is a **spin label** ($P^\sigma$, $F^\sigma$, $n_\sigma$); and in
> density-functional theory $\sigma_{\alpha\alpha}$, $\sigma_{\alpha\beta}$,
> $\sigma_{\beta\beta}$ are the **density-gradient invariants**
> $\nabla\rho_{\sigma_1}\!\cdot\!\nabla\rho_{\sigma_2}$. The manual does not
> rename any of them, because the source does not.

**Fock matrices.** $F$ (restricted) or $F^\alpha$, $F^\beta$ (unrestricted).
$H^{\text{core}} = T + V$. $S$ is the overlap matrix, $X$ the orthogonalizing
transform, $J$ the Coulomb matrix, $K$ the exchange matrix, $G$ the fused
closed-shell two-electron matrix $J - \tfrac12 K$.

**The convergence residual** is the Frobenius norm of the commutator
$FPS - SPF$ throughout. Its exact form differs by flavour — see the caveat in
[`ScfSettings`: every setting, its default and its effect](11-scf.md#scfsettings-every-setting-its-default-and-its-effect).

**Determinism tier.** Every result records `strong/fp64`: for a fixed binary on a
fixed target, the same input produces bitwise-identical `f64` output regardless of
thread count. What that does and does not cover is [The determinism contract](05-foundation.md#the-determinism-contract).

## Architecture and the layering rule

Thirty crates carry a rank in the default workspace build (twenty-nine under
`crates/` plus `cli/qemicore-cli`), and the ranks form a **strict total order**. Every
internal dependency edge must point to a strictly lower rank; there is no
exception mechanism. `tests/tests/layering.rs::dependency_edges_point_downward`
reads the manifests as text — offline, and in a fraction of a second — and
asserts it.

| rank | crate | rank | crate |
|---:|---|---:|---|
| 0 | `qemicore-common` | 15 | `qemicore-props` |
| 1 | `qemicore-tensor` | 16 | `qemicore-ops` |
| 2 | `qemicore-mol` | 17 | `qemicore-qir` |
| 3 | `qemicore-basis` | 18 | `qemicore-sim` |
| 4 | `qemicore-pbc` | 19 | `qemicore-stateprep` |
| 5 | `qemicore-libcint-sys` | 20 | `qemicore-estim` |
| 6 | `qemicore-ints` | 21 | `qemicore-resource` |
| 7 | `qemicore-scf` | 22 | `qemicore-interop` |
| 8 | `qemicore-dft` | 23 | `qemicore-uq` |
| 9 | `qemicore-solv` | 24 | `qemicore-opt` |
| 10 | `qemicore-pw` | 25 | `qemicore-dist` |
| 11 | `qemicore-gbloch` | 26 | `qemicore-workflow` |
| 12 | `qemicore-corr` | 27 | `qemicore-ai` |
| 13 | `qemicore-wannier` | 28 | `qemicore` |
| 14 | `qemicore-embed` | 29 | `qemicore-cli` |

The workspace also builds the tools (`card-check`, `manual-gen`, `calibrate`,
`basis-vendor`, `pseudo-vendor`, `py-models-gen`, `surface-bench`) and the
`tests` integration crate; `bindings/qemicore-py` is `exclude`d from the default build so
`cargo build` at the root does not require a Python interpreter.

The diagram shows the mean-field spine only; the table above is the full
order.

```mermaid
graph TD
    CLI["qemicore-cli · rank 29<br/>argv, JSONL, signals, atomic writes"]
    FACADE["qemicore · rank 28<br/>re-exports, provider registry"]
    DFT["qemicore-dft · rank 8<br/>grids, functionals, XcContribution"]
    SCF["qemicore-scf · rank 7<br/>RHF/UHF/ROHF, DIIS, SOSCF, stability, guesses"]
    INTS["qemicore-ints · rank 6<br/>IntegralEngine trait, McMurchie-Davidson, Boys"]
    SYS["qemicore-libcint-sys · rank 5<br/>(stub)"]
    BASIS["qemicore-basis · rank 3<br/>shells, vendored library, AO ordering, .qbas format"]
    MOL["qemicore-mol · rank 2<br/>elements, geometry, validation, structure I/O, symmetry"]
    TENSOR["qemicore-tensor · rank 1<br/>Matrix, eigh, GEMM, deterministic reductions"]
    COMMON["qemicore-common · rank 0<br/>QError, JobSpec/CalcResult, Ctx, hash, report"]

    CLI --> FACADE
    FACADE --> DFT
    FACADE --> SCF
    DFT --> SCF
    SCF --> INTS
    INTS --> BASIS
    INTS -.-> SYS
    BASIS --> MOL
    MOL --> TENSOR
    TENSOR --> COMMON
```

The ranking is the *refinement* of the conceptual layer bands. Two
decisions in it are worth stating because they were corrected when the
workspace was first built:

* **`tensor` sits above `common`, not beside it**. The
  original design had both depending on nothing internal. Building the workspace
  showed the rule could not hold: `tensor` needs `Ctx` for cancellation inside
  long contractions and `MemoryBudget` for budgeted allocation, and both live in
  `common`.
* **`dft` sits above `scf`** because it *implements* `scf::fock::FockContribution`.
  The driver must not know about grids or functionals — that split is what keeps
  a functional library's FFI out of the driver crate.

The same "siblings turn out to have an order" thing then happened again with
`basis` → `mol`. "Two exceptions in two days is a pattern, not a special case,"
so the test abandoned its exception list for the total rank: "a rule with no
escape hatch is one that stays true." Encoding those as same-layer exceptions
"would mean a growing exception list that quietly becomes the real architecture."

Three further layering tests run in CI: `ai_is_a_dependency_of_no_domain_crate`
(the AI layer, `qemicore-ai`, implements domain traits and is depended upon only
by the two composition roots, the facade and the CLI),
`periodic_foundations_depend_only_on_molecular_and_numeric_foundations` and
`only_sys_crates_permit_unsafe`.

Method documentation is **colocated, never centralized**: 451 `*.card.json`
files sit beside the code they describe (`rhf.card.json` next to `rhf.rs`, and
so on). The rationale, the gate, and the full card list are
[Method cards and the CI gate](22-validation.md#method-cards-and-the-ci-gate).

## What is not implemented

This is the most useful part of an evaluation. Everything below is absent from
the current tree or partial in it, and where a file exists it is named.
Per-crate detail follows in the chapters themselves; this is the index. The
capabilities that are still partial, and what keeps each there, are listed in
the README under "What is still partial".

### Capability areas that have no crate of their own

Twenty-nine crates are under `crates/`. Seven capability areas have no crate
of their own: there is no `active`, `ham`, `mm`, `qec`, `semi`, `store` or
`libxc-sys` crate (a `block2-bridge` is kept outside this repository by
policy, and it is not here either).
For four of them the function exists inside another crate rather than not at
all: active-space selection and Hamiltonians are `qemicore_corr::active`, the
result store is `qemicore_workflow::store`, the surface-code and
magic-state-factory models are `qemicore_resource::{qec, factory}`, and the
second-quantized Hamiltonian a resource estimate is made for is built in
`qemicore_resource::hamiltonian` over `qemicore-ops`. For the rest there is
nothing: **no molecular-mechanics engine** (`mm`), **no semiempirical method**
(`semi`) and **no libxc binding** (the functionals
are native, [Exchange–correlation functionals](02-capabilities.md#exchangecorrelation-functionals)). A minimal native
DMRG exists inside `qemicore-stateprep` (`qemicore prepare --state mps`,
[Quantum documents](04-commands.md#quantum-documents));
the block2 bridge stays outside the workspace by policy.

### Algorithmic limits of what does run

* **The dense, in-core ERI array is the default below 120 basis functions.**
  `IntegralEngine::eri_dense` returns a flat $n_{\text{bf}}^4$ `Vec<f64>`, so
  memory on that route grows as $n_{\text{bf}}^4$. An integral-direct Fock
  build (`engine.fock = "direct"`) and density-fitted J/K (`"df"`, the default
  above 120 functions) exist beside it; there is no density-fitting auxiliary
  set beyond Kr. Two ceilings are quoted
  in the sources for the dense array and they are not the same number; see the
  conflict note in
  [Doc-versus-code disagreements, and how each was settled](22-validation.md#doc-versus-code-disagreements-and-how-each-was-settled).
* **Real, collinear orbitals only.** Complex and spin-flip (GHF) instabilities
  are *detected* but cannot be followed; the code says so and the warning text
  tells the user the reported energy is above the true Hartree–Fock minimum.
* **Angular momentum** is capped at `MAX_ANGULAR_MOMENTUM = 6` in the
  McMurchie–Davidson backend — "not a limitation of the algorithm — the
  recurrences are general — but a bound on the fixed-size scratch." What has
  and has not been exercised at $l \ge 2$ is [Validity domain](09-integrals.md#validity-domain).
* **`Derivative::First`** is a variant of the integral-engine enum but no
  backend implements it — it exists in the signature from the first commit
  because widening the trait later would break every backend. Analytic
  Hartree–Fock and Kohn–Sham gradients do not go through it: the derivative
  integrals are contracted with the density in `qemicore_ints::gradient`.
  There is no analytic gradient or Hessian for MP2, coupled cluster or the
  multireference methods; their derivatives are numerical.
* Screening is Schwarz-bound only, `Screening::default().threshold = 1e-12`,
  "tight enough that screening does not perturb a 1e-8 SCF convergence."
* When this list was first written everything above was exercised only in
  Cartesian Pople basis sets, only for H–Ar, and only in the gas phase, with
  no dispersion correction, no relativistic correction, no ECP, no excited
  state, no frequency and no thermochemistry. Those arrived later and are
  described in [The method table](02-capabilities.md#the-method-table) and the later chapters: implicit solvent — C-PCM,
  COSMO and SMD — and point or Gaussian charge embedding, with Hartree–Fock
  and Kohn–Sham gradients in an environment; D3(BJ) and D4 dispersion; ECP and
  X2C routes; excited states, frequencies and thermochemistry; a dispersion
  Hessian. Still absent: a molecular-mechanics engine, a four-component
  relativistic treatment, ECPs for the lanthanides Ce–Lu, and all-electron
  basis sets beyond Kr.

### Implemented but unreachable from the CLI

This section was long when the CLI accepted one property and one file format.
Most of what it listed is now reachable, and saying so is the point of keeping
the section: numerical **and analytic gradients** are `task.prop = "gradient"`
and the properties built on them are their own props; **every structure format**
is reachable through `mol.format` or by classification of the text
([Structure I/O](06-molecules-and-basis.md#structure-io)); **point-group symmetry** is detected on every run and
reported under `symmetry`, with a near-symmetry advisory
([Point-group symmetry](06-molecules-and-basis.md#point-group-symmetry)); the **advisory geometry checks** run on every
job and their findings arrive as warnings ([Advisory geometry checks](06-molecules-and-basis.md#advisory-geometry-checks)).

What remains implemented and unreachable:

* **The verified basis-file loader** ([The loader](06-molecules-and-basis.md#the-loader)). `format.rs`
  exposes `parse_unverified` and the library ships its sets compiled in; a job
  cannot point at a basis file on disk. (`qemicore model-run` takes basis and
  ECP text embedded in its JSON request; that is a separate, bounded model
  route, not a `JobSpec`.)
* Symmetry is **detected and reported, not exploited**: no integral or SCF path
  uses it to skip work ([Point-group symmetry](06-molecules-and-basis.md#point-group-symmetry)).
* **The `SOnlyEngine`** integral backend, used by `tests/tests/golden.rs` and by
  most of RHF's own unit tests in `crates/qemicore-scf/src/rhf.rs`. The CLI
  always constructs `MdEngine` ([The s-only engine (`backend/native/s_only.rs`)](09-integrals.md#the-s-only-engine-backendnatives_onlyrs)).
* **`Screening::threshold`.** Every `ScfSettings` field is now settable
  through the job's `engine` block and enters the run id
  ([`ScfSettings`: every setting, its default and its effect](11-scf.md#scfsettings-every-setting-its-default-and-its-effect)); the
  Schwarz threshold is not carried on `ScfSettings` and stays at its default.

### Contract features described but not present

* `qemicore convert` now exists ([Quantum documents](04-commands.md#quantum-documents)),
  for circuits, operators, and other programs' decks and logs. What it does
  **not** do is turn a foreign deck into a `JobSpec`: a deck is read into a
  neutral structure in the deck's own method and basis names, and the mapping
  to this engine's methods is not made there.
  `qemicore serve` exists (MCP over stdio or localhost HTTP, [Running a job](03-running.md)); `query` and
  `explain` are among its tools and subcommands of their own ([Campaigns and the result store](04-commands.md#campaigns-and-the-result-store);
  `qemicore explain --db <file.qdb> --run <id>`). There is no `cancel` tool:
  a served run past its wall-time ceiling is cancelled by the guardrail.
* `qemicore rerun` — printed by every failure report, not implemented.
* The `--ascii` fallback flag for reports.
* `Combination::Quadrature` and `WorstCase` are selectable only where an
  answer or reaction network combines several results
  (`qemicore_workflow::answers`); a single job's budget is always combined
  with the default.
* `DeterminismTier::Recorded` and `FastMath` exist as enum variants; nothing
  sets them and `Ctx::new()` is always `Strong`.
* `Ctx`'s documented provenance recorder ("once wired") does not exist: the
  decision record at the provider seams
  (`qemicore_common::provenance::record`) is written, a unified provenance
  log is not. (`Ctx::seed` now has consumers: the simulators' sampling,
  molecular dynamics and the Wannier code.)
* The offline oracle runner does not exist as code. The calibration tool that
  measures the accuracy contract's ladder, `tools/calibrate`, does; it is
  described in [The accuracy contract](21-accuracy-contract.md).
* `tools/manual-gen` generates `doc/method-reference.md` and the citation
  registry but not the user manual or the validation report, which is why you
  are reading a hand-written manual.
* HDF5 output, a Postgres store backend, OS-trust signing of release binaries
  (no release has been cut), and Cirq or pytket hardware adapters (the one
  vendor adapter is Qiskit, tested on local simulators only).

### One-line stub files

Thirteen files in the workspace are a single `//! TODO(phase-N): …` line
with no code (twenty-two when this section was first written; the rows below
say which have since been filled); `tensor/src/backend/{cpu,cuda}.rs` are
one-line doc comments of the same shape without the `TODO`. Two more are
multi-line doc comments with no declarations: `libcint-sys/src/lib.rs` (9
lines) and its `build.rs` (8 lines).

| Area | Files |
|---|---|
| Provenance | `common/src/provenance/replay.rs` — the replay records of [Replay, the time capsule and the SBOM: `record`, `replay`, `capsule`, `sbom`](04-commands.md#replay-the-time-capsule-and-the-sbom-record-replay-capsule-sbom) are written by `qemicore_workflow::replay` instead; `record.rs` (the decision record at the provider seams) and `citation.rs` are implemented |
| Report renderers | `common/src/report/{plain,campaign,crossover,tsv}.rs` — only `markdown.rs` and `jsonl.rs` exist |
| Tensor core | `tensor/src/{layout,contract,sparse}.rs`, `tensor/src/backend/{cpu,cuda}.rs` — there is no sparse tensor, no general contraction engine, and the `cuda` feature is a name with nothing behind it |
| Integrals | `backend/libcint.rs`, `backend/native/rys.rs` (`df.rs`, `rij.rs`, `seminumerical_k.rs` and `screening.rs` are now implemented; see [Exchange–correlation functionals](02-capabilities.md#exchangecorrelation-functionals) and [Density-fitted and integral-direct Fock builds](11-scf.md#density-fitted-and-integral-direct-fock-builds)) |
| Relativistic | no stub left: `ints/src/relativistic/soc.rs` is implemented. Spin-free one-electron X2C for HF and KS (energies, gradients, optimization, frequencies, moments) and spin–orbit coupling by state interaction over TDA or CASCI states; no two-electron or dipole picture change, point nuclei only, no four-component treatment, and general heavy-element accuracy is not validated |
| SCF | `scf/src/{smearing,broken_symmetry}.rs` — no fractional occupations in the molecular SCF, no broken-symmetry setup or Yamaguchi projection (the two periodic engines smear on their own, [Plane-wave DFT jobs](08-periodic-methods.md#plane-wave-dft-jobs) and [Gaussian periodic jobs: `GTO-HF`, `GTO-DFT`, `GTO-MP2`](08-periodic-methods.md#gaussian-periodic-jobs-gto-hf-gto-dft-gto-mp2), and the Gaussian one takes a broken-symmetry start, `cell.gaussian.initial_moments`) |
| Basis | `basis/src/auto/select.rs` — no `basis=auto` (`auto/ladder.rs` is implemented: basis-set ladders such as `cc-pV[DT]Z`) |
| FFI | `libcint-sys/src/lib.rs` and its `build.rs` — libcint is **not vendored, not linked, not callable**; the backend was planned behind `IntegralEngine` and deliberately not taken |
| Bindings | none any longer: `bindings/qemicore-py` is a PyO3 module with `run`, the report renderers and a generated typed layer ([The Python package and its typed models](03-running.md#the-python-package-and-its-typed-models)); the ASE calculator is written (`qemicore.ase`); the `agent` extra named in its `pyproject.toml` is empty |
| Tooling | `tools/manual-gen` generates only the per-method reference and the citation registry; the user manual and validation report are not generated |

### Listed as absent in earlier revisions and now present

What an earlier revision of this section listed as absent and is now present,
as `qemicore capabilities` reports it:

* **Correlated methods** (`corr`): MP2 and its named variants (SCS-MP2,
  SOS-MP2, κ-MP2, σ²-MP2), with the double-hybrid functionals built on the
  same second-order sum; `coupled_cluster` — CCSD and CCSD(T) on RHF, UHF
  and (as `ROHF-CCSD`, `ROHF-CCSD(T)`) ROHF references,
  and their pair-natural-orbital siblings PNO-CCSD and PNO-CCSD(T);
  `multireference` — CASSCF, NEVPT2, CASPT2, MC-PDFT and selected CI, with
  state averaging and the multi-state forms of CASPT2 and NEVPT2; the direct
  RPA and σ-functionals (`RPA`); an opt-in density-based basis-set
  correction of MP2 and coupled-cluster energies; and
  `excitations` — CIS, TDHF, TDA, TDDFT and EOM-CCSD. Each is a single-point
  calculation on an isolated molecule with the limits of
  [The method table](02-capabilities.md#the-method-table) and [MP2, integral factorization and active spaces](17-correlation.md#mp2-integral-factorization-and-active-spaces). There is no
  reduced-scaling (DLPNO) coupled cluster: the name is refused.
* **Properties and exports** (`props`): population analyses, multipoles, and
  cube, molden and FCIDUMP export.
* **Environment** (`solv`): the `environment` block — C-PCM and COSMO
  conductor-like solvation, SMD, and point or Gaussian charge embedding, for
  single-point HF and Kohn–Sham energies, and Hartree–Fock and Kohn–Sham
  gradients and optimisations in C-PCM, COSMO or charges.
* **Dispersion** (`dft::dispersion`): D3(BJ), D3(BJ)-ATM and D4 on PBE, PBE0,
  B3LYP, BLYP, SCAN, r²SCAN-family and Hartree–Fock energies (D4 by name on
  `wB97X-D4` and `B97M-D4`), gradients, optimisations,
  frequencies (with the dispersion Hessian), saddle searches, IRC, NEB and
  anharmonic analyses, in the gas phase or added to an implicit-solvent or
  embedded energy.
* **Optimization, uncertainty and workflow** (`opt`, `uq`, `workflow`,
  `interop`).
* **The quantum-computing stack** (`ops`, `qir`, `sim`, `stateprep`, `estim`,
  `resource`): the `quantum` block lists eight verbs — `compile`,
  `simulate`, `convert`, `prepare`, `estimate`, `solve`, `cost` and `embed` —
  reached as `qemicore circuit`, `simulate`, `convert`, `prepare`,
  `estimate`, `solve`, `cost` and `embed`
  ([Quantum documents](04-commands.md#quantum-documents)),
  with a Jordan–Wigner fermion mapping, and resource estimation is
  `task.prop = "resource"`. These are documents of their own and do not enter
  `JobSpec` execution.

`qemicore-embed`, `qemicore-pw`, `qemicore-wannier` and `qemicore-gbloch`,
which an earlier revision listed here as libraries no job reached, are now
jobs: the `fragmentation` block ([Quantum embedding jobs](17-correlation.md#quantum-embedding-jobs-fragmentation)),
`PW-DFT` cell jobs with downfolding, phonons and the dielectric constant
([Plane-wave DFT jobs](08-periodic-methods.md#plane-wave-dft-jobs)), the Gaussian periodic methods
([Gaussian periodic jobs: `GTO-HF`, `GTO-DFT`, `GTO-MP2`](08-periodic-methods.md#gaussian-periodic-jobs-gto-hf-gto-dft-gto-mp2)), and the
lattice embeddings of `qemicore embed`.
