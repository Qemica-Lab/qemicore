# Running a job

What a caller meets when running one calculation with `qemicore run`: the
command line and its flags, the job document (`JobSpec`, with its `mol`,
`task`, `method` and `xc` blocks), the result document `result.json` and the
Markdown report, statuses and exit codes, the progress stream, cancellation,
the memory ceiling, and what the run id covers. The code is in
`cli/qemicore-cli`, `crates/qemicore-common` (the schema, the error taxonomy,
the report renderer) and `crates/qemicore-workflow` (the executor). Read the
command surface and the worked run first; the field tables, the error codes
and the table of refusals at the end are reference. Every command other than
`run` is in [The other commands](04-commands.md).

This section covers the process boundary: how a job is submitted, what files come
back, how a run is stopped, what the run identifier does and does not cover.
Everything below is read from the sources named; where a number was measured, the
source that records the measurement is named too.

**Contents**

- [The command surface](#the-command-surface)
  - [Flags of `run`](#flags-of-run)
  - [What `about` prints](#what-about-prints)
- [The input format](#the-input-format)
  - [`JobSpec`](#jobspec)
  - [`MoleculeSpec`](#moleculespec)
  - [`TaskSpec`](#taskspec)
  - [`MethodSpec`](#methodspec)
  - [`XcSpec`](#xcspec)
  - [A complete worked input](#a-complete-worked-input)
- [A worked run](#a-worked-run)
- [The output format (`result.json`)](#the-output-format-resultjson)
  - [Property blocks under `props`](#property-blocks-under-props)
  - [What the document guarantees](#what-the-document-guarantees)
  - [Failure results](#failure-results)
- [The Markdown report](#the-markdown-report)
- [Statuses, warnings and exit codes](#statuses-warnings-and-exit-codes)
- [The published error codes](#the-published-error-codes)
- [The JSONL progress stream](#the-jsonl-progress-stream)
- [Cancellation](#cancellation)
- [Memory limits](#memory-limits)
- [Running on a cluster](#running-on-a-cluster)
  - [System requirements](#system-requirements)
  - [Installing on a cluster](#installing-on-a-cluster)
  - [Which binary](#which-binary)
  - [Threads](#threads)
  - [Memory and wall time](#memory-and-wall-time)
  - [`qemicore submit`](#qemicore-submit)
  - [The result store and campaign database on shared file systems](#the-result-store-and-campaign-database-on-shared-file-systems)
- [Output integrity](#output-integrity)
  - [Hazard 1 — the stale result, and why the file is deleted first](#hazard-1--the-stale-result-and-why-the-file-is-deleted-first)
  - [Hazard 2 — the half-written file, and the clear-then-rename protocol](#hazard-2--the-half-written-file-and-the-clear-then-rename-protocol)
  - [The panic barrier](#the-panic-barrier)
  - [Writing the outputs is part of the job](#writing-the-outputs-is-part-of-the-job)
- [Reproducibility: what the run id covers](#reproducibility-what-the-run-id-covers)
  - [What the hash covers, and what it leaves out](#what-the-hash-covers-and-what-it-leaves-out)
  - [Settings that moved into the identity: the grid and the stability mode](#settings-that-moved-into-the-identity-the-grid-and-the-stability-mode)
  - [The refused `params` field](#the-refused-params-field)
- [The Python package and its typed models](#the-python-package-and-its-typed-models)
- [What is refused, and with which code](#what-is-refused-and-with-which-code)

## The command surface

The binary is named `qemicore` (`[[bin]] name = "qemicore"` in
`cli/qemicore-cli/Cargo.toml`). Argument parsing is hand-rolled in
`cli/qemicore-cli/src/main.rs` rather than delegated to a crate — the module
header gives the reason, written when the surface was four flags: every
dependency is a decision that must be argued and license-audited.
The table follows `qemicore help` of version 0.1.0.

| Command | Effect |
|---|---|
| `qemicore run …` | Run one job: the engine contract. |
| `qemicore campaign --db <file.qdb> [--stream <mode>] [--memory-gib N]` | Run every pending job in a SQLite campaign container, writing each result back into it. |
| `qemicore graph <file> [--db <file.qdb>] [--output <out.json>] [--report <out.md>] [--plan]` | Run a workflow graph: `[[step]]` jobs that read each other's results, a `[network]` of species and reactions, the `[stationary]` barrier workflow, or the `[vibronic]` band between two ground states. Every step is an ordinary job with an ordinary run id, taken through the store when `--db` names one; the graph result is recorded there too. `--plan`, or `plan --graph <file>`, prices the steps without running them; `explain --db <f> --graph <id>` and `query --db <f> --graphs` read recorded graphs, and `graph --db <f> --id <graph-id>` runs a recorded graph again from the store alone. [Workflow graphs, reaction networks and the barrier workflow: `graph`](04-commands.md#workflow-graphs-reaction-networks-and-the-barrier-workflow-graph). |
| `qemicore codes [--json \| --check <path>]` | Print the stable error-code list with exit codes; `--json` is the versioned artifact (`codes/0.1`), and `--check` compares a committed copy. |
| `qemicore model-run --request <model.json> --output <result.json> [--memory-gib N] [--cancel-file <path>] [--stream <mode>] [--model-store <models.sqlite>]` | A bounded native ECP model gradient or optimization, with all basis and ECP data embedded in the request and an optional separate local model cache; the usage text labels it unvalidated, with no physical ECP claim ([Effective core potentials](14-ecp.md)). |
| `qemicore train --store <file.qdb> [--provider guess\|overlap\|planner\|all] [--version <v>] [--out <weights.json \| dir>] [--benchmark]` | Read the finished runs and quantum documents of a store or campaign file and retrain the named providers on the committed data plus the store's; the file is used with `run`, `plan` or `serve` `--weights <site>=<file>` and `--provider <site>=learned:<version>`. |
| `qemicore worker [--listen <host:port>] [--memory-gib N] [--cancel-file <path>]` | Serve the Fock-build tiles of a job naming this address in `engine.workers`, until cancelled; prints `listening on ADDR` (default `127.0.0.1:0`, a free port). The session token is read from `QEMICORE_DIST_TOKEN`. `--memory-gib` is the ceiling of its budgeted allocations (none without it). |
| `qemicore submit --scheduler <slurm\|pbs\|torque> <job.toml\|job.json>... [--output <result.json>] [--nodes N] [--cpus N] [--time HH:MM:SS] [--partition P \| --queue Q] [--account A] [--memory-gib N] [--worker-port <port>] [--name <name>] [--qemicore <path>] [--script <file.sh>] [--dry-run]` | Write a batch script that runs the job with `qemicore run` and `sbatch` or `qsub` it; with `engine.workers`, `qemicore worker` on every allocated node but the first, their addresses passed with `run --workers`. `--cpus` is the cores, and threads, on each node: without it a Slurm job asks for whole nodes (`--exclusive`) and a PBS submission is refused. `--memory-gib` is the ceiling of the run and of each worker; the scheduler is asked for `N + N/8 + 1` GiB per node. Several job files are one array job, an element each. `--dry-run` prints the script instead. See [Running on a cluster](#running-on-a-cluster). |
| `qemicore jobs status --scheduler <slurm\|pbs> [--user U] [--from <file>] [--json]` | The scheduler's queue (`squeue`, `qstat`) read back as rows: id, name, state, time, nodes, reason or queue; `--from` reads a saved listing. |
| `qemicore explain --db <f.qdb> --run <id> [--json]` \| `--code <CODE>` \| `--result <result.json>` | A finished calculation from a store by its run id (its report, or with `--json` what was asked, what ran, why, what was refused or warned, the uncertainty report and the stored document); an error, warning or guardrail code (meaning, conditions, exit code, the way through); or the same explanation of a result file. [The agent surface](04-commands.md#the-agent-surface). |
| `qemicore query --db <f.qdb> [--max-error E] [--level L] [--method M] [--basis B] [--formula F] [--experiment K] [--status S] [--dominant kind] [--confidence c] [--origin o] [--after n] [--has-block name] [--limit N] [--json]` | Finished results out of a store or campaign, filtered on their columns, the error budget among them ([Campaigns and the result store](04-commands.md#campaigns-and-the-result-store)). |
| `qemicore manual [--json \| --check <path>]` | The structured manual — commands, tools, job fields with types, defaults and doc comments, properties, methods and codes — generated from the build; committed as `doc/qemicore-manual.json`, and `--check` byte-compares a copy ([The agent surface](04-commands.md#the-agent-surface)). |
| `qemicore answer-species --db <f.qdb> --run <id> --label <name> [--role r] [--coefficient n]` | A species record for an answer job's `answer` block, filled from a stored `frequencies` result ([The method table](02-capabilities.md#the-method-table)). |
| `qemicore trajectory --request <job.json> --result <result.json> [--extxyz <file>] [--continue <job.json>] [--steps n]` | What is done with a finished MD job: `--extxyz` writes its stored frames as extended XYZ (species, positions in Å, forces in eV/Å, energy in eV), `--continue` writes the job that carries the trajectory on from `md.final_state` ([MD: files and continuation](16-derivatives.md#md-trajectory-files-and-continuation)) |
| `qemicore plan --request <file> [--memory-gib N]` | What the request would run, without running it: the run id (the same content hash the run carries), the canonical spec, the level and its rationale with the contract's accounting, the basis size, and whether the two-electron representation the spec resolved to fits the ceiling. Refuses exactly what the run would refuse. The document carries a cost estimate (`cost.seconds`, with the model stated and `confidence: "heuristic"`) and the `uncertainty_report`. Also takes `--provider <site=name>` and `--weights [<site>=]<file>` as `run` does, and `plan --graph <file>` prices a workflow graph. |
| `qemicore capabilities [--json]` | The engine as data: methods with parameters, defaults, ranges and budget terms from the method cards; properties; basis and auxiliary sets; Fock builds; schema ids; the error catalogue. Assembled at run time from the tables the engine dispatches on, so it cannot describe an older engine. |
| `qemicore serve [--max-seconds S] [--max-session-seconds S] [--max-jobs N] [--max-jobs-per-minute N] [--max-requests-per-minute N] [--max-concurrent-calls N] [--memory-gib N] [--call-memory-gib N] [--max-call-disk-mib N] [--max-disk-mib N] [--limits f.json] [--store f.qdb] [--http <127.0.0.1:PORT> [--allow-remote]] [--weights [<site>=]<file>]` | The same operations over the Model Context Protocol, JSON-RPC 2.0 on stdin/stdout one message per line: tools `capabilities`, `codes`, `manual`, `session`, `plan`, `run`, `graph`, `quantum`, `explain`, `query`. With `--http`, over HTTP instead (`POST /mcp`, one JSON-RPC message per request, a session per client sharing the store), loopback only unless `--allow-remote`, every request carrying `Authorization: Bearer` with `QEMICORE_SERVE_TOKEN` or the token printed at start. Each tool returns its document as text and as `structuredContent`; a refusal is a failed result document with its `remediation`, `isError = true`. Every guardrail has a finite default and refuses with a typed report ([The agent surface](04-commands.md#the-agent-surface)); session and rate ceilings take `unlimited` to lift them explicitly. Only stdout carries protocol messages; progress goes to stderr. |
| `qemicore circuit …` | Compile a logical circuit from a Hamiltonian and a construction (Trotter, block encoding, qubitization walk, phase estimation, state preparation): registers, structural and gate counts, λ, the logical resource trace, and the circuit as OpenQASM 3 or QIR. [Quantum documents](04-commands.md#quantum-documents). |
| `qemicore simulate …` | Execute a circuit (OpenQASM 3 or QIR text) on a native simulator — statevector, stabilizer, matrix-product state, tensor network or logical (with optional Clifford+T rotation synthesis) — and report classical bits, sampled counts, expectation values and what the backend has to say about itself. [Quantum documents](04-commands.md#quantum-documents). |
| `qemicore convert …` | Read one text format and write another: `qasm3` ↔ `qir`; FCIDUMP or fermion-operator text → qubit-operator text (Jordan–Wigner); qubit-operator dialect ↔ dialect; Gaussian, ORCA and PySCF decks → a neutral job structure (no `JobSpec`); Gaussian and ORCA logs → a structured record. [Quantum documents](04-commands.md#quantum-documents). |
| `qemicore prepare …` | Build an initial state for phase estimation from an FCIDUMP and a state specification (`hf`, `mp2`, `ci` from CASCI or selected CI, `mps` from the native DMRG, or caller-supplied determinants): its energy, what truncation dropped, the DMRG sweep history, the overlap with the ground state with every figure labelled exact, lower bound or estimate and the repetitions phase estimation then needs, orbital entropies, and the preparation circuit with its registers and gate counts. [Quantum documents](04-commands.md#quantum-documents). |
| `qemicore estimate …` | The spatial one- and two-particle reduced density matrices of such a state, $N$, $S_z$, $S^2$ and the energy — each with a standard error — exactly, by grouped Pauli measurement, or by Pauli or fermionic classical shadows on the simulated state; the state-preparation cost of a precision target, bound and estimate labelled; the preparation count of a Hellmann–Feynman force; with `--energy-readout`, the energy alone from a measurement run of its own by coefficient splitting, basis-rotation fragments or a purified two-particle matrix, with a seeded bootstrap interval. [Quantum documents](04-commands.md#quantum-documents). |
| `qemicore solve …` | The ground energy by an early-fault-tolerant algorithm — quantum Krylov, statistical, Gaussian-filtered or robust phase estimation, quantum subspace expansion, sample-based quantum diagonalisation (SQD, from shots of the state or measured counts) — in the solver result shape: the energy, the error and what it rests on, depth and repetitions, the caller's assumptions repeated, the product-formula error apart, and exact diagonalisation beside it. [Quantum documents](04-commands.md#quantum-documents). |
| `qemicore cost …` | The fault-tolerant cost of a published materials model (Hubbard, Bloch-orbital factorisations, first quantisation) from its parameters, with which rows of the source's tables it reproduces. [Quantum documents](04-commands.md#quantum-documents). |
| `qemicore embed …` | Lattice DMET or single-site DMFT on a Hubbard model, optionally writing the fragment-plus-bath or impurity Hamiltonian as an FCIDUMP for the commands above. [Quantum documents](04-commands.md#quantum-documents). |
| `qemicore measurement-programs --hamiltonian <file> --preparation <file> --output <result.json> …` | The programs a grouped Pauli estimate of a Hamiltonian needs: one per measurement setting (the preparation, the basis change, every qubit measured) and the calibration programs the mitigation reads, each with its text and the program hash a hardware result is matched by. Takes `--request` like the eight commands above. |
| `qemicore import-results --result <hardware-result.json> --program <file> --observable <file> … --output <result.json> [--mitigation none\|tensored\|tensored_programs\|full] …` | Read a `qemicore.hardware-result` document back against the program exported for it, matched by the hash of the program's text, and report each observable with its standard error from the counts; `--mitigation` corrects the counts for readout error and reports the raw reading beside it. One Hamiltonian over several documents is the `--request` form. |
| `qemicore record --request <in> --output <record.json>` | Run a job or a quantum request and write a replay record: the resolved request, its result, and the release identity and platform of the build. [Replay, the time capsule and the SBOM: `record`, `replay`, `capsule`, `sbom`](04-commands.md#replay-the-time-capsule-and-the-sbom-record-replay-capsule-sbom). |
| `qemicore replay <record\|result> …` \| `--db <f.qdb> --run <id>` | Run a recorded calculation again and compare bit for bit: exit `0` identical, `20` with the differing JSON pointers and ulp distances; a record of another release is refused unless `--across-releases`. [Replay, the time capsule and the SBOM: `record`, `replay`, `capsule`, `sbom`](04-commands.md#replay-the-time-capsule-and-the-sbom-record-replay-capsule-sbom). |
| `qemicore capsule refresh\|verify …` | Record a directory of requests into an archive keyed by release identity and platform, never overwriting a sample; replay every archived record. [Replay, the time capsule and the SBOM: `record`, `replay`, `capsule`, `sbom`](04-commands.md#replay-the-time-capsule-and-the-sbom-record-replay-capsule-sbom). |
| `qemicore sbom [--scope binary\|workspace]` | The build's software bill of materials, CycloneDX 1.5 JSON, from the lock file compiled into the binary. [Replay, the time capsule and the SBOM: `record`, `replay`, `capsule`, `sbom`](04-commands.md#replay-the-time-capsule-and-the-sbom-record-replay-capsule-sbom). |
| `qemicore about` \| `--version` \| `-V` | Version, engine, determinism tier, license, release identity and platform ([Replay, the time capsule and the SBOM: `record`, `replay`, `capsule`, `sbom`](04-commands.md#replay-the-time-capsule-and-the-sbom-record-replay-capsule-sbom)). |
| `qemicore help` \| `--help` \| `-h` \| *(no args)* | Usage. Exits `0`. |
| anything else | Usage on stderr, then `INVALID_INPUT` on field `argv`, exit `2`. |

### Flags of `run`

| Flag | Alias | Default | Meaning |
|---|---|---|---|
| `--request <in.toml\|in.json>` | `-r` | **required** | the job (`JobSpec`), as TOML or JSON |
| `--output <out.json>` | `-o` | **required** | where `result.json` (`CalcResult`) is written |
| `--report <out.md>` | — | not written | also render the Markdown report (`report::markdown::render`) |
| `--cancel-file <path>` | — | not watched | cancel when this path appears |
| `--stability <off\|check\|follow>` | — | `check` | orbital-Hessian analysis mode (`StabilityMode::default()`, `crates/qemicore-scf/src/stability.rs`) |
| `--grid <coarse\|medium\|fine>` | — | `medium` | integration grid, for DFT only; written into `engine.grid` before hashing |
| `--memory-gib <N>` | — | `4` | memory ceiling; must parse as a positive `u64` (`DEFAULT_MEMORY_GIB` in `main.rs`) |
| `--stream <summary\|partial>` | — | `summary` | `partial` adds typed partial results (SCF residuals, gradient components, ladder rungs, optimization cycles) and stage enter/leave edges to the progress stream |
| `--store <file.qdb>` | — | no store | reuse and record results by content hash ([Campaigns and the result store](04-commands.md)) |
| `--verify-cache`, `--verify-cache-every <N>` | — | off | recompute every reusable cache entry, or approximately 1/N distinct keys, and compare; require `--store` |
| `--cube-dir <dir>` | — | none | where `task.cubes` writes its `.cube` files; not part of the run id. A request asking for cubes without it is refused |
| `--molden <file>` | — | not written | write the orbitals as a molden file; sets `task.molden`, which is part of the run id |
| `--model <file>`, `--hr-dat <file>` | — | not written | write the downfolded model of a `[cell]` job (`task.prop = "downfold"`) as JSON, and its H(R) in the Wannier90 `_hr.dat` layout in eV; they set `cell.downfold.export` |
| `--provider <site=name>` | — | default | who decides an adaptive step: `initial_guess = learned:v3` or `planner = learned:v1` (or `default`); written into `task.providers`, so hashed; repeatable. The decisions are in the result's `decisions` |
| `--weights [<site>=]<file>` | — | committed model | a provider retrained by `qemicore train`, named `learned:<version>`; repeatable; its hash enters the cache key |
| `--workers <h:p,h:p>` | — | the request's | replace `engine.workers` (not hashed; what `qemicore submit` scripts pass) |
| `--fcidump <file>` | — | not written | write the active-space Hamiltonian the job used as an FCIDUMP, for `circuit`, `prepare`, `estimate` and `solve`; sets `task.fcidump`, which is part of the run id, and names the file, which is not. CASSCF, NEVPT2, CASPT2 and SCI jobs, and dense closed-shell resource estimates with `task.active_space`; refused `UNSUPPORTED` elsewhere ([The method table](02-capabilities.md#the-method-table)) |
| `--operators <file>` | — | not written | write property operators over the active orbitals of that FCIDUMP, for `estimate --properties`; sets `task.operators` (to the default families when the document has no block), which is part of the run id. Requires `--fcidump`; refused `UNSUPPORTED` on periodic, retained-interaction, ECP, X2C, environment and UHF jobs ([The method table](02-capabilities.md#the-method-table)) |
| `--fchk <file>` | — | not written | write the orbitals of a single-point HF, RHF or UHF job (with or without a functional) as a formatted checkpoint file; sets `task.fchk`, which is part of the run id ([The method table](02-capabilities.md#the-method-table)) |
| `--cosmo <file>` | — | not written | write the conductor-limit surface of a C-PCM or COSMO job as a TURBOMOLE-layout `.cosmo` file; sets `method.continuum.conductor.export_cosmo` (creating the blocks when absent), which is part of the run id, and names the file, which is not; refused on any other job by the resolver |

Omitting either `--request` or `--output` is `INVALID_INPUT` on the field `argv`
(exit 2); so is an unrecognised flag. `--memory-gib` requires a positive integer;
anything else, including a missing value, is `INVALID_INPUT` with the offending
value quoted. `--stability` accepts exactly `off`, `check` or `follow`.

> **The short aliases `-r` / `-o` are undocumented in `qemicore help`.**
> `print_usage()` now lists `--stability`, `--grid`, `--memory-gib` and
> `--cancel-file`, and states which of them enter the run id, but the aliases
> are accepted by the parser without appearing in the usage text.

### What `about` prints

`qemicore about` prints, verbatim (the `release` and `platform` lines are
explained under "Replay, the time capsule and the SBOM" in
[The other commands](04-commands.md); the release digest is this build's):

```
qemicore 0.1.0
engine: native-md (McMurchie-Davidson, general angular momentum)
determinism: strong/fp64
license: Apache-2.0
release: qemicore-0.1.0-6b5f6e9807a0dfee (toolchain 1.97.1, numerical convention native-occupied-frame/2, dependencies c9e865d2280e1600)
platform: aarch64-macos
```

Both the engine string and the determinism string are literals in `main.rs` and
in `run::run_info`; neither is read back from `Ctx::tier()` or from the engine
that actually ran. Today they are correct (`run::execute` constructs `MdEngine`
unconditionally and `Ctx::new()` is `DeterminismTier::Strong`); they are not
*derived*, so a future build that changed either would not automatically change
what the result file claims.

## The input format

Defined in `crates/qemicore-common/src/schema/job.rs`. TOML, JSON and SQLite are
three *views* of this one struct, never three parsers. Field names align with
Qemica's own `JobSpec` so translation is a rename-free mapping — and since the
audit pass that promise is real rather than aspirational: `multiplicity` and
`basis_set`, the two Qemica spellings the docs advertised while serde accepted
only `mult` and `basis`, are serde **aliases** (deserialization-only, so an
aliased document and a canonical one produce the same content hash and run id).

Unknown-field policy is split by level, deliberately. The **top level** of
`JobSpec` ignores unknown fields — forward compatibility is a tested property
(`unknown_fields_are_ignored`), and `deny_unknown_fields` is banned on result
types because with it every additive change becomes breaking. Every **nested
block** (`mol`, `task`, `method`, `xc`, and the whole `engine` tree) refuses
them: an unknown top-level field is a document from a future schema, but a
misspelled key inside a block the caller clearly meant to fill is a request they
believe was honoured. Before the split, `{"mol":{"multiplicity":3}}` ran a
singlet, `{"method":{"basis_set":"def2-TZVP"}}` ran STO-3G, and a typo inside
`xc` produced 20% exact exchange with no semilocal terms at all — each silently,
under a run id the caller trusted (the audit's worst confirmed finding).

### `JobSpec`

| Field | Type | Default | Notes |
|---|---|---|---|
| `schema` | string | `"job/0.1"` | `JOB_SCHEMA` in `schema/version.rs` |
| `mol` | `MoleculeSpec` | **required** | |
| `task` | `TaskSpec` | all-defaults | |
| `method` | `MethodSpec` | all-defaults | |
| `engine` | `EngineSpec` | all-defaults | the SCF, integral, fitting, grid, stability, optimiser and response controls, each documented with the route that reads it ([The method table](02-capabilities.md#the-method-table), [Exchange–correlation functionals](02-capabilities.md#exchangecorrelation-functionals), [the manual's index](../qemicore-manual.md)); hashed; unknown keys refused. Its opt-in route members, each absent by default and a job without them the job it was: `grid_scheme` (`"product"` \| `"lebedev"`, absent ⇒ `"product"`; more accurate at a named level on more points, not cheaper; [the Lebedev grid scheme](13-dft.md#the-lebedev-grid-scheme-enginegrid_scheme)); `cosx` (a block, possibly `{}`, beside `exchange = "seminumerical"`: `kernel` `"batched"` (default) \| `"per_point"`; `schedule` `"2-4"` (default when no level is given) \| `"1-3"`, or `iterations` (level 1–5) with `final` (a finer level); about ten times slower than the dense or RI-JK route at the size it was timed; [the RI-J + COSX route](17-correlation.md#the-ri-j--cosx-route-enginecosx)); `coulomb` (`"split"`, absent ⇒ the stored tensor, needs `fock = "df"` stated; a memory route, not a speed route; [the split Coulomb build](17-correlation.md#the-split-coulomb-build-enginecoulomb--split)); `eri_kernel` (`"scalar"` \| `"matrix"`, absent ⇒ `"scalar"`; the same integrals to rounding, `1.74` times faster on one core at the size it was timed; [the matrix-form integral kernel](17-correlation.md#the-matrix-form-integral-kernel-engineeri_kernel)); and four more values of `auxiliary` and `auxiliary_correlation`, `"auto"`, `"auto-small"`, `"auto-large"` and `"auto-very-large"` (a fitting set generated from the orbital basis, with `fock = "df"`; [automatic auxiliary sets](17-correlation.md#automatic-auxiliary-sets-engineauxiliary--auto)) |
| `cell` | optional `CellSpec` | absent | a periodic structure and the blocks of its engines ([Crystals and periodic structure](07-crystals.md), [Periodic electronic-structure methods](08-periodic-methods.md)); in the identity. Opt-in members of `cell.gaussian`, each absent by default ([Gaussian periodic jobs: `GTO-HF`, `GTO-DFT`, `GTO-MP2`](08-periodic-methods.md#gaussian-periodic-jobs-gto-hf-gto-dft-gto-mp2)): `exchange_contraction` (`"density"` default, `"orbitals"`); `mp2` (`GTO-MP2` only: `variant`, default `"MP2"`; `kappa`, default 1.1 Eh⁻¹; `sigma`, default 0.4 Eh⁻²; `frozen_core`; `auxiliary`); `finite_size` (`{coarse_kmesh}`, the two-mesh extrapolation); `pair_storage` (`"every"` default, `"unique"`; [fitted k-pair storage](08-periodic-methods.md#fitted-k-pair-storage-cellgaussianpair_storage)); `fit` (`"compensated"` default, `"range_separated"`) with `fit_omega` (default `0.6` Bohr⁻¹ with the range-separated fit; faster for diffuse bases and slower for compact cells; [the range-separated periodic fit](08-periodic-methods.md#the-range-separated-periodic-fit-cellgaussianfit)); `fragment_correction` (`GTO-MP2` only: `fragments`, required; `solver`, default `"ccsd(t)"`; `bath_threshold`, default `1e-6`; `bno_threshold`, default `1e-6`; [a fragment correction of periodic MP2](08-periodic-methods.md#a-fragment-correction-of-periodic-mp2-cellgaussianfragment_correction)). Opt-in members of `cell.qdet`: `double_counting` (`"hartree_fock"` default, `"exact_g0w0"`), `head` (`"bare"` default, `"screened"`), `spin_flips` (default `0`) ([quantum defect embedding options](17-correlation.md#quantum-defect-embedding-options-cellqdetdouble_counting-head-spin_flips)) |
| `embedding` | optional `EmbeddingSpec` | absent | external point charges: `unit` (`"angstrom"` or `"bohr"`, **required**), `charges` (list of `{position: [x, y, z], charge, exponent}`, 1–4096; `exponent`, in inverse square Bohr, makes a Gaussian charge and is on every charge or none), optional `schema` (`"qemicore.embedding/1"`, written back). Hashed. Unknown keys inside it are refused. HF/KS energies, and HF gradients and optimisations; see [The method table](02-capabilities.md#the-method-table) |
| `fragmentation` | optional `FragmentationSpec` | absent | quantum embedding (not the point charges of `embedding`): `scheme` (`"dmet"` or `"projection"`), `fragments` (DMET energy: atom lists partitioning the molecule) or `atoms` (projection subsystem, or a resource job's region) or `sequence` (resource job: nested atom sets, the last is the region), `solver`, `bath_threshold` (DMET), `level_shift` (projection), `window` (`{electrons, orbitals}`, resource only), and for a DMET energy `self_consistent`, `correlation_potential`, `potential_fit`, `potential_convergence`, `max_iterations`, `bath_truncation`, `local_orbitals` (`lowdin`, `iao`, `meta_lowdin`) and `bath_natural_orbital_threshold` (the systematically improvable embedding), and for a projection energy `virtual_shells` with `virtual_shell_threshold` (concentric-localisation virtuals); atoms numbered from one; defaults written back, the last three members only when given; hashed; unknown keys refused. `task.prop` `energy` or `resource` only; see [Quantum embedding jobs](17-correlation.md#quantum-embedding-jobs-fragmentation) |
| `answer` | optional `AnswerSpec` | absent | the thermochemistry of an answer job (`task.prop` = `rate`, `equilibrium`, `pka`, `redox`): `species` (records, each with `label`, `role` or `coefficient`, `temperature`, one of `pressure`/`molarity`, `electronic_energy`, `zero_point_energy`, `enthalpy_correction`, `gibbs_correction`, `entropy`, optional `symmetry_number`, `imaginary_wavenumber`, `terms`, `omitted`, `solvation`, `run_id`), `molecularity`, `tunnelling`, `path_degeneracy`, `proton`, `reference_pka`, `electrons`, `electron_convention`, `reference_electrode`, `combination`, `error_sharing`, `proton_reference`, `electrode_reference`, `computed` (structures; pKa, redox and equilibrium), `solvation_model`, `climb` (written only when true), and on the saddle `imaginary_wavenumber_terms`; in the identity; refused on every other property. See [The method table](02-capabilities.md#the-method-table) |
| `model` | optional `ModelSpec` | absent | the one-band Hubbard model of a model-Hamiltonian job (`task.prop` = `crossover` or `dmft`), which has no structure: `lattice` (`"chain"`, `"rectangle"`), `lx`, `ly`, `t`, `u` (**required**), `boundary`, `filling`, `tight_binding` (a `qemicore.tight-binding/1` document) or `tight_binding_file` (read by the job file's reader into `tight_binding`), `mesh`, and the `afqmc`, `dmft`, `dmrg` control blocks; members written only when given; in the identity; refused on every other property. See [Model-Hamiltonian jobs: `task.prop = "crossover"` and `"dmft"`](08-periodic-methods.md#model-hamiltonian-jobs-taskprop--crossover-and-dmft) |
| `params` | map string → JSON | `{}` | a `BTreeMap`, not a `HashMap`, so the content hash is stable. **Refused if non-empty**: nothing reads it, so a request placed here would be discarded and the result would answer a different question. Settings go in `engine`. |
| `rng_seed` | u64 | `0` | hashed, and the seed of the job's context (`Ctx::seed()`); no method a molecular `JobSpec` job runs reads it yet, and the periodic, ECP, X2C and retained-interaction routes refuse a non-zero value |

### `MoleculeSpec`

| Field | Type | Default | Notes |
|---|---|---|---|
| `geom` | string | **required** | XYZ block, **Ångström** |
| `charge` | i32 | `0` | |
| `mult` | u32 | `1` | spin multiplicity $2S+1$ |

`geom` is kept as *text*, not parsed coordinates, so the job file round-trips
byte-for-byte and the content hash covers exactly what the user wrote.

`run.rs` always parses it with `mol::io::xyz::parse`. That parser accepts both
the standard form (count line, comment line, atoms) and a bare list of atom
lines, because inline `geom` blocks carry neither header — the discriminator is
whether the first line parses as a bare integer. Blank lines and lines starting
`#` are skipped; each remaining line needs at least four whitespace-separated
fields; a malformed line produces `INVALID_INPUT` with field
`mol.geom:line <n>`. Ångström→Bohr conversion happens here and nowhere else.
Full parser detail: [XYZ](06-molecules-and-basis.md#xyz).

### `TaskSpec`

| Field | Type | Default | Notes |
|---|---|---|---|
| `prop` | string | `"energy"` | one of the properties `qemicore capabilities` lists: `energy`, `gradient`, `polarizability`, `hyperpolarizability`, `dipole`, `optimize`, `saddle`, `frequencies`, `anharmonic`, `irc`, `neb`, `md`, `resource`, `dynamics`, `excitations`, `nmr`, `hyperfine`, `gshift`, `soc`, `gw`, the cell properties `bands`, `dos`, `downfold`, `phonons`, `dielectric`, `qdet`, the model-Hamiltonian jobs `crossover`, `dmft`, and the answer jobs `rate`, `equilibrium`, `pka`, `redox` |
| `counterpoise` | optional object | absent | Explicit `fragments`, each with zero-based `atoms`, integer `charge` and `multiplicity`. Native fixed-geometry own/full-basis calculations for single-basis energy jobs; separate root `counterpoise` result, with ordinary complex energy and uncertainty unchanged |
| `target` | optional string | absent | engages the accuracy contract: the cheapest ladder level whose calibrated error meets it, e.g. `"25 kcal/mol"` (also kJ/mol, eV, mHa, Ha); contradicts a pinned method; cleared from the identity once the level is chosen, the level staying in it |
| `level` | optional string | absent | a rung of the contract's ladder by its key (`MP2/cc-pVTZ`, `PBE0/6-31G*`; `CCSD(T)/cc-pVDZ` is the coupled-cluster composite); needs a `target`. The contract then chooses nothing: it runs that level, reports its claim against the target (`plan.contract.met`, false before anything runs when the claim is over it) and never climbs to another. For running every species of one relative energy at one level. Refused for a level that is not a rung, one with no error model for the job's spin class, one the job is not eligible for, and beside `task.learned`; provenance like the target, so the job has the pinned level's run id |
| `budget` | optional string | absent | the contract's compute ceiling, e.g. `"60 s"`, `"10 min"`, `"2 h"`; needs a `target`; the level chosen must also be predicted to finish within it by the stated cost model, else `TARGET_UNREACHABLE` names both numbers; provenance like the target |
| `learned` | optional `{rung}` or `{model_file}`, optional `descriptor` | absent | a learned Δ-rung beside `task.target`: the `learned-rung/1` object inline, or in a job file the path of one (relative to the job file, at most 96 MiB), read into `rung` before the run id is taken; never both. `descriptor`: absent for the reference `coulomb-eigenvalues` spectrum, or `pair-power-means:<composition>` (e.g. `pair-power-means:1x2,8x1` for water), which must be the rung's and the molecule's. Energy, gradient and optimisation; no frequencies. See [Learned Δ-rungs in the contract](21-accuracy-contract.md#learned-δ-rungs-in-the-contract) |
| `intent` | optional string | absent | the caller's reason for the job; recorded under `run.intent`, never hashed |
| `experiment` | optional string | absent | the experiment or campaign the job belongs to; recorded under `run.experiment`, never hashed |
| `cubes` | optional list | empty | any of `"density"`, `"spin-density"`, `"esp"`, `"homo"`, `"lumo"` and `"mo:<n>"`, and for an open-shell reference `"alpha-homo"`, `"alpha-lumo"`, `"beta-homo"`, `"beta-lumo"`, `"alpha:<n>"`, `"beta:<n>"` (ROHF: the four frontier names and `"mo:<n>"`): render each as a Gaussian cube file. On a CASSCF, NEVPT2 or CASPT2 energy: `"density"`, `"spin-density"`, `"esp"` and `"mo:<n>"` of the job's own orbitals, the active ones natural. Part of the identity; the *directory* is not, and is given as `--cube-dir` |
| `molden` | optional bool | false | write the basis and every orbital as a molden file; set by `--molden <file>` as well, which also names the file. On a CASSCF, NEVPT2 or CASPT2 energy the orbitals are the job's own: optimised core and external orbitals and the natural orbitals of the active space with their occupations ([Orbitals of a multireference job](17-correlation.md#orbitals-of-a-multireference-job-taskmolden-taskcubes)). Part of the identity |
| `fcidump` | optional bool | false | write the active-space Hamiltonian the job used as an FCIDUMP (`NORB`/`NELEC`/`MS2` of the active sector; the core-energy record is the folded core plus the nuclear repulsion); set by `--fcidump <file>` as well, which also names the file. Part of the identity. Multireference jobs and dense closed-shell resource estimates with `active_space` only ([The method table](02-capabilities.md#the-method-table)) |
| `operators` | optional block | absent | write property operators over the active orbitals of the FCIDUMP: `families` (required; any of `electrons`, `spin_z`, `dipole`, `quadrupole`, `mulliken`, `lowdin`), `origin` (bohr; absent is the centre of nuclear charge), `units` (`atomic`, the default, always written; or `debye`). Set by `--operators <file>` to the default families when absent. Part of the identity; requires `fcidump` ([The method table](02-capabilities.md#the-method-table)) |
| `fchk` | optional bool | false | write the orbitals as a formatted checkpoint file; set by `--fchk <file>` as well, which also names the file. Part of the identity. Single-point HF, RHF and UHF jobs only ([The method table](02-capabilities.md#the-method-table)) |
| `irreps` | optional bool | false | label every orbital by the irreducible representation of the molecule's abelian point group it carries, under `props.irreps`; part of the identity |
| `charges` | optional string | absent | `"chelpg"`, `"mk"` (`"merz-kollman"`) or `"resp"`: ESP fits under `props.esp`; `"resp-two-stage"`: two-stage fitting under `props.resp`, requiring exactly one of `task.resp`, `task.resp_topology` or `task.resp_import`; `"hirshfeld"` or `"cm5"`: free-atom partitions under `props.hirshfeld`; `"hirshfeld-i"`: iterative ionic-reference partitions under `props.hirshfeld_i`; `"becke"`: fuzzy-cell populations under `props.becke`; `"bader"`: finite-box attraction basins under `props.bader`. Part of the identity |
| `resp` | optional object | absent | Requires `charges="resp-two-stage"`; required nonempty `stage_two_free` atom list, optional `stage_one_equivalences` and `stage_two_equivalences` class lists. All indices are zero-based; lists are canonicalized. Chemical choices are supplied, not inferred |
| `resp_topology` | optional object | absent | Alternative to `resp`: required `bonds` triples `[atom,atom,order]`, optional `formal_charges`, `isotopes` and `max_search_nodes`. Derives exact graph equivalences and CH2/CH3 selection from explicit topology; no coordinate bond perception or stereochemistry |
| `resp_import` | optional object | absent | Alternative to both constraint requests: imports explicit V2000/bounded V3000 SDF or MOL2 topology from `mol.geom`. Optional `formal_charges`, `isotopes`, `max_search_nodes`; canonicalizes to `resp_topology`. MOL2 partial charges are never formal charges |
| `charge_grid` | optional grid object | medium for Becke/Hirshfeld-I, otherwise absent | Independent quadrature: `preset`, `radial`, `angular_degree`, `prune`, with the same presets as the DFT grid. Requires `charges = "becke"` or `"hirshfeld-i"`; resolved controls enter identity without changing `engine.grid` |
| `hirshfeld_i` | optional object | 200 iterations, convergence 1e-6 e, mixing 1 | Requires `charges = "hirshfeld-i"`; `max_iterations`, `convergence`, `mixing` control native iterative stockholder populations under `props.hirshfeld_i`. No physical charge uncertainty is inferred from the stopping threshold |
| `bader` | optional object | `{spacing:0.2, padding:5.0, association_radius:0.5}` only for Bader | Positive lengths serialized as Bohr numbers. Independent uniform grid and geometric association policy; requires `charges = "bader"`. Not an accuracy target; does not change `engine.grid` |
| `bader_convergence` | optional object | absent | Explicit `population_tolerance`, `count_tolerance` (electrons), `expansion_cells`, `max_rounds` (1–8) and `consecutive_rounds` (1–max_rounds). Requires Bader charges; tests independent box/spacing stability. Omitted/null preserves fixed-grid identity. Implemented under verification |
| `localize` | optional string | absent | `"boys"` or `"pipek-mezey"`: localise the occupied orbitals after the SCF and report them under `props.localized` (centroid, spread and per-atom Mulliken population of each); a restricted closed-shell reference only; part of the identity, the energy untouched |
| `active_space` | optional `{electrons, orbitals, selection, atomic_orbitals, threshold, picked_orbitals}` | absent (every orbital) | resource and dynamics jobs, and `CASSCF`, `NEVPT2`, `CASPT2` and `SCI` energies (required by the first three; [The method table](02-capabilities.md#the-method-table)), part of their identity and refused on every other job; a multireference energy is computed in the space, with an open shell (`mol.mult > 1`) offered for the `window` selection only and the `diagnostic` and `construction` members refused; `selection` is `"window"` (default) or `"natural"`; a resource or dynamics estimate is made for the core-embedded Hamiltonian of the space and the MP2 correlation outside it becomes the `active_space` budget term; `selection` is `"window"` (canonical orbitals nearest the Fermi level), `"natural"` (MP2 natural orbitals by occupation) or `"avas"` (projection onto the atomic orbitals named in `atomic_orbitals`, each `"<element or 1-based atom> <s\|p\|d\|f\|g>"` for every such shell of the working basis or, with its principal number (`"N 2p"`), that shell of the STO-3G minimal set, one kind per job; active above `threshold`, default 0.2; the counts are then decided by the run and must be absent) or `"entropy"` (every MP2 natural orbital whose single-orbital entropy reaches `threshold` times the largest, default 0.1, Stein and Reiher's rule; counts decided by the run); `"uno"` (the natural orbitals of a symmetry-broken UHF determinant occupied within `[threshold, 2 − threshold]`, default 0.02; counts decided by the run) is read by an all-electron closed-shell `CASSCF` energy only and refused on every other job; on the systems measured it supplied the size of the space, not better orbitals than a window of that size ([§ Active space by UHF natural orbitals](17-correlation.md#active-space-by-uhf-natural-orbitals-taskactive_spaceselection--uno)) |
| `symmetry_shift` | optional string | absent ⇒ `"off"` | resource jobs only: `"particle_number"` subtracts an operator that vanishes on the electron-number sector from the Hamiltonian before it is costed, lowering the one-norm; reported under `resource.symmetry_shift`; written back only when it names the shift; refused by name with tensor hypercontraction, on cell and retained-interaction Hamiltonians and with every allocation search ([the particle-number symmetry shift](20-resource-estimation.md#the-particle-number-symmetry-shift-tasksymmetry_shift)) |

Ordinary `hirshfeld`/`cm5` jobs use the DFT grid when a functional is selected,
and the default molecular grid otherwise; `task.charge_grid` is not a control
for these two schemes. Planning includes the actual embedded neutral-atom
references, grid/sampling workspace and retained charge vectors. Memory and
cancellation failures fail the job; scientific unavailability of an optional
partition leaves its block absent. Cached requests must meet the complete plan
and contain a finite, correctly shaped requested partition, or they are
recomputed. Structural cache checks are not a full density replay.

Native callers can use `qemicore_workflow::hirshfeld::owned::charges` and its
`workspace_bytes` quote. The non-cloneable result retains only its output
allowance after computation; `into_parts` transfers that owner with the data,
while `into_value` explicitly returns storage responsibility to the caller.
Neutral atomic references, raw quadrature counts and CM5 parameters are
unchanged. No renormalization, physical-error certificate or external runtime
is introduced; the retained [CM5 provenance and licence](../../data/cm5/README.md)
continue to apply.

### `MethodSpec`

| Field | Type | Default | Notes |
|---|---|---|---|
| `method` | string | `"HF"` | see [The method table](02-capabilities.md#the-method-table) |
| `functional` | string | `""` (empty ⇒ Hartree–Fock) | see [Exchange–correlation functionals](02-capabilities.md#exchangecorrelation-functionals) |
| `basis` | string | `"STO-3G"` | a vendored set, a ladder such as `cc-pV[DT]Z`, or `"auto"`: the engine chooses the treatment, freezes the conventional core of an MP2 or coupled-cluster job that names no `frozen_core`, and reports both under `basis_selection` ([The engine chooses the basis treatment](06-molecules-and-basis.md#the-engine-chooses-the-basis-treatment-methodbasis--auto)) |
| `basis_auto` | optional object `{"tolerance": …}` | absent | read only with `basis = "auto"`: `tolerance` (a number and a unit, e.g. `"1 mHa"`) makes the engine climb successively larger basis treatments until its estimate of the basis-set error of the energy is within it, or the largest it can hold, reported under `basis_selection.climb`; energy jobs only; not part of the identity of the job that runs ([Climbing to a tolerance](06-molecules-and-basis.md#climbing-to-a-tolerance-methodbasis_autotolerance)) |
| `solvent` | string | `""` (gas phase) | the solvation **model**: `"cpcm"` (also `"c-pcm"`), `"cosmo"` or `"smd"`, case-insensitive, resolved to lower case; anything else ⇒ `INVALID_INPUT`. C-PCM and COSMO need `dielectric`; SMD needs `smd_solvent` or `smd`. HF/KS energies, and HF gradients and optimisations in C-PCM and COSMO; see [The method table](02-capabilities.md#the-method-table) |
| `dielectric` | number ≥ 1 | absent | the solvent's static dielectric constant; with `cpcm` and `cosmo` required unless `solvent_name` gives it (then written back, and another number refused), refused without a model; `1` is vacuum. With `smd_solvent = "water"` it overrides 78.36 (written back as 78.36 when absent); refused beside `smd` and beside a non-water `smd_solvent` |
| `solvent_name` | optional string | absent | a C-PCM or COSMO solvent from the Minnesota Solvent Descriptor Database by name or alias; written back as the table's name with its `dielectric` (and, on an excitation job, its `n²` as `optical_dielectric`); refused on SMD and without a model |
| `smd_solvent` | optional string | absent | SMD's solvent by name or alias from the same table; refused without `solvent = "smd"` |
| `smd_radii` | optional string | absent ⇒ `"smd"` | `"smd"` (2009 Table 3) or `"smd18"` (Br 2.60 Å, I 2.74 Å); written back only as `"smd18"`; energies, gradients and the certificate, not with a solver or diagonal control |
| `optical_dielectric` | number in [1, ε] | absent | `n²` of a C-PCM or COSMO excitation job's solvent; required there unless `solvent_name` gives it; written back resolved; refused on every other job |
| `continuum` | optional object | absent | opt-in continuum controls, every member written back only when not its default: `solver` (`"dense"` default, `"automatic"`, `"krylov"`) with `krylov` {`tolerance` 1e-10, `max_iterations` 2000, `restart` 60}; `potentials` (`"stored"` default, `"direct"`: no table of the surface elements' potential integrals, which each SCF iteration then evaluates twice; energies only, not beside `certificate`, `conductor`, `outlying`, `correction`, `elements = "fallback"` or `smd_radii = "smd18"`); `ief_diagonal` (`"row_sum"` default, `"self_field"`; SMD with IEF-PCM); `sccs` {the molecular SCCS continuum, in place of `method.solvent`: `preset`, `permittivity`, `rho_min`, `rho_max`, `surface_tension_dyn_cm`, `pressure_gpa`, `grid` {`spacing_bohr` 0.25, `margin_bohr` 7}, `tolerance` 1e-13; written back fully resolved; energies only}; `elements` (`"refuse"` default, `"fallback"`; SMD); `outlying` (`"none"` default, `"renormalise"`); `certificate` {`relative_sigma` 0.05, `fallback_relative_sigma` 0.16, `grouping` `"per_element"`/`"per_atom"`, `secant_check` false}; `conductor` {`averaging_radius` 0.5 Å, `export_cosmo` false, `cosmosac` {COSMO-SAC on the surface: `variant`, `parameters`, `temperature`, `sigma_scale_relative`, `bond_tolerance`, `min_segment_area`, `log_p`, `mixture`, `vapour_pressure`, `solvent_molar_volume`}; C-PCM and COSMO}; `correction` {`model` `"freesolv-smd-rhf-631gs-water/1"`; the learned residual correction of an SMD water energy at its stamp only}. Refused without a model |
| `smd` | optional `{dielectric, refractive_index, acidity, basicity, surface_tension, aromatic_carbon_fraction, halogen_fraction}` | absent | SMD's solvent by its seven descriptors, all required (surface tension in cal mol⁻¹ Å⁻²); exclusive with `smd_solvent` |
| `smd_electrostatics` | optional string | absent ⇒ `"iefpcm"` on an SMD job | `"iefpcm"` or `"cpcm"`; written back on an SMD job, refused on every other |
| `dispersion` | optional string | absent | `"d3bj"`, `"d3bj-atm"` or `"d4"` on a PBE, PBE0, B3LYP (or B3LYP-G), BLYP, SCAN, r²SCAN-family or Hartree–Fock job; resolved to `"d4"` without being asked, and written back, on `wB97X-D4` and `B97M-D4`, whose name carries the model; energy, gradient, optimize, frequencies, saddle, irc, neb and anharmonic, gas phase or in an environment; see [The method table](02-capabilities.md#the-method-table) |
| `dispersion_parameters` | optional `{s6, s8, a1, a2, s9}` | absent | explicit damping parameters for `dispersion`, each optional (`a2` in Bohr): all of `s6`, `s8`, `a1`, `a2` stand alone (label `custom`, any functional or a composed `xc`), fewer are laid over the functional's row (`<row>+override`); energy, gradient and Hessian; refused without `dispersion`; see [The method table](02-capabilities.md#the-method-table) |
| `mp2` | optional `{kappa, sigma}` | absent ⇒ `kappa = 1.1` on `kappa-MP2`, `sigma = 0.4` on `sigma2-MP2` | the regularisation strength of the method that reads it, written back; refused on every other method; see [The method table](02-capabilities.md#the-method-table) |
| `density` | optional string | absent ⇒ `"self-consistent"` | `"hf"` evaluates `functional` on the converged Hartree–Fock density (density-corrected DFT); single-point energies of pure functionals and global hybrids on RHF or UHF over dense integrals only; written back only when `"hf"`; see [Exchange–correlation functionals](02-capabilities.md#exchangecorrelation-functionals) |
| `density_sensitivity` | optional bool | absent ⇒ `false` | with `density = "hf"`: one extra SVWN cycle and the density sensitivity against 2 kcal/mol; written back only when `true`; refused without `density = "hf"` |
| `cavity` | optional `{radius_scale, frequency}` | absent ⇒ `1.2`, `4` on a solvated job | van der Waals radius scale (> 0) and icosahedral frequency (1–16); resolved and written back on a solvated job, refused without `solvent` |
| `xc` | optional `XcSpec` | absent | overrides `functional` |
| `multireference` | optional object | absent | controls of `CASSCF`, `NEVPT2`, `CASPT2` and `SCI`, refused on every other method. `energy_tolerance` (Eh, default `1e-9`), `gradient_tolerance` (default `1e-6`): CASSCF convergence, for the first three; `max_iterations`: CASSCF macro-iterations (default 60) or SCI selection iterations (default 40); `contraction`: NEVPT2, `"sc"` (default), `"pc"` or `"uc"`; `shift`: CASPT2, `{"kind": "real" \| "imaginary", "value": Eh > 0}`, absent ⇒ none; `ipea_shift`: CASPT2, Eh ≥ 0, absent or `0` ⇒ the unmodified Hamiltonian (no named default; written back only when not zero); `regularizer`: CASPT2, `{"kind": "imaginary_diagonal" \| "sigma1" \| "sigma2", "value": Eh > 0}`, refused together with `shift`; `on_top` (`tPBE`, `tBLYP`, `tSVWN`, `ftPBE`, `ftBLYP`, `ftSVWN`, `tPBE0`; required) and `pdft_lambda` (`[0, 1]`): `MC-PDFT` only; `epsilon1` (default `1e-4` Eh), `epsilon2` (default `1e-8` Eh), `criterion` (`"heat-bath"` default, or `"perturbative"`), `max_determinants` (default 65 536, at most 262 144), `max_external` (default 4 194 304): SCI; `pt2_batch`, `pt2_tail` (`epsilon_deterministic`, `draws`, `samples`, `seed`), `spin_closure` and `extrapolate` (a list of `ε₁`): SCI on dense integrals, each written back only when named (see "Selected-CI options" in [MP2, integral factorization and active spaces](17-correlation.md#mp2-integral-factorization-and-active-spaces)). `selected` (`CASSCF` only; a block, possibly empty): optimise the orbitals for the variational state of a selected CI instead of the complete active space's — `epsilon1`, `epsilon2`, `criterion`, `max_determinants`, `max_external` (an `SCI` job's members and defaults), `max_selections` (default 20), `spin_closure` (default `true` here), `perturbative` (default `true`); `energy.total` is `E_var`; validated up to four electrons in four orbitals only; written back whole, and only when named (see "CASSCF on a selected wavefunction" in [MP2, integral factorization and active spaces](17-correlation.md#mp2-integral-factorization-and-active-spaces)). A member the named method does not read is `INVALID_INPUT`; the ones it reads are resolved and written back, so they are part of the identity `evaluation` (`NEVPT2`, `CASPT2`): `"factored"` (what runs when absent; bounded by memory) or `"frame"` (the reference implementation, at most 32 orbitals in all); written into the canonical document only when given. `states` (`CASSCF`, `NEVPT2`, `CASPT2`, `MC-PDFT` and the `ECP-` forms; refused on `SCI`, which finds one state): optimise the orbitals for the weighted average of that many lowest states of the job's multiplicity (absent ⇒ the lowest state of the sector, whatever its spin); `weights` (with `states`: relative, positive, one per state, lowest first; absent ⇒ equal; written back divided by their sum); `target` (with `states`: the state, counted from 0, whose energy `energy.total` reports and a derivative job differentiates; absent ⇒ `energy.total` is the weighted average). `multistate`: with `states`, `"qd"` on `NEVPT2` (QD-NEVPT2; with `contraction = "pc"` the partially contracted coupling) or `"ms"`, `"xms"`, `"xdw"` on `CASPT2` (multi-state CASPT2 in the determinant frame, energy only; `multistate_exponent`, default `50` Eh⁻², with `"xdw"`); `intermediates` (`NEVPT2`, strongly contracted, factored): `"explicit"` (what runs when absent) or `"contracted"`, written back only when `"contracted"` — see [MP2, integral factorization and active spaces](17-correlation.md#mp2-integral-factorization-and-active-spaces). `ci_solver` (`CASSCF`, `NEVPT2`, `CASPT2` and their `ECP-` forms): the configuration solver inside CASSCF — `"auto"` (what runs when absent: dense up to 4096 determinants, direct above), `"dense"` or `"direct"`; written into the canonical document only when it names `"dense"` or `"direct"`. `optimizer` (`CASSCF`, `NEVPT2`, `CASPT2`, `MC-PDFT` and the `ECP-` forms; refused on `SCI`): how CASSCF chooses its orbital step — `"default"` (what runs when absent: trust-region Newton on the orbital Hessian at fixed densities, linear convergence), `"quasi-newton"` (the same Hessian plus a symmetric rank-one secant estimate of the orbital–configuration coupling from the last 8 interior steps; a step that raises the energy discards the estimate and is retaken on the default model; same convergence test) or `"second-order"` (the coupling itself applied to vectors, one response solve per state per Hessian-vector product; quadratic convergence near the solution, 4–8 times the default's wall time on small active spaces; applied Hessian only; for a state average its lowest coupled curvature replaces the finite-difference relaxed check). All three minimise the same energy and agree at convergence to the tolerances (within `2e-11` Eh in the tests, on the same state). Measured macro-iterations, water/6-31G CAS(4,4): singlet 15 / 11 / 9, triplet 43 / 13 / 13, two-singlet average 41 / 14 / 8. Not run on the ECP forms or above CAS(4,4). Written into the canonical document only when it names `"quasi-newton"` or `"second-order"`. |
| `frozen_core` | `"none"`, `"conventional"`, or a count | absent (all-electron) | MP2 and its named variants, the perturbative step of a double hybrid, CCSD, CCSD(T) and the multireference methods (there: the lowest canonical orbitals, never rotated and never excited from; `window` selection only; refused for SCI with an active space), refused elsewhere; `"conventional"` is 1s for Li–Ne and 1s2s2p for Na–Ar summed over the atoms, resolved to the count before hashing and written back only when non-zero; the count that ran is on `result.correlation` (MP2) or `result.coupled_cluster` |
| `pno` | optional object | absent | controls of `PNO-CCSD` and `PNO-CCSD(T)`: `preset` (`loose`, `normal`, `tight`, or `LoosePNO`, `NormalPNO`, `TightPNO`), `cut_pno`, `cut_pairs`, `cut_tno`, `localization`, `triples`, `extrapolation` (`cut_pno_loose` default `1e-6`, `cut_pno_tight` `1e-7`, `factor` `1.5`; its presence runs both thresholds and extrapolates, and `cut_pno` beside it is refused), and `domains` (optional: absent, the method's defaults, written back; `criterion` = `mulliken` or `differential_overlap`, `cut_mulliken` (Mulliken only), `cut_differential_overlap` (differential overlap only), `cut_orthogonal`, `cut_distant`, `measure_full_space`, `fit` = `global` or `local`); the methods run on the factorised routes only; the thresholds that ran written back as numbers; refused on every other method. The member `convergence` was removed on 2026-11-18 and is an unknown field |
| `range_separated` | optional object | absent | `wB97M-V`, `wB97X-V` and `wB97X-D4` only: `omega`, `short_range_exchange`, `long_range_exchange`, `vv10_b`, `vv10_c` (the functional's own, written back; another value is refused) and `nonlocal_grid`, the one control; `wB97X-D4` has no VV10 member and no nonlocal grid, and refuses each ([Exchange–correlation functionals](02-capabilities.md#exchangecorrelation-functionals)) |
| `nonlocal_correlation` | optional object | absent | `B97M-V` only: `vv10_b`, `vv10_c` (the functional's own, written back; another value is refused) and `grid`, the grid of the VV10 double sum (default 75/29, pruned), the one control |
| `fno_threshold` | number in (0, 1) | absent (full virtual space) | drops the virtual naturals of the unrelaxed MP2 density below this spin-summed occupation and semicanonicalises the rest; part of the identity. `MP2` (closed shell only): the reported correlation energy is the truncated one, `correlation.fno` carries the full one and the exact correction, which is also a `Bound` term in the budget. `CCSD`, `CCSD(T)` (closed shell: dense, `df`, Cholesky; open shell: dense; energy only): the amplitude equations and `(T)` run in the kept space and the same second-order difference is added as an estimate, itemised in `coupled_cluster.frozen_natural` with a `heuristic` term ([The method table](02-capabilities.md#the-method-table)). Refused on every other method |
| `naf_threshold` | number > 0, Hartree | absent (every fitting function) | natural auxiliary functions for `CCSD`/`CCSD(T)` with `fno_threshold` on `engine.fock = "df"`, closed shell: drops the fitting functions whose eigenvalue of `W` over the correlated orbital pairs is below it, e.g. `5e-2`; itemised in `coupled_cluster.frozen_natural.auxiliary` with its own heuristic error; part of the identity; refused everywhere else, by name |
| `focal_point` | optional object `{"basis": …}` | absent | `CCSD`/`CCSD(T)` only, energy only: the basis set or ladder of the Hartree–Fock and MP2 parts of a focal-point composite whose coupled-cluster increment is taken in `method.basis`; `energy.total` becomes the composite, itemised in `coupled_cluster.focal_point` and labelled a heuristic, with the increment's basis-set error named as not estimated ([The method table](02-capabilities.md#the-method-table)); part of the identity |
| `rpa` | optional object | absent ⇒ every default on an `RPA` job | `method.method = "RPA"` only (`INVALID_INPUT` on every other method): `sigma` (absent ⇒ the direct RPA; `"P1"`, `"W1"`, `"S1"`, `"S2"` or `"<set>@<functional>"`, the σ-functional published for the job's functional), `quadrature` (default `50`, 4 to 1000), `scale` (default `2.5` Ha), `frozen_core` (default `0`), `interaction` (`"ri"` when a RIFIT set matched to the basis is vendored, else `"cholesky"`), `auxiliary` (with `"ri"`), `cholesky_threshold` (default `1e-10`, with `"cholesky"`); every member resolved and written back; itemised in the result's `rpa` block ([the direct RPA and σ-functionals](17-correlation.md#direct-rpa-and-σ-functionals-methodmethod--rpa)) |
| `basis_correction` | optional object | absent | closed-shell `MP2`, `CCSD` and `CCSD(T)` energies over the dense integrals only: the density-based basis-set correction added to `energy.total`. `kind` (`"dbbsc"`, the only one), `on_top` (`"ueg"` default, `"extrapolated"`), `cabs_singles` (on when an auxiliary basis resolves), `ri_basis` (the RIFIT set matched to `method.basis`), `cabs_threshold` (default `1e-8`), `grid` (the `fine` preset); an empty block takes every default; written back resolved; itemised in the result's `basis_correction` block ([the density-based basis-set correction](17-correlation.md#density-based-basis-set-correction-methodbasis_correction)) |

### `XcSpec`

| Field | Type | Default | Notes |
|---|---|---|---|
| `exact` | f64 | `0.0` | exact-exchange fraction, must lie in $[0,1]$ |
| `terms` | list of `[f64, string]` | `[]` | coefficient / component-name pairs |
| `label` | string | `""` ⇒ recorded as `"custom"` | appears in `plan.level` |

`MethodSpec` derives `PartialEq` but deliberately **not** `Eq`: the mixing
coefficients are floats, and the content hash — not `==` — is what decides
whether two jobs are the same.

The full set of documented defaults, pinned by the test
`minimal_json_gets_documented_defaults`, is `mol.charge = 0`, `mol.mult = 1`,
`task.prop = "energy"`, `task.target` absent, `method.method = "HF"`,
`method.basis = "STO-3G"`, `method.functional` and `method.solvent` empty,
`method.dielectric`, `method.cavity` and `embedding` absent,
`rng_seed = 0`, `schema = "job/0.1"`.

### A complete worked input

```json
{
  "schema": "job/0.1",
  "mol": {
    "geom": "3\nwater at its STO-3G optimum\nO  0.000000  0.000000  0.000000\nH  0.000000  0.757200  0.586500\nH  0.000000 -0.757200  0.586500\n",
    "charge": 0,
    "mult": 1
  },
  "task": { "prop": "energy" },
  "method": {
    "method": "HF",
    "basis": "STO-3G",
    "xc": {
      "label": "my-b3lyp",
      "exact": 0.20,
      "terms": [[0.80, "slater"], [0.72, "b88-gradient"],
                [0.19, "vwn5"],   [0.81, "lyp"]]
    }
  },
  "rng_seed": 0
}
```

This is a restricted Kohn–Sham calculation: `method: "HF"` selects the RHF
driver because the molecule is closed-shell, and the `xc` block supplies the
Fock contribution. `plan.level` in the result will read `my-b3lyp/STO-3G`.

## A worked run

Request (`water.json`) — the geometry is an XYZ block in **Ångström**, carried as
text so the content hash covers exactly what was written:

```json
{"mol":{"geom":"O 0.0 0.0 0.0\nH 0.0 0.7572 0.5865\nH 0.0 -0.7572 0.5865\n","charge":0,"mult":1},
 "method":{"method":"HF","basis":"STO-3G"}}
```

Invocation:

```sh
qemicore run --request water.json --output result.json --report report.md
```

Progress arrives on **stderr** as newline-delimited JSON, one object per SCF
iteration:

```
{"stage":"root/scf","iteration":1,"value":-74.68280448565739}
{"stage":"root/scf","iteration":2,"value":-74.92439576816436}
…
{"stage":"root/scf","iteration":8,"value":-74.96302316286685}
```

The result file (`result/0.1`), abbreviated only where marked:

```json
{
  "schema": "result/0.1",
  "status": "ok",
  "run": {
    "id": "cb34ae70",
    "version": "0.1.0",
    "numerical_convention": "native-occupied-frame/2",
    "engine": "native-md",
    "wall_seconds": 0.02336775,
    "determinism": "strong/fp64",
    "memory_limit_bytes": 4294967296
  },
  "formula": "H2O",
  "plan": { "level": "RHF/STO-3G", "rationale": "pinned" },
  "energy": {
    "total": -74.96302316286685,
    "scf": -74.96302316286685,
    "nuclear": 9.189533762639684
  },
  "unc": {
    "terms": [ { "kind": "numeric", "minus": 1e-8, "plus": 1e-8,
                 "basis": "bound", "coverage": null,
                 "source": "SCF convergence residue" } ],
    "combination": "linear"
  },
  "diag": {
    "converged": true,
    "iterations": 8,
    "residual": 1.1055445254629683e-9,
    "homo": -0.3912367979315834,
    "lumo": 0.6051718824832314,
    "stability": { "converged": true, "lowest_eigenvalue": 0.7251233734693893,
                   "lowest_class": "spin", "threshold": 1e-6, "follows": 0,
                   "search": { … } }
  },
  "symmetry": { "point_group": "C2v", "order": 4, "tolerance": 1e-6 },
  "props": { "mulliken": [ … ], "lowdin": [ … ], "dipole": { … },
             "quadrupole": { … }, "octupole": { … }, "hexadecapole": { … } },
  "warnings": []
}
```

> The energy above is at H = $(0, \pm0.7572, 0.5865)$ Å. The water numbers quoted
> in [Recorded energies: water / STO-3G](13-dft.md#recorded-energies-water--sto-3g) are at
> $(0, \pm0.757, 0.587)$ Å, and the golden value $-74.9659$ in
> [Validated against a published number](22-validation.md#validated-against-a-published-number) is at the STO-3G *optimized*
> geometry ($R = 0.9896$ Å, angle $100.0°$). Three different geometries, three
> different energies; each is labelled where it appears.

A smaller session, H₂ at $R = 0.7414$ Å:

```console
$ cat h2.json
{
  "mol": { "geom": "H 0.0 0.0 0.0\nH 0.0 0.0 0.7414\n", "charge": 0, "mult": 1 },
  "method": { "method": "HF", "basis": "STO-3G" }
}

$ qemicore run --request h2.json --output result.json --report report.md
{"stage":"root/scf","iteration":1,"value":<E after iteration 1>}
{"stage":"root/scf","iteration":2,"value":<E after iteration 2>}
...                                        (one line per SCF iteration, on stderr)

$ echo $?
0
```

The converged total energy for this input is the pinned golden anchor
$-1.116684$ Ha (`tests/tests/golden.rs`).

## The output format (`result.json`)

`crates/qemicore-common/src/schema/result.rs`, schema string `"result/0.1"`.
The `0.x` series makes **no compatibility promise**; 1.0 begins the
additive-only guarantee. The core of the serialized surface, tabulated below,
was kept deliberately small — only what the consuming GUI already reads — even
though the internal types (`Budget`, `ErrorTerm`, provenance) are complete.
Methods and properties added since carry optional blocks of their own
(`symmetry`, `props`, `correlation`, `coupled_cluster`, `multireference`,
`resource`, …), omitted when absent and described with the method.

| Path | Type | Notes |
|---|---|---|
| `schema` | string | `"result/0.1"` |
| `status` | `"ok"` \| `"warn"` \| `"fail"` | |
| `run.id` | string | 8 hex chars, or the literal `"unknown"` (below) |
| `run.version` | string | `CARGO_PKG_VERSION` |
| `run.engine` | string | literal `"native-md"`; `"native-md-matrix"` on a job with `engine.eri_kernel = "matrix"` |
| `run.wall_seconds` | f64 | |
| `run.determinism` | string | literal `"strong/fp64"` |
| `run.numerical_convention` | string | the build's `NUMERICAL_CONVENTION`, e.g. `"native-occupied-frame/2"` |
| `run.memory_limit_bytes` | u64 | the ceiling the run was given (`--memory-gib`); outside the run id |
| `formula` | string | e.g. `"H2O"`; C, then H, then the rest by symbol (Hill only when carbon is present, [Identity and formula](06-molecules-and-basis.md#identity-and-formula)) |
| `plan.level` | string | e.g. `"RHF/STO-3G"` or `"B3LYP/STO-3G"` |
| `plan.rationale` | string | `"pinned"`, `"open-shell HF resolved to UHF"`, or the accuracy contract's rationale when `task.target` chose the level |
| `energy.total` / `.scf` / `.nuclear` | f64, Hartree | |
| `energy.correlation` | f64 | omitted when absent (no correlated method ran) |
| `unc.terms[]` | error terms | |
| `unc.combination` | `"linear"` \| `"quadrature"` \| `"worst_case"` | `linear` by default |
| `diag.converged` | bool | |
| `diag.iterations` | u32 | |
| `diag.residual` | f64 | $\lVert FPS-SPF\rVert_F$ |
| `diag.homo`, `diag.lumo` | f64 | omitted when absent |
| `diag.xc_electrons` | f64 | DFT only: electrons the grid recovered, `∫ρ` — the one grid diagnostic with an exactly known answer; omitted for Hartree–Fock |
| `diag.s_squared`, `.s_squared_exact` | f64 | omitted for RHF |
| `diag.stability` | `{converged, lowest_eigenvalue?, lowest_class, threshold, follows, search?}` | what stability analysis computed, omitted when it did not run (a functional is present, or `engine.stability.mode = "off"`). `lowest_eigenvalue` is the lowest orbital-Hessian eigenvalue the Davidson solves **returned** over the analysed classes of rotation, in Hartree, omitted when the orbital space is full and there is nothing to vary; `lowest_class` is `real`, `spin`, `complex` or `spin-flip`; `threshold` is the one the run resolved, and `SCF_UNSTABLE` is raised exactly when the eigenvalue lies below its negative; `converged` says whether every Davidson solve met its tolerance or diagonalized its whole rotation space, and an unconverged solve that found nothing negative has shown nothing; `follows` counts instabilities followed; `search` is `{starts, supplied_starts, roots, roots_converged, products, restarts, exhaustive}`, what the solves searched summed over the analysed classes, where `exhaustive` is true only when every class's rotation space had at most 48 parameters and was diagonalized whole, the one case in which the eigenvalue is the lowest there is and not the lowest found (the key is absent from a result stored before 2026-10-12). Without this block the absence of `SCF_UNSTABLE` could not be told apart from an analysis that never ran. **What it does not show:** a returned eigenvalue is an upper bound on the lowest, and `converged` says the four roots each solve followed were resolved, not that no lower root exists, so a value below `-threshold` proves a saddle point and a value above it shows only that the search of [Davidson's method for the lowest eigenvalue](12-stability.md#davidsons-method-for-the-lowest-eigenvalue) found nothing lower (until 2026-10-12 one root was followed from six coordinates, and a density-fitted unrestricted run of the ethynyl radical returned `+0.055`, converged, in the `spin-flip` class, where an exact zero spin-rotation mode exists; it now returns that zero mode; for an open-shell determinant with no instability the value is a zero mode at noise level, inside the threshold). A result stored before that date keeps the eigenvalue its solve returned. For an extrapolated basis the block is the largest rung's: the smaller rungs are run without the analysis. A result stored before 2026-10-12 has no block even when its analysis ran, so absence in a reused result means "not recorded", and such a store entry differs from a fresh computation under `--verify-cache` in `/diag` |
| `warnings[]` | `{code, severity, stage, message}` | |
| `error` | tagged `QError` | omitted unless `status == "fail"` |
| `remediation` | array | the way through each refusal and warning above, as data: `trigger` (the code), `action` (`{"kind":"patch","patch":[RFC 6902 add/replace/remove ops against the job]}` or `{"kind":"alternative","name":…}`), `effect`, optional `cost`, and `closes` (`"success"` or the code to expect instead). Every patch closes: applied to the job that triggered it, it yields success or a different code, which `tests/remediation.rs` holds for every code that offers one. Omitted when empty |

### Property blocks under `props`

The optional blocks a result carries under `props`, beside the Mulliken and
Löwdin populations:

| Path | Type | Notes |
|---|---|---|
| `dipole` | optional block | the electric dipole about the centre of nuclear charge: `au`, `debye`, `magnitude_debye`, `origin_bohr` |
| `quadrupole` | optional block | the traceless (Buckingham) quadrupole `Θ_kl = ½ Σ q (3 r_k r_l − r² δ_kl)` about the same origin: `au` and `debye_angstrom` as 3×3 tensors, `origin_bohr`; `zz` of a linear molecule along `z` is the literature's number |
| `octupole` | optional block | the traceless (Buckingham) octupole `Ω_klm = ½[5 T_klm − (δ_lm W_k + δ_km W_l + δ_kl W_m)]`, `W_a = Σ_d T_dda`, about the same origin: `au` and `debye_angstrom_squared` as 3×3×3 tensors, `origin_bohr`. All twenty-seven components are written although ten are distinct, so a consumer indexing `[k][l][m]` need not know the packing convention |
| `hexadecapole` | optional block | Buckingham rank-four moment: `au` in e·a₀⁴ and `debye_angstrom_cubed` in D·Å³, each 3×3×3×3 in x/y/z index order, plus `origin_bohr`. All 81 components are stored; 15 are distinct before the trace constraints. Older results default to absence |
| `multipoles` | optional block | requested compact ranks 1–12: `status=computed`, `convention`, `density`, `origin_kind`, `origin_bohr`, and `moments` containing rank, unit and x/y/z powers with raw/traceless components; or `status=unavailable`, requested `ranks` and a typed `error`. Absence is not zero |
| `esp` | optional block | when `task.charges` asked: `scheme`, `charges` (one per atom, summing to the molecular charge), `points`, `rms` and `relative_rms` of the fitted potential, `conditioning` (largest over smallest magnitude eigenvalue of the fitted system — how determined the charges are), and `dipole_au`, the dipole the charges alone produce, about the same origin as `dipole.au` |
| `resp` | optional block | explicit two-stage fit: computed method, density, canonical settings, shared points, `stage_one` and `stage_two` charges/diagnostics and final dipole; or unavailable with typed error. Final charges are `stage_two.charges` |
| `localized` | optional block | when `task.localize` asked: `scheme`, `functional_before`/`functional_after`, `sweeps`, and one `{centroid_bohr, spread_bohr2, populations}` per occupied orbital |

### What the document guarantees

**Run-varying data is confined to `run`.** Timestamps and wall time never appear
inline in the energy block, so `diff` over two result files is a determinism
check rather than a wall of metadata noise.
`result.rs::run_varying_fields_are_confined_to_run` enforces it by copying `b.run`
onto `a` and asserting full equality. `the_qemica_surface_is_present` asserts the
exact JSON paths the GUI reads (`energy.total`, `energy.scf`, `diag.homo`,
`diag.lumo`, `diag.converged`, `warnings`, `status`, `schema`).

**`status` is `warn` when any warning has `Warning` severity or worse.** An
`Info`-severity entry — `SCF_FOLLOWED_INSTABILITY`, `FUNCTIONAL_OVERRIDDEN` — is
recorded without degrading the status; flipping `warn` for informational notices
taught callers to ignore the field, which was the audit's point. Warn is not a
failure and the exit code is still 0, because the exit code comes from
`result.error`, which is `None` for a warned run.

**The `unc` budget is real but thin.** RHF, UHF and ROHF each push exactly one
term: `kind = Numeric`, magnitude $\max(\text{residual},\ \text{settings.convergence})$,
confidence basis `Bound`, source `"SCF convergence residue"`. The comment
explains why nothing else is there: "The basis and method terms are owned by
other layers and are absent here rather than guessed: an incomplete budget that
says so beats a complete-looking one that invents its terms." So the `±` printed
in `report.md` for an STO-3G calculation is the *convergence* residue only — on
the order of $10^{-8}$ Ha — and is emphatically **not** an estimate of the error
against experiment or against a complete basis. The type system behind it is
[`schema/` — the serialized contract](05-foundation.md#schema--the-serialized-contract).

Terms combine by `Combination::Linear` (sum of magnitudes) by default, because
"reporting tight intervals and later widening them is a credibility problem, and
the reverse is not." The total inherits the *weakest* confidence basis among its
terms, so a budget is never advertised as stronger than its softest term.

### Failure results

Two classes are handled differently.

*Scientific* failures — `SCF_NO_CONV` and `CANCELLED` — are caught inside
`run::execute` and returned as a populated `fail` result: real `run.id`, real
`formula`, real `plan.level`, and any warnings already accumulated. "A
non-converged SCF is a *result*, not an absent one: the GUI needs the iteration
count and residual to tell the user what to change."

Every *other* error raised **after the run id exists** — capability refusals,
`MEM_EXCEEDED` during the integrals, a cancellation, a numeric failure — is now
also converted to a failure result *inside* `run::execute`, carrying the real
eight-character id, so the caller can correlate the failure with the job that
failed. Only errors raised **before resolution** (an unreadable request file,
malformed JSON, a bad `engine` block) still reach `main.rs`'s catch-all,
`CalcResult::failed(run_info("unknown", 0.0), …)`, because before the spec is
resolved there is genuinely no identity to report. (Post-id failures stamped
`"unknown"` — a MEM_EXCEEDED whose id had been computed lines earlier — were an
audit finding.) For
`method: "CCSDT"` the process exits `3` and leaves a document under the
job's own id (a request that is not valid JSON leaves the same shape with
`"id": "unknown"` and exit `2`):

```json
{ "schema": "result/0.1", "status": "fail",
  "run": { "id": "712d4b8a", "version": "0.1.0",
           "numerical_convention": "native-occupied-frame/2", "engine": "native-md",
           "wall_seconds": 0.000299167, "determinism": "strong/fp64",
           "memory_limit_bytes": 4294967296 },
  "formula": "", "plan": { "level": "", "rationale": "" },
  "energy": { "total": null, "scf": null, "nuclear": null },
  "diag": { "converged": false, "iterations": 0, "residual": null },
  "error": { "code": "UNSUPPORTED", "what": "method \"CCSDT\"",
             "hint": "this build implements HF, RHF, UHF, ROHF and MP2, with the MP2 variants SCS-MP2, SOS-MP2, kappa-MP2 and sigma2-MP2 (energies); CCSD and CCSD(T) energies on a closed-shell RHF or an open-shell UHF reference, … and CASSCF, NEVPT2, CASPT2 and SCI energies in an active space (task.active_space), with MC-PDFT energies on the CASSCF; and RPA energies on a closed-shell reference (method.rpa). …" } }
```

In both cases `CalcResult::failed` sets `energy.total`, `energy.scf`,
`energy.nuclear` and `diag.residual` to `f64::NAN` and `converged = false`.

> **`null` in a failure document.** `serde_json` renders a non-finite `f64` as
> the JSON literal `null`, and the embedded ` ```json qemicore-result ` payload
> inside a failure `report.md` carries the same `null`s. The three energies
> and `diag.residual` are declared with `deserialize_with = "nan_on_null"`
> (`schema/result.rs`), so `CalcResult::from_json` reads such a document back
> as `NaN`. This was once a defect: while those fields were plain `f64`, a
> failure document Qemicore itself wrote was refused with `malformed result
> JSON: invalid type: null, expected f64`. A consumer must tolerate `null` in
> the energy block.

## The Markdown report

Rendered by `crates/qemicore-common/src/report/markdown.rs` when `--report` is
given: `report::markdown::render(&CalcResult) -> Result<String>`. It depends on
nothing but the `schema` types, which is what makes it *provably a view*: a
number can only reach the report by coming from a field. Deriving numbers by
re-parsing a rendered report is the failure this design exists to eliminate.

Five constraints are contracts rather than style:

1. **A restricted CommonMark subset.** Permitted: headings, paragraphs, GFM pipe
   tables, fenced code, inline code, bold, links. Banned: raw HTML, reference
   links, setext headings, nested blockquotes. The reason is concrete — the
   Qemica GUI is Godot, which renders BBCode rather than Markdown, so a converter
   is needed, and this subset is small enough that a few hundred lines of GDScript
   covers all of it. "A format the GUI can only partly render is worse than a
   smaller one it renders exactly." `no_raw_html_or_unsupported_constructs`
   asserts the output contains no `<`, no `\n===`, no `\n> `.
2. **Every numeric sits in a code span**, so a renderer applies a monospace face
   by rule rather than re-deriving it (JetBrains Mono for numbers, Inter for
   prose, in Qemica's convention). `every_numeric_sits_in_a_code_span` walks every
   table cell and fails on any cell that starts with a digit but is not wrapped in
   backticks.
3. **TOML front matter** delimited by `+++`, never YAML
   (`front_matter_is_toml_not_yaml`).
4. **Fixed heading slugs**, so a GUI maps sections to tabs without guessing:
   `## Result`, `## Plan`, `## Uncertainty`, `## Diagnostics`, `## Warnings`,
   `## Data`, and `## Status — fail` on the failure path.
5. **An embedded canonical payload**: the whole `CalcResult` JSON inside a
   ` ```json qemicore-result ` fence. "The anti-cclib move: a consumer parses
   *this*, never the prose above." `the_canonical_payload_is_embedded_and_tagged`
   extracts the fence and asserts it parses back to an identical `CalcResult`.

**Renderer hardening (audit pass).** Five ways the report could say something the
result does not, each now fixed and pinned by one test: a non-finite energy is
*quoted* in the TOML front matter (bare `NaN` is not TOML); an empty error budget
states its absence instead of rendering `**±-0.000 kcal/mol** — weakest basis
\`unknown\``; a HOMO survives a missing LUMO (a filled minimal basis reports
"no unoccupied orbitals" rather than dropping both); the dominant-term marker is
matched by identity, so duplicate-kind terms no longer *all* read **dominant**;
and warning text is escaped before entering the GFM table, where one `|` used to
grow extra columns silently.

Formatting is fixed: energies at `{:.10}` in Hartree, the uncertainty column at
`{:.2e}`, per-term uncertainties converted to kcal/mol at `{:.4}`, orbital
energies at `{:.6}`, the convergence residual at `{:.2e}`. The `±` is restated in
prose as ``**±{kcal:.3} kcal/mol** — weakest basis `{tag}` `` so it carries the
same visual weight as the number itself; the doc notes that burying it would
waste the work that produced it. Confidence bases render as `bnd` / `est` /
`heur`, and the dominant error term is marked `**dominant**` in its table row.

Two consequences worth knowing:

* The headline uncertainty is printed as `±{:.3} kcal/mol`, so the default
  numeric term (1e-8 Ha ≈ 6.3e-6 kcal/mol) renders as `**±0.000 kcal/mol**`.
* On the failure path the report prints the stable code, the `Display` message,
  the exit code, and a replay line ``Replay: `qemicore rerun <run-id>` ``.
  **There is no `rerun` subcommand** (the command that runs a result again is
  `replay`), and for a failure raised before resolution the id is the literal
  `unknown` (see [Known inconsistencies in the shipped build](22-validation.md#known-inconsistencies-in-the-shipped-build)).

## Statuses, warnings and exit codes

`status` is `ok` when no warning exceeds `Info` severity, `warn` when at least
one is `Warning` or worse, and `fail` when `error` is populated.

The warnings a molecular job most often meets. This is not the whole list:
the catalogue of this build holds 126 warning codes, `qemicore manual --json`
lists them all, and `qemicore explain --code <CODE>` explains any one.

| Code | Severity | Stage | Raised when |
|---|---|---|---|
| `FUNCTIONAL_OVERRIDDEN` | warning | `plan` | both `method.functional` and an `xc` block were given; the composed block wins |
| `SPIN_CONTAMINATION` | warning | `scf` | $\langle S^2\rangle - S(S+1) > 0.1$ |
| `SCF_UNSTABLE` | warning | `scf` | the converged solution is a saddle at `DEFAULT_THRESHOLD = 1e-6` |
| `SCF_FOLLOWED_INSTABILITY` | info | `scf` | `--stability follow` descended past one or more instabilities |
| `SCF_SPIN_FLIP_LOWER` | info | `scf` | an open shell (`mol.mult > 1`) whose only negative class is spin-flip: a minimum among determinants of the kind requested. For ROHF the class is negative whenever the UHF energy is lower; otherwise a determinant of lower spin projection lies below |
| `SCF_REFERENCE_UNSTABLE` | info | `scf` | the Hartree–Fock reference of a CASSCF, NEVPT2, CASPT2 or SCI job is a saddle point; the method goes beyond the determinant |
| `ACTIVE_SPACE_MOVED` | warning | `corr` | a CASSCF converged to an active space that no longer holds an orbital it started from: an entry of `multireference.casscf.start_retained` is under 0.1 |
| `FREQ_NOT_STATIONARY` | warning | `frequencies` | the residual gradient exceeds the optimizer's own `max_force`, so the harmonic expansion has a linear term and the wavenumbers are not vibrations |
| `OPT_CHARACTER` | warning | `optimize/verify` | the Hessian computed at the converged structure has a different count of imaginary modes than the search sought: a minimum reached at a saddle, or a saddle search that landed elsewhere. The forces converged either way; this is the only check that tells them apart. Displace along the imaginary mode and optimize again, or search for a saddle if that was meant |
| `THERMO_LOW_FREQUENCY` | warning | `thermo` | a mode below 100 cm⁻¹ under the harmonic model, whose entropy diverges as the frequency goes to zero. Names `engine.thermo.entropy = "quasi-rrho"`, and is not emitted under it |
| `X2C_THERMO_ACCURACY_UNVALIDATED`, `ECP_THERMO_ACCURACY_UNCALIBRATED` | warning | `x2c_frequencies`, `ecp/thermochemistry` | an X2C or paired-ECP frequency job published opt-in thermochemistry: harmonic RRHO on the model's own modes, electronic term from the multiplicity only, no physical accuracy claim |
| `X2C_THERMO_REFUSED`, `ECP_THERMO_REFUSED` | warning | `x2c/thermochemistry`, `ecp/thermochemistry` | thermochemistry was requested on such a job and a vibrational wavenumber is not strictly positive, or the requested conditions are positive and finite yet leave the kernel no finite correction; the frequencies are kept and the correction is absent |
| `ECP_OPT_CHARACTER` | warning | `ecp/optimization-verify` | a paired search converged and its opt-in full-space harmonic check did not pass: a full Cartesian force above the optimizer thresholds, a non-positive curvature, or the two references disagreeing |
| `IRC_NOT_STATIONARY` | warning | `irc` | the path starts where the gradient is above what a converged search leaves, so the unstable mode there is not a reaction coordinate |
| `IRC_ENDPOINTS_COINCIDE` | warning | `irc` | the two directions ended at the same structure, so the barrier is between a structure and itself |
| `IRC_INCOMPLETE` | warning | `irc` | a direction ran out of steps while still descending; the connectivity is a guess and that barrier a lower bound |
| `IRC_CORRECTOR_UNCONVERGED` | warning | `irc` | on some path steps the Gonzalez–Schlegel corrector ran out of iterations above its tolerance; those points are the last ones evaluated, not constrained minima on their spheres |
| `NEB_NOT_CONVERGED` | warning | `neb` | the band ran out of iterations with a perpendicular force still above the threshold; its highest image is a poorer guess than the numbers suggest |
| `NEB_NO_CLIMBING_IMAGE` | warning | `neb` | no image climbed to the saddle, so the band only brackets it and the barrier is a lower bound |
| `NEB_ENDPOINT_NOT_CONVERGED` | warning | `neb/endpoint-opt` | a requested endpoint optimization exhausted its cycle budget; the band uses its last evaluated geometry, not a converged or verified minimum |
| `NEB_ENDPOINT_CHARACTER` | warning | `neb/endpoint-verify` | a converged optimized endpoint has imaginary non-rigid modes in its fresh native Hessian; the endpoint and band are retained, but minimum character is not established |
| `NEB_SPACING_UNRESOLVED` | warning | `neb/adaptive` | the final geometric spacing exceeds the requested threshold; increase the image cap/iteration ceiling or inspect the initial path; force convergence is independent |
| `NEB_ENERGY_GAP_UNRESOLVED` | warning | `neb/adaptive` | the final absolute adjacent-image energy gap exceeds the requested threshold; increase the image cap/iteration ceiling or inspect the path; neither gap nor force convergence bounds the barrier error |

`SCF_UNSTABLE` is raised for a saddle point of the method requested. Two reports
that are not one are notes instead (`crates/qemicore-workflow/src/execute/instability.rs`):
the spin-flip class alone on an open shell, whose rotations leave the
determinants of the requested kind — OH at ROHF/STO-3G has −8.8e-3 there
because its UHF energy is 1.1 mEh lower, the nitrogen atom, where the two
coincide, +6e-17, and a triplet H₂ at the singlet's bond length −1.2 because
the singlet lies below — and any instability of the reference of a
multireference job. Neither sets the status to `warn`; `diag.stability` carries
the same eigenvalue either way.

`SCF_UNSTABLE` chooses its remedy text by instability class, because the classes
differ in whether anything can be done — and two of the four name a solution
this engine cannot reach:

| Class | Message |
|---|---|
| `spin` | "spin symmetry wants to break, which a restricted method cannot follow: rerun as UHF" |
| `complex` | "complex orbitals lie lower; this engine carries real orbitals only, so the reported energy is above the true Hartree-Fock minimum" |
| `spin-flip` (a closed shell, or an open shell with another class negative too) | "a non-collinear (GHF) solution, or a determinant of another spin projection, lies lower; this engine carries collinear spins at the requested multiplicity only" |
| `real` (other) | "rerun with `--stability follow` to descend to the lower solution" |

## The published error codes

`crates/qemicore-common/src/error.rs` defines the taxonomy; `qemicore codes`
prints it from `code_catalogue()` (`crates/qemicore-workflow/src/execute.rs`). Three properties make this a public
contract rather than an implementation detail: stable string codes decoupled from
the Rust variant names (via `#[serde(tag = "code")]`, so the JSON discriminator
*is* the published code string), structured context fields rather than formatted
strings, and `#[non_exhaustive]` so new variants are additive. `QError` derives
both `Serialize` and `Deserialize` — Qemicore writes it into `result.json` and
Qemica reads it back, so the reverse direction is part of the contract.

| Code | Exit | Meaning (as printed by `qemicore codes`) | Structured fields |
|---|---:|---|---|
| `SCF_NO_CONV` | 10 | SCF reached the iteration limit; try soscf, damping, or check multiplicity | `iterations: u32`, `residual: f64`, `threshold: f64`, `stage: String` |
| `SCF_UNSTABLE` | 10 | converged to a saddle point; re-run from a broken-symmetry guess | `kind: String`, `lowest_eigenvalue: f64` |
| `TARGET_UNREACHABLE` | 11 | requested accuracy not reachable within the compute budget | `target: String`, `achieved: String` |
| `MEM_EXCEEDED` | 12 | job exceeded its memory budget; raise the limit or reduce the basis | `requested_bytes: u64`, `available_bytes: u64` |
| `CANCELLED` | 130 | cancelled by the caller | `stage: String` |
| `INVALID_INPUT` | 2 | malformed or self-inconsistent input; the field is named in the message | `field: String`, `message: String` |
| `UNSUPPORTED` | 3 | capability not present in this build or phase; the hint names the path forward | `what: String`, `hint: Option<String>` |
| `NUMERIC` | 20 | numerical failure such as a singular matrix | `operation: String`, `message: String` |
| `IO` | 74 | filesystem or serialization failure | `path: String`, `message: String` |
| `INTERNAL` | 70 | a bug in Qemicore; never the caller's fault | `location: String`, `message: String` |
| `OPT_NO_CONV` | 10 | geometry optimization hit its cycle limit; the result carries the structure it reached, so raise opt.max_cycles and restart from that geometry | `cycles: u32`, `max_force: f64`, `force_threshold: f64`, `max_displacement: f64`, `displacement_threshold: f64` |

Success is 0 for both `ok` and `warn`. `130` is the conventional
$128+\text{SIGINT}$; `SIGTERM` conventionally gives 143, but the catalogue maps
*cancellation* to one code so a pipeline branches on the outcome rather than on
which signal produced it. Exit codes are `u8` at the process boundary: `exit_for`
in `main.rs` narrows and falls back to `70` if a code were ever to exceed 255.
`published_exit_codes_are_in_range` (`tests/tests/termination.rs`)
checks the printed catalogue has at least ten entries, each in `1..=255`.

`NUMERIC` is deliberately generic — `qemicore-common` sits below `qemicore-tensor`
and must not depend on it, so the tensor layer's failures are expressed as
`operation` + `message` strings rather than a typed linear-algebra error.
`INTERNAL` is separated from every other variant "because it is never the user's
fault and never has a remediation".

`TARGET_UNREACHABLE` is raised by the accuracy contract (`task.target`,
`task.budget`). `SCF_UNSTABLE` as an *error* is raised by the response and
excited-state solvers (the TDDFT and Bethe–Salpeter modules); an instability
of the ground-state SCF is reported through the `SCF_UNSTABLE` *warning*
instead, and the SCF never fails for it.

Sample output:

```console
$ qemicore codes
CODE                   EXIT  MEANING
SCF_NO_CONV              10  SCF reached the iteration limit; try soscf, damping, or check multiplicity
SCF_UNSTABLE             10  converged to a saddle point; re-run from a broken-symmetry guess
TARGET_UNREACHABLE       11  requested accuracy not reachable within the compute budget
MEM_EXCEEDED             12  job exceeded its memory budget; raise the limit or reduce the basis
CANCELLED               130  cancelled by the caller
INVALID_INPUT             2  malformed or self-inconsistent input; the field is named in the message
UNSUPPORTED               3  capability not present in this build or phase; the hint names the path forward
NUMERIC                  20  numerical failure such as a singular matrix
IO                       74  filesystem or serialization failure
INTERNAL                 70  a bug in Qemicore; never the caller's fault
OPT_NO_CONV              10  geometry optimization hit its cycle limit; the result carries the structure it reached, so raise opt.max_cycles and restart from that geometry
```

The layout is `{:<22} {:>4}  {meaning}`, and the catalogue order is the order of
`code_catalogue()` — not sorted, and append-only, which is why `OPT_NO_CONV`
is last and not beside `SCF_NO_CONV`. A test asserts the codes are unique and that
the catalogue covers every variant; `codes_are_stable` exists specifically so
that renaming a Rust variant cannot silently change a published identifier.

Non-fatal diagnostics use a separate `Warning { code, severity, stage, message }`
attached to a *successful* result, with `Severity` in `{Info, Warning, Error}`.
A degraded capability appends a warning; it never returns success with an
unexplained gap.

## The JSONL progress stream

Progress is newline-delimited JSON on **stderr**, and stdout stays clean so it
can be piped. Three properties are contractual, per the `main.rs` module header:

* It is **ephemeral and non-authoritative**. The result file is the only source of
  truth and nothing may be reconstructed from the stream.
* **stdout stays clean.**
* The line is hand-built (`JsonlProgress::emit`) rather than serde-derived, "so a
  progress event can never fail to serialize mid-run."

The object has four possible keys:

| Key | Type | When present |
|---|---|---|
| `stage` | string | always — the `Ctx` scope path |
| `iteration` | integer | when the emitter supplies one |
| `value` | number | when supplied **and** `is_finite()` |
| `fraction` | number in $[0,1]$ | when supplied |

The SCF loops pass `(Some(iteration), Some(E_total), None)` once per
iteration, with `stage` one of `root/scf` (RHF), `root/uhf` or `root/rohf`,
so for a Hartree–Fock single point the default stream is **one line per SCF
iteration**, as in the worked run. Other stages emit events of their own:
about 180 source files in sixteen crates now call `Ctx::progress`, the
optimisation, correlated, periodic and resource modules among them. A
linear-response excitation solve emits one per Rayleigh–Ritz step, under
`root/excitations/tda` or `root/excitations/tddft`, with the largest residual
norm of the requested roots, in Hartree, as its `value`: it falls to
`task.excitations.tolerance`, where the solve stops.
`--stream partial` adds typed partial results (SCF residuals, gradient
components, ladder rungs, optimization cycles) and stage enter/leave edges;
`--stream summary`, the default, is byte-identical to the stream before
those existed.

**Nothing is emitted during integral generation** — which the on-demand harness
measured at 82% of a single-point calculation at 56 basis functions
(`crates/qemicore-scf/src/rhf.card.json`, `scaling.measured`, citing
`tests/tests/perf.rs`). A GUI drawing a progress bar from this stream will show
nothing at all for the majority of the wall time.

## Cancellation

`cli/qemicore-cli/src/cancel.rs`. The library has been cancellable for a while —
`Ctx` carries a token that the Fock build checks per row and the eigensolver per
sweep — but until this module existed nothing could *set* it from outside the
process, so a caller's only option was to kill the job and lose the result file.

Two mechanisms, because one does not cover the platforms this ships on:

| Mechanism | Where it works | Who uses it |
|---|---|---|
| `SIGINT` / `SIGTERM` | Unix | Ctrl-C, shell job control, process supervisors |
| `--cancel-file <path>` | everywhere, including Windows | a GUI spawning the binary |

**Why Windows needs the file.** Windows has no catchable termination signal:
`TerminateProcess` cannot be intercepted, so a Windows GUI that killed the job
would get no result file at all. `register_signals` is written as an explicit
`#[cfg(not(unix))]` no-op rather than being silently omitted, so the platform
difference is visible in the code and not just in the docs.

**Mechanics.** Cancellation is a **request**, honoured cooperatively at the next
check inside the numerics (one Fock row, one Jacobi sweep). The job unwinds
through the ordinary error path and still writes `result.json` with status
`fail`, code `CANCELLED`, and exit **130**. A background thread polls every
`POLL = 50 ms`; total latency is that plus the in-loop granularity. At 50 ms the
poll dominates and is still far below human reaction time while costing nothing
measurable against a calculation. The file is tested with `Path::exists()`, which
is `false` on any IO error — the right reading, since an unreadable path is not a
cancellation request.

**Second-signal behaviour.** Registration order in `register_signals` is
load-bearing: `signal_hook::flag::register_conditional_shutdown` is installed
*first* so that on the first signal it observes the flag still clear and does
nothing, leaving `register` to set it; on the second it sees the flag set and
exits immediately with `CANCELLED_EXIT = 130`, losing the result file.
**Reversing the two lines would make a single Ctrl-C an immediate kill.** The
second signal deliberately skips the result file: "someone pressing Ctrl-C twice
has stopped asking politely."

**What each ending leaves behind:**

| Ending | Result file | Exit |
|---|---|---|
| normal completion | full result, `status` `ok` or `warn` | 0 |
| first `SIGINT`/`SIGTERM`, or `--cancel-file` appears | result with `status: fail`, `error.code: CANCELLED`, the correct formula and `plan.level` | 130 |
| second `SIGINT`/`SIGTERM` | **none** (cleared at startup, never rewritten) | 130 |
| `SIGKILL` / OOM kill / force-quit | **none** | — |

A cancelled run is a *reported* outcome, not a hole. A killed run is an absence,
which the caller can at least detect.

**The watcher guard.** `watch` returns a `Watcher` whose `Drop` stops the polling
thread within one `POLL`. Without it the thread runs until process exit holding a
clone of the `Ctx` — so the context, its progress sink and its budget outlive the
job. For a one-shot CLI that is one thread nobody notices; for daemon and
server modes, or for a host embedding the library, it is an unbounded
leak of a thread and a full context per job. **Measured at 20 jobs: 16 threads
before, 36 after, none of them exiting** (`cancel.rs`, `Watcher` doc comment). The
guard is `#[must_use]`, and `cmd_run` holds it until after the outputs are
written.

Tests (`tests/tests/cancellation.rs`, driving the real binary): SIGINT and SIGTERM
each exit 130 with a `CANCELLED` result; the cancel file does the same on every
platform; a cancelled run finishes sooner than an uncancelled one ("cancelling
must be faster than letting the job finish, or it is not cancellation — it is
waiting with extra steps"); an uncancelled job with a non-existent cancel file
still exits 0; repeated signals exit 130 whichever path wins the race, and any
file left behind is a well-formed cancelled result rather than a truncated one.
The suite drives the binary with **exact child PIDs**, because shell-based probing
repeatedly measured the wrong thing — `pkill -f` and `pgrep -f` also match the
wrapping subshell, so the signal went to the shell and the job quietly ran to
completion.

In-process, `tests/tests/resource_release.rs` measures that a cancelled run gives
everything back: 200 rounds of cancel-and-drop with the budget asserted back to
zero each time, and RSS growth bounded by `RSS_GROWTH_LIMIT_KIB = 8 * 1024`. The
constant's comment records the observation behind it — measured drift is **~256
KiB over 350 rounds and decelerating**, which is the allocator holding freed
arenas rather than a leak.

## Memory limits

`Ctx::new()` has an **unlimited** budget — right for tests and for library
embedding, where the host already controls memory. A *process* has no such
backstop, so the CLI sets a real ceiling: `memory_gib.saturating_mul(1 << 30)`,
because "a structured `MEM_EXCEEDED` naming the figure is worth far more than an
OOM kill."

`DEFAULT_MEMORY_GIB = 4` in `main.rs`, and the constant carries its own
justification: the dense-ERI array is $n_{\text{bf}}^4 \times 8$ bytes, so 4 GiB
corresponds to roughly **150 basis functions** — "close to where the
stored-integral approach stops being the right algorithm anyway."

The check happens in `mcmurchie_davidson.rs::eri_dense`, *before* the integrals
are computed, so the refusal is fast rather than the machine grinding first, and
only when the array is at least `MemoryBudget::THRESHOLD = 1 MiB`. It uses
`check`, not `reserve` — the mechanism and the bug that produced the split are
[`ctx.rs` — the execution context](05-foundation.md#ctxrs--the-execution-context).

Measured refusal, from
`tests/tests/termination.rs::oversized_system_reports_a_memory_failure_rather_than_being_killed`:
24 carbons is 120 basis functions, needing ~1.66 GB, which does not fit
`--memory-gib 1`. The run exits `12`, stderr names `MEM_EXCEEDED`, and the result
file carries the code.

`Ctx::with_memory_limit` starts a new independent budget while preserving the
shared cancellation token, progress sink, scope, seed and determinism tier.
Clones made before setting the limit still cancel the same run in both directions.
It does not reserve capacity from the previous context.

`Ctx::reserve_memory(bytes)` instead funds a capped workspace from the caller's
budget. It charges the whole positive quota exactly, including values below the
usual small-array threshold. Nested native allocations consume that workspace;
the parent holds one quota charge, not a second copy of every allocation. Clones
and nested workspaces keep the charge alive until their last owner drops, including
error and unwind paths. Zero, insufficient parent capacity and cancellation are
refused. Keep returned diagnostic storage under a separate retained admission if
it outlives the workspace. This is an accounted-storage ceiling, not an RSS
forecast, a convergence guarantee or automatic-job integration by itself.

The native dense-integral build has two quotes.
`MdEngine::eri_dense_workspace_bytes` prices every ordered shell quartet's
kernel scratch as live at once, independent of the worker count — a ceiling,
and for one atom in a quadruple-zeta basis an enormous one (oxygen in
cc-pVQZ: ~20 GiB beside a 73 MB array). `MdEngine::eri_dense_execution_bytes`
prices what the build holds at once on the current rayon pool: the array, the
quartet list, one batch of blocks and one quartet kernel per worker, never
more than the ceiling. The reference-atom SCFs of the Hirshfeld, CM5 and
Hirshfeld-I partitions are planned and admitted with the second. Before
2026-10-30 they used the first, and water in cc-pVQZ with CM5 charges planned
24.1e9 bytes (1.41e9 without charges), so every quadruple-zeta job with a
stockholder partition was refused at the 4 GiB default; it now plans 1.83e9
on a 14-thread machine, against a measured peak of 1.69e9 bytes resident
(cc-pVTZ: 0.23e9 planned, 0.14e9 resident). The plan grows by roughly 16 MB
per worker for that basis (1.62e9 on one thread, 2.63e9 on 64).

## Running on a cluster

What has been run, on 2026-11-21, all in containers on one 64-bit ARM
machine and none of it on a production cluster:

- the static binary on Alpine 3.24, Debian 13, CentOS 7 (glibc 2.17) and
  Rocky Linux 8 and 9;
- `qemicore submit --scheduler slurm` against Slurm 24.11 with one node: a
  job with `--cpus`, a whole-node job, a three-element array, a memory
  request the node could not meet (refused by `sbatch`, reported with its
  message), and a running job cancelled with `scancel`, which left a `fail`
  result with code `CANCELLED`;
- a distributed Hartree–Fock energy between two containers, the worker
  started five seconds after the run: every tile computed by the worker, the
  run id and properties those of the in-process run.

Not run: PBS Pro and Torque (their scripts are tested as text and as shell
syntax only), a Slurm allocation of more than one node, any x86-64 machine,
and the `linux-static` CI job and release workflow that build the archives
below.

### System requirements

| | Needed | Notes |
|---|---|---|
| CPU | x86-64 or 64-bit ARM | on x86-64, AVX2 and FMA (Intel Haswell, AMD Zen, or later) for the faster build; any x86-64 for the portable one ([Which binary](#which-binary)) |
| Operating system | Linux, kernel 3.2 or later | the minimum of the Rust standard library. CentOS/RHEL 7, 8 and 9 and their rebuilds, SLES, Debian, Ubuntu and Alpine all qualify; CentOS 6 (kernel 2.6.32) does not |
| C library | none for the static binary | it carries musl. A binary built for `*-linux-gnu` needs glibc 2.17 or later |
| Other software | none | no MPI, BLAS or LAPACK, no Python, no environment module, no runtime data directory: the basis sets, pseudopotentials and parameter tables are compiled into the executable |
| Privileges | none | one file, run from wherever it is copied; no installer, no root |
| Disk | a few hundred megabytes for the executable | the static builds made for the tests in this section were 160–170 MB, with debug symbols left out |
| Memory | set per run | `--memory-gib`, 4 GiB of budgeted arrays by default ([Memory limits](#memory-limits)) |
| Network | none to run | a distributed Hartree–Fock job needs TCP between its nodes on one port; building from source needs crates.io |
| File system | any for results | job files and the executable must be at the same absolute path on the submitting node and the compute nodes for `qemicore submit`; see the last subsection for the SQLite store |
| Scheduler | optional | `qemicore submit` writes scripts for Slurm, PBS Professional and Torque; `qemicore run` needs none |

What of this has been run is listed above: the static executable on Alpine
3.24, Debian 13, CentOS 7 and Rocky Linux 8 and 9, all on 64-bit ARM. The
kernel floor and x86-64 are stated from the toolchain's documentation and the
build configuration, not from a run.

### Installing on a cluster

There is one file to install. Either take it from a release or build it.

**1. From a release archive.** No release has been tagged yet, so this is
what the release workflow is written to publish, not something that has been
downloaded. Each tag carries, per target, `qemicore-<target>.tar.gz`, a
`.sha256` beside it, an SBOM and a build-provenance attestation. Pick the
archive from the table in [Which binary](#which-binary), then:

```sh
sha256sum -c qemicore-x86_64-unknown-linux-musl-x86-64-v3.sha256
tar xzf qemicore-x86_64-unknown-linux-musl-x86-64-v3.tar.gz
install -m 755 qemicore-x86_64-unknown-linux-musl-x86-64-v3/qemicore "$HOME/bin/"
```

Put it on a file system the compute nodes mount. The `data/` directories in
the archive are licence texts and provenance for the embedded tables; the
executable does not read them.

**2. Build the static binary in a container, and copy it.** This is the
route used for every Linux test in this section. It needs a machine with a
container runtime and the same CPU architecture as the cluster — a
workstation, or a login node with Podman or Apptainer — and network access to
crates.io:

```sh
git clone https://github.com/Qemica-Lab/qemicore && cd qemicore
docker run --rm -v "$PWD:/src" -w /src rust:1-alpine sh -c \
  'apk add --no-cache musl-dev && cargo build --release --locked -p qemicore-cli'
scp target/release/qemicore cluster:bin/
```

Alpine's own C library is musl, so the result is the static binary with no
cross-compiler to set up. (The builds made here mounted the source read-only
and kept `CARGO_TARGET_DIR` in a container volume; the command above writes
`target/` into the checkout instead, which is the simpler form and was not
itself run.) The pinned toolchain (`rust-toolchain.toml`) is
fetched on the first `cargo` call. The builds made here took about ten minutes
on eight cores with link-time optimisation turned off
(`CARGO_PROFILE_RELEASE_LTO=off`); the release profile's thin LTO takes longer
and was not timed. For compute nodes with AVX2 and FMA add
`-e RUSTFLAGS="-C target-cpu=x86-64-v3"` to the `docker run` line (not built
or run here).

**3. Build on the cluster itself.** With no container runtime, install the
toolchain in the home directory (no root) and build with the system compiler:

```sh
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
. "$HOME/.cargo/env"
git clone https://github.com/Qemica-Lab/qemicore && cd qemicore
cargo build --release --locked -p qemicore-cli
cp target/release/qemicore "$HOME/bin/"
```

This needs `gcc` (SQLite is compiled from C) and glibc 2.17 or later, and it
produces a binary linked against the cluster's glibc. Such a build was made
here on a glibc 2.17 image and ran on CentOS 7 through Debian 13. It is as
fast as the static one, and its results are the same at every thread count
on one system; its last digits differ between systems with different glibc
versions ([Which binary](#which-binary) has the measurement). Use it when
the numbers only need to agree within one cluster. For the static binary
without a container the build needs a musl C compiler (`musl-gcc`) and
`rustup target add x86_64-unknown-linux-musl`, then `--target
x86_64-unknown-linux-musl`; most clusters do not have one installed.

**Check the installation**, on a login node and then inside a job:

```sh
qemicore about                      # version, release identity, platform
cat > h2o.toml <<'JOB'
[mol]
geom = """
O 0.0 0.0 0.0
H 0.0 0.757 0.587
H 0.0 -0.757 0.587
"""

[method]
method = "HF"
basis = "STO-3G"
JOB
qemicore run --request h2o.toml --output h2o.json --threads 4
qemicore submit --scheduler slurm h2o.toml --cpus 4 --time 00:05:00 --dry-run
```

The run exits 0 and writes `h2o.json` with `"status": "ok"`. The last line
prints the batch script without submitting it; drop `--dry-run` to submit. An
"Illegal instruction" from the first command means the x86-64-v3 build is on
a CPU without AVX2: use the portable archive.

### Which binary

A release carries three Linux archives, all statically linked against musl,
so none depends on the node's C library, on a module, or on MPI or BLAS:

| Archive | Runs on | Use it for |
|---|---|---|
| `qemicore-x86_64-unknown-linux-musl` | any x86-64 CPU | login nodes, old hardware, anything |
| `qemicore-x86_64-unknown-linux-musl-x86-64-v3` | x86-64 with AVX2 and FMA (Intel Haswell, AMD Zen, and later) | compute nodes |
| `qemicore-aarch64-unknown-linux-musl` | 64-bit ARM | ARM clusters and cloud nodes |

The first is compiled for the x86-64 baseline, which has no fused
multiply-add instruction. The fused matrix kernel (`qemicore_tensor::gemm`,
under the fitted and seminumerical Fock builds, the blocked
exchange-correlation quadrature and the coupled-cluster contractions) then
calls the C library for every `mul_add`, and the loops around it vectorise
two wide instead of four. Prefer the second archive wherever
`grep -q avx2 /proc/cpuinfo` succeeds; on a CPU without those instructions it
stops with an illegal-instruction signal. The two are meant to give the same
bits — Rust never fuses a multiply and an add on its own, and the hardware
instruction rounds as the library routine does — and the release workflow
replays the recorded sample with each to hold that.

A build from source needs the pinned Rust toolchain and a C compiler (SQLite
is compiled in). `RUSTFLAGS="-C target-cpu=native"` builds for the node it is
compiled on, by the same argument.

**Build for the musl target, not the default one, if results are to be the
same on every node.** `exp`, `erf` and the other elementary functions come
from the C library. The static musl binary carries its own copy; a binary
built for `*-linux-gnu` uses the node's, and glibc's differ between versions
in the last digit. Measured with one such binary (built against glibc 2.17)
and one job, benzene B3LYP/cc-pVDZ, total energy in Hartree:

| Where it ran | Total energy |
|---|---|
| CentOS 7 (glibc 2.17) | `-232.10831704231416` |
| Rocky Linux 8 (glibc 2.28) | `-232.10831704231455` |
| Rocky Linux 9 (glibc 2.34) | `-232.10831704231342` |
| Debian 13 (glibc 2.41) | `-232.10831704231387` |
| the static musl binary, on all of them | `-232.10831704231234` |

Each of these is the same at every thread count; they differ from one
another by about 1e-12 Hartree. That is far below any chemical meaning and it
is not bitwise reproducibility across machines, which only the static binary
gives.

The static binary does not use musl's own memory allocator, which takes a
lock for every allocation and so serialises threads that allocate at once; it
is linked with mimalloc. Measured on 14 cores of the ARM machine above,
benzene/cc-pVDZ, wall seconds (single timings in a virtual machine):

| Job | static, musl's allocator | static, mimalloc (what ships) | glibc build |
|---|---|---|---|
| HF, stored integrals | 7.35 | 2.49 | 2.23 |
| HF, density-fitted | 16.72 | 12.24 | 12.90 |
| B3LYP | 9.92 | 6.12 | 4.30 |
| MP2 | 8.93 | 2.57 | 2.88 |

On one thread the three take the same time. The energies and properties of
all four jobs are the same bits with either allocator, at 1, 4, 8 and 14
threads. The allocator is in the `qemicore` executable built for a
`*-linux-musl` target only; other targets, the library crates, the Python
module and the separate `qemicore-dist-worker` binary keep the system one.

### Threads

Every command computes on one thread pool. Its size is, in order: `--threads
<N>` (a flag of any command), `RAYON_NUM_THREADS`, and otherwise every CPU the
process may use — on Linux the cores a scheduler's cgroup or affinity mask
leaves it, so a job confined to 16 cores of a 64-core node runs 16 threads
without being told. The count never changes a result.

Two things the default does not do:

- It counts hardware threads. On a node with two threads per core, give the
  number of cores.
- It does not place threads or memory on NUMA domains. On a multi-socket node
  the scheduler's binding (`srun --cpu-bind=cores`) or `numactl
  --interleave=all` is the caller's to choose; neither has been measured here.

### Memory and wall time

`--memory-gib` is the ceiling of the allocations the run budgets (the large
arrays), not of the process; ask the scheduler for more than it. `qemicore
submit` asks for `N + N/8 + 1` GiB per node. A scheduler that ends a job at
its wall time sends `SIGTERM` first: the run then stops at its next check and
writes a `fail` result with code `CANCELLED` ([Cancellation](#cancellation)),
if it gets there before the scheduler's kill follows (Slurm's `KillWait`, 30 s
by default).

### `qemicore submit`

`qemicore submit --scheduler <slurm|pbs|torque> <job>...` writes a batch
script and submits it (`sbatch`, `qsub`); `--dry-run` prints it.

| What | Slurm | PBS Pro (`pbs`) | Torque |
|---|---|---|---|
| cores, `--cpus C` | `--cpus-per-task=C` | `select=N:ncpus=C` | `nodes=N:ppn=C` |
| no `--cpus` | whole nodes, `--exclusive` | refused | refused |
| memory, `--memory-gib M` | `--mem=` per node | `:mem=` per node | `mem=`, the whole job's |
| several job files | `--array=0-K` | `-J 0-K` | `-t 0-K` |

With `--cpus` the script also exports `RAYON_NUM_THREADS`, so the thread count
is the request even where the site does not confine a job to its cores.

Several job files make one array job: one element per file, each a `qemicore
run` on one node with the cores, memory and wall time given, each result
written beside its job as `<job>.result.json`. That is the form for many
independent calculations; there is no limit on how many elements run at once.

A job with `engine.workers` (a distributed Hartree–Fock energy) is submitted
alone, on its coordinator's node and one node per worker. The script starts
`qemicore worker` on the other nodes and the run waits for each: a worker that
is not listening yet is tried again until the job's connect timeout
(`engine.worker_timeouts`, 10 s by default); one that never listens fails the
run by name. The workers listen on `--worker-port`, or on 47000 plus the batch
job's number modulo 1000. They accept any peer that knows the session token,
which travels in clear text: use this on a cluster's private network only.

### The result store and campaign database on shared file systems

`--store <file.qdb>` and `campaign --db` are SQLite files in write-ahead-log
mode. That mode shares state between processes through memory, so every
process that has the file open must be on the same node. Keep the file on a
node-local disk, or on a shared file system opened from one node at a time;
several nodes writing one file over NFS, Lustre or GPFS can corrupt it.
Lustre additionally needs to be mounted with `flock` for SQLite's locks to
work at all. The `result.json` of each run is an ordinary file and has no such
constraint.

## Output integrity

`cmd_run` runs a fixed sequence, and the ordering is the design:

1. build `Ctx` (progress sink + memory limit);
2. start the cancellation watcher — *before any work*, so a request arriving
   during the integrals is honoured rather than missed;
3. **clear** any output left by a previous run;
4. run the calculation inside a **panic barrier**;
5. **write** the outputs through a temporary and a rename;
6. exit on `result.error`.

### Hazard 1 — the stale result, and why the file is deleted first

A cooperative cancellation writes a result file. A hard kill — `SIGKILL`, the OOM
killer, a second Ctrl-C, a GUI force-quit — cannot: no code runs, so whatever is
on disk is what the caller reads next.

The comment in `main.rs` records what that cost:

> Measured: a `SIGKILL` mid-run used to leave the *previous* job's `result.json`
> in place, parsing cleanly with `status: ok` and a different molecule's energy. A
> GUI has no way to tell that from a real answer. Absence it can tell: no file
> means the engine died without reporting.

`clear_stale` therefore removes `--output` and, if requested, `--report`, before
any work starts. A missing file is not an error; a file that exists and *cannot*
be removed is, because the run would otherwise end with a stale artifact the
caller believes is fresh.

The regression test (`tests/tests/cancellation.rs::a_hard_kill_does_not_leave_a_stale_result`)
carries two of its own lessons, both worth repeating because they are how this
kind of test passes while testing nothing:

- The harness must **not** clear the output itself. The first version used the
  shared `spawn` helper, which removes the output file — so the harness was doing
  the cleanup the engine is supposed to do, and the test passed against code that
  had the bug. `spawn_keeping_output` exists solely to avoid that.
- A fixed 400 ms sleep before the kill failed under `cargo test` while passing
  under `--release`: an unoptimized binary needs **~450 ms** to get from `exec` to
  the clear, against **~8 ms** optimized, so the kill landed before the code under
  test had run. The test now polls for the file to disappear, with a 20 s
  deadline.

### Hazard 2 — the half-written file, and the clear-then-rename protocol

`std::fs::write` truncates first and fills after, leaving a window in which the
file is short. Two things can land in that window: a second Ctrl-C, which exits
immediately without unwinding, and a GUI polling for the result. Both would read a
truncated JSON document.

`write_atomic` writes to a **sibling** temporary named `<output>.part` and then
renames it over the target. The temporary is a sibling and not in the system temp
directory because a cross-device rename is not atomic and can fail outright; a
same-directory rename is atomic on every target platform. If the rename fails, the
`.part` file is removed before the `IO` error is returned, so a failed write does
not leave its own small stale-file problem behind.
`tests/tests/termination.rs::results_are_written_whole` asserts the `.part` file
is gone after a successful run.

### The panic barrier

`run_guarded` wraps the whole calculation in `guard("cli/run", …)`, which:

- **replaces the panic hook** for the duration, because the default hook prints a
  backtrace to stderr — the exact channel the GUI parses as JSONL progress — and
  substitutes `qemicore: internal error: {info}`;
- catches the unwind and downcasts the payload from `&str`, then `String`, else
  reports `"panic with a non-string payload"`;
- converts it to `QError::Internal { location: "cli/run", … }`, i.e. code
  `INTERNAL`, exit `70`, with the panic message preserved.

Without it a bug would exit 101 with a Rust backtrace and no file at all — the one
outcome a subprocess-spawning GUI cannot interpret. The barrier does not pretend
the bug did not occur: `INTERNAL` is documented in the catalogue as "never the
caller's fault". Its behaviour is pinned by three unit tests at the bottom of
`main.rs`, including that ordinary errors pass through unchanged.

### Writing the outputs is part of the job

`tests/tests/termination.rs` opens with the regression that motivated the file:
when the result file could not be written, the CLI printed the failure to stderr
and then exited **0**. A caller trusting the exit code would go on to read a
missing file — or a stale one at the same path. Now a failed write is the job's
failure:

| Situation | Exit | Test |
|---|---:|---|
| `--output` in a non-existent directory | 74 | `unwritable_output_fails_with_an_io_status` |
| `--output` is a directory | non-zero | `a_stale_result_is_never_passed_off_as_fresh` |
| `--request` does not exist | 74 (`IO`, not `INVALID_INPUT`) | `missing_request_is_an_io_failure` |
| malformed request JSON | 2, and a result file containing `INVALID_INPUT` and `"status": "fail"` | `malformed_input_writes_a_result_and_exits_nonzero` |
| bad arguments | 2, before any work | `argument_errors_are_reported_without_running` |

## Reproducibility: what the run id covers

`run.id` is the first 8 hex characters of the job's content hash
(`ContentHash::short`), computed as `content_hash(&JobSpec, JOB_SCHEMA)` with
`JOB_SCHEMA = "job/0.1"` and `HASH_VERSION = "qemicore-blake3-v1"`, over BLAKE3.
The construction, the type tags, and the float canonicalization are
[`hash.rs` — content hashing](05-foundation.md#hashrs--content-hashing). Two runs of an identical spec produce an
identical id; changing the basis changes it.

### What the hash covers, and what it leaves out

**What is inside the hash:** `schema`, `mol.geom` (as text, byte for byte),
`mol.charge`, `mol.mult`, `task.prop`, `task.target`, `method.method`,
`method.functional`, `method.basis`, `method.solvent`, the whole `method.xc` block
(`exact`, `terms`, `label`), `engine.stability`, `params`, `rng_seed`. On a job
in an environment, also `method.dielectric`, both members of `method.cavity`
as resolved, and the whole `embedding` block (contract identifier, unit and
every charge as written — the same charges stated in Bohr and in Ångström are
two documents and two ids). None of these keys is written for a job that
names no environment, so every such job's id is what it was before they
existed.

`engine` is the block for settings that change the number, and it is hashed
*after resolution*: the CLI resolves each field against the compiled default and
writes the resolved value back before hashing. So omitting a setting and writing
its default down produce the same id, while a change to a compiled default
changes every id — which is correct, because the id names the calculation that
ran and not the request that was typed.

**What is outside it — and this is the honest part:**

| Outside the hash | Where it lives | Why, or what it costs |
|---|---|---|
| `--memory-gib` | `run.memory_limit_bytes` | **Deliberately outside.** A memory ceiling constrains *running* a calculation without describing it: the same job under two budgets is the same calculation, and one of them may simply fail to finish. Hashing it would fork the ids of identical work — the `--stability` defect pointing the other way. Recorded under `run` instead, because a `MEM_EXCEEDED` result cannot be read without knowing the budget. |
| `Screening::threshold` | `Screening::default()` inside `driver.rs` | perturbs the converged energy, and is the last numerical control not on the input surface. It is not carried on `ScfSettings`, so exposing it means changing that crate's interface rather than the CLI's mapping. It cannot vary within one binary, so it cannot collide today. The opt-in density-weighted screening of a direct build is on the input surface (`engine.screening`, `engine.screening_threshold`) and enters the identity on the jobs that set it. |
| Integral engine | `MdEngine::new()` hard-coded in `run::execute` | one engine; its matrix-form kernel is chosen by `engine.eri_kernel = "matrix"`, which is inside the hash and reported as `run.engine = "native-md-matrix"` |
| Qemicore version | `run.version`, outside the hashed `JobSpec` | — |

The rule the first row states, because it is the one that decides every future
knob: **identity is what was computed; provenance is how it was run.** A resource
constraint never enters identity. The caveat that keeps that honest as the engine
grows — if a future version *chooses an algorithm* by how much memory it has, an
integral-direct path when the stored one will not fit, then the chosen algorithm
belongs in the hash, and the constraint that produced the choice still does not.
Today nothing branches on the budget; it only refuses allocations.

### Settings that moved into the identity: the grid and the stability mode

**The integration grid moved the other way**, because it fails that test: a coarse
grid and a fine one give different energies for the same molecule and functional,
so they are different calculations. It is now `engine.grid`, resolved and hashed.
Measured on water/STO-3G/SVWN:

| `--grid` | run id | `energy.total` |
|---|---|---:|
| `coarse` | `a0e2deba` | `-74.7320000777` |
| `medium` | `7ceff51d` | `-74.7321041105` |
| `fine` | `d3615b65` | `-74.7321049048` |

The ids and digits above were recorded by an earlier build. Version 0.1.0
(numerical convention `native-occupied-frame/2`) gives the same three jobs,
water at H = $(0, \pm0.757, 0.587)$ Å, the ids `211c1b5b`, `f55f7bc0` and
`38359770` and the energies `-74.7320000646`, `-74.7321040975` and
`-74.7321048921`: every id moves when a compiled default does, as the
paragraph on `engine` above says.

A grid may be named or spelled out and both reach one id: `{"preset": "fine"}` is
resolved into the radial/angular/prune triple it stands for and *that* is hashed,
so the two spellings are one job. A grid set on a calculation with no functional
is refused rather than ignored — there is no grid in a Hartree–Fock run, so
accepting the setting would discard it and hashing it would fork the ids of
identical work.

**`--stability` used to be in that table, and the demonstration is kept because
it is the clearest statement of why the block above exists.** The flag was passed
beside the spec rather than inside it, so it never reached the hash. UHF/STO-3G on
H₂ at 3.0 Å, run three times from one request file:

| `--stability` | run id, before | run id, after | `energy.total` |
|---|---|---|---:|
| `off` | `bac42ff7` | `553372d7` | `-0.6560482511` |
| `check` | `bac42ff7` | `92f28aa0` | `-0.6560482511` |
| `follow` | `bac42ff7` | `3198cac3` | `-0.9332846583` |

Three different result documents, two energies 0.277 hartree apart — about 174
kcal/mol — under one identifier. That identifier is meant to be the key of the
result store, the campaign-dedup `UNIQUE` constraint, and the replay handle,
so it was a collision waiting for those consumers to exist.

The fix was not to hash the flag as well but to delete the channel: `run::execute`
no longer takes a stability argument, and the CLI writes the flag into
`spec.engine` before calling it. A setting can no longer reach the science without
passing through the hash, which is a property of the shape rather than a rule
somebody has to remember.

### The refused `params` field

**The converse hole is closed too, and it was the worse of the two.** `params` was
hashed and read by nothing, so adding a key forked the run id while changing no
physics. But the identity defect was the smaller half: the request itself was
*discarded*. Measured, before the fix — a job asking for `compute_cubes` and
`excited_nstates: 5` returned `status: ok`, a ground-state energy of
`-1.11668439`, and no warnings. The companion GUI already composes requests with
`compute_cubes`, `excited_nstates`, `ncas`/`nelecas`, `scan_atoms` and a dozen
more, so this was the shape of a wrong answer waiting for the two to be wired
together.

The fix is to refuse a non-empty `params` rather than to drop it from the hash —
the problem was never the hash. The field stays in the schema on purpose:
`JobSpec` tolerates unknown fields by design, so deleting `params` would make
exactly those documents parse quietly and ignore the request. The field existing
is what makes the refusal possible. (The energies match the values recorded in
`data/golden/provenance.toml`: "Following the mode takes `-0.65604825` to
`-0.93328466` with `<S^2> = 1.00`"; the measured $\langle S^2\rangle$ here is
0.99859.)

What *is* reproducible, and gated in CI, is the determinism contract of
[The determinism contract](05-foundation.md#the-determinism-contract).

## The Python package and its typed models

`bindings/qemicore-py` is a PyO3 extension module, built with maturin
(`pyproject.toml`, module `qemicore._qemicore`, Python ≥ 3.10) and excluded
from the default workspace build. Its surface is the job document in and the
result document out — the JSON of [The input format](#the-input-format) and [The output format (`result.json`)](#the-output-format-resultjson), unchanged:

| `qemicore.` | What it does |
|---|---|
| `run(spec, progress=None)` | Run one job. `spec` is a `dict` or JSON text; the result is a `dict` shaped like `result.json`. `progress` is any callable receiving one `dict` per progress event (`stage`, and `iteration`, `value`, `fraction` when present); a callback that raises is cleared and does not fail the calculation. A chemical or input refusal **returns** a result with `status = "fail"`; only a failure to produce a document raises. |
| `render_markdown(result)`, `render_graph_markdown(result)`, `render_graph_plan_markdown(plan)` | The Markdown report of a result, a graph result or a graph plan, rendered by the CLI's own Rust code. |
| `error_codes()`, `version()` | The error catalogue; the engine version (also `qemicore.__version__`). |
| `capabilities()`, `plan`, `query`, `explain`, `tools`, `unit_constants` | Also exported (`qemicore.__all__`): the documents of the commands and served tools of the same names. |
| `run_with_providers`, `decide_initial_guess`, `decide_active_space`, `decide_plan`, `decide_overlap`, `decide_error_estimate` | The decision sites Python can implement (initial guess, active space, planner, overlap, error estimator); each `decide_*` call returns its decision record. |

The module imports in an interpreter with no quantum framework installed,
which `python/tests/test_bindings.py` checks.

**The typed layer, `qemicore.models`.** Dataclasses for the job, result,
plan and graph documents (`JobSpec`, `CalcResult`, `GraphPlan`,
`GraphResult` and every nested type), **generated** from the JSON Schema that
`schemars` derives from the Rust serde types: `tools/py-models-gen` writes
`bindings/qemicore-py/schema/*.schema.json` and the modules under
`python/qemicore/models/`, and `cargo run -p py-models-gen -- --check` fails,
naming each file, when a committed copy differs from a fresh rendering — so a
field added to the Rust schema cannot be missing from Python without the gate
saying so. Every class has typed fields and docstrings from the Rust doc
comments, `from_dict`/`to_dict` and `from_json`/`to_json`, and a round trip
reproduces a document key for key. Decoding follows the engine's own rules:
an unknown key is refused where the engine refuses it (inside a nested
block) and kept where it ignores it (the top level), and a missing required
key, a wrong type or range and an unknown tag raise `SchemaError` naming the
path. `None` means absent, and the engine supplies the default.
`qemicore.models.run(spec, progress=None)` takes a `JobSpec`, a `dict` or
JSON text, hands the engine JSON exactly as `qemicore.run` does, and returns
a `CalcResult`. In a notebook a `CalcResult`, `GraphResult` or `GraphPlan`
displays through `_repr_markdown_` as the report the CLI writes, rendered by
the same Rust code — nothing is rendered in Python.

```python
from qemicore.models import JobSpec, run

spec = JobSpec.from_dict({
    "mol": {"geom": "H 0 0 0\nH 0 0 0.74\n"},
    "method": {"method": "RHF", "basis": "STO-3G"},
})
result = run(spec)
result.energy.total        # -1.1167593...
result                     # in a notebook: the CLI's Markdown report
```

`python/tests/test_models.py` (standard library only) round-trips the time
capsule's requests and results, every job in `doc/examples` and documents a
current `run`, `plan` and `graph` wrote, and checks that the typed `run` is
the JSON `run` underneath; its notebook tests need the compiled extension
and say so when they skip. The `ase` extra of `pyproject.toml` enables
`qemicore.ase.QemicoreCalculator` (`python/qemicore/ase.py`), which
computes energy, forces and dipole for molecules, and
energy, forces and stress for plane-wave cells; the `agent` extra names no
dependency. The typed API has been complete since 2026-10-15.

## What is refused, and with which code

All from `run::execute`, each refusal carrying a hint that names the path forward
(asserted by `unsupported_requests_name_the_path_forward`):

| Request | Code | Hint |
|---|---|---|
| `task.prop` outside the properties `qemicore capabilities` lists | `UNSUPPORTED` | lists what this build computes and what each costs |
| `task.target` no level meets, or none within `task.budget` | `TARGET_UNREACHABLE` | names the most accurate level and its calibrated error, or the level that would meet the target and its predicted time beside the budget, and which number to move |
| `task.budget` without a target, or a target with a pinned method | `INVALID_INPUT` | the budget is the contract's to spend; give one or the other |
| method outside `HF`/`RHF`/`UHF`/`ROHF`/`MP2`/`SCS-MP2`/`SOS-MP2`/`kappa-MP2`/`sigma2-MP2`/`CCSD`/`CCSD(T)`/`ROHF-CCSD`/`ROHF-CCSD(T)`/`PNO-CCSD`/`PNO-CCSD(T)`/`EOM-CCSD`/`CASSCF`/`NEVPT2`/`CASPT2`/`MC-PDFT`/`SCI`/`RPA` (and the ECP, X2C and periodic method families of their own sections) | `UNSUPPORTED` | names the methods this build implements; higher coupled-cluster models, spin-restricted and spin-adapted open-shell coupled cluster, and multireference CI and coupled cluster are not implemented |
| `CASSCF`, `NEVPT2` or `CASPT2` without `task.active_space`, or any of the four with an empty one | `INVALID_INPUT` on `task.active_space` | names the method; only `SCI` runs without an active space |
| a multireference method with a `task.prop` other than `energy`, `gradient`, `optimize`, `saddle`, `irc`, `frequencies`, `dipole` and `polarizability` (`hyperpolarizability`, `anharmonic`, `neb`, `md`, `excitations`, `resource`, `dynamics`, …) | `UNSUPPORTED` | names the property and the method; no multireference response or relaxed density exists; a resource estimate is requested on an RHF job, or the Hamiltonian exported with `task.fcidump` |
| a numerical derivative or finite-field property of a multireference energy (the properties admitted above; [§ Numerical derivatives and field properties of multireference energies](15-geometry-optimization.md#multireference-energies-and-field-properties)) on `SCI`; with `method.multireference.states` or `weights` and no `target`; on a factorised route (`engine.fock = "df"`, `engine.cholesky_threshold`); with an `avas` or `entropy` selection; with `task.fcidump` or `task.operators`; with `method.fno_threshold`, `task.target` or `task.budget`; with `engine.ir_response`, `engine.raman_field`, `engine.raman_intensity` or `engine.hessian_response = "analytic"`; `engine.ir_step` or `engine.raman_step` off a frequency job | `UNSUPPORTED` | names the derivative and the combination; `MC-PDFT`, a multi-state treatment, `method.multireference.selected` and the `uno` selection are energy-only by their own rows |
| a multireference method with `task.target` or `task.budget` | `UNSUPPORTED` | the accuracy contract has no multireference rung |
| `CASSCF` or `SCI` with `engine.auxiliary_correlation` | `INVALID_INPUT` on `engine.auxiliary_correlation` | neither runs a perturbation theory to read a second set; drop it |
| any multireference method with `engine.fock = "direct"` and no `engine.cholesky_threshold`, with `"df"` and a threshold together, with a correlation-fitting set as `engine.auxiliary`, or on a factorised route with `evaluation = "frame"` or a `natural`/`entropy` selection | `UNSUPPORTED` | the factorised routes are `engine.fock = "df"` and `engine.cholesky_threshold`; the result's `multireference.factorization` block states the factors and their heuristic error terms |
| a multireference method with `method.fno_threshold`, a basis-set ladder, a functional, a solvent, an `embedding` block, `method.ecp`, `method.nuclei`, a `cell`, `engine.interaction`, `task.counterpoise` or a density analysis or export | `UNSUPPORTED` | names the method and the field; see [The method table](02-capabilities.md#the-method-table) |
| an open-shell multireference job with a `natural`, `avas` or `entropy` selection | `UNSUPPORTED` | an open shell starts from ROHF orbitals and is offered with the `window` selection only |
| `task.active_space.selection = "picked"` on anything but an all-electron closed-shell `CASSCF`, `NEVPT2`, `CASPT2` or `SCI` energy of the lowest state over the dense integrals: `MC-PDFT`, the `ECP-` methods, a resource or dynamics estimate, any `task.prop` but `energy`, `mol.mult > 1`, `method.multireference.states`, `target` or `selected`, `engine.fock = "df"`, `engine.cholesky_threshold`, `task.fcidump`, `task.operators`, `method.frozen_core`, a named `task.providers.active_space` | `UNSUPPORTED` | the rule takes the canonical orbitals listed in `picked_orbitals` (1-based, the numbering of a `mo:<n>` cube) with every other occupied orbital as core, by moving the reference's columns; it was run on those four energies only. A derivative would select again at every displaced geometry, and a pick names orbitals by their place in the energy order |
| `selection = "picked"` with no `picked_orbitals`, an orbital listed twice, numbered 0 or past the basis, a list with no occupied orbital, `electrons` or `orbitals` that are not the list's, or `atomic_orbitals` or `threshold`; `picked_orbitals` on another selection | `INVALID_INPUT` | the list is the space: two electrons for each listed orbital that is occupied; names `task.active_space.picked_orbitals` or `task.active_space` |
| `task.active_space.selection = "uno"` on anything but an all-electron closed-shell `CASSCF` energy over the dense integrals: `NEVPT2`, `CASPT2`, `MC-PDFT`, `SCI`, the `ECP-` methods, a resource or dynamics estimate, any `task.prop` but `energy`, `mol.mult > 1`, `method.multireference.states`, `target` or `selected`, `engine.fock = "df"`, `engine.cholesky_threshold`, `engine.eri_kernel`, `task.fcidump`, `task.operators`, `method.frozen_core`, a named `task.providers.active_space` or `.initial_guess` | `UNSUPPORTED` | names `task.active_space.selection = "uno"` and what it met; none of the combinations was run |
| `selection = "uno"` with `electrons` or `orbitals`, or a `threshold` outside (0, 1) | `INVALID_INPUT` | the counts are the rule's; names `task.active_space` or `task.active_space.threshold` |
| `selection = "uno"` on a molecule whose UHF determinant keeps spin symmetry | `NUMERIC` | no natural orbital is fractionally occupied, so the rule selects nothing; the message carries ⟨S²⟩, `E(UHF) − E(RHF)`, the lowest stability eigenvalue and the follows, and no window is substituted |
| a multireference job above a ceiling: 128 orbitals or 2048 rotations (CASSCF, NEVPT2, CASPT2 on the dense route; a factorised route is admitted by its workspace against 2³² bytes instead), 4096 active determinants (NEVPT2 and CASPT2 on any route, and a CASSCF with `ci_solver = "dense"`; a CASSCF that names no solver runs the direct one above 4096 and is bounded by memory); 32 orbitals in all (NEVPT2 or CASPT2 with `evaluation = "frame"` only); 32 active orbitals (SCI) | `UNSUPPORTED` | names the method, the count and the ceiling, before the SCF where the request fixes the shape |
| `method.multireference` on another method, or a member of it the named method does not read | `INVALID_INPUT` on `method.multireference[.member]` | names the methods that read it; drop it |
| `method.frozen_core` on a multireference job with a rotated selection, on `SCI` with an active space, or above the space's core count | `UNSUPPORTED` / `INVALID_INPUT` on `method.frozen_core` | the frozen orbitals are the lowest canonical ones |
| `task.fcidump` on a job with no active-space Hamiltonian | `UNSUPPORTED` | names `task.fcidump` and why the job has none; multireference jobs and dense closed-shell resource estimates with `task.active_space` |
| `task.fcidump` in the document without `--fcidump <file>` | `INVALID_INPUT` on `--fcidump` | the engine will not choose a file name |
| `task.operators` without `task.fcidump`, or on a periodic, retained-interaction, ECP, X2C, environment or UHF job, or on a job with no active-space Hamiltonian | `UNSUPPORTED` | names `task.operators` and the reason; the file is paired with the FCIDUMP of the same job by hash |
| `task.operators.families` empty, repeated or unknown; `units` other than `atomic` and `debye`; a non-finite `origin` | `INVALID_INPUT` on the member | lists the families |
| `task.fchk` on ROHF, a correlated or multireference method, a property other than the energy, a basis-set ladder, an accuracy contract, or a periodic, retained-interaction, ECP or X2C job | `UNSUPPORTED` | names `task.fchk` and what the file cannot hold |
| `task.fchk` with a shell of `g` or above | `UNSUPPORTED` | the refusal of `qemicore_interop::fchk`, before the SCF |
| `task.operators` or `task.fchk` in the document without its flag | `INVALID_INPUT` on `--operators` / `--fchk` | the engine will not choose a file name |
| open-shell `CCSD` or `CCSD(T)` (UCCSD on UHF) with a PNO method, EOM-CCSD, `engine.fock = "direct"` without `engine.cholesky_threshold`, `method.naf_threshold`, `engine.rohf_convention`, a frozen core above the β occupation, more than 96 correlated orbitals of one spin over the dense array, or a factorised workspace above its ceiling | `UNSUPPORTED` | names coupled cluster and what the unrestricted route lacks |
| open-shell `CCSD`/`CCSD(T)` from factors (`engine.fock = "df"` or `engine.cholesky_threshold`), or `ROHF-CCSD`/`ROHF-CCSD(T)`, with a property other than the energy, `method.fno_threshold`, `method.focal_point` or a basis-set ladder; `ROHF-CCSD`/`ROHF-CCSD(T)` at `mol.mult = 1` | `UNSUPPORTED` | names the route (from three-index factors, or on an ROHF reference) and the member |
| `method.reference` other than `"uhf"` | `INVALID_INPUT` (`method.reference`) | names the value the member takes and where the ROHF-referenced methods are named |
| `method.reference = "uhf"` on a method other than `MP2`, `CCSD`, `CCSD(T)`; on an open shell; or with a `task.prop` other than `energy`, a basis-set ladder, `method.fno_threshold`, `method.naf_threshold`, `method.focal_point`, an environment, a dispersion correction, counterpoise, the contract or a density analysis | `UNSUPPORTED` | names the member of the request the route is not wired with; the hint says what it runs with |
| `CCSD` or `CCSD(T)` with a `task.prop` other than `energy`, `gradient`, `optimize`, `saddle`, `irc`, `frequencies`, `dipole`, `polarizability` and (`CCSD`) `excitations`: `hyperpolarizability`, `anharmonic`, `neb`, `md`, `resource`, `dynamics`, … | `UNSUPPORTED` | names the property; no analytic coupled-cluster gradient, response or relaxed density exists; the derivatives are central differences of the total energy ([§ Numerical derivatives of correlated energies](15-geometry-optimization.md#correlated-energies)) and the dipole and polarizability finite-field derivatives of it ([§ Numerical derivatives and field properties of multireference energies](15-geometry-optimization.md#multireference-energies-and-field-properties)) |
| a numerical derivative or finite-field property of `MP2`, `CCSD` or `CCSD(T)` with a PNO method, `method.fno_threshold`, coupled cluster on a factorised route (`engine.fock = "df"`, `engine.cholesky_threshold`), `task.target` or `task.budget`, a basis-set ladder, an environment, `engine.ir_response`, `engine.raman_field`, `engine.raman_intensity` or `engine.hessian_response = "analytic"`; `engine.ir_step` or `engine.raman_step` off a frequency job | `UNSUPPORTED` | names the derivative and the combination; MP2 with `engine.fock = "df"` runs |
| `CCSD` or `CCSD(T)` with `engine.fock = "direct"` and no `engine.cholesky_threshold`, with `"df"` and a threshold together, or with `engine.auxiliary_correlation` and no `"df"`; a PNO method on the dense route (neither `"df"` nor a threshold) | `UNSUPPORTED` | names the route that is missing or doubled; `"df"` alone and `engine.cholesky_threshold` alone run the factorised routes |
| factorised `CCSD` or `CCSD(T)` whose own workspace exceeds 2³² bytes | `UNSUPPORTED` | names the counts and the byte ceiling, before the SCF for a fit |
| `CCSD` with `task.prop = "excitations"` on a factorised route (`engine.fock = "df"` or `engine.cholesky_threshold`) asking for triplets (`spin = "triplet"`/`"both"`) or a `spectrum` | `UNSUPPORTED` | names the excited states, what was asked and the route; patches: `spin = "singlet"` without the spectrum (singlet energies on the route), or the dense route |
| EOM-CCSD with `engine.fock = "direct"` and no `engine.cholesky_threshold`; factorised EOM-CCSD whose own workspace exceeds 2³² bytes; dense EOM-CCSD over more than 64 correlated orbitals | `UNSUPPORTED` | names the ceiling or the missing factorisation; patches add `engine.cholesky_threshold` where the job asks for singlet energies only |
| `CCSD` or `CCSD(T)` with a functional, `method.ecp`, `method.nuclei`, a `cell`, `engine.interaction`, `task.counterpoise` or a density analysis or export | `UNSUPPORTED` | names coupled cluster and the field; see [The method table](02-capabilities.md#the-method-table) |
| `method.fno_threshold` on a coupled-cluster job with a PNO method, a `task.prop` other than `energy`, a basis-set ladder or `method.focal_point`; `method.naf_threshold` without `method.fno_threshold`, without `engine.fock = "df"`, or on an open shell | `UNSUPPORTED` | names frozen natural orbitals or natural auxiliary functions and the combination |
| a coupled-cluster basis-set ladder with `engine.cholesky_threshold`, a PNO method, or a `task.prop` other than `energy` | `UNSUPPORTED` | names the extrapolation and the combination |
| `method.focal_point` with a PNO method, a `task.prop` other than `energy`, `engine.cholesky_threshold`, `engine.auxiliary_correlation`, a ladder in `method.basis`, or a low-level basis that is the job's own | `UNSUPPORTED` | names the composite and the combination |
| `method.naf_threshold` or `method.focal_point` on a method that is not `CCSD` or `CCSD(T)`; a threshold out of range; a `method.focal_point.basis` this build does not have | `INVALID_INPUT` | names the field |
| dense `CCSD` or `CCSD(T)` over more than 128 correlated orbitals | `UNSUPPORTED` | names the ceiling and the counts; `engine.fock = "df"` or `engine.cholesky_threshold`, a smaller basis or a frozen core |
| `RHF` with an open shell | `INVALID_INPUT` | names the multiplicity and the unpaired count; "use UHF or ROHF" |
| `method.solvent = "smd"` with an unknown `smd_solvent`, `method.cavity.radius_scale`, a `task.prop` other than energy, gradient, optimize, frequencies, saddle and irc, or an element outside SMD's table without the fallback | `UNSUPPORTED` | names SMD and the field; the element check is at plan time |
| `method.continuum` controls the model cannot take: `ief_diagonal` off IEF-PCM, `elements` off SMD, `conductor` on SMD, `conductor.cosmosac` on a charged solute or a range-separated functional, a certificate with `self_field`, a solver or diagonal with the fallback or SMD18, `potentials = "direct"` with a `task.prop` other than `energy` or beside `certificate`, `conductor`, `outlying`, `correction`, the fallback or SMD18 | `UNSUPPORTED` | names the control and the model |
| `method.continuum.correction` off its model's stamp: on C-PCM or COSMO, a property other than the energy, a method other than RHF, a basis other than 6-31G*, a charged or open-shell solute, a dispersion correction, SMD18 radii, the fallback, a solver other than `"automatic"` at its defaults or the self-field diagonal, another solvent, dielectric constant, electrostatics or cavity frequency, a density-fitted reference or an external field; an unknown `model` is `INVALID_INPUT` | `UNSUPPORTED` | names the field and what differs; the plan refuses it too |
| an unknown spelling or out-of-range number in `method.continuum`; `krylov` with the dense solver | `INVALID_INPUT` (that member) | lists the spellings or the range |
| SMD without its solvent, with both `smd_solvent` and `smd`, with `method.dielectric` beside `smd`, or an unknown `smd_electrostatics`; an SMD control without `solvent = "smd"` | `INVALID_INPUT` (that field) | name the solvent or its descriptors; drop the stray control |
| `method.solvent` other than `cpcm`/`c-pcm`/`cosmo`/`smd` | `INVALID_INPUT` (`method.solvent`) | the field names the model, not the solvent |
| `method.solvent` without `method.dielectric` or `method.solvent_name`; a dielectric constant below 1 or not finite, or other than the named solvent's | `INVALID_INPUT` (`method.dielectric`) | names the model; give the number or the name |
| `method.dielectric`, `method.cavity`, `method.solvent_name`, `method.continuum` or `method.optical_dielectric` without `method.solvent` | `INVALID_INPUT` (that field) | set `method.solvent`, or drop it |
| `method.cavity.radius_scale` ≤ 0, `method.cavity.frequency` outside 1–16 | `INVALID_INPUT` (that field) | names the model and the range |
| a solvated job whose cavity exceeds 4096 surface elements, or with an atom heavier than Ar | `UNSUPPORTED` | names the count and the ceiling, or the atom; given by `plan` too |
| `embedding` with `unit` other than `angstrom`/`bohr`, a foreign `schema`, or no charges | `INVALID_INPUT` (`embedding.unit`, `.schema`, `.charges`) | names point-charge embedding; a missing `unit` is a malformed document |
| `embedding` with more than 4096 charges | `UNSUPPORTED` | names the count and the ceiling |
| `embedding` with a charge within `1e-6` Bohr of a nucleus | `INVALID_INPUT` (`embedding.charges`), as a failed result under the job's id | names the charge and the atom |
| `method.solvent` together with `embedding` | `UNSUPPORTED` | the two terms would not polarise one another |
| `method.solvent` or `embedding` with any `task.prop` but the energy, its derivatives (`gradient`, `optimize`, `frequencies`, `saddle`, `irc`) and, in C-PCM or COSMO, `excitations`; a derivative with a range-separated functional or `task.step` | `UNSUPPORTED` | names the model and the property; the analytic gradient of the environment is wired for Hartree–Fock and LDA, GGA and global-hybrid Kohn–Sham references, exact or density-fitted |
| `engine.opt.scf_start` other than `guess` or `previous`; `previous` on a finite-difference gradient, `ROHF`, a provider block, an accuracy target or a route with an optimizer of its own (ECP, X2C, interaction, periodic) | `INVALID_INPUT` (`engine.opt.scf_start`) | the carried start is the guided RHF/UHF driver's, behind the analytic gradient of an ordinary molecular job |
| a member of `engine.hessian` other than `seeded` on a frequency job in an environment | `INVALID_INPUT` (that member) | in an environment the block reads `seeded` alone |
| an `embedding` block in which some charges carry an `exponent` and others do not, or an exponent that is not positive and finite | `INVALID_INPUT` (`embedding.charges`) | every charge of a block is a Gaussian charge or none is |
| `method.dispersion` other than `d3bj`/`d3bj-atm`/`d4`, on a composed `xc`, `wB97M-V`, `wB97X-V`, `B97M-V` or any functional but PBE, PBE0, B3LYP, BLYP, SCAN and the r²SCAN family (Hartree–Fock has a row; `wB97X-D4` and `B97M-D4` take `d4` alone), or with a response, excited-state, dynamics or resource `task.prop`, rotor scans or isotopologue spectra, a cell, the contract, a correlated method or ROHF | `INVALID_INPUT` / `UNSUPPORTED` | names the dispersion correction and the field |
| `method.dispersion_parameters` without `method.dispersion`, with a negative or non-finite value, or with fewer than `s6`, `s8`, `a1`, `a2` on a functional that has no vendored row | `INVALID_INPUT` (`method.dispersion_parameters`) / `UNSUPPORTED` | names the field; a complete override needs no row |
| `SCS-MP2`, `SOS-MP2`, `kappa-MP2` or `sigma2-MP2` with any `task.prop` but `energy`, `method.fno_threshold`, a basis-set ladder, `task.target`/`task.budget`, a functional, a solvent, a dispersion correction, or any member of `task`, `method` or `engine` outside its positive list | `UNSUPPORTED` | names the variant and the member; `method.mp2.kappa`/`.sigma` on a method that does not read it is `INVALID_INPUT` |
| a double-hybrid `method.functional` with any `task.prop` but `energy`, `method.dispersion` or `method.dispersion_parameters`, a `method.method` other than HF, RHF or UHF, a solvent, `engine.certify`, a ladder, the contract, an export, or any member outside its positive list; a DSD name without its dispersion model | `UNSUPPORTED` | names the functional and the member; the unknown name lists those defined |
| `method.density = "hf"` with any `task.prop` but `energy`, a range-separated or nonlocal-correlation functional, a double hybrid, `method.xc`, a `method.method` other than HF, RHF or UHF, `engine.fock` other than `dense`, a solvent, a ladder, the contract, an export, a cell, or any member outside its positive list | `UNSUPPORTED` | names the member; an unknown density, `density_sensitivity` without `density = "hf"` and a job with no functional are `INVALID_INPUT` |
| `MC-PDFT` with any `task.prop` but `energy`, `engine.fock` other than `dense`, `engine.cholesky_threshold`, a functional, a dispersion correction, a solvent, a ladder, the contract, an export, or any member outside its positive list; `method.method` = `CMS-PDFT`, `XMS-PDFT`, `L-PDFT` or `MS-PDFT`; `on_top = "tLDA"` | `UNSUPPORTED` | names the member; a missing or unknown `on_top` and a `pdft_lambda` outside `[0, 1]` are `INVALID_INPUT` |
| `method.multireference.ipea_shift` or `.regularizer` on `NEVPT2`, `CASSCF`, `SCI` or `MC-PDFT`; a `regularizer` together with `shift`; a negative `ipea_shift`; an unknown regulariser kind | `INVALID_INPUT` | names the member |
| `method.multireference.multistate = "ms"`, `"xms"` or `"xdw"` without two or more `states`, with `evaluation = "factored"`, with `ipea_shift` (`xms`, `xdw`), on a factorised route or an `ECP-` method; `multistate_exponent` without `"xdw"`; `intermediates = "contracted"` with `contraction = "pc"`/`"uc"`, `evaluation = "frame"`, `multistate = "qd"`, a factorised route, an `ECP-` method or a `task.prop` other than `energy` | `INVALID_INPUT` | names the member; a multi-state treatment with a `task.prop` other than `energy` is `UNSUPPORTED` naming `task.prop`; a degenerate model space (`xms`, `xdw`) is `UNSUPPORTED` from the run |
| `cell.qdet.double_counting = "exact_g0w0"` without `screening = "crpa"`; `cell.qdet.head = "screened"` with `screening = "bare"`; more `cell.qdet.spin_flips` than the active space holds (from the run) | `INVALID_INPUT` | names the member |
| `cell.gaussian.fit = "range_separated"` with `task.prop = "gradient"`, with `cell.gaussian.reference_grid` or with an explicit `cell.gaussian.eta`; `cell.gaussian.fit_omega` without that fit or outside `0.1`–`3` Bohr⁻¹; an unknown `fit` | `INVALID_INPUT` | names the member (`cell.gaussian.fit`, `.fit_omega` or `.eta`) |
| `engine.coulomb = "split"` on Hartree–Fock, a functional with exact exchange, a meta-GGA or a functional with a route of its own, an open shell, `engine.fock` other than a stated `"df"`, `engine.exchange`, `engine.screening`; `engine.second_order.mode` other than `"off"` beside it; an unknown `coulomb` | `INVALID_INPUT` | names `engine.coulomb` (or `engine.second_order.mode`); any `task.prop` but `energy`, an ECP, X2C, cell, solvent, embedding, ladder, contract, correlated method or generated auxiliary set beside it is `UNSUPPORTED` naming the member and `engine.coulomb` |
| `engine.grid_scheme = "lebedev"` with any `task.prop` but `energy`; with SCAN, a range-separated hybrid, B97M-V, a double hybrid, `method.density = "hf"`, RPA, MC-PDFT, the basis-set correction or a correlated method; with an ECP, X2C, cell, solvent or embedding; with `engine.exchange`, `engine.screening`, `engine.coulomb` or `engine.certify`; with a ladder, the contract or any `task` member but `prop` | `UNSUPPORTED` | names `engine.grid_scheme` and the member; an unknown spelling and either value on a job without a functional are `INVALID_INPUT` under `engine.grid_scheme`; a grid below the functional's floor on the scheme, or an angular degree above 131, is `INVALID_INPUT` under `engine.grid` |
| `engine.cosx` without `engine.exchange = "seminumerical"`; an unknown `kernel` or `schedule`; `schedule` beside `iterations` or `final`; `final` without `iterations` or not finer than it; a level outside 1–5; `engine.fock = "dense"` or `"direct"` beside the block; `engine.exchange_grid`, `.exchange_fitting` or `.exchange_grid_check` beside it; `engine.coulomb = "split"` on an unrestricted determinant or over a generated auxiliary set | `INVALID_INPUT` | names the member (`engine.cosx`, `engine.cosx.kernel`, `.schedule`, `.iterations`, `.final`, `engine.exchange_grid…` or `engine.coulomb`); any `task.prop` but `energy`, any other `task` member, a pure functional, a meta-GGA, a range-separated hybrid or B97M-V, ROHF, a correlated method, an ECP, X2C, cell, solvent, embedding, ladder, the contract, `engine.screening`, `engine.certify` or `engine.grid_scheme` beside it is `UNSUPPORTED` |
| `cell.gaussian.fragment_correction` on `GTO-HF` or `GTO-DFT`; with any member of `cell.gaussian.mp2`, `pair_storage = "unique"`, `fit = "range_separated"` or `finite_size`; on a supercell above 64 basis functions; with `fragments` absent or empty, naming an atom outside the primitive cell, leaving one out or holding one twice; a `solver` other than `"ccsd(t)"` or `"ccsd"`; `bath_threshold` outside `(0, 0.1]` or `bno_threshold` outside `[0, 1]` | `INVALID_INPUT` | names `cell.gaussian.fragment_correction` or its member; spin, smearing and a gradient are refused as on every `GTO-MP2` job |
| `method.multireference.pt2_batch`, `.pt2_tail`, `.spin_closure` or `.extrapolate` on `CASSCF`, `NEVPT2`, `CASPT2` or `MC-PDFT`, or on a factorised `SCI` (`engine.fock = "df"`, `engine.cholesky_threshold`); `pt2_batch = 0`; `pt2_tail.epsilon_deterministic` below `epsilon2`, `draws` or `samples` below 2; `extrapolate` with fewer than 2 or more than 64 thresholds, a negative or repeated one, or together with `pt2_tail` | `INVALID_INPUT` | names the member |
| `engine.eri_kernel = "matrix"` with any `task.prop` but `energy`; with `engine.fock = "df"`, named or resolved (above 120 basis functions when `fock` is absent); with a range-separated hybrid, B97M-V or a double hybrid; with a correlated method on `engine.fock = "direct"`; with any method but HF, RHF, UHF, ROHF, MP2, CCSD, CCSD(T) and CASSCF; with an ECP, X2C, cell, solvent or embedding; with `engine.auxiliary`, `.cholesky_threshold`, `.exchange`, `.cosx`, `.screening`, `.coulomb`, `.certify` or `.workers`; with a ladder, the contract or any member outside its positive list | `UNSUPPORTED` | names `engine.eri_kernel` and the member; an unknown spelling is `INVALID_INPUT` under `engine.eri_kernel` |
| `method.multireference.selected` with `states`, with `optimizer = "second-order"`, on `engine.fock = "df"` or `engine.cholesky_threshold`, on an `ECP-` or X2C method, on an open shell, with a `task.active_space.selection` other than `"window"`, with any `task.prop` but `energy`, with `task.fcidump` or `task.operators` | `UNSUPPORTED` | names `method.multireference.selected` and the member; the block on `NEVPT2`, `CASPT2`, `MC-PDFT` or `SCI`, a negative `epsilon1` or `epsilon2`, an unknown `criterion`, `max_selections = 0` and `max_determinants = 0` are `INVALID_INPUT` naming the member |
| `method.pno.extrapolation` with `method.pno.cut_pno`, thresholds that do not tighten, or a factor outside `[0, 2]` | `INVALID_INPUT` | names the member |
| `method.solvent` or `embedding` with `ROHF`, `MP2` or coupled cluster and any `task.prop` but `energy`; with coupled cluster and `method.fno_threshold` or `method.focal_point` | `UNSUPPORTED` | names the model and the method |
| `method.solvent` or `embedding` with an ECP or X2C method, `method.ecp`, `method.nuclei`, a `cell`, `engine.interaction`, `task.counterpoise`, `task.target`/`task.budget`, a basis-set ladder, `task.active_space`, the resource controls, `task.split_calibration`, `task.resp_ensemble` or `task.irreps` | `UNSUPPORTED` | names the model and the field; see [The method table](02-capabilities.md#the-method-table) |
| `method.solvent` or `embedding` with `engine.stability` in any mode but `"off"`, or with `engine.cholesky_threshold` | `UNSUPPORTED` | names the model; the drivers decline the analysis when a Fock contribution is present |
| functional outside `SVWN`/`LDA`/`LSDA`/`PW92`/`PBE`/`PBE0`/`B3LYP`/`B3LYP-G`/`B3LYPG`/`BLYP`/`SCAN`/`r2SCAN`/`r2SCANh`/`r2SCAN0`/`r2SCAN50`/`wB97M-V`/`wB97X-V`/`wB97X-D4`/`B97M-V`/`B97M-D4` and the double hybrids | `UNSUPPORTED` | lists the available names and the `xc` block |
| `wB97X-D4` or `B97M-D4` with `method.dispersion` other than `d4`; `wB97X-V` or `B97M-V` with any `method.dispersion` | `UNSUPPORTED` | the name carries D4 (the first pair), or VV10 already carries the dispersion (the second) |
| `method.nonlocal_correlation` on a functional other than `B97M-V`; `method.range_separated` on one that is not range-separated; a VV10 member or `nonlocal_grid` on `wB97X-D4`; a constant that is not the functional's own | `INVALID_INPUT` | names the block or the member |
| `SCAN`, an r²SCAN-family functional, `wB97M-V`, `B97M-V` or `B97M-D4` with a named `engine.grid` below the functional's floor | `INVALID_INPUT` (`engine.grid`) | names the floor and `engine.grid = {radial, angular_degree}` |
| `SCAN` or an r²SCAN-family functional with a response property; `B97M-D4` with any property but `energy`, `gradient` and `optimize`; `wB97M-V`, `wB97X-V`, `wB97X-D4` or `B97M-V` with any property but the energy, and the three range-separated ones with `engine.fock = "df"`; `engine.exchange` or `engine.screening` outside a single-point energy of their methods | `UNSUPPORTED` | names the route and what it cannot answer |
| DFT with `ROHF` | `UNSUPPORTED` | "run the open-shell case as UHF" |
| basis other than the vendored one | `UNSUPPORTED` | from `BasisSet::build` |

> The unsupported-functional hint is **incomplete**: it reads *"available: SVWN,
> PBE, PBE0, B3LYP, B3LYP-G, BLYP, SCAN, r2SCAN, r2SCANh, r2SCAN0, r2SCAN50,
> wB97M-V, wB97X-V, wB97X-D4, B97M-V, B97M-D4, and the double hybrids …"*, but
> the match arms also accept
> `PW92`, `LDA`, `LSDA` and the spelling `B3LYPG`.
>
> `B3LYP` and `B3LYP-G` are two functionals (2026-10-29). `B3LYP` is
> `B3LYP-VWN5`, ORCA's and Turbomole's; `B3LYP-G` is Gaussian's, with the
> RPA-fitted VWN, and is what PySCF calls `B3LYP`. They differ by 37 mEh on
> water/def2-SVP.

A refusal is still a written result — see [Failure results](#failure-results).
