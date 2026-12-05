# The other commands

The commands of `qemicore` that are not a single `run`: the eight quantum
document commands (`circuit`, `simulate`, `convert`, `prepare`, `estimate`,
`solve`, `cost`, `embed`), which take a `qemicore.quantum-request/1` document
instead of a job; `record`, `replay`, `capsule` and `sbom`; `graph`, with
reaction networks and the barrier and vibronic workflows; the agent surface
(`capabilities`, `plan`, `explain`, `manual`, `serve`); and `campaign`,
`query` and the result store behind `run --store`. The crates are
`qemicore-workflow` (the entry points), `qemicore-qir`, `qemicore-sim`,
`qemicore-interop`, `qemicore-stateprep`, `qemicore-estim`,
`qemicore-resource` and `qemicore-embed`. Read
[Running a job](03-running.md) first: the job and result documents, the exit
codes and the run id are defined there, and the full command table is its
first section. The commands `measurement-programs`, `import-results`,
`train`, `worker`, `submit` and `jobs status` have a row in that table and no
section here.

**Contents**

- [Quantum documents](#quantum-documents)
  - [`qemicore circuit` — compile](#qemicore-circuit--compile)
  - [`qemicore simulate` — execute](#qemicore-simulate--execute)
  - [`qemicore convert` — interchange](#qemicore-convert--interchange)
  - [State specifications](#state-specifications)
  - [`qemicore prepare` — an initial state](#qemicore-prepare--an-initial-state)
  - [`qemicore estimate` — density matrices and properties](#qemicore-estimate--density-matrices-and-properties)
  - [`qemicore solve` — the ground energy, with the classical default](#qemicore-solve--the-ground-energy-with-the-classical-default)
  - [`qemicore cost` — a published model of a materials Hamiltonian](#qemicore-cost--a-published-model-of-a-materials-hamiltonian)
  - [`qemicore embed` — a lattice model, and its quantum region](#qemicore-embed--a-lattice-model-and-its-quantum-region)
  - [What the quantum commands cost](#what-the-quantum-commands-cost)
  - [What the quantum commands do not offer](#what-the-quantum-commands-do-not-offer)
- [Replay, the time capsule and the SBOM: `record`, `replay`, `capsule`, `sbom`](#replay-the-time-capsule-and-the-sbom-record-replay-capsule-sbom)
  - [The release identity](#the-release-identity)
  - [The replay record](#the-replay-record)
  - [Replaying and comparing](#replaying-and-comparing)
  - [The time capsule](#the-time-capsule)
  - [The software bill of materials](#the-software-bill-of-materials)
- [Workflow graphs, reaction networks and the barrier workflow: `graph`](#workflow-graphs-reaction-networks-and-the-barrier-workflow-graph)
  - [A step is an ordinary job](#a-step-is-an-ordinary-job)
  - [Checks, order, identity](#checks-order-identity)
  - [Through the store, and failure](#through-the-store-and-failure)
  - [Reaction networks: `[network]`](#reaction-networks-network)
  - [The barrier workflow: `[stationary]`](#the-barrier-workflow-stationary)
  - [The quantum-force cost model: `task.force_cost`](#the-quantum-force-cost-model-taskforce_cost)
  - [The vibronic band: `[vibronic]`](#the-vibronic-band-vibronic)
  - [What the graph command does not implement](#what-the-graph-command-does-not-implement)
- [The agent surface](#the-agent-surface)
  - [Guardrails](#guardrails)
  - [The uncertainty report](#the-uncertainty-report)
  - [Explaining codes and results, and the structured manual](#explaining-codes-and-results-and-the-structured-manual)
  - [The conformance loop](#the-conformance-loop)
- [Campaigns and the result store](#campaigns-and-the-result-store)
  - [The database file: journal mode, path collisions and foreign files](#the-database-file-journal-mode-path-collisions-and-foreign-files)
  - [Cache verification](#cache-verification)
  - [Querying stored results](#querying-stored-results)

## Quantum documents

Eight commands reach the quantum crates — `qemicore-qir` (the program IR and
its constructions), `qemicore-sim` (the simulators), `qemicore-interop`
(the interchange formats), `qemicore-stateprep` (initial states and their
overlap analysis) and `qemicore-estim` (measurement, and the
early-fault-tolerant energy solvers). They do not take a `JobSpec`. Each takes a
self-contained request of schema `qemicore.quantum-request/1`, in which every
source is embedded as text, and writes a result of schema
`qemicore.quantum-result/1`. The library entry points are
`qemicore_workflow::quantum::{execute, execute_json}`
(`crates/qemicore-workflow/src/quantum.rs`); the CLI handlers
(`cli/qemicore-cli/src/quantum.rs`) build the request and validate nothing the
library validates.

The FCIDUMP these commands read can come from a classical job: `qemicore run
--fcidump <file>` writes the active-space Hamiltonian of a CASSCF, NEVPT2,
CASPT2 or SCI job, or of a resource estimate with `task.active_space`, with a
core-energy record that includes the nuclear repulsion — so `prepare --state
ci --source casci` on it returns the CASSCF job's own total energy
([The method table](02-capabilities.md#the-method-table)). `--operators <file>` beside it writes the property
operators `estimate --properties` reads. The last two commands read no file
at all: `cost` costs a published model of a materials Hamiltonian from its
parameters, and `embed` embeds a lattice model and can write the FCIDUMP of
its quantum region for the others.

Each command has two forms. `--request <req.json>` hands a request document
over unchanged. The flags form reads the files it is pointed at and builds the
same document; the two give the same `content_hash` and the same bytes.
`--output <result.json>` is required by both and is written on failure too.
`--memory-gib` and `--cancel-file` mean what they mean for `run`.

**The result.** `schema`, `version`, `content_hash`, `status` (`ok` or
`fail`), `identity`, `data`, `error_code`, `error`. There is no `run` block:
the result holds no wall time, no timestamp and no path, and is the same bytes
for one request on every run and at every thread count
(`tests/tests/quantum_documents.rs`). `identity` is the *resolved* request —
every default written in — with each source text replaced by its BLAKE3 digest
and byte length; `content_hash` is the content hash of `identity`. The seed is
part of it. A file's path never is: the flags form puts the file's contents in
the request, and names an observable by its file name only.

**Failures.** Text that is not a request (malformed JSON, an unknown field,
verb, construction, backend or format, or fields that name no calculation) is
refused before an identity exists; the CLI then writes a result with
`content_hash: null`. Any later refusal — a source that does not parse, a
ceiling, the memory budget — is a result with `status: fail`, the error whole,
and the id a successful run would have had. Exit codes are those of [Statuses, warnings and exit codes](03-running.md#statuses-warnings-and-exit-codes).
Some failures keep their `data` beside the error, because the data is what
the caller needs to act on it: a deck with unmapped keywords, and a part of a
result that was asked for by name and refused by the module that makes it — a
circuit export the format cannot hold (`circuit`, `prepare`), or a force cost
with no constant to state (`estimate`).

**Formats** are named, never guessed from the text: by `--format` / `--from`,
or by a file extension the caller chose (`.qasm`, `.qasm3` → `qasm3`; `.ll` →
`qir`; `.fcidump` → `fcidump`).

**Output paths.** An output that names an input — by either spelling, or as the
`.part` sibling the atomic writer goes through — or another output is refused
(`INVALID_INPUT` on `argv.output`, exit 2) before anything is touched. The
files of `--qasm`, `--qir`, `--write` and `--write-state` are written only
when `status` is `ok`.

### `qemicore circuit` — compile

```sh
qemicore circuit --hamiltonian h2.fcidump --construction qpe-trotter \
    --time 1.0 --steps 2 --bits 6 --no-measure --initial-basis 1100 \
    --qasm qpe.qasm --output circuit.json
```

| Flag | Meaning |
|---|---|
| `--hamiltonian <file>` | An FCIDUMP (mapped by Jordan–Wigner: spin orbital $2p$ is α of spatial orbital $p$, $2p+1$ its β, spin orbital $j$ is qubit $j$) or operator text. |
| `--format <F>` | `fcidump`, `openfermion_qubit`, `qiskit_labels` or `openfermion_fermion`. Operator text also needs `--qubits <N>`: no dialect says how wide its register is. |
| `--no-core-energy` | For an FCIDUMP: leave the core energy out of the operator. By default it is the identity term, so eigenvalues are total energies. |
| `--construction <kind>` | `trotter` (`--time`, `--order`, `--steps`), `block-encoding`, `walk`, `qpe-walk` (`--bits`, `--no-measure`), `qpe-trotter` (both sets), `state-prep` (`--amplitudes a,b,…`, no Hamiltonian). |
| `--initial-basis <0101>` \| `--initial-amplitudes <a,b,…>` | A state preparation written in front of the construction: a basis state (character $j$ is system qubit $j$), or real normalised amplitudes through the rotation tree of `qemicore_qir::state_prep`. With a walk, the selection register is also put in `PREPARE\|0⟩` (request field `initial_state.selection`, default `prepare` there). |
| `--initial-state <state.json>` | A *prepared* state in front of the construction: a state specification (the file `prepare --write-state` writes; request field `initial_state.system.prepared`), resolved against the Hamiltonian, which must then be an FCIDUMP. Its preparation circuit — `sum_of_slaters` or `mps_prep` — is mapped onto the system register and its ancillas become a register of their own, `preparation`, behind the construction's last qubit. `data.preparation` then carries `construction`, `ancillas` and the state as `prepare` reports it. A matrix-product state with an `ordering` is refused: its circuit writes the register of the site order, not the one the construction acts on. |
| `--trotter-error <E>` | The operator-norm error the Trotter steps must guarantee: fewer steps than the commutator bound needs are refused with its count; without the flag the bound is reported. |
| `--no-optimize` | Skip the standard pass pipeline of `qemicore_qir::optimize`. |
| `--synthesis-epsilon <X>` `[--max-t-count <N>]` | Synthesise each off-grid rotation of the final circuit into Clifford+T for the logical trace (request field `synthesis = {epsilon, max_t_count}`), as for `simulate` below. The export is still the circuit as compiled, not the synthesised program. |
| `--qasm <file>`, `--qir <file>` | Ask for the final circuit as OpenQASM 3 / QIR and say where the text goes. |

`data` holds: `hamiltonian` (qubits, terms, `one_norm`, the identity
coefficient, the mapping statement, and for a dump `NORB`, `NELEC`, `MS2` and
the core energy); `lambda`, the normalisation of the block encoding, for the
constructions built on one; `qubits`, `clbits` and `registers` (role, start,
length, in the fixed order system · selection · control · phase · scratch);
`structure`, the counts of the construction's node read from the IR without
lowering (PREPARE, SELECT, reflections, Pauli exponentials, Fourier transforms,
Toffolis); `gates_before` and `gates_after` the optimizer (gates, T, Toffoli,
CX, two-qubit, Clifford, rotations, depth); `optimization` (rounds, whether it
converged, the angle it discarded); `logical`, the resource trace of
`qemicore_sim::logical::resources` when every rotation is a multiple of
$\pi/4$ within $10^{-12}$, and that module's refusal otherwise; `readout`, for
a phase estimation, the formula that turns the register's integer $m$ into an
energy and the largest step between neighbouring $m$; and `exports`.

For the command above, on the minimal-basis H₂ dump of
`crates/qemicore-interop/tests/fixtures/h2_sto3g.fcidump`: 10 qubits (system
0–3, phase 4–9), `structure.pauli_rotation = 3654`, 32 852 gates lowered and
29 446 after optimization, no logical trace (the angles are generic), and
`readout.formula = "energy = -2*pi*s / (time * 2^bits), …"` with an
`energy_step` of 0.0982 $E_h$.

Gates outside the base profile's instruction set leave as exact native
sequences, up to a global phase: `cy` as `sdg·cx·s` on the target, `sx` and
`sxdg` as `h·s·h` and `h·sdg·h`, `ccz` as `ccx` conjugated by `h`, `phase` as
`rz` (until 2026-10-29 these were refused, so a walk or QPE-over-walk circuit
had no QIR export). A QIR export is refused by the QIR writer for a circuit
the base profile cannot hold (a conditioned gate, a gate after a measurement,
a classical bit not measured exactly once). The refusal is in `data.exports.qir_refusal`, verbatim, **and fails the
request** (exit 3): an artifact that was asked for and not produced is not a
success.

### `qemicore simulate` — execute

```sh
qemicore simulate --circuit qpe.qasm --shots 2000 --sample-qubits 4-9 --seed 7 \
    --observable h2.fcidump --output simulation.json
```

| Flag | Meaning |
|---|---|
| `--circuit <file>`, `--format qasm3\|qir` | The circuit. It runs from $\lvert 0\dots0\rangle$; a preparation is part of the circuit. |
| `--backend <B>` | `auto` (default), `statevector`, `stabilizer`, `mps`, `logical`, `tensornet`. |
| `--seed <N>` | Seed of the measurement stream (default 0). Part of the id. |
| `--shots <N>`, `--sample-qubits <0,2,8-13>` | Sample the final state `N` times (at most $2^{20}$), reading the qubits named in the order named; all of them by default. |
| `--max-bond <N>`, `--cutoff <X>` | Truncation of the `mps` backend; refused with any other. |
| `--max-rank <N>`, `--amplitudes <0101,1100>`, `--full-state` | The `tensornet` backend: the largest tensor rank a contraction may reach (default and ceiling 30), the basis-state amplitudes to contract (character $k$ is qubit $k$; at most 4096), and the whole state (at most 16 qubits). |
| `--synthesis-epsilon <X>` `[--max-t-count <N>]` | The `logical` backend: synthesise each rotation that is not a multiple of $\pi/4$ into Clifford+T within ε (request field `synthesis`). |
| `--observable <file>` with `--observable-format <F>`, `--observable-qubits <N>` | An operator whose expectation value in the final state is reported. One per command line; a request document holds any number. |

**The tensor-network backend** (`qemicore_sim::tensornet`) contracts a
*unitary* circuit exactly, as a network of gate tensors in a deterministic
greedy order (cheapest change in stored entries, then multiply-adds, then
ids): the amplitudes asked for, the full state, or the expectation value of
each observable through a doubled network with backward light-cone pruning.
Every contraction the request asks for is priced by
`tensornet::plan`/`plan_expectation` before any runs, the peak bytes are
admitted against the memory budget then, and a contraction whose largest
rank would pass `max_rank` is refused. `data.tensornet` reports the
amplitudes, the state and the cost — tensors, steps, largest rank,
multiply-adds, peak bytes — with the price beside it as `planned`. Shots are
refused (a contraction holds no state to sample), and so are measurements,
resets and classically conditioned gates.
It equals the statevector backend to `1e-10` on random 3–12-qubit circuits
and reaches circuits past the statevector ceiling (a 40-qubit GHZ state in
its tests); it does no contraction-order optimisation or slicing, and is
never chosen by `auto`.

**Rotation synthesis on the logical backend.** Without it an off-grid
rotation is refused by name. With `--synthesis-epsilon ε` each `Rz(θ)` —
and `Rx`, `Ry` and `Phase`, routed through `Rz` — is replaced by the
Clifford+T word with the fewest T gates within ε, by exhaustive search over
the Matsumoto–Amano normal form up to `--max-t-count` T gates (default 20,
at most 24; ε at least `1e-9`). The trace then reports
`rotations_synthesised`, each rotation's T count and error, and a
whole-program bound `synthesis_error_bound` = Σε; a rotation no word within
the depth brings within ε is refused by name in `logical.refusal`. The
search reaches only a few `1e-3` in practice: there is no number-theoretic
synthesis.

```sh
qemicore simulate --circuit ghz40.qasm --backend tensornet \
    --amplitudes 0000000000000000000000000000000000000000,1111111111111111111111111111111111111111 \
    --output ghz.json
qemicore simulate --circuit qpe.qasm --backend logical --synthesis-epsilon 1e-2 \
    --output trace.json
```

**`auto` is a rule about the circuit, not about the machine.** Every gate a
named Clifford gate → `stabilizer`, exact at any width a circuit may have
(4096 qubits). Otherwise, a register within the statevector ceiling (30
qubits) → `statevector`. Otherwise refused: the matrix-product backend would
take the circuit, but its answer depends on the bond cap, so it is asked for
by name and never chosen; nor is the tensor-network backend, whose cost
depends on the contraction order. The rule does not read the memory budget; a
statevector that does not fit it fails with `MEM_EXCEEDED` and the figure.
`data.backend` says which simulator held the state and `data.reason` why.

**Shots sample the final state; they do not re-run the circuit.** A circuit
that measures a qubit has collapsed it once, by the seeded draw, and every
shot reads that outcome. To see the distribution of a readout register, leave
it unmeasured (`--no-measure` when compiling) and sample it, as above. Shots
come from a second stream derived from the seed, so no shot reuses a
measurement's draw.

`data` holds `classical_bits` (character $i$ is bit $i$) and, for a register
of 1 to 64 bits, `classical_value` $=\sum_i b_i 2^i$; `samples.counts`, most
frequent first, each with `bits`, `index` and `count`; `expectations`
(`value`, `imaginary`, and what the operator source held); for `mps`,
`truncation` — discarded weight, the error-norm bound, the number of
truncating decompositions, the largest bond, the squared norm of the stored
state (which is **not** renormalised, and which the expectation values are not
divided by), and whether the bounds apply (they are bounds for a unitary
circuit only); for `logical`, the resource trace.

For the command above the most frequent readouts are $m = 12$ (1050 of 2000)
and $m = 11$ (542): the exact energy, $-1.1373\,E_h$, sits at $m = 11.58$, and
the two decode to $-1.178$ and $-1.080\,E_h$, one step of the six-bit register
apart. `tests/tests/quantum_end_to_end.rs` holds the same chain to the closed
form of minimal-basis H₂ and to exact diagonalisation by `qemicore-ops`, over
the qubitization walk and over a product formula.

#### Worked samples on the statevector backend

*Added 2026-11-21.* Two small circuits with the files that go in and the
`data` that comes out, run with the binary of that day. The outputs are
copied from the result documents and abridged where marked: `identity` (the
resolved request, each file replaced by its digest), the members that are
`null` on this backend (`truncation`, `logical`) and the `null` members of an
operator summary are left out.

**A three-qubit GHZ state: shots and an expectation value.** The circuit,
`ghz.qasm`:

```
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
h q[0];
cx q[0], q[1];
cx q[1], q[2];
```

The observable $Z_0Z_1 + \tfrac12 X_0X_1X_2$ as OpenFermion qubit-operator
text, `zz.txt` (the text does not say how wide its register is, so the
command does):

```
1.0 [Z0 Z1] +
0.5 [X0 X1 X2]
```

```sh
qemicore simulate --circuit ghz.qasm --backend statevector --shots 1000 --seed 7 \
    --observable zz.txt --observable-format openfermion_qubit --observable-qubits 3 \
    --output ghz.json
```

`ghz.json`, exit code 0:

```json
{
  "schema": "qemicore.quantum-result/1",
  "version": "0.1.0",
  "content_hash": "6f0de05b2b4e0f583341583eb7130a849fbba2c8bef4d05fc22c6136dbdf5c61",
  "status": "ok",
  "data": {
    "verb": "simulate",
    "requested": "statevector",
    "backend": "statevector",
    "reason": "asked for by name",
    "qubits": 3,
    "clbits": 0,
    "instructions": 3,
    "seed": 7,
    "classical_bits": "",
    "classical_value": null,
    "measurements": 0,
    "resets": 0,
    "samples": {
      "shots": 1000,
      "qubits": [0, 1, 2],
      "counts": [
        {"bits": "111", "index": 7, "count": 539},
        {"bits": "000", "index": 0, "count": 461}
      ]
    },
    "expectations": [
      {
        "name": "zz.txt",
        "operator": {"format": "openfermion_qubit", "qubits": 3, "terms": 2,
                     "one_norm": 1.5, "identity_coefficient": 0.0},
        "value": 1.5000000000000004,
        "imaginary": 0.0
      }
    ]
  },
  "error_code": null,
  "error": null
}
```

Only `000` and `111` are drawn, 461 and 539 of 1000 (the expected count is
500 with a standard deviation of 15.8). The state is an eigenstate of both
strings with eigenvalue $+1$, so the expectation value is $1 + \tfrac12$; the
`4e-16` is rounding and is not removed. The same seed gives the same counts
on every machine and at every thread count. In `bits`, character $k$ is the
$k$-th qubit of `samples.qubits`, and `index` is $\sum_k b_k 2^k$. With
`--backend auto` this circuit goes to the stabilizer simulator instead, every
gate being a named Clifford gate; the counts are then drawn by that backend's
own sampler and are not these (508 and 492 at the same seed).

The same request as a document, for `--request` or the library
(`qemicore::workflow::quantum::execute_json`); a file's text goes in whole,
and the result has the same `content_hash` as the one above:

```json
{
  "schema": "qemicore.quantum-request/1",
  "task": {
    "verb": "simulate",
    "backend": "statevector",
    "circuit": {"format": "qasm3",
                "text": "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[3] q;\nh q[0];\ncx q[0], q[1];\ncx q[1], q[2];\n"},
    "seed": 7,
    "shots": 1000,
    "observables": [
      {"name": "zz.txt",
       "operator": {"format": "openfermion_qubit", "qubits": 3,
                    "text": "1.0 [Z0 Z1] +\n0.5 [X0 X1 X2]\n"}}
    ]
  }
}
```

**Teleportation: mid-circuit measurement and feed-forward.** Qubit 0 is put
in $R_y(1)\lvert 0\rangle$, qubits 1 and 2 share a Bell pair, and the two
measured bits condition the corrections on qubit 2. `teleport.qasm`:

```
OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[2] c;
ry(1.0) q[0];
h q[1];
cx q[1], q[2];
cx q[0], q[1];
h q[0];
c[0] = measure q[0];
c[1] = measure q[1];
if (c[1]) x q[2];
if (c[0]) z q[2];
```

and `z2.txt`:

```
1.0 [Z2]
```

```sh
qemicore simulate --circuit teleport.qasm --backend statevector --seed 3 \
    --shots 2000 --sample-qubits 2 \
    --observable z2.txt --observable-format openfermion_qubit --observable-qubits 3 \
    --output teleport.json
```

`data` of `teleport.json`, abridged as above:

```json
{
  "verb": "simulate",
  "requested": "statevector",
  "backend": "statevector",
  "reason": "asked for by name",
  "qubits": 3,
  "clbits": 2,
  "instructions": 9,
  "seed": 3,
  "classical_bits": "10",
  "classical_value": 1,
  "measurements": 2,
  "resets": 0,
  "samples": {
    "shots": 2000,
    "qubits": [2],
    "counts": [
      {"bits": "0", "index": 0, "count": 1538},
      {"bits": "1", "index": 1, "count": 462}
    ]
  },
  "expectations": [
    {
      "name": "z2.txt",
      "operator": {"format": "openfermion_qubit", "qubits": 3, "terms": 1,
                   "one_norm": 1.0, "identity_coefficient": 0.0},
      "value": 0.5403023058681401,
      "imaginary": 0.0
    }
  ]
}
```

With seed 3 the measurements read $c_0 = 1$, $c_1 = 0$ (`classical_bits` is
`"10"`, character $i$ being bit $i$), so the `z` correction ran and the `x`
did not. Qubit 2 then holds the state qubit 0 started in:
$\langle Z_2\rangle = \cos 1 = 0.5403023058681398$, reproduced to `3e-16`,
and 1538 of 2000 shots read `0` against an expected
$2000\cos^2\tfrac12 = 1540.3$. Another seed takes another branch of the two
measurements and arrives at the same $\langle Z_2\rangle$; the shots sample
the one collapsed final state and do not re-run the circuit, as stated above.

### `qemicore convert` — interchange

```sh
qemicore convert --from gaussian_input --input water.gjf --output job.json \
    --write job-only.json --accept-unmapped
```

| `--from` | `--to` | Notes |
|---|---|---|
| `qasm3` | `qir` | The one target; `--to` may be left out. |
| `qir` | `qasm3` | Base profile only. |
| `fcidump`, `openfermion_fermion` | `openfermion_qubit` \| `qiskit_labels` | Jordan–Wigner. `--no-core-energy` for a dump; `--qubits` for operator text. |
| `openfermion_qubit` | `qiskit_labels` | and the reverse. Labels are little-endian: the rightmost letter is qubit 0. `data.convention` states it. |
| `gaussian_input`, `orca_input`, `pyscf_input` | `foreign_job` \| `jobspec` | `foreign_job`, the default: the neutral structure of `qemicore_interop::chem`. `jobspec`: a native job, below. |
| `gaussian_log`, `orca_log` | `log_record` | Energies in hartree, coordinates in bohr. |
| `vasprun`, `outcar`, `chgcar`, `qe_xml` | `record` | VASP `vasprun.xml`, `OUTCAR`, `CHGCAR`; Quantum ESPRESSO `data-file-schema.xml`. |
| `wannier90_win`, `wannier90_eig`, `wannier90_mmn`, `wannier90_amn`, `wannier90_hr` | `record` | The five Wannier90 files. |
| `tight_binding` | `wannier90_hr` | The model a downfold job writes with `run --model` (`qemicore.tight-binding/1`), as `_hr.dat` in electronvolts. |

`--write <file>` puts the converted text — or, for a deck, a log or a
plane-wave file, the job or the record as JSON — in a file of its own.
`--qir-version 1|2` chooses the spelling of a QIR export (typed pointers, the
default, or opaque ones) on `convert`, `circuit` and `prepare`; it is written
into the resolved request when QIR is exported and refused when it is not.

**To `foreign_job`, a deck is not turned into a job this engine runs.** `data.job` carries the
deck's method and basis *in the deck's own names*, lower-cased, with the
program beside them, because the same name is not the same method in every
program. Everything the reader did not understand is in `data.job.unmapped`,
verbatim. A deck with a non-empty list describes a different calculation from
its translation, so without `--accept-unmapped` the command exits 3
(`UNSUPPORTED`) with the translation and the list in the result and writes no
`--write` file. For the Gaussian fixture of `qemicore-interop`
(`#P B3LYP/6-31G(d) Opt Freq SCF=Tight EmpiricalDispersion=GD3BJ`) the list is
`["SCF=Tight", "EmpiricalDispersion=GD3BJ"]`.

**To `jobspec`, it is — where the names mean the same thing.**

```sh
qemicore convert --from gaussian_input --to jobspec --input water.gjf \
    --output translate.json --write water.job.json
qemicore run -r water.job.json -o water.out.json
```

The deck goes through `qemicore_interop::chem::translate`, and `data.translation`
is its report in five lists: `mapped` (a keyword and the field it became),
`ignored` (a keyword that changes no number, with the reason), `defaults` (a
default of the deck's program written into the job, such as the frozen core of
a correlated method), `differences` (where the two programs differ and the job
has no field to close the gap: grid, convergence, density fitting, pure
against Cartesian `d` functions) and `blocking`. `data.jobspec` — and the
`--write` file — is there exactly when `blocking` is empty. A blocking keyword
fails the request (exit 3) with the translator's refusal and the report beside
it, **and `--accept-unmapped` does not change that**: a job that left the
keyword out would be a different calculation. A name is translated only where
it names the same thing: Gaussian's `B3LYP` is refused because it uses VWN
functional III where the native `B3LYP` uses VWN5, and ORCA's `B3LYP` is
translated because it uses VWN5. `# HF/STO-3G` on water gives the job
`{"method": "HF", "basis": "STO-3G"}` with the geometry in ångström, which the
planner accepts and `run` executes (`tests/tests/quantum_convert_extensions.rs`,
`cli/qemicore-cli/tests/convert_translate.rs`). The tables were held to the
programs' manuals; no deck was run in its own program for comparison.

**Plane-wave and Wannier files** are read by `qemicore_interop::materials`
into `data.record`: the reader's structure member for member, under the
reader's member names — `final_step.energies_ev`, `cell_bohr`,
`hoppings_ev[r][m·n_w + n]` as `[re, im]` — with `file` naming the format. A
`CHGCAR` record also carries `lattice_angstrom`, `cell_volume_angstrom3` and
`electrons`, which the reader defines. A record is admitted against the
memory budget at eight times its source. The readers were written from the
formats' documentation and are tested on hand-written fixtures.

The deck and log readers were written from the programs' documented formats
and are tested on hand-written fixtures, not on a corpus of real files; the
QIR writer was not validated against a QIR toolchain. `qemicore capabilities`
says so under `quantum.convert`, where the ceilings of every construction,
backend and format are listed from the constants that enforce them.

### State specifications

`prepare`, `estimate` and `solve` — and `circuit --initial-state` — take a
*state specification*: a state of the dump's own $(N_\alpha, N_\beta)$ sector,
named by how it is obtained. It is resolved by one function
(`quantum::prepare::build_state`), so the same specification is the same state
in every command, and it is a function of the Hamiltonian and the
specification alone (the DMRG seed is a field of the specification).

| `--state` | Request | The state |
|---|---|---|
| `hf` | `{"kind": "hf"}` | The determinant filling the lowest α and β orbitals **of the dump's order**. It is the Hartree–Fock state only if the dump is in canonical, energy-ordered orbitals; `state.reference.fock` reports the closed-shell Fock matrix's largest off-diagonal element and whether the occupied orbitals lie below the virtual ones, and does not assume either. |
| `mp2` `[--max-determinants N]` | `{"kind": "mp2", "max_determinants"}` | The first-order state on that determinant, $\lvert\Phi\rangle + \sum t_{ij}^{ab}\,a_a^\dagger a_b^\dagger a_j a_i\lvert\Phi\rangle$ with $T_{ij}^{ab} = (ia\vert jb)/(\varepsilon_i+\varepsilon_j-\varepsilon_a-\varepsilon_b)$, cut to its leading determinants. **Refused** (`UNSUPPORTED`) unless the dump is a closed shell whose Fock matrix is diagonal to $10^{-6}\,E_h$ (`CANONICAL_TOLERANCE`) with the aufbau determinant as reference; the refusal says which condition failed. |
| `ci --source casci` \| `--source sci --epsilon1 E [--epsilon2 E]` | `{"kind": "ci", "source": {…}, "max_determinants"}` | The leading determinants of a classical CI vector: the ground vector of the whole sector by `qemicore_corr::casci` (at most 4096 determinants in the sector), or the variational vector of a heat-bath selected CI by `qemicore_corr::sci`. `state.cut` reports the kept and dropped weight; `state.source` the solver's own energy *before* the cut. |
| `mps` `[--max-bond N] [--cutoff X] [--sweeps N] [--energy-tolerance X] [--ordering 0,2,1,3] [--state-seed N]` | `{"kind": "mps", …}` | The matrix-product state of the native two-site DMRG of `qemicore_stateprep::dmrg` (at most 12 orbitals, bond dimension at most 256; default 64). `state.source.sweeps` is the sweep history with the discarded weight of every sweep. `converged` means the sweep energy stopped changing; it is not a certificate of the ground state. |
| `determinants --determinants 1100:0.8,0011:-0.6` | `{"kind": "determinants", "terms": [{"bits", "coefficient"}]}` | A list the caller supplies, taken as given: it must lie in the sector and be normalised, and is refused — never rescaled — otherwise. |
| `--state-file <state.json>` | the file's contents | A specification written by `prepare --write-state`, or by hand. |

A determinant is written as a string of `0` and `1` in which character $j$ is
spin orbital $j$ (spin orbital $2p$ is α of orbital $p$, $2p+1$ its β) — the
spelling of `--initial-basis` — and as the integer $\sum_j b_j 2^j$.
`max_determinants` defaults to 4096, the most
`qemicore_stateprep::sum_of_slaters` prepares, and is refused above it. `qemicore capabilities` lists every kind of state, estimator and solver
method with the ceilings it enforces, each read from the constant of the
crate that enforces it, under `quantum.states`, `quantum.prepare`,
`quantum.estimate` and `quantum.solve`.

Every command reports the state the same way, under `state`: `energy`
$=\langle\psi\vert H\vert\psi\rangle$ **of the state as returned**, after any
cut (with the dump's core energy unless `--no-core-energy`); `variance`;
`reference`; `source`; `cut`; and, for an expansion, `determinants`, heaviest
first.

### `qemicore prepare` — an initial state

```sh
qemicore prepare --hamiltonian h2.fcidump --state ci --source casci \
    --max-determinants 2 --overlap --qasm prep.qasm --write-state state.json \
    --output prepare.json
```

| Flag | Meaning |
|---|---|
| `--hamiltonian <file>` | An FCIDUMP; nothing else states orbitals, electrons and a spin sector. `--no-core-energy` leaves the core energy out of every energy. |
| `--state …` \| `--state-file <f>` | The state, as above. |
| `--overlap` | The overlap analysis of `qemicore_stateprep::overlap`, passed through field for field. `--confidence <c>` (default 0.95) for the repetition count; `--no-exact` skips the diagonalisation of the sector; `--ground-lower-bound`, `--excited-lower-bound`, `--ground-estimate`, `--gap-estimate` supply spectral information. |
| `--circuit`, `--qasm <file>`, `--qir <file>` | Lower the preparation — `sum_of_slaters` for an expansion, `mps_prep` for a matrix-product state — and report its registers and gate counts; the file flags also write it and imply `--circuit`. |
| `--entropies` | For `mps` only: occupation probabilities, one- and two-orbital entropies (natural logarithm), mutual information, natural occupations. |
| `--write-state <file>` | Write the resolved specification, every default written in, for the next command. |

**Every overlap figure carries its kind.** `state.overlap` holds the exact
norm, energy and variance; `exact` — the sector's ground and first excited
energy and $\lvert\langle\psi_0\vert\psi\rangle\rvert^2$, when the sector is
within 16 384 determinants; `eckart_bound` and `variance_bound`, each
`{"value", "kind": "lower_bound"}`, when the request supplies the spectral
bounds they need (they are theorems *given that the inputs are lower bounds*,
which is not checked); `estimate`, `kind: estimate`, from an estimated ground
energy and gap; and `qpe` — the success probability the best figure gives,
that figure's kind, $1/p$ and
$\lceil \ln(1-c)/\ln(1-p)\rceil$ repetitions for confidence $c$. The counts
are for ideal phase estimation; leakage from a finite phase register is not
modelled.

For the command above, on the H₂ fixture: the CAS vector has four
determinants of which the two open-shell ones carry no weight, so the cut to
two drops nothing (`cut.dropped_weight = 0`); the state is
$0.99362\,\lvert 1100\rangle - 0.11274\,\lvert 0011\rangle$ at
$-1.137285\,E_h$ with zero variance, `overlap.exact.overlap` is 1 and one
repetition suffices. The circuit has six qubits — `system` 0–3, `index` 4,
`flag` 5, both ancillas returned to $\lvert 0\rangle$ — and 16 gates: one
rotation, two Toffolis, seven two-qubit gates. `--state hf` on the same dump
gives $-1.116714\,E_h$, variance $0.03287\,E_h^2$, and an exact overlap of
0.98729.

The circuit of a matrix-product state prepares the register of the state's
*site order* (`circuit.ordering`). With `--ordering` that is not the register
the Hamiltonian is mapped on; `estimate` and `solve` are unaffected — they
read the state's amplitudes in the dump's orbital labels — and
`circuit --initial-state` refuses it.

### `qemicore estimate` — density matrices and properties

```sh
qemicore estimate --hamiltonian h2.fcidump --state-file state.json \
    --estimator grouped-pauli --shots 40000 --seed 7 --two-body \
    --epsilon 0.01 --delta 0.05 --output estimate.json
```

| Flag | Meaning |
|---|---|
| `--estimator <E>` | `exact` (default): exact expectation values, every standard error zero. `grouped-pauli` (`--shots`, `--commutation qwc\|commuting`, `--allocation uniform\|weight-proportional`). `pauli-shadows`, `fermionic-shadows` (`--snapshots`, `--batches`). |
| `--seed <N>` | Seed of the measurement streams (default 0). Part of the id. |
| `--two-body` | Also estimate the spin-summed spatial two-particle matrix. |
| `--epsilon <ε> --delta <δ>` | Cost a precision target: state preparations for *every* reported figure to be within ε at once with probability $1-\delta$. Refused with `exact`. |
| `--properties <operators.json>` | The property readout: the operator file a job wrote with `run --operators` beside the FCIDUMP. With `--select <a,b,…>` (some of its properties, in that order), `--covariance` (the covariance of every pair), `--target <name>=<ε>` (repeatable: cost a precision in the property's own units), `--property-delta <δ>` (default 0.05) and `--orbital-hash <hex>`. Not with `pauli-shadows`. |
| `--force-cost <force.json>` | The force-cost sub-task: the file is the request's `force_cost` object — `components` (one `{"one_body": [[…]], "two_body": […]}` of derivative integrals per force component), `epsilon`, `delta`, `estimator`, `basis`. |

`data` holds `one_rdm` — `alpha`, `beta` and a standard error per element,
with `alpha[p·m + q]` $=\langle a^\dagger_{q\alpha} a_{p\alpha}\rangle$ (the
layout of `qemicore_estim::readout`, which is that of
`qemicore_corr::casci::OneParticleDensity`; note the transposition) — and,
with `--two-body`, `two_rdm.values[((p·m + q)·m + r)·m + s]`
$=\sum_{\sigma\tau}\langle a^\dagger_{p\sigma} a^\dagger_{r\tau} a_{s\tau}
a_{q\sigma}\rangle$ with `errors`; then `particles`, `sz`, `s_squared` and
`energy`, each `{"value", "standard_error"}`.

**The energy is estimated as its own observable**, and so are $N$, $S_z$ and
$S^2$. A property contracted from estimated matrix elements has no error bar —
the elements share shots and their covariance is not kept — so none is
reported for a sampled estimator. The exact estimator, whose matrices carry
no error, also reports `exact.contracted_energy` and the necessary
N-representability conditions (`exact.checks`).

**Size rule.** The register is at most 16 qubits
(`qemicore_estim::rdm::MAX_SPIN_ORBITALS`: eight spatial orbitals). The
two-particle matrix is then at most $8^4 = 4096$ values with as many errors,
and is reported whole whenever it is asked for; there is no second threshold.

`sampling` says what was spent (`settings` — the groups of a grouped
estimator, the distinct random bases of a shadow estimator — and `shots`).
`account` is the cost of the target: a list of counts, each with its `rule`
and its `basis`, `bound` (Hoeffding for grouped Pauli; median-of-means and
Bernstein for shadows — finite-sample inequalities that hold for any state) or
`estimate` (the central limit theorem with the variances **measured in the
same run**). The two are never merged.

For the command above (the state of the `prepare` example): 21 observables in
19 qubit-wise groups; `energy` $=-1.13370 \pm 0.00300\,E_h$ against the exact
$-1.13729$; `particles` $=2$ and `sz` $=0$ with standard error exactly zero,
because a number-conserving state has no variance in the computational basis;
`one_rdm.alpha[0]` $=0.98771 \pm 0.00080$ against $0.98729$. The target of
$0.01$ at $\delta = 0.05$ costs 2 525 039 preparations by the bound and
501 350 by the estimate.

A force cost that `qemicore_estim::force_cost` refuses — `estimator:
number_conserving_shadows` (no constant is held for its bound), or `basis:
estimate` with `fermionic_shadows` — **fails the request** (exit 3): the
refusal is in `data.force_cost.refusal`, verbatim, beside the matrices that
were estimated. A count that is given carries `basis`, the `rule` that
produced it and `excluded`: it is the sampling cost of the Hellmann–Feynman
term alone.

#### Property readout

**Property readout.** A charge or a dipole component contracted from the
estimated matrix above would have no error bar, so it is taken the other way:
the classical job writes the property as an operator over the active orbitals
(`run --operators`), and `--properties` estimates each as one observable with
`qemicore_estim::property`.

```sh
qemicore run -r casscf.json -o casscf.out.json --fcidump h.fcidump --operators ops.json
qemicore prepare --hamiltonian h.fcidump --state ci --source casci \
    --write-state state.json --output prepare.json
qemicore estimate --hamiltonian h.fcidump --state-file state.json \
    --properties ops.json --select dipole_z,mulliken_charge_0 --covariance \
    --target dipole_z=0.01 --estimator grouped-pauli --shots 20000 --seed 5 \
    --output sampled.json
```

Before anything is measured the file is held against the request's FCIDUMP —
its orbital count and sector against `NORB`, `NELEC` and `MS2`, and the
FCIDUMP hash it recorded against the hash of that text — and refused
(`INVALID_INPUT`, exit 2) on any mismatch, or if it records no hash: operators
written in other orbitals give a plausible wrong number. `data.properties`
then holds, per property, `name`, `units`, `value`, `standard_error`,
`constant` (the frozen core and the nuclei, from the file), `frozen_core`,
`measured`, `estimator`, `shots`, and `account` when the property has a
target; `covariance` when asked of a sampled estimator; `joint_account` for
more than one target; and the file's `orbital_hash` and `fcidump_hash`. The
readout is a measurement run of its own with the request's seed, and its
state preparations are counted apart from those of the matrices. The
estimators are `exact`, `grouped-pauli` and `fermionic-shadows`;
`pauli-shadows` is refused by name (`UNSUPPORTED`, exit 3).

For water/STO-3G CASSCF(4,4) (total energy $-75.008637\,E_h$): the exact
readout gives `dipole_z` $=0.647415\ e\,a_0$ (constant $2.166496$),
`mulliken_charge_0` $=-0.344157\,e$ and `lowdin_charge_0` $=-0.234715\,e$ on
the oxygen, and `electrons` $=10$. The command above gives `dipole_z`
$=0.6458 \pm 0.0180$ and `mulliken_charge_0` $=-0.3458 \pm 0.0197$ from 20 000
preparations in 8 settings, with covariance $-3.49\times10^{-4}$; the target
of $0.01$ on `dipole_z` costs 1 256 516 preparations by the grouped bound
and 280 202 by the grouped estimate.

Every estimator runs on the simulated statevector. There is no hardware
backend.

#### The energy readout: `estimate.energy` and `--energy-readout`

*Added 2026-11-17. Libraries: `qemicore_estim::{coefficient_splitting,
purification, bootstrap}`; job layer:
`crates/qemicore-workflow/src/quantum/energy_readout.rs`; tests:
`tests/tests/energy_readout_jobs.rs`. A fourth scheme, `basis_rotation`
(fragments on the particle-number-sector simulator), was removed on
2026-11-18 as dominated by `grouped`: its variance was larger on every system
tried (H4: `1.50` against `1.02`) and no circuit of its rotations existed. A
request that names it is refused.*

The estimate verb measures the matrices and the scalars together. The `energy`
object of an estimate request asks for the energy alone from **a measurement
run of its own**, seeded with the request's seed, its shots counted apart. On
the command line `--energy-readout <energy.json>` reads that object from a file.

```json
{"scheme": {"kind": "coefficient_splitting", "commutation": "commuting",
            "proxy": {"kind": "hf"}},
 "shots": 20000,
 "bootstrap": {"replicas": 200, "level": 0.95}}
```

| `scheme.kind` | What it measures | Members (defaults) |
|---|---|---|
| `grouped` | the Hamiltonian as one grouped observable, weight-proportional shots | `commutation` (`qwc`) |
| `coefficient_splitting` | overlapping groups; the coefficient of a shared string divided among them, shares and shot fractions optimised for a proxy state | `commutation`, `overlap` (`"earlier"`; `"none"` is the partition), `regularisation` (`0.01`), `max_sweeps` (`1000`), `tolerance` (`1e-7`), **`proxy` (required)** |
| `purified_rdm` | the spin-orbital two-particle matrix by grouped strings, projected onto the two-positivity (DQG) conditions, energy contracted from it | `commutation`, `max_iterations` (`500`), `tolerance` (`1e-6`) |

Inside the block every default is written in on resolution, so a default
spelled out and a default left out are one content hash; a request without the
block is the request it was.

- **The proxy is never assumed.** The split estimate is unbiased whatever the
  proxy, but its variance is not: a poor proxy can lose to the plain grouping.
  The request must name a state specification (`{"kind": "hf"}`, a CI
  expansion, …). `energy_readout.splitting` reports the variance factor
  $N\,\mathrm{Var}$ of the split and of the partition on the regularised proxy
  **and on the measured state**, so a loss is visible.
- **Purification is off unless named**, and its energy carries no standard
  error. It is biased (too high on average for a ground state). **Measured in
  the library under shot noise: 15 to 19 per cent closer to the exact energy
  than the raw contraction on H2, and 3.3 times further on H4.** The raw
  contraction is reported beside it.
- **The bootstrap** (`bootstrap = {replicas, level}`, defaults 200 and 0.95;
  `null` is none) resamples each measurement setting's counted outcomes and
  recomputes the scheme's statistic. Both the percentile and the basic
  interval are reported; `headline` names which one `interval` repeats:
  `"percentile"` for the linear schemes and **`"basic"` for the purified
  energy**, whose percentile interval lies on one side of the truth and
  covered the exact energy in none of the library's experiments. The basic
  interval still undercovers.

The result member `energy_readout`: `scheme`, `value`, `standard_error`
(absent for `purified_rdm`), `shots`, `settings`, `shots_per_setting`, `seed`,
and the scheme's record (`splitting` or `purification`) and
`bootstrap`. Sampling, purification and the bootstrap are bitwise independent
of the thread count.

Refusals carry the member under the `quantum.` prefix
(`quantum.estimate.energy.shots`, `.scheme.regularisation`, `.scheme.overlap`,
`.scheme.tolerance`, `.bootstrap.replicas`,
`.bootstrap.level`); a `coefficient_splitting` scheme without `proxy` is not a
request. The readout is wired on the `estimate` verb; the `solve` verb does not
take it.

**Measured (library):** on LiH with fully commuting groups the variance factor
falls from `0.882` to `0.232` **only with the exact state as proxy and 2000
sweeps** (`0.275` at the defaults); plain basis-rotation fragments were *worse*
than the existing grouping (H4: `1.50` against `1.02`), which is why that
scheme was removed; purification as above.

### `qemicore solve` — the ground energy, with the classical default

```sh
qemicore solve --hamiltonian h2.fcidump --state hf \
    --method robust-phase-estimation --precision 0.001 --overlap-floor 0.9 \
    --sampling guaranteed --seed 3 --output solve.json
```

| Flag | Meaning |
|---|---|
| `--hamiltonian <file>` | An FCIDUMP (Jordan–Wigner), or operator text with `--format` and `--qubits` as `circuit` takes it. |
| `--state …` \| `--state-file <f>` \| `--initial-basis <0101>` \| `--initial-amplitudes <a,b,…>` | The initial state: a state specification (FCIDUMP only), a basis state, or real amplitudes. Exactly one. |
| `--method <M>` | `krylov` (`--basis real-time\|chebyshev`, `--dimension`, `--step` — the evolution time of one application, required for real time — `--threshold`); `statistical-phase-estimation`, `robust-phase-estimation` (`--precision`, `--failure-probability`); `gaussian-filter` (also `--width`); `qcels` (`--precision`, `--points`, `--depth-constant`); `odmd` (`--snapshots`, `--embedding`, `--time-step`, `--threshold`, `--signal complex\|real`); `subspace-expansion` (`--spin-flip`, `--diagonal`, `--doubles` for the pool, `--threshold`, `--commutation`, `--allocation`); `sample-based-diagonalisation`, or `sqd` (`--samples-per-batch`, `--batches`, `--iterations`, `--spin-symmetrise`\|`--no-spin-symmetrise`, `--max-space` for the largest space a batch may diagonalise (request field `max_determinants`), `--counts <file>`; FCIDUMP only). |
| `--selection product\|determinants` | For `sample-based-diagonalisation` (`method.selection`): `product` (default) diagonalises each batch in the product of the distinct α and β strings it drew; `determinants` in exactly the determinants drawn, with their spin partners under spin symmetrisation. The default spelled out is the request without the member. |
| `--sampler state\|counts\|time-evolution\|imported` | Where the samples come from (`method.sampler`). Left out, it is read from the input given: `--sampling <N>` (state), `--counts`, a time-evolution flag below, or `--counts-file`. Two inputs are refused by field. |
| `--krylov-dimension <d>`, `--evolution-time-step <Δt>`, `--shots-per-state <N>`, `--evolution-tolerance <ε>` | The time-evolution sampler (`method.time_evolution = {krylov_dimension, time_step, shots_per_state, tolerance}`; defaults 8, π over the width of the spectral enclosure, 1000, 1e-10): samples of `exp(−i k Δt H)` of the `--initial-basis` determinant, `k = 0 … d − 1`, pooled. See below for what it is and is not. |
| `--counts-file <file>` | A `qemicore.sqd-counts/1` document (`method.counts_file = {"text": …}`): `schema`, `qubits`, `bit_order` (`qubit_0_last`, Qiskit's, or `qubit_0_first`), `spin_orbitals` (`interleaved`, this workspace's, or `alpha_then_beta`, ffsim's and qiskit-addon-sqd's), optional `source`, and `counts` from a bitstring or `0x…` key to shots. Both declarations are required: a wrong guess at either is a plausible energy from the wrong space. |
| `--diagnostics`, `--no-classical-comparison`, `--reference none\|casci` | What the samples were worth (`method.diagnostics = {enabled, classical_comparison, reference}`), in `data.detail.diagnostics`. |
| `--counts <file>` | For `sample-based-diagonalisation`: measured outcomes instead of shots drawn here — a `qemicore simulate` result whose `--sample-qubits` were `0, 1, …` in order, or a JSON list of `{"bits", "count"}` with character `j` for qubit `j` (request field `method.counts`). Without it, `--sampling <N>` draws `N` shots of the initial state. |
| `--unitary exact\|trotter\|walk` | How the base unitary is realised. `exact` is the exact-evolution **oracle** of `qemicore_estim::hadamard_test` — no circuit; it needs the spectrum: the whole one up to 10 qubits, and above them the spectrum of the particle-number sector the initial state lies in, up to 5000 states, when the Hamiltonian conserves that sector (see [the sector spectrum](#the-exact-oracle-above-ten-qubits-the-sector-spectrum)). `trotter` (`--order`, `--steps`) and `walk` are circuits, every gate of which is applied to the simulated state. Default `exact`; `walk` for, and only for, the Chebyshev basis; none for a subspace expansion or a sample-based diagonalisation. |
| `--qasm <file>`, `--qir <file>` `[--qir-version 1\|2]` | *Added 2026-11-21.* Write the method's circuit (request field `export`; `data.circuit` on the result): the Hadamard test of one application of the base unitary at the evolution time the method chose, real quadrature, ancilla measured into one classical bit, without the preparation of the initial state. With `--unitary trotter` or `walk` only: `exact` is an oracle with no circuit, and `subspace-expansion` and `sample-based-diagonalisation` apply no unitary, so both are refused by field. A method's deeper circuits repeat the controlled block, `solution.cost.max_depth` times in the deepest. |
| `--sampling analytic\|guaranteed\|<N>` | `analytic` (default): expectation values read off the state. `guaranteed`: the number of shots the method's own bound asks for. `<N>`: a fixed count (`{"fixed": N}` in a request). Krylov and subspace expansion state no bound, and refuse `guaranteed`. QCELS and ODMD refuse it too (`UNSUPPORTED`): their published sample conditions carry no constants, and the request is not run at another count. A sample-based diagonalisation takes `<N>` shots of the state, or none at all when `--counts` gives them. |
| `--overlap-floor <η>`, `--gap <Δ>`, `--prior-energy <E> --prior-radius <r>` | **The caller's assumptions** (`assumptions.overlap`, `.gap`, `.prior`). The phase estimations and QCELS read the overlap floor; the Gaussian filter reads all three; Krylov, ODMD and subspace expansion read none. A method's missing assumption and an assumption no method reads are both refused. |

`data` is laid out with the quantum solver beside the classical
default: `solution` — `energy`; `error` with `assurance` (`bound`: a
finite-sample inequality under the stated assumptions; `estimate`: a
first-order or central-limit figure; `heuristic`: no error statement) and
`failure_probability`; `cost` (`max_depth`, the controlled applications of the
unitary in the deepest circuit, `max_evolution_time`, `circuits`,
`repetitions`, `total_evolution_time`); `overlap`, the assumption the
statement needs; `trotter`, the product-formula error **as an entry of its
own** — the measured distance of the lowered step from exact evolution, and
that distance as an energy — never folded into `error`. Then `assumptions`,
the caller's, repeated with `checked: false`; `classical`, exact
diagonalisation when the register is within 10 qubits, or of the state's
sector for an oracle request above them — `dimension`, `lowest_eigenvalue`
(of the matrix that was diagonalised: the sector's, for a sector),
`ground_energy` (the lowest level the state has weight on) and `overlap`, the
weight that is actually there, which is the success probability textbook
phase estimation would have from the same state; and `detail`, what the
method reports beyond the common shape — the designed parameters of a phase
estimation, or for the subspace methods every Ritz value and the
`regularisation` report (every overlap eigenvalue, those dropped, the
condition numbers, and the lowest energy at every truncation rank). A
subspace expansion's `detail.energies` are the ground state and the excited
states its pool reaches, with `excitation_energies`.

#### The opening command, worked

For the command above: `energy` $=-1.137231\,E_h$ with `error`
$6.14\times10^{-4}$, `assurance: bound`, `failure_probability: 0.01`, given
an overlap of at least 0.9; twelve generations of 74 shots per quadrature,
1776 repetitions in 24 circuits, the deepest applying the unitary 2048 times
(`max_evolution_time` 1706, `total_evolution_time` $5.05\times10^{5}$ in
$E_h^{-1}$). Beside it, `classical.ground_energy` $=-1.137285$ and
`classical.overlap` $=0.98729$: the estimate is $5.4\times10^{-5}\,E_h$ from
the exact energy, and the assumed floor of 0.9 was true. With `--method
krylov --dimension 3 --step 0.7` and analytic sampling the same command gives
$-1.1372852150654729$, `assurance: heuristic`, and a `regularisation` report
that kept two of three overlap eigenvalues ($2.98$, $0.0235$; dropped
$8\times10^{-17}$).

#### The exact oracle above ten qubits: the sector spectrum

*Added 2026-12-03. Library: `qemicore_estim::exact::Spectrum::in_sector`,
`solver::System::with_sector_spectrum`; tests:
`crates/qemicore-estim/tests/hadamard_test.rs`.*

The oracle applies `e^{-iHt}` by diagonalisation, and the whole matrix of a
register stops at 10 qubits (1024 states). A fermion Hamiltonian conserves
`N_α` and `N_β`, and a state specification lies in one such sector, so the
oracle needs the block of that sector alone: 400 determinants for six
electrons in six orbitals where the register has 4096 states, 4900 for eight
in eight where it has 65 536. A `solve` request on more than 10 qubits whose
unitary is `exact` — by name or by a method's default — is therefore given
the sector's spectrum when

- every basis state the initial state has an amplitude on carries the same
  number of set qubits of even index and of odd index (`N_α`, `N_β` in the
  Jordan–Wigner layout; a basis state, a state specification);
- the sector has at most 5000 states (`exact::MAX_SECTOR_DIMENSION`); and
- the Hamiltonian's action on every basis state of the sector stays in it
  (a column that carries more than `1e-10` of its largest element out is
  refused: an operator text that is not a fermion operator of this layout).

Otherwise the request is refused as it was, by the oracle, naming both
ceilings. `classical` is then the sector's: `dimension` is the sector's and
`lowest_eigenvalue` is the lowest level **of the sector**, which is the
lowest level of the operator only if no other electron count undercuts it.
A request within 10 qubits is diagonalised whole as before, and a request
above them that asks for `trotter` or `walk`, or for a method that applies no
unitary, is built without any spectrum as before: no result that existed
moves. Measured (N₂ in 6-31G, CASSCF dumps, 12 threads): robust phase
estimation and a three-vector Krylov space on 12 qubits take 0.07 s each
(refused before); on 16 qubits 52 s and 0.93 GB, all of it the
diagonalisation of the 4900-state block, and `classical.ground_energy` is
the CASSCF energy of the job that wrote the dump to `1e-14` Eh.

#### QCELS and ODMD

**QCELS** (`method.kind = "qcels"`, alias
`quantum_complex_exponential_least_squares`; `qemicore_estim::qcels`, Ding and
Lin 2023) fits one complex exponential to the Hadamard-test signal on a
schedule of doubling time steps, for a state dominated by one level
(`assumptions.overlap` above 0.71). `precision`, `points` per level (default
5) and an optional `depth_constant` δ = T_max·ε. With the exact signal of
exact evolution at the depth constant the paper's proof allows (the default)
the result is `assurance: bound` within the precision; with a product formula
`estimate`; with a fixed number of shots, or a smaller depth constant,
`heuristic` with `error: null`. At its proven setting the deepest circuit is
shorter than robust phase estimation's only above an overlap of about 0.97.
`detail` carries the design (`depth_constant`, `proven_depth_constant`,
`proven`, `tau`, `shot_noise_ratio`) and every level's interval, energy,
fitted amplitude and residual.

**ODMD** (`method.kind = "odmd"`, alias
`observable_dynamic_mode_decomposition`; `qemicore_estim::odmd`, Shen et al.
2025) reads the ground energy from a linear model of time-delayed samples of
the same signal: `snapshots`, `embedding` (default 0.5), optional `time_step`
and `threshold`, and `signal` (`complex`, or `real` for half the circuits).
It reads no assumption and states no error: every result is `heuristic`, and
`detail` carries the diagnostics — the time step and its limit, the kept
`rank` and singular values, the `residual` of the linear model, the `modulus`
of the chosen eigenvalue, every mode, and the `trace` of the estimate at
smaller sizes with its `drift`. Both take exact and Trotter unitaries, and
`analytic` or fixed sampling. On minimal-basis H₂ from the Hartree–Fock
determinant: QCELS at precision `1e-3` returns `−1.137295` (exact
`−1.137285`), ODMD with 16 snapshots the exact energy to `1e-10`
(`tests/tests/quantum_solve.rs`).

```json
{ "verb": "solve", "hamiltonian": { "format": "fcidump", "text": "…" },
  "initial_state": { "prepared": { "kind": "hf" } },
  "method": { "kind": "odmd", "snapshots": 16, "signal": "real" },
  "sampling": { "fixed": 20000 }, "seed": 5 }
```

#### Sample-based diagonalisation

**Sample-based diagonalisation** (`qemicore_estim::sample_diagonalisation`;
Kanno et al. 2023, Robledo-Moreno et al. 2025) reads every
computational-basis outcome as a determinant, and diagonalises the dump's
Hamiltonian classically in the space they span. The first round postselects
the outcomes with the dump's α and β counts. Each later round repairs the
others from the average orbital occupations of the round before
(configuration recovery). Each of `batches` batches draws `samples_per_batch`
distinct determinants, weighted by their counts. Its space is the product of
the α and β strings it drew, or their union for both spins with spin
symmetrisation (the default when $N_\alpha = N_\beta$). The space is
diagonalised by the Davidson solver of selected CI
(`qemicore_corr::sci::diagonalise_space`). `solution.energy` is the lowest
batch energy over every round, a variational upper bound with `error: null`
and `assurance: heuristic`. `detail` holds every round (valid and recovered
shots, distinct determinants, every batch's space, energy and $\langle
S^2\rangle$, the averaged occupations), the best space's dimension,
$\langle S^2\rangle$ and natural occupations, and its sixteen heaviest
determinants. Shots drawn here hold the state and so stop at 20 qubits.
Supplied counts go further, to the 32 orbitals of a 64-bit determinant: above
20 qubits the state is not held, the initial state must be a basis state
(its `mean_energy` is read off the diagonal Pauli strings), and there is no
`classical` default.

```sh
qemicore solve --hamiltonian h2.fcidump --state ci --source casci \
    --method sqd --sampling 200 --seed 3 --output sqd.json
qemicore prepare --hamiltonian water.fcidump --state ci --source casci \
    --qasm prep.qasm --output prep.json
qemicore simulate --circuit prep.qasm --shots 4000 --sample-qubits 0-13 \
    --output samples.json
qemicore solve --hamiltonian water.fcidump --state hf --method sqd \
    --counts samples.json --output sqd.json
```

On minimal-basis H₂ the first command returns the full-CI energy: the two
closed-shell determinants span the whole sector once symmetrised.

#### Samplers, imported counts and diagnostics of the sample-based diagonalisation

**Sample-based diagonalisation: the options of 2026-11-17** (`method.selection`,
`sampler`, `time_evolution`, `counts_file`, `diagnostics`;
`qemicore_estim::{sample_diagonalisation, sector}`;
`tests/tests/sqd_option_jobs.rs` holds each to the library call, bit for bit).
Every member is absent from a request that does not name it, and the
defaults spelled out are absence, so no content hash recorded before them
moved.

- **The time-evolution sampler** draws its samples from
  `|ψ_k⟩ = exp(−i k Δt H)|ψ_0⟩`, the sampler of sample-based Krylov
  diagonalisation, and hands the pooled counts to the same loop. **The states
  are evolved exactly in the particle-number sector by this program
  (`qemicore_estim::sector`). It is a classical simulation: it models neither
  the product-formula (Trotter) error nor the noise a device would add**, and
  the diagnostics say so of every result built on it. It holds no
  statevector, so it is bounded by the sector simulator's memory admission
  and not by the 20-qubit statevector limit: a request above that limit runs
  on the dump alone, with a basis state as its reference and no classical
  default beside it. `Δt` left out is `π` over the width of the interval the
  sector's spectrum is enclosed in — shorter than the step of the published
  convergence theorem, never longer. `data.detail.time_evolution` lists every
  Krylov state: its shots, distinct and new determinants, the survival
  `|⟨ψ_0|ψ_k⟩|²` and the truncation bound of its step.
- **Imported counts** are read by `import_counts` and converted to this
  workspace's interleaved layout; the document enters the request's identity
  by its digest, and `data.detail.imported` repeats what it declared. That
  the counts belong to the Hamiltonian or its orbitals is not checked.
- **The diagnostics** (`diagnose`) report the unique configurations and the
  fraction of the sector they are; the discovery curve and the Good–Turing
  probability that one more shot returns an unseen determinant; the energy
  against the dimension of the space; **heat-bath selected CI at the
  dimension of the best batch**, beside the sampled energy; the weight of
  the `casci` reference the samples cover, when asked; and the origin of the
  samples (`classical_state` for shots of a state held here,
  `simulated_evolution` for the time-evolution sampler, `imported` for
  `counts` and `counts_file`, whose origin this program cannot tell), with a
  `statement` ready to print.

Measured: on the sector simulator, 3 α and 3 β electrons in 10 orbitals are
14 400 amplitudes (1.3 MB) against 1 048 576 (16.8 MB) for the statevector,
one cluster-Jastrow layer takes 4.5 ms against 0.95 s, and the amplitudes
agree with the full simulator to `3e-14`. On water CAS(4,4) at 2000 shots a
state the Krylov sampler's error falls from `7.4e-3` Eh (the reference
alone) to `1.1e-5` Eh with 4 states and to the full-CI energy with 8; through
a solve request at 400 shots a state it is `3.0e-3` Eh with 4 states and
`1.1e-5` Eh with 8. **On the same system classical heat-bath CI at equal
dimension was lower than the sampled subspace at 50, 500 and 5000 shots** —
which is what the classical comparison is there to show. Refused, by the
request's field under the `quantum.` prefix: two sources of samples, a
sampler without its input, `sampling` beside `counts`, `counts_file` or
`time_evolution`, a time-evolution reference that is not a basis state, and
every value out of range (`quantum.solve.method.time_evolution.krylov_dimension`,
`quantum.solve.method.counts_file.schema`, …).

```sh
qemicore solve --hamiltonian water_cas44.fcidump --initial-basis 11110000 \
    --method sqd --krylov-dimension 8 --shots-per-state 400 \
    --diagnostics --reference casci --output sqd.json
```

#### How `prepare`, `estimate` and `solve` are tested

`tests/tests/quantum_{prepare,estimate,solve}.rs` hold the three verbs to
references they do not compute: every state against the simulated export of
its own circuit and the energy `qemicore-ops` gives it; the exact matrices
against the classical CI density; each solver against exact diagonalisation
on H₂ and on a spin chain given as operator text.
`crates/qemicore-estim/tests/sample_diagonalisation.rs` holds the
sample-based diagonalisation to full CI on water in the minimal basis: a
sample of the whole sector is full CI, sampled spaces lie above it and fall
with the shots, and recovery under a bit-flip channel never raises the
energy.

### `qemicore cost` — a published model of a materials Hamiltonian

```sh
qemicore cost --model hubbard --side 8 --hopping 1 --interaction 4 \
    --scheme qubitization --precision 0.01 --output hubbard.json
```

The models are the method modules of `qemicore_resource`, each with its own
card; the command hands them the request's numbers unchanged.

| `--model` | Flags | Module |
|---|---|---|
| `hubbard` | `--side`, `--hopping`, `--interaction`, `--precision` (in the unit of the hopping), `--scheme plaquette\|so-ffft\|so-ffft-plus\|qubitization`; for the Trotter schemes `--synthesis-fraction`, `--hwp-ancillas` | `hubbard::trotter` (Campbell 2022; Kivlichan *et al.* 2020), `hubbard::qubitization` (Babbush *et al.* 2018) |
| `first-quantized` | `--electrons`, `--nuclear-charge`, `--volume` (bohr³, cubic cell), `--momentum-bits`, `--precision`, `--rotation-bits`, `--registers nM,nR,nT,amplified\|plain` (absent: the Toffoli-minimising widths, which the result reports) | `first_quantized` (Su *et al.* 2021) |
| `first-quantized-pseudopotential` | `--parameters <model.json>`: `electrons`, `reciprocal`, `bits`, `species`, `arithmetic` (`interpolation` required), `difference_set`, `lambda_local`, `lambda_nonlocal`, `precision` | `first_quantized::pseudopotential` (Berry *et al.* 2024) |
| `bloch` | `--representation sparse\|sf\|df\|thc`, `--spin-orbitals`, `--mesh a,b,c`, `--lambda`, `--precision`, `--momentum-register`, `--coefficient-bits`, `--rotation-bits`; `--nonzero` (sparse), `--auxiliary-rank` (sf, df), `--eigenvectors`, `--angle-bits` (df) | `bloch::{sparse, single_factorization, double_factorization}` (Rubin *et al.* 2023) |

`--parameters <model.json>` gives any model's members as a JSON object in
place of its flags. `data` holds `logical` (`system_qubits`, `logical_qubits`,
`steps`, `toffolis_per_step`, `toffolis`, `t_gates` where the model counts T
gates, `lambda` and `lambda_parts`), `details` (everything else the module
returned: error constants, register widths, QROM splits), `description` (the
module's own account of its formulas and inputs), `citations` (as the card
gives them) and **`table_check`**, which is never dropped: `statement` is the
module's sentence about which rows of its source's tables it reproduces,
verbatim; `unverified` says whether that sentence holds the marker
`UNVERIFIED AGAINST TABLE`; and `status` is `verified`, `partly_unverified` or
`unverified`. A number from a model that did not reproduce its table is the
model's number, not the paper's.

Where the module yields the block-encoding cost shape of the molecular
estimates (`data.house_cost`; for a Trotter model, T gates folded into Toffoli
equivalents at four per Toffoli by the module's own `cost()`), `data.physical`
is the estimate a `task.prop = "resource"` job makes per encoding, by the same
two calls: `SurfaceCode::physical` (`code_distance`, `physical_qubits`,
`seconds`) and `qemicore_resource::factory::estimate` (`factory`). The device,
the code and the failure target are that job's defaults, written into the
resolved request and settable (`--target-failure`, `--error-rate`,
`--cycle-seconds`, `--threshold`, `--prefactor`); a device over threshold
gives `achievable: false` and no machine. The pseudopotential model has no
logical-qubit expression in its source, so it has neither block and says so
in `physical_omitted`.

For the command above: $\lambda = 512$, 227 476 walk steps and $2.9\times
10^8$ T gates — the $2.3\times10^5$ queries of Babbush *et al.*'s Table VI
and the T count of its Table IV — on 166 logical qubits, with `table_check.status`
`partly_unverified` (the queries reproduce; the logical ancillae exceed Table
IV's). The physical block is distance 17 and 95 948 data qubits, and a
two-level factory estimate of 378 634 qubits in all. The plaquette scheme at
`--side 8 --precision 0.3264 --hwp-ancillas 32` gives the 162 logical qubits
of Campbell's Table II, and `--model bloch --representation sf
--spin-orbitals 116 --mesh 2,2,2 --lambda 183778.821 --precision 0.0016
--auxiliary-rank 464` the 89 162 logical qubits and $7.86\times10^{13}$
Toffolis of Rubin *et al.*'s Table VI (`tests/tests/quantum_cost.rs`).

`--construct hubbard` builds instead of costing: the Hubbard LCU block
encoding of an open chain of `--chain` sites (at most 8, sixteen system
qubits) with `--hopping` and `--interaction`, constructed and lowered by
`qemicore_resource::hubbard::block_encoding::run` (request model
`hubbard_block_encoding`, members `chain`, `hopping`, `interaction`). The
result's `data.circuit` holds the registers, the structural counts, the gate
counts of the lowered circuit and the circuit as OpenQASM 3, which `--qasm`
writes to a file; `data.logical` the Toffolis of one query and `λ`;
`data.details` the strings (`4B + 3S + 1`), `λ` beside the Eq. (60) one-norm
`2Bt + Su` (`lambda_formula`), the rotations and gates, and the cost model's
Toffolis and T gates per walk query (`10N/4`, `10N`) beside the circuit's own.
It is the same block as the qubitization model's but not the same circuit
(`notes`), its `table_check` is `unverified` (no table tabulates it), and one
query is not a computation, so there is no physical estimate. A chain above
eight sites is the module's refusal (exit 3); `--construct` with `--model` is
refused.

```sh
qemicore cost --construct hubbard --chain 2 --hopping 1 --interaction 4 \
    --output chain.json --qasm chain.qasm
```

`--representation thc` is refused in the words of
`qemicore_resource::bloch::tensor_hypercontraction_refusal` (exit 3): the
source itemises that block encoding and prints no total. A parameter that
belongs to another scheme or representation is refused before an identity
exists; a value outside a model's domain — an odd side under `plaquette`, a
side Kivlichan's table has no row for under `so-ffft` — is the module's own
refusal, as a failed result.

### `qemicore embed` — a lattice model, and its quantum region

```sh
qemicore embed --model hubbard --cells 6,1,1 --hopping 1 --u 4 --fragment 2,1,1 \
    --method dmet --fcidump cluster.fcidump --output dmet.json
qemicore prepare --hamiltonian cluster.fcidump --state ci --source casci \
    --output prepare.json
```

The methods are those of `qemicore_embed`. The model is a Hubbard-class
model with one site per cell (`--cells L,1,1` is a chain, `L,L,1` a square
lattice; `--boundary p|a,p|a,p|a`, `--hopping`, `--u`, and `--orbitals`,
`--u-prime`, `--j`, `--v`, `--electrons` for the multi-orbital and extended
forms); `--fragment a,b,c` merges cells into the fragment, so a two-site
fragment of a chain is `2,1,1`.

| `--method` | Flags | What it is |
|---|---|---|
| `dmet` | `--solver casci\|mean-field`, `--one-shot`, `--fit fragment-and-bath\|fragment`, `--potential-convergence`, `--max-iterations`, `--damping` | `periodic_dmet`: density-matrix embedding with the cell as the fragment; closed shells only. |
| `dmft` | `--chemical-potential` (required), `--bath-orbitals`, `--beta`, `--frequencies`, `--fit-frequencies`, `--fit-weight-power`, `--particle-hole-symmetric`, `--mixing`, `--convergence`, `--max-iterations` | `dmft`: one band, one site, with the exact-diagonalisation impurity solver of `impurity`. |

`data` holds `energy_per_site`, `double_occupancy` (per fragment orbital, or
of the impurity), `quasiparticle_weight` (DMFT), `converged`, `history` (every
cluster or impurity solve), `details` (the correlation potential and the bath
singular values of DMET; the bath, the impurity model and the solver's own
figures of DMFT), and `errors`: the method's typed terms, each with `name`,
`value`, `unit`, `basis` (`measured`, `bound` or `heuristic`) and `detail`. **A
self-consistency that reaches its iteration limit is not a failure**: both
modules return it with its history, and the result has `converged: false`.

`--fcidump <file>` (the request's `export_fcidump`) writes the quantum region:
for DMET the cluster of fragment and bath orbitals in the sector of its
electron pairs, for DMFT the impurity and its bath in the ground sector the
solver found (`data.fcidump.exact_energy` is that solver's energy). The
lowest eigenvalue of the dump is the *region's* ground-state energy, not the
lattice's energy per site, which is a contraction of the region's densities.
The dump's orbitals are site-like, fragment or impurity first: `--state hf`
on it is those sites doubly occupied, not the region's Hartree–Fock
determinant, whose energy is `data.fcidump.mean_field_energy`; use `--state
ci` or `mps`.

For the command above (a half-filled six-site ring, $U = 4t$): 35 cluster
solves, `energy_per_site` $=-0.596981\,t$ against the lattice Hartree–Fock
$-0.333333$, `double_occupancy` $=0.135295$ on both sites, and a
`correlation_potential.fit_residual` of $0.108$ (measured); the exported
four-orbital cluster has the CASCI energy $0.421729$ through `prepare`, which
is what `qemicore_corr::casci` gives for the library's own cluster
Hamiltonian (`tests/tests/quantum_embed.rs`). One-site DMET of a ten-site
ring is held there to its closed form, and the two-site ring as one fragment
to $U/2 - (U^2/4 + 16t^2)^{1/2}$. `--method dmft --chemical-potential 1
--bath-orbitals 3 --beta 50 --frequencies 64 --particle-hole-symmetric` on
the six-site ring at $U = 2t$ converges in 10 iterations to $Z = 0.9304$ and
$\langle n_\uparrow n_\downarrow\rangle = 0.2014$.

**Not offered here.** A lattice from a downfolded solid: `--model wannier`
is refused by name (`UNSUPPORTED`), because `lattice::from_model` takes the
whole downfolded model — interactions, filling and its Hubbard-class
reduction — and a downfold job writes the tight-binding part alone. Cluster
DMFT, an open-shell lattice reference (a half-filled ring closes for $4m+2$
sites, or $4m$ closed antiperiodically) and the molecular DMET and
defect-embedding pipelines of the same crate are not reached by this command
(molecular DMET and projection embedding run as jobs through the
`fragmentation` block instead).

### What the quantum commands cost

*Measured 2026-12-03, 12 threads, on active-space dumps of N₂ in 6-31G
(`qemicore run --fcidump`) and on synthetic circuits. "Before" is the build
of the day before; results marked ≡ are the same result document, byte for
byte.*

| Command | Case | Before | Now | |
|---|---|---|---|---|
| `simulate`, stabilizer | 1000 qubits, 200 000 gates, 1000 shots | 30.8 s | 1.0 s | ≡ |
| `simulate`, statevector | 28 qubits, 1000 shots: peak memory | 6.15 GB | 4.1 GB | ≡ |
| `solve`, subspace expansion | 12 qubits | 18.0 s | 2.6 s | ≡ |
| `solve`, Krylov, `exact` | 10 qubits, 3 vectors | 2.2 s | 0.6 s | ≡ |
| `solve`, Krylov, `trotter` | 12 qubits, 3 vectors | 62.5 s | 0.04 s | `7e-13` Eh |
| `solve`, robust phase estimation, `trotter` | 8 / 12 qubits | 4.7 / 353 s | 1.3 / 82 s | same energy |
| `solve`, `exact` | 12 / 16 qubits | refused | 0.07 / 52 s | new |
| `circuit`, `trotter`, one step | 20 / 24 qubits (3863 / 9525 strings) | 15.3 / 164 s | 1.7 / 17 s | bound at `4e-9` |

- **Shots of a stabilizer state** are worked out once and evaluated a shot
  (`Tableau::shot_sampler`): which of the named qubits is drawn and which the
  earlier outcomes determine does not depend on the outcomes. The outcomes
  are those of measuring a copy of the tableau, draw for draw.
- **Shots of a statevector** keep the running sum of the probabilities at
  every 64th amplitude instead of at every one: an eighth of a byte an
  amplitude where the table was eight, which was a third of a sampled
  simulation's memory. The same indices from the same draws.
- **A circuit unitary's expectation values** (`solve --unitary trotter|walk`)
  are read from the states the unitary reaches without its control, which
  every word of a method shares; the circuit of each word, simulated from the
  start with its ancilla, is `hadamard_test::Engine::simulated_amplitude` and
  agrees to rounding. The deep circuits of a phase estimation still apply
  every gate of every power: 82 s of the table is 8192 product-formula steps.
- **The commutator bound of a product formula** (`data.trotter_bound`) is
  summed an outer term a thread. Its second sum moved by what one
  accumulator over every triple had lost: `6e-11` of itself for 1081 strings,
  `4e-9` for 3863.

What was measured and left as it is:

- **A phase estimation over the walk carries its scratch register in the
  state.** The multiply controlled gates of SELECT take `k − 2` clean scratch
  qubits for `k` controls, and the simulator holds them: six electrons in six
  orbitals at seven phase bits are 35 qubits (12 system, 8 selection, 7
  phase, 8 scratch), four in three are 25 (89 s, 0.55 GB), four in four are
  29 (8.6 GB of amplitudes). The scratch is zero outside a ladder and the
  phase register could be replaced by the autocorrelation of the walk; both
  are changes to the circuit or to what is simulated, and neither is made.
- **A compiled phase estimation holds about 500 bytes a gate**: 3.4 GB for
  the six million gates of eight orbitals over a product formula, 6 GB for
  ten orbitals over the walk, and the compile verb admits none of it against
  the memory ceiling.
- **The matrix-product backend is one thread**, in the one-sided Jacobi
  decomposition of every two-site block: 19 s for 40 qubits at depth 40 and
  bond 64, cubic in the bond.
- **The purified two-particle matrix** (`estimate.energy`, `purified_rdm`)
  diagonalises three matrices 500 times a bootstrap replica with the complex
  Jacobi solver: 42 s at 8 qubits and 595 s at 12 with the default 200
  replicas.
- **A matrix-product state specification of more than 65 536 determinants**
  is refused by the analysis of its energy after the sweeps have run (18 s
  for twelve orbitals).

### What the quantum commands do not offer

**Not offered.** Every chain above starts from a dump written elsewhere — a
job's own active-space Hamiltonian is written by `qemicore run --fcidump` and
read here like any other. Complex amplitudes in any initial state. Amplitudes of the final
state of a simulation in the result. A state specification on an operator-text
Hamiltonian. Any execution but simulation: `estimate` and `solve` sample from
the simulated statevector. None of the eight commands is a `JobSpec` task, and
none of their results enters a job's error budget.

## Replay, the time capsule and the SBOM: `record`, `replay`, `capsule`, `sbom`

The design asks that "same input, same answer, ten years later" be a test:
every release's artifact archived with its SBOM, every provenance record
naming its release, and CI replaying a sample from an earlier release
bitwise. This section is what exists of that (2026-10-14), read from
`crates/qemicore-workflow/src/replay.rs` and its submodules, and — at equal
length — what does not.

### The release identity

**The release identity.** A build names itself
`qemicore-<version>-<16 hex digits>`, the digest taken over four things
compiled into the binary (`replay/release.rs`): the package version; the
numerical convention (`NUMERICAL_CONVENTION`, the constant a result already
carries as `run.numerical_convention`); the toolchain channel of
`rust-toolchain.toml`; and BLAKE3 over every *registry* package of
`Cargo.lock` as `name version checksum`. Workspace members are left out of
that last digest, so adding a crate or an internal dependency does not move
the identity. `qemicore about` prints it, with the platform class
(`aarch64-macos`, `x86_64-linux-musl`, …), which is recorded beside the
identity and never inside it.

> **It is not a source hash.** Two commits with the same version, convention,
> toolchain and third-party closure share one identity. A commit hash is not
> available at build time without a build script that shells out to git, and
> none is used. What a `result.json` itself carries is unchanged: `run.version`
> and `run.numerical_convention`. The full identity is in the replay record,
> the capsule index, the replay report and the SBOM — not in the result
> document, whose bytes this work did not alter.

### The replay record

**The replay record** (`qemicore.replay-record/1`). A `result.json` names its
request by an eight-character id and does not contain it, so a result alone
cannot be run again. `qemicore record --request <in> --output <record.json>`
runs a job and writes the unit that can: the *resolved* request (every default
spelled out), the result, the release identity, the platform and the memory
ceiling. `run.wall_seconds` is written as zero, `run.cached` as false and
`cache_audit` is dropped; nothing else of the result is touched, and two
records of one request are the same bytes. A quantum request
(`qemicore.quantum-request/1`, [Quantum documents](#quantum-documents)) is recorded through the same command
and the same record, with `kind: "quantum"`.

### Replaying and comparing

**Replay.** `qemicore replay <record.json>` runs the embedded request again
and compares:

| Input | What is needed |
|---|---|
| a replay record | nothing else; a `--request` beside it is refused |
| a `result.json` | `--request <in.toml\|in.json>`, checked against the result's run id before anything runs |
| `--db <file.qdb> --run <id>` | a campaign container supplies the request from its job table; a plain result store holds results only, and needs `--request` |

The verdict's comparator is the cache audit's (`store::audit`, the store's
`--verify-cache`): every typed top-level field of the result, canonical JSON
bytes against canonical JSON bytes. No tolerance exists anywhere in it. On top
of that, `replay/compare.rs` walks the recorded document *as written* against
the replayed one and lists each differing leaf by JSON pointer, with both
values and, for floats, the number of representable doubles between them
(`ulps`; `-0.0` and `0.0` are one apart). A member this build's result type
does not model is therefore reported, not dropped. The report
(`qemicore.replay-report/1`) is the standard output, or `--output`; it carries
no clock and no path, and two reports of one replay are the same bytes. At most
256 differences are listed; `differences_total` counts all of them.

| Excluded from comparison | Why |
|---|---|
| `/run/wall_seconds` | wall-clock time of one invocation |
| `/run/cached` | whether one invocation was served from a store |
| `/run/intent`, `/run/experiment` | caller annotations, outside the request's identity |
| `/cache_audit` | one invocation's own cache-audit record |
| `/run/version`, `/run/numerical_convention` | across releases only: they name the release, which the report states for both sides |

The replay runs under the **memory ceiling the record names** — the result
reports its ceiling, and that member is compared — and under the strong
determinism tier. The thread count is the caller's: [The determinism contract](05-foundation.md#the-determinism-contract) makes results
independent of it, and the tests replay every archived entry at 1, 2 and 8
threads.

| Exit | Meaning |
|---|---|
| `0` | bitwise identical |
| `20` (`NUMERIC`) | the replay ran and differs; the report lists where. The code `run --verify-cache` gives a mismatch |
| `2` (`INVALID_INPUT`, field `replay.*`) | refused before anything ran: `replay.request` — no embedded request, or not the request that produced the result; `replay.schema` — a result schema this build does not read; `replay.release` — another release (below); `replay.record` — a record whose parts contradict each other; `replay.determinism`; `replay.memory`; `replay.run` |

A record from **a different release** is refused, naming both — `replaying
under a different release: <recorded> vs <running> (differs in toolchain)` —
unless `--across-releases` is given, in which case it is replayed and
compared, and the report's `release.matches` is `different`. A bare result
names only a version and convention; when both are this build's the report
says `matches: "version"`, which is all a result file can establish. A request
that exports files (cubes, molden, checkpoint, FCIDUMP, operators, downfolded
models) replays its result document; the files are not part of a record, and
the report's `notes` say so.

### The time capsule

**The time capsule.** `tests/fixtures/capsule/` holds:

```
requests/                                   ten small requests, the sample's definition
archive/<release identity>/<platform>/      index.json + one replay record per request
```

The ten: an RHF energy, a UHF doublet, a B3LYP energy, MP2, CCSD(T), an RHF
gradient, a CASSCF(2,2), a C-PCM energy, a plane-wave PBE cell at 2 Ha, and a
resource estimate — each a fraction of a second to two seconds in a debug
build. The index (`qemicore.capsule-index/1`) lists per entry the request
hash, the BLAKE3 of the result document and of the record file, and
`must_stay_bitwise`.

`qemicore capsule verify --archive <dir>` replays everything. An entry whose
sample is this build's own — same release identity, same platform — must be
bitwise identical (exit `20` otherwise). Any other sample is replayed across
releases or platforms and its differences are *findings*: printed, and a
failure only where the index marks the entry `must_stay_bitwise`, which is set
by hand and today on nothing. `--require-release` fails when the archive holds
no sample of the running release. `tests/tests/time_capsule.rs` is the same
gate as a test, and `.github/workflows/replay.yml` runs it.

The archive grows; it is not rewritten. To record the sample of a new release
identity:

```
qemicore capsule refresh --requests tests/fixtures/capsule/requests \
                         --archive  tests/fixtures/capsule/archive
```

writes `archive/<new identity>/<platform>/` and refuses if it exists. Because
the identity is not a source hash, the numbers of an *unreleased* build can
change under an unchanged identity; `--replace-unsealed` regenerates such a
development sample, and the diff of the committed records is the review.
`--seal` marks a sample as a release's: a sealed sample is never rewritten on
any flag, and a build that computes something else needs a new version or
numerical convention to say so.

> **What this proves today, and what waits on a first release.** The archive
> holds three release identities of version 0.1.0, none of them sealed, all
> recorded on one platform (`aarch64-macos`). The gate therefore
> proves that the current build reproduces what it recorded — the same build
> against itself, from files, in a later process, at any thread count — and
> that the archive format and the cross-release path work, the latter on
> synthetic samples in the unit tests. The stricter form of that requirement,
> "a sample of results from release `N−k` **with that release's binary**",
> needs an archived binary of an earlier release, and there is none:
> no release has been cut and `release.yml` has never run. That workflow now
> archives, per target, the binary, its SBOM and the sealed sample the binary
> recorded itself; `replay.yml`'s `earlier-releases` job downloads the last
> five and runs each old binary on its own sample. Both are written and
> neither has executed. One observation short of that exists: an optimized
> build of this tree from two days earlier reproduces, bit for bit, the six
> entries whose methods it had (RHF, UHF, B3LYP, MP2, the gradient, the
> resource estimate), which is evidence that results do not depend on the
> optimization level and nothing more.
>
> Nor is bitwise identity **across platforms** established. Transcendental
> functions come from the platform's maths library; a sample recorded on
> another platform is replayed and reported, not asserted, for that reason.

### The software bill of materials

**The SBOM.** `qemicore sbom [--scope binary|workspace] [--timestamp <T>]
[--output <file>]` prints the build's software bill of materials as CycloneDX
1.5 JSON, from the lock file compiled into the binary — no source tree and no
tool beside it. The root package is `metadata.component`; every other package
in scope is a component with, for a registry crate, its package URL
(`pkg:cargo/<name>@<version>`) and the registry's SHA-256 from the lock file;
`dependencies` is the lock file's graph. `binary` (the default) is what the
lock file makes reachable from `qemicore-cli` — a superset of any one binary,
since a lock file does not distinguish development or platform-specific
edges; `workspace` is every package. Eight vendored data sets are components
of type `data`, each with its manifest's path, BLAKE3 and stated licence.

Licences are stated where known and not guessed where not. A workspace member
has the workspace's (`Apache-2.0`; a test holds that every member inherits
it). A third-party package has **no** licence member and the property
`qemicore:license = NOASSERTION`: a lock file records none, and `deny.toml`'s
allow-list — written once into `metadata.properties` — is a statement about
the set. The output is byte-identical across runs. It carries a
`metadata.timestamp` only when `--timestamp YYYY-MM-DDThh:mm:ssZ` or
`SOURCE_DATE_EPOCH` gives one, never the clock, and no `serialNumber`.
CycloneDX was chosen over SPDX 2.3 because SPDX requires a creation time.
Not done: validation against the published JSON schema by a schema validator
(the required members were read from the schema and are tested one by one),
signing, and VEX.

## Workflow graphs, reaction networks and the barrier workflow: `graph`

A campaign ([The command surface](03-running.md#the-command-surface)) is a flat list of independent jobs. A graph is the
other shape real work has — steps that read each other's results — with
two things built on it: a network of species and
reactions whose answers share error terms, and "quantum at the stationary
points". This section is what exists of the three (2026-10-14), read from
`crates/qemicore-workflow/src/{graph,network,stationary,force_cost}.rs` and
`crates/qemicore-common/src/schema/graph.rs`, and what does not.

```text
qemicore graph <graph.toml|graph.json> [--db <file.qdb>] [--output <out.json>]
               [--report <out.md>] [--plan] [--memory-gib <N>] [--cancel-file <path>]
qemicore graph --db <file.qdb> --id <graph-id> [--plan] [--output <out.json>] [--report <out.md>]
qemicore plan --graph <graph.toml|graph.json>
qemicore explain --db <file.qdb> --graph <id> [--json] [--mechanism <name>]
qemicore query --db <file.qdb> --graphs
```

`graph` exits `0` when every step succeeded, `1` when a step failed or was
blocked (the document is still written), `130` when it was cancelled (the
document is still written), and by the error's own class when the graph is
refused before anything runs. The library entry points are
`qemicore_workflow::graph::{check, plan, execute, execute_stored}`; the
command is a shell around them.

### A step is an ordinary job

A graph document (`graph/0.1`) is a list of `[[step]]` tables. Each has a
`name` and the blocks of a job — `mol`, `task`, `method`, `engine`, and for an
answer step `answer` — except that the parts which come from another step are
*named* instead of given:

| Member | Reads | Source step must compute |
|---|---|---|
| `geometry_from = "<step>"` | the converged structure | `optimize` or `saddle` |
| `geometry_from = "<step>:forward"` / `":reverse"` | that end of the reaction path | `irc` |
| `[[step.species]]` `from = "<step>"` | the thermochemistry, as one species of an answer (`rate`, `equilibrium`, `pka`, `redox`) | `frequencies` |
| `[[step.species]]` `energy_from = "<step>"` | the total energy, error terms and omissions, replacing the frequency step's | `energy`, with a `mol` block equal to the frequency step's |
| `active_space_from = "<step>"` | the `task.active_space` request | anything that states one |

There is **no `orbitals_from`**: the engine takes no starting orbitals from
another calculation (`engine.guess` names a construction, not a file).

Once the steps a step reads have results, the step is *materialised* into a
`JobSpec` and handed to the same `execute_cached` a single `run --store`
uses. A structure is written as XYZ text — the atom count, an empty comment
line, then `symbol x y z` in Ångström, each number the shortest decimal that
reads back to the same double — with `mol.format = "xyz"`, and charge and
multiplicity taken from the step's own `mol` where it states them and from
the source step otherwise. Because that text is fixed, **a step has the run
id of the same job written by hand**: `tests/tests/graph_jobs.rs` runs
optimise → frequencies → single point as a graph and as three hand-written
jobs and requires equal run ids, bit-equal energies, and that the hand-written
jobs are cache hits in the graph's store. Every step record carries the
materialised job (`steps[].job`), which is all a replay needs.

A `[defaults]` block gives the `method` and `engine` of a step that names
none, each taken whole: nothing is merged field by field, and an answer step
takes neither.

### Checks, order, identity

`check` refuses, before anything runs and naming the step: a malformed or
repeated name, a reference to a step that does not exist, a dependency of the
wrong kind (a structure asked of an `energy` step), a cycle, a step with both
a structure and a `geometry_from`, and any job `settings::canonical_spec`
refuses — resolved, for a step whose structure comes from another, at that
step's *starting* structure. What the engine refuses only when it runs (an
unknown basis set, an SCF that does not converge) is that step's failure, not
a refusal of the graph.

Steps are taken **one at a time**, in the topological order that picks the
alphabetically first ready step. Nothing is run concurrently: each job is
already parallel inside, and two at once would contend for one memory
ceiling. The result is bitwise the same at 1, 2 and 5 threads (tested).

The **graph id** is a content hash of the checked structure: every step by
name — so the order of `[[step]]` tables does not enter — with its job
resolved as far as it can be before anything has run and its coordinates left
out where they are a dependency's to supply, plus the `network` and
`stationary` blocks. A sparse step and the same step with a setting spelled
out at its resolved value share an id; a changed setting, structure,
dependency or name changes it (tested).

### Through the store, and failure

With `--db`, a step whose run id the store holds is not recomputed
(`steps[].cached`, `cache_hits`), and the graph result is recorded in the same
file in a table of its own, `graph_document`, keyed by graph hash and engine
version; `explain --graph` and `query --graphs` read it. The table is created
on first use and the container's `user_version` is not bumped: a build that
predates graphs opens the file without noticing. A *failed* graph is recorded
too — its document is the record of what failed — while failed step results,
as always, are not cached.

A failed step fails nothing else by itself. The steps that read it, and the
steps that read those, are recorded as `blocked` with `blocked_by` naming the
failed steps; every other step runs.

**A recorded graph, run again.** A graph run through a store also keeps its
document (`graph_spec`, keyed by the graph hash, beside `graph_document`).
`qemicore graph --db x.qdb --id <graph-id>` — with `--plan`, `--output` or
`--report` as for a file — re-reads that document and runs it again from
the store alone, refusing a document whose identity under this build is not
the one it was recorded under. A replayed graph equals the original through
the same store, wall times aside. Both graph tables sit in the container
without a schema-version bump (decided on 2026-10-15): older
readers ignore them and existing containers open unchanged.

**The served `graph` tool.** `qemicore serve` has a `graph` tool taking a
document (`graph`, the JSON `qemicore graph` reads) or the `id` of a graph
recorded in the session's own store — never a path — whose answer is the
document `qemicore graph` prints. Its guardrails ([The agent surface](#the-agent-surface))
count every step as a job and refuse a graph that would pass the job ceiling
whole, take one rate token per call, refuse when the plan's summed step
predictions exceed the time left (otherwise the watchdog cancels and the
unreached steps come back blocked as cancelled), hold the largest step to the
memory ceiling, and meter step and graph documents against disk.

`graph --plan` returns `graph-plan/0.1`: every step with the level, basis
size, memory need and cost estimate of its own plan, the sum of the predicted
times and the largest memory need. A step whose structure comes from another
is priced at that step's starting structure and marked `stand_in`; an answer
step has no price and is listed as unpriced.

### Reaction networks: `[network]`

```toml
[network]
error_sharing = ["basis"]
[network.level.method]            # generated species: optimise and frequencies here
method = "RHF"
basis  = "STO-3G"
[network.single_point.method]     # and one single point each here
method = "RHF"
basis  = "cc-pV[DT]Z"

[[network.species]]
name = "H2"
mol  = { geom = "H 0 0 0\nH 0 0 0.71\n" }
[[network.species]]
name = "Li2"
mol  = { geom = "Li 0 0 0\nLi 0 0 2.70\n" }
[[network.species]]
name = "LiH"
mol  = { geom = "Li 0 0 0\nH 0 0 1.51\n" }

[[network.reactions]]
name      = "r1"
reactants = ["H2", "Li2"]
products  = ["LiH", "LiH"]
target    = "factor of 2 in K"
[[network.reactions]]
name      = "r2"
reactants = ["LiH", "LiH"]
products  = ["Li2", "H2"]

[[network.cycles]]
name      = "there-and-back"
reactions = ["r1", "r2"]
```

A species is **generated** from a starting structure (`<name>.opt`, a saddle
search for `saddle = true`; `<name>.freq`; and `<name>.sp` when the network
names a single point) or **bound** to existing steps (`frequencies`, and
optionally `energy`). A reaction becomes answer steps — `<name>.equilibrium`,
and `<name>.rate` where it names a `saddle` — so every reaction quantity has
a run id. Reactions are checked for balance in atoms and charge before
anything runs.

Per reaction the result gives `ΔE`, `ΔH°`, `ΔG°` and `K`, and `k(T)` with
its tunnelling correction where there is a saddle, each with its interval.
`ΔG°`, `K` and `k` are the answer steps' own; `ΔE` and `ΔH°` are combined
here from the same sources.

**Which error terms are one source**, stated on every result
(`network.sharing`):

1. The same species in several reactions carries the same sources in each. It
   is one calculation with one run id; this is not an assumption.
2. Between *different* species, a term is one source only for the kinds listed
   in `error_sharing`, and only where the two species' energies come from
   steps whose resolved `method` and `engine` blocks are identical (the level
   id, a hash of the two). Listing a kind is the request's statement that such
   a level's error is common to the species; the level check is the part the
   engine can verify. **Nothing is listed by default.**
3. Everything else is its species' own.

Distinct sources combine by `combination`, `linear` unless stated.

On the exchange above, with RHF/cc-pV[DT]Z single points whose extrapolation
carries a heuristic basis term (4.858, 1.815 and 3.140 mEh for H₂, Li₂ and
LiH), `ΔG°(r1)` is 16.683 kcal/mol ± 12.953 mEh with nothing shared and
± 0.392 mEh with `error_sharing = ["basis"]`:
`2·b(LiH) + b(H2) + b(Li2)` against `|2·b(LiH) − b(H2) − b(Li2)|`, both
reproduced by hand in `tests/tests/network_jobs.rs`, which also requires
`ΔG°` and `K` to equal `qemicore_opt::answers::equilibrium::run` called
directly on records the test fills itself.

> **A pinned level carries no method term to share.** The jobs above report
> their SCF convergence residue (10⁻⁸ Eh) and, where they extrapolate, a
> basis term; none carries a method-error term. A network over pinned
> single-basis jobs therefore has intervals of a few 10⁻⁸ Eh, which is the
> budget those jobs hold, not a statement that the chemistry is that
> accurate.

**Cycles.** A declared cycle (`-` reverses a leg) is evaluated from its net
stoichiometry, so a cycle closed species by species is exactly zero with
exactly zero width; beside it, `independent` is the same sum with every leg's
interval taken as its own quantity (± 0.785 mEh for the cycle above, twice
the width of one leg; a leg traversed forward and back, `["r1", "-r1"]`, is
one quantity and cancels in both).
A cycle that is *not* closed species by species — two records of one molecule
at two levels — is a real difference, and `closes` says whether zero lies in
its interval.

**The rate-limiting step.** For a declared linear mechanism (each step with a
saddle, the products of one the reactants of the next) the result gives the
free-energy profile, the step with the smallest rate constant, and the
rate-limiting saddle: the one lying highest above the most stable state that
precedes it (the energetic span of one pass; Kozuch and Shaik, *Acc. Chem.
Res.* **44**, 101 (2011)), with the interval of that span and `decided` —
whether the budget separates it from the runner-up, the difference of two
spans being itself a combination of species free energies in which what they
share cancels. `explain --db <f> --graph <id> --mechanism <name>` prints it.

**The contract.** `target` on a reaction's `K` and `rate_target` on its `k`
are passed to the answer step, which resolves them into a tolerance on the
governing free energy; where the budget misses it, `network.verdict` names the
source to improve, the species that carry it and the reach it must come down
to. For the target above — a tolerance of 0.654 mEh on `ΔG°` — the budget
with the basis term shared (0.392 mEh) meets it. With nothing shared
(12.953 mEh) it does not, and the verdict names `LiH/basis`, which enters
twice and reaches 6.280 mEh, and says that removing it entirely would still
leave 6.673 mEh: no single source closes the target, and every source
together would have to shrink by the factor 0.051. **Without `climb`,
nothing is re-run at a higher level**: the tolerance is the output.

**Climbing the contract: `[network] climb = true`.** A target counts as met
*under the contract* when every species of its governing free energy — the
net stoichiometry for `K`; the saddle and the reactants for `k` — came from
a contract-chosen job, all at one level of the ladder, and that level's
claim on a relative energy, taken once, plus `Σ|ν_i| ×` the runs' own terms
is within the tolerance `T`; the budget-only verdict stays beside it. The
claim is a measured interval of reaction energies at one level, so the
cancellation between species is already in it: it is not divided between
the species, and it is the widest over their classes, since one level claims
differently for a closed shell, an open shell and a second-row molecule
([Climbing the species](02-capabilities.md#climbing-the-species), the same rule on an answer job).

A species has one energy in a network, so targets that share a species
cannot be given levels of their own. Every target the first pass did not
meet is put in a **group** with each target it reaches through shared
species, met ones included, and the group is run at one level: the cheapest,
by the cost prediction summed over the group's species, that every species
is eligible for and whose claim holds each target's own tolerance. Each
species is re-run as a single point `<species>.climb` with `task.level` that
level and `task.target` the tightest tolerance among the targets it is in,
so the job-level contract reports on that level and tries no other. A group
whose targets are all met is left alone, and a group that shares no species
with another chooses its own level. A climb runs each species once: the
level is chosen on its claim, and when the runs' own terms — convergence
residues, fits, orders of magnitude below a claim — then leave a target
past its tolerance, it is reported not met at that level with the margin,
and a target tighter by that margin asks for the next level. (An answer
job's climb climbs again there; a network does not, because the jobs it may
run are counted before it starts.)

Until 2026-11-29 the tolerance was split `t = T/Σ|ν_i|` between the species
and each was handed to the job-level contract alone. That asked of each
species what was only measured of their difference — the four species of
H₂ + Li₂ → 2 LiH needed a target four times the claim — and let one
reaction's species land on different levels.

The climb is a further graph run through the same store with the first pass
seeded, and the network is evaluated again on the new energies.
`network.climb` carries the rule, the first-pass verdict, per reaction the
coefficients, the tolerance, the level, the verdict before and after and
whether it climbed (or why not), per species the level, claim
and run ids, and the steps the climb took. Not climbed, with the reason:
targets already met in a group that is all met, targets on answers that were
not computed, `k` targets under Eckart tunnelling (not linear in the
energies), and a target no level of its group holds, which is named with
`TARGET_UNREACHABLE` and the narrowest claim there is; a species whose
single point the engine refuses — a continuum that refuses the contract — is
named, and its reactions keep their first-pass verdict. `climb` absent or
`false` leaves the graph's identity and document unchanged. The climbed
graph written by hand and run without `climb` gives a bit-identical network,
and each climb single point is the hand-written energy job (same run id, a
cache hit) (`tests/tests/network_jobs.rs`); on H₂ + Li₂ → 2 LiH a tolerance
of 6.64·10⁻² Eh on `ΔG°` runs all three species at RHF/6-31G, whose claim
for first-row closed shells is 6.33·10⁻² Eh (2026-11-29; the split rule
needed 2.7·10⁻¹). `graph
--plan` bounds the extra jobs (`climb_jobs`: one single point per species and
one answer step per reaction quantity), which the served tool's job
guardrail counts, but does not price their memory or time. The count is a
bound: a climb runs nothing a second time.

```toml
[network]
climb = true
[network.level.method]
method = "RHF"
basis  = "STO-3G"
# species and reactions as above; the target is on r1's K
```

### The barrier workflow: `[stationary]`

```toml
[defaults.method]
method = "RHF"
basis  = "STO-3G"

[stationary]
workflow = "barrier"
reactant = { geom = "H 0 0 -1.07\nC 0 0 0\nN 0 0 1.16\n" }
product  = { geom = "H 0 0 2.16\nC 0 0 0\nN 0 0 1.17\n" }
saddle   = { geom = "H 0.0 1.10 0.25\nC 0.0 0.0 0.0\nN 0.0 0.0 1.19\n" }   # a guess

[stationary.quantum]
active_space = { electrons = 8, orbitals = 8 }
[stationary.quantum.level]
method = { method = "RHF", basis = "STO-3G" }
engine = { cholesky_threshold = 1e-6 }
```

This expands into steps: `reactant.opt`, `product.opt` (`optimize`);
`saddle.opt` (`saddle`, from the guess — **a guess is required**, none is
derived from the two minima); `path` (`irc`); `path.forward.opt` and
`path.reverse.opt` (`optimize` from each end); `<role>.freq`; `<role>.<name>`
(`energy`) for every `[[stationary.single_points]]`; `<role>.quantum`
(`resource`) when `quantum` is given; and the answers `barrier.equilibrium`
and `barrier.rate` through a three-species network.

**A saddle that does not connect is not a barrier.** A relaxed path end *is*
a minimum when no interatomic distance differs from that minimum's by more
than `connection_tolerance` (0.05 bohr). The classical steps run first; unless
one end is the reactant and the other the product, the answers and the
estimates are recorded as blocked by `[the saddle does not connect the two
minima]`, `barrier.withheld` says which minimum each end reached, and no
barrier is stated. For HCN → HNC the relaxed ends are within 5·10⁻⁵ bohr of
their minima and 2.29 bohr from the other; pairing the same saddle
with a second HCN as "product" is reported as not connecting (tested).

**The classical barrier** is reported at the geometry level and at every
single point: 69.251, 49.941 and 19.310 kcal/mol forward, reverse and
reaction at RHF/STO-3G, equal to the hand-chained jobs (tested). The free
energies and the rate are the network's reaction `barrier`: `ΔG‡` 63.612 and
`ΔG°` 18.872 kcal/mol.

**One active space.** The three `resource` jobs carry one active-space
request (the saddle's and the product's read the reactant's) and one set of
settings; the report checks the three resolved jobs' `method`, `engine` and
`task` for equality and the three selected spaces for one size and rule.
`quantum.active_space_at` may restate the request for one structure — for a
selection whose inputs name atoms — and a request whose sizes or rules differ
is refused before anything runs. Whether the three spaces are *the same
space* is measured (`stationary/overlap.rs`): the second structure is
superposed on the first, the reference and active orbitals are recomputed at
both, each set is written in its structure's symmetrically orthogonalised
basis `X = S^{1/2} C`, and the singular values of `X₁ᵀX₂` are the cosines of
the principal angles between the spaces. They are all one for a rigidly moved
copy and for a space that holds every orbital (tested); for HCN → HNC the
eight-orbital space gives smallest values of 0.898 (reactant against
saddle) and 0.881 (saddle against product), and the frontier pair (2, 2)
gives 0.000 and 0.431 against the threshold `1/√2`: the window takes one of
linear HCN's two degenerate π orbitals, which need not be the one that
becomes the saddle's in-plane frontier orbital.

**One budget.** Each difference — forward barrier, reverse barrier, reaction
energy — has one budget composed from the two structures' terms
(`stationary/budget.rs`):

| Term | Entered as | Evidence |
|---|---|---|
| basis-set incompleteness | one shared source | one basis on the same atoms; the one-sided residual of the same extrapolation at each |
| active-space truncation | shared **only** when sizes and rule agree *and* the measured overlap reaches the threshold; independent otherwise | the term at each then estimates the same discarded correlation |
| factorization | independent | a bound on a magnitude at each structure; the signs are unknown |
| phase-estimation precision | independent | each estimation is its own run |

A shared source moves the difference by the difference of its two signed
reaches; an independent pair by both. The same composition with nothing
shared is reported beside it. For the eight-orbital space the forward
barrier's estimated sources reach ± 6.898 mEh against ± 53.116 mEh
uncorrelated (the active-space terms are 23.109 mEh at the saddle and 26.807
at the reactant; shared, their difference; apart, their sum); for the
frontier pair, whose overlap fails, the two are equal at ± 272.167 mEh. `tests/tests/stationary_jobs.rs` composes each again by hand from the
three stored estimates' terms.

> **These numbers are not an interval on the barrier.** A resource budget
> always omits the logical error (and the basis term, in one basis set), so
> `budget.complete` is false and `minus`/`plus` are the reach of the
> *estimated* sources only. `budget.omitted` lists what is left out.

Resources are given per structure and per difference: for a difference, two
phase estimations run one after another on one device — the larger register,
the summed queries, Toffolis and runtime — labelled as plain arithmetic.

### The quantum-force cost model: `task.force_cost`

On a `task.prop = "resource"` job with an active space,
`task.force_cost = {}` adds `resource.force_cost`: the state preparations a
Hellmann–Feynman force over that space needs for every component to be within
`tolerance` (ε_F, default `1e-4` Eh/bohr) with probability
`1 − failure_probability` (default `0.05`), by `estimator`
(`fermionic_shadows` by default; `pauli_shadows`, `grouped_pauli`) and
`confidence` (`bound`). The count is `qemicore_estim::force_cost::run`'s; what
the job adds is the derivative Hamiltonians, one per nuclear coordinate.

**What they contain** — and the result says so (`included`, `excluded`): the
derivative of the active-space Hamiltonian's integrals at fixed
molecular-orbital coefficients, basis functions moving with their atoms:
`∂h_pq/∂x` (kinetic, nuclear attraction with the derivative of the operator
itself, and the frozen core's Coulomb and exchange) and `∂(pq|rs)/∂x`. **Not**
the overlap-derivative (reorthonormalisation) term, the response of the
orbital coefficients, the nuclear-repulsion derivative or the derivative of
the core's own energy; nor the gate cost of a preparation or the bias of an
inexact eigenstate.

The integral layer never forms a derivative-integral array, so each element
is recovered by polarisation of the density-contracted gradient:
`∂(pq|rs)/∂x = Q(D^{pq}+D^{rs}) − Q(D^{pq}) − Q(D^{rs})`. That is
`P(P+1)/2` gradient contractions for `P = m(m+1)/2` orbital pairs, so the
model is offered for **at most eight active orbitals**. The assembly agrees
with a five-point finite difference of the value integrals to 10⁻⁸ Eh/bohr,
for H₂ and for LiH with a frozen core, and the job's count equals the
estimator called directly on those finite-difference coefficients
(`tests/tests/force_cost_jobs.rs`).

The count is multiplied out as **plain arithmetic, labelled as such**: one
geometry step is one force; `optimization_steps` (default 30, the request's
number, not a prediction) times that; and each times the job's own
phase-estimation query count. For HCN's frontier pair at RHF/STO-3G:
6.94·10⁹ preparations for one force and 2.08·10¹¹ for thirty steps, each a
phase estimation of 9.35·10³ walk-operator queries.

**Refused**, in the estimator's own words and as the job's error unchanged:
`number_conserving_shadows` (no constant is held for its bound) and
`confidence = "estimate"` (the job prepares no state to take variances in).
Refused at the door: any job but a resource estimate with an active space;
ECP, X2C, periodic, retained-interaction, solvated and embedded jobs; the
enclosed diagnostic; and a job that keeps no dense integrals.

### The vibronic band: `[vibronic]`

```toml
[defaults.method]
method = "HF"
basis  = "STO-3G"

[vibronic]
mol     = { geom = "H 0 0 0\nH 0 0 0.74\n" }
initial = { charge = 0, mult = 1 }
final   = { charge = 1, mult = 2 }
max_quanta      = 14       # ceiling on total quanta of a final level (default 3)
broadening_fwhm = 300.0    # cm⁻¹, optional; presentation only
# max_orthogonality_defect = 0.05   # default
```

Two ground states of one molecule — a neutral and its cation for a
photoelectron band, a singlet and a triplet — because those are the only
states this engine optimises and takes Hessians of: **there is no
excited-state gradient** (no TDDFT, CIS or EOM gradient), so an excited
state cannot be one of the two. The template expands into `initial.opt`,
`final.opt` (`optimize`, each at its state's charge and multiplicity) and
`initial.freq`, `final.freq` (`frequencies` at each converged structure),
ordinary jobs with ordinary run ids. A state may give its own starting
structure (`final = { charge, mult, geom }`), atoms in the order of `mol`.

The vibronic step then reads the two stored harmonic analyses back into
`qemicore_opt::anharmonic::duschinsky::run`: mass-weighted Eckart alignment of
the two minima, the Duschinsky rotation `J = L′ᵀL` and displacement `K`, the
Huang–Rhys factors, both reorganisation energies, and the Franck–Condon
factors from the initial vibrationless level for every final level up to
`max_quanta`. Added from the two jobs: the 0–0 energy, electronic and with the
harmonic zero-point change, and each line's position (0–0 plus `Σ v′ω′`). The
report is the graph result's `vibronic` block — no `CalcResult` field — with
the sticks, the fraction of the band they hold (`captured`; below 0.99 it
warns `VIBRONIC_BAND_UNCAPTURED`), the orthogonality defect (above 10⁻³ it
warns `VIBRONIC_DUSCHINSKY_NOT_ORTHOGONAL`), and an optional Gaussian envelope
labelled as presentation.

**H₂ → H₂⁺ at HF/STO-3G** (tested): 5481.1 → 2745.2 cm⁻¹, bond 0.7122 →
1.0605 Å, `d` = 2.231, `S` = 2.488; 0–0 14.383 eV (electronic 14.553 eV).
The factors equal the overlaps of a displaced, frequency-changed oscillator
computed by quadrature from those two wavenumbers and bond lengths, and the
0–0 factor the closed form for two Gaussians. Relative to v = 2 the profile
at v = 0–3 is 12.0, 52.9, 100.0, 103.2 with its maximum at v = 3; the
measured He I progression peaks at v = 2 and reads 44.8, 92.2, 100.0, 96.9
(J. L. Gardner and J. A. R. Samson, *Vibrational intensity distributions in
the photoelectron spectrum of hydrogen*, NASA-CR-142931, 1975, Table 1). A
minimal basis softens the ion's vibration to 2745 cm⁻¹ (the H₂⁺ fundamental
is near 2190 cm⁻¹ and the harmonic H₂ value near 4400 cm⁻¹), overstates the
neutral's, and lengthens the shift, so its band is broader and peaks one
quantum late; the 0–0 energy is about 1 eV below the adiabatic ionisation
energy (about 15.43 eV). A comparison, not a validation.

**Refused**, by name: per-state structures whose atoms are not in the
molecule's order (no permutation is searched for), a charge and multiplicity
that do not fit the electrons, an atom, more modes or final levels than the
library takes, settings out of range — all before anything runs; and after the
steps, recorded in the report with no profile: an imaginary mode at either
minimum (the optimiser did not find a minimum), a change of mode count
between the states (a linear and a bent minimum, e.g. HCO⁺ and HCO), and a
Duschinsky matrix further from orthogonal than `max_orthogonality_defect`,
with the defect measured and reported (H₂O → H₂O⁺: 7.1·10⁻³).

Not in the profile, and listed on every result: hot bands (the initial state
is vibrationless), Herzberg–Teller terms, the electronic factor itself
(photoionisation cross-section or transition moment), anharmonicity of
either surface, axis switching beyond zeroth order, rotational structure.

### What the graph command does not implement

- **No concurrency between steps.** One at a time, by choice.
- **A graph is not a campaign row.** A graph request is JSON or TOML; the
  store holds its steps' results, its result document and its request
  document, which `--id` re-runs.
- **The climb is single points only**, at the structures of the first pass:
  no optimisation or frequency job is re-run at the rung the contract picks,
  and nothing is climbed without a target or for a quantity under Eckart
  tunnelling.
- **No saddle guess from the minima.** The barrier workflow does not run a
  band to find one.
- **No quantum energy.** The workflow estimates what three quantum single
  points would cost and how uncertain their differences would be; it runs
  none, and a force is costed, never measured.
- **Restricted closed-shell references only** for the quantum half, as the
  resource estimate itself requires.
- The active-space overlap recomputes two references per comparison; nothing
  is read from the store, which holds no orbitals.

## The agent surface

Four renderings over what already exists, and one protocol:

* **`qemicore capabilities`** — the engine as one JSON document, assembled from
  the tables the engine dispatches on: methods with parameters, defaults and
  ranges from the method cards, the property list the executor itself reads, the
  basis registry, the auxiliary sets, the Fock builds, the schema ids, the error
  catalogue and which codes carry remediations.
* **`qemicore plan`** — the run's identity, level, rationale, contract
  accounting, basis size, memory verdict and predicted cost, without running.
  The plan's id *is* the run's id, which a test holds.
* **`remediation`** — every refusal and warning that names a way through carries
  it as data: a JSON Patch (RFC 6902's `add`, `replace`, `remove`) against the
  job that triggered it, or a named alternative, with the effect and what it
  leads to. The numbers in a patch are computed, not quoted from the message —
  `TARGET_UNREACHABLE` offers the loosest target the ladder meets and the budget
  the target's level needs; `MEM_EXCEEDED` offers `df`, `direct` and the rise in
  `--memory-gib` that would fit. `tests/tests/remediation.rs` applies every patch
  the engine emits and holds that each yields success or a *different* code,
  because a remediation that loops is a budget sink for a caller that cannot
  tell.
* **`task.intent` and `task.experiment`** — the caller's reason and the campaign
  a job belongs to, recorded on `run` and never hashed.
* **`qemicore query`** — the finished results in a campaign or store file,
  filtered on the columns the store indexes for queries, error budget included ([Campaigns and the result store](#campaigns-and-the-result-store)).
* **`qemicore explain --db <file> --run <id>`** — one finished calculation
  from a store or campaign by its run id (or the full content hash): its report,
  or with `--json` the stored document with the row `query` lists. What "why
  did this run do what it did" means over a store: the plan it followed, its
  warnings and refusals with their remediations, its budget.
* **`qemicore serve`** — the same operations over the Model Context Protocol,
  JSON-RPC on stdin and stdout, one message per line: `capabilities`, `codes`,
  `manual`, `session`, `plan`, `run`, `graph`, `quantum`, `query`, `explain` — the last
  by a `code` or, over the session's store, by a `run_id`. Each returns its document as text and as
  `structuredContent`; a refusal is the failed result document with its
  remediations. The guardrails are per call and per session, because agents
  loop: a wall-time ceiling that cancels through the context and still returns a
  `CANCELLED` document, a memory ceiling a call may lower but never raise, and
  `--max-jobs`, and `--max-jobs-per-minute`, a rate on when runs start: a
  `run` past it is refused with the wait to retry after (the full set of
  guardrails is below). A job runs beside the loop rather than inside it, so
  `notifications/cancelled` naming the running request cancels it mid-run with
  the same `CANCELLED` document, `ping` is answered while it runs, and a `run`
  that sent `_meta.progressToken` receives `notifications/progress` on stdout —
  the same JSONL line stderr would carry, with a fraction or an iteration —
  before its response. `query` reads the file `serve --store` names and refuses when
  there is none — a `db` argument would be a filesystem read primitive wearing a
  chemistry tool's name. With `--http <127.0.0.1:PORT>` the same tools are
  served over HTTP (`POST /mcp`, a session per client sharing the store),
  loopback only unless `--allow-remote`, every request carrying a bearer
  token.

### Guardrails

**Guardrails, enforced by the library.** The ceilings live in
`qemicore_workflow::guardrails` — a `Session` with `Limits`, enforced in the
entry points the served interface calls (`admit_request`, `plan`,
`admit_run`, the run itself) rather than in the protocol loop — and every
refusal is a typed `guardrail/0.1` report: the limit, its scope, the ceiling,
what is used, the request's estimate, `retry_after` and a remediation in the
ordinary schema. Every limit has a finite default, listed under
`capabilities.guardrails` with the ceilings in force for the session:

| Limit | Scope | Default | Flag |
|---|---|---:|---|
| wall time | call / session | 3600 s / 86 400 s | `--max-seconds`, `--max-session-seconds` |
| memory | call / session | 4 GiB / 4 GiB | `--call-memory-gib`, `--memory-gib` |
| stored result bytes | call / session | 64 MiB / 1 GiB | `--max-call-disk-mib`, `--max-disk-mib` |
| jobs | session | 1000 | `--max-jobs` |
| job rate | session | 60 per minute | `--max-jobs-per-minute` |
| request rate | interface | 600 tool calls per minute | `--max-requests-per-minute` |
| concurrent calls | interface | 64 | `--max-concurrent-calls` |

`--limits <file.json>` sets any of them by name; a session or rate ceiling is
lifted only explicitly, by `unlimited` on the command line or `null` in the
file. Wall time is refused up front when the plan prices the job above the
ceiling or the session's remaining time, and otherwise cancelled at the
ceiling through `Ctx`, returning a complete `CANCELLED` document marked
`cancelled_by_guardrail`; memory is the call's `Ctx` limit; disk counts the
bytes of result documents recorded in the session's store (a result over the
allowance is returned but `not_recorded`); rates are token buckets on an
injectable clock. The codes are `GUARDRAIL_WALL_TIME`, `GUARDRAIL_MEMORY`,
`GUARDRAIL_JOBS`, `GUARDRAIL_DISK`, `GUARDRAIL_RATE` and
`GUARDRAIL_CONCURRENCY`. The `session` tool returns the ceilings and what the
session has used of them — requests, calls in flight, jobs, run seconds,
store bytes, refusals by code.

### The uncertainty report

**The uncertainty report.** Served `plan` and `run`, and `qemicore plan`,
attach an `uncertainty_report`: the dominant term of the budget with every
term's share (the Euler allocation of `qemicore_uq::propagate`), what would
reduce it — a JSON Patch on `/task/target`, or `irreducible` — and an
applicability verdict, the out-of-distribution flag of the calibration. It
is derived on request and never written into `CalcResult`, so no stored
result moves. No calibrated model in this build has certified coverage, so
the verdict is at best `unverified`.

### Explaining codes and results, and the structured manual

**`explain` and the manual.** `qemicore explain --code <CODE>` explains any
error, warning or guardrail code — meaning, the conditions that raise it,
its exit code and the way through — from a catalogue held to the raise sites
in both directions by a test; `explain --result <file>` explains a result
file, and `explain --db <f> --run <id>` a stored run (the full request only
for campaign rows, since the cache store keeps the request's hash).
`qemicore manual [--json | --check <path>]` and the served `manual` tool give
the structured manual — job fields from the schema source's serde attributes
and doc comments with resolved defaults, commands from the usage text, codes
from `explain` — committed as `doc/qemicore-manual.json` and byte-compared by
`--check`. That file is generated and current; this one is not.

### The conformance loop

**The conformance loop.** `tests/tests/agent_conformance.rs` is a
fixed-policy agent speaking JSON-RPC only: it tests a hypothesis, escalates
by the knob the uncertainty report names, stops with a typed verdict citing
`query` and `explain`, stops on the job, wall-time and rate guardrails, and
declines to decide when the model is out of distribution; the same loop
passes over the binary's stdio.

## Campaigns and the result store

A **campaign** is a SQLite container of pending jobs; `qemicore campaign` runs
each and writes the result back, counting failures from the result's own status
rather than from whether the call returned an error — most refusals come back as
a *successful call* carrying a failed document, which is the point of the
structured taxonomy.

Campaign execution consults the same database's content-hashed store through
the normal cache guards. Repeated compatible jobs retain separate queue/result
rows but reuse the calculation, with `run.cached = true` and the current row's
intent/experiment. Successful fresh results also become available to subsequent
`run --store` calls; failures are not memoized. A differing memory ceiling or
stale feature metadata causes recomputation. Completed campaign rows are not
rerun on restart. This new campaign memoization path is implemented under
verification; campaign execution remains serial, and the
cache-audit flags below apply to `run`, not `campaign`.

The runner uses `Campaign::try_claim` to execute a row only if this invocation
actually changed it from pending to running. A row claimed since the pending
list was read is skipped, and the final summary counts only this invocation's
completed results. The older `claim` API remains an idempotent state-change
request and does not report ownership. This claim-handling correction is under
verification; it does not introduce worker leases, automatic recovery of
abandoned running rows or a parallel worker pool.

The **store** memoizes by resolved content hash and engine version, and carries
the *current* caller's intent rather than the earlier one's. Reuse additionally
requires matching recorded native engine, `strong/fp64` tier and exact memory
ceiling. These checks are not source/toolchain/architecture attestation.

### The database file: journal mode, path collisions and foreign files

Persistent campaign/store databases use SQLite write-ahead logging (WAL), so
readers can retain a consistent snapshot while one writer commits. Anonymous
temporary and in-memory databases keep their native journal modes. This mode
and the shared guarded store connection are implemented under verification.
WAL is local concurrency support, not a distributed database or parallel worker
pool. **Close all database connections before copying only the main `.qdb`
file.** While connections are open, `-wal` and `-shm` sidecars may be present;
do not delete them or assume the main file alone includes committed results.
With `run --store`, request, result/report, temporary and export paths must not
alias the database or its SQLite sidecars. Collisions are refused before stale
output cleanup (or before generated cube writes); existing symlinks and Unix
hard links are checked as well. This is a path preflight, not protection against
another process maliciously replacing files between checks and writes.

Query rows and explained documents retain the exact selected occurrence's
payload, including its error terms and provenance. Repeated calculation hashes
are deduplicated after filtering and uncertainty ordering; equal-budget ties
prefer a campaign row, then the earliest submission. A cache replacement cannot
replace the terms of an older campaign result. Unreadable typed budgets cause
an error rather than a partial budget; a zero query limit returns no rows. This
source-row correction is implemented under verification.

Both file openers refuse databases tagged for another application and untagged
databases containing schema objects or a nonzero user version. Only an empty,
unversioned untagged file can become a new Qemicore database. Schema migration
and historical result indexing commit together; a failure leaves the previous
schema/version and stored data intact. These initialization safeguards are
implemented under verification.

### Cache verification

```sh
qemicore run --request job.json --output result.json --report report.md \
  --store results.qdb --verify-cache
qemicore run --request job.json --output result.json \
  --store results.qdb --verify-cache-every 10
```

`--verify-cache` recomputes every otherwise reusable entry using the native
engine. `--verify-cache-every N` selects approximately `1/N` distinct keys,
deterministically, for `N` from `1` through `1000000`. Repeated keys always
select the same bucket; this is not a fresh random draw per hit. These flags
require `--store`, are last-wins, and do not change the calculation's identity.
Cube/molden jobs bypass caching and refuse verification.

The additive `cache_audit` result/report records `not_reused`, `not_selected`,
`matched`, `mismatch`, or `recompute_failed`. Only a successfully recomputed and
compared entry can be `matched`. All typed scientific fields are compared,
including nested results, budgets, warnings and provenance. Only elapsed wall
time, cache-hit flag, caller intent/experiment and the audit record itself are
excluded. Streamed fingerprints locate changes, and matching fingerprints
are confirmed by exact canonical typed-JSON bytes. Finite floating-point bits
and signed zero are distinguished; JSON null/unavailable placeholders do not
retain arbitrary NaN payload bits. Reported differing paths are top-level JSON
pointers, not a detailed recursive diff. The projection is capped at `64 MiB`;
comparison storage is admitted against the context's memory budget and
cancellation remains cooperative.

Audited hits return fresh results with `run.cached` false (omitted in JSON).
A mismatch returns the fresh scientific payload but marks the result failed,
with `NUMERIC`, operation `cache/verify`, and CLI exit code `20`. A failed
recomputation retains its original error. In both cases, and on a match, the
stored entry remains untouched for inspection; no automatic repair occurs.
Misses or stale/incompatible entries follow normal execution and recording,
with `not_reused`, not a verification claim. An ordinary unaudited hit carries
no audit record. This is invocation-local evidence, not database-wide or
physical-accuracy certification. No external chemistry runtime or service is
used.

### Querying stored results

The queryable half is `qemicore query`, and this is the query that
motivates it:

```
qemicore query --db campaign.qdb --max-error "1 kcal/mol" --method MP2
```

Every filter is a column that the writer derived from the payload at the moment
it stored it — level, method, basis, formula, `task.experiment`, outcome, the
dominant error term, the confidence basis, and the total error itself in the
units `task.target` takes. Nothing in the query path parses a result document to
decide whether it matches, which is the whole difference between this and the
parsing script it replaces. Each row still comes back with its error terms,
because "which approximation dominates this number" is the question that makes
an interval actionable. `--json` is the agent's form, and `query` is a tool on
`qemicore serve`. Three filters make the store an agent's memory: `--origin`
(`campaign` or `store`), `--after <sequence>` (the store's insertion sequence,
which every row carries — results hold no times by design, so "what is new
since I last looked" is a sequence number) and `--has-block <name>` (a result
block that must be present, such as `coupled_cluster` or `dispersion`);
`--limit` caps the rows. `query --graphs` lists recorded graphs
([Workflow graphs, reaction networks and the barrier workflow: `graph`](#workflow-graphs-reaction-networks-and-the-barrier-workflow-graph)).

Three things the schema had to keep separate:

* **The queue's state is not the calculation's outcome.** A job that finished
  with warnings is `done` in the queue and `warn` in its result. Querying the
  first for the second would merge them silently, so `outcome` is its own
  column.
* **One calculation is one row.** The store's cache and the campaign's results
  live in one file by design, and a `finished_result` view unions
  them — a user asking about their results is asking about both. A calculation
  held by both sides is the same numbers by construction, same resolved hash and
  same engine version, so it is returned once and `origin` says where it was
  found.
* **The ceiling compares against the worse side.** The reported interval is
  two-sided and a filter is one number. A query for results within 1 kcal/mol
  that admitted one whose upper deviation was three would be answering a
  question nobody asked.

#### The container's first migration

This is the container's **first migration**, and the version rule was written
for it: `PRAGMA user_version` moves 1 → 2, the tables gain their columns, and
every row already in the file is re-indexed from its own payload — which is
correct rather than a guess precisely because the columns were never a second
definition of a result. A payload the migration cannot read stops it and names
the row. Skipping would produce a container that answers "every result below
1 kcal/mol" with a list that quietly omits one, and a wrong number with
provenance is the failure the whole error budget exists to prevent.
