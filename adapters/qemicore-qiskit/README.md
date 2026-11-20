# qemicore-qiskit

A thin Qiskit adapter for Qemicore. It is a separate
Python package, versioned on its own (0.1.0), outside the Rust workspace, and
installed as the `qiskit` extra of `qemicore-py` (`pip install
qemicore[qiskit]`) or on its own. Qiskit is a dependency of this package and
never of Qemicore: the two meet in files.

```
qemicore (Rust)                         this package (Python)
───────────────                         ─────────────────────
Submission::openqasm3(circuit)  ──►  OpenQASM 3 text + circuit hash
                                         qiskit.qasm3.loads
                                         transpile for the backend
                                         backend.run / SamplerV2
hardware::run(document)         ◄──  qemicore.hardware-result v1 JSON
HardwareResult::outcomes(submission)
```

```python
from qiskit.providers.basic_provider import BasicSimulator
import qemicore_qiskit
from qemicore_qiskit import Program

program = Program(text=open("bell.qasm").read(), circuit_hash="17851696…")
document = qemicore_qiskit.run([program], BasicSimulator(), shots=4000, seed=7)
qemicore_qiskit.write(document, "bell.result.json")
```

- `run(programs, backend, shots=…, seed=…, optimization_level=1)` loads each
  program, transpiles it for `backend` with Qiskit's preset pass manager,
  runs all of them as one job and returns the document: per circuit the
  counts (keys with `c[0]` rightmost, `clbit_order: "c0_rightmost"`), the
  layout onto physical qubits, transpilation metadata; and the backend's
  calibration from its `Target`.
- A `qiskit_ibm_runtime` backend is submitted through that package's
  `SamplerV2`. `qiskit-ibm-runtime` is the optional `ibm` extra and is
  imported only when such a backend is passed; this package handles no
  account, token or network itself. **This path has never run**: the tests
  use Qiskit's local `BasicSimulator`, `GenericBackendV2` and
  `StatevectorSampler` only.
- `run_sampler(programs, sampler, shots=…)` runs untranspiled programs on a
  `BaseSamplerV2` primitive that takes abstract circuits.
- `check_document` holds a document to the count rules of the Rust reader
  (key width, non-negative integers, shots = sum) before it is written.

The document format is defined in `crates/qemicore-interop/src/hardware.rs`.

## Tests

```sh
python -I -m pytest adapters/qemicore-qiskit/tests
```

with this package, `qiskit` and `qiskit-qasm3-import` installed. The tests
run Bell and GHZ(3) — the programs Qemicore exported, committed with their
hashes under `crates/qemicore-interop/tests/fixtures/hardware/` — on the
local simulators with fixed seeds. The Rust tests read the documents this
adapter wrote from them (`tests/hardware.rs`).

## Other vendors: not built

- **Google (Cirq)** — not built. No Cirq code, test or fixture exists.
- **Quantinuum (pytket)** — not built. No pytket code, test or fixture
  exists.
- **Other fault-tolerant systems** — none. Qemicore's QIR export
  (`qir_llvm`) is the route a QIR-consuming toolchain would take; it has
  been parsed by an LLVM, and no QIR consumer has been run.

An adapter for any of them would load the exported OpenQASM 3 or QIR with
that vendor's SDK, run it, and write the same document, stating its SDK's
bit order in `clbit_order` (the format takes `c0_rightmost` and
`c0_leftmost` and has no default). How each SDK reads OpenQASM 3 and orders
its measurement keys was not checked for this package and would be the
first thing such an adapter's tests pin. Each would be its own package beside this one, with its own version, and a
`qemicore-py` extra.
