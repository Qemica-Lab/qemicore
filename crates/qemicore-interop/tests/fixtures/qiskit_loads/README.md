# Qiskit reads our OpenQASM 3

Programs written by `qemicore_interop::qasm3::export` and read by **Qiskit
2.4.2**'s full OpenQASM 3 importer, `qiskit.qasm3.loads`, which uses
**`qiskit_qasm3_import` 0.6.0** and the reference parser **`openqasm3`
1.0.1** (NumPy 2.5.4, Python 3.14.4, macOS 27 arm64). Generated once,
offline, on **2026-10-18**. No test runs Python: `tests/qiskit_reads_ours.rs`
reads these files and what Qiskit built.

The application venv has Qiskit 2.4.2 but not
`qiskit_qasm3_import`, so this run used a separate, throw-away venv outside
the repository (`python3 -m venv …; pip install qiskit==2.4.2
qiskit-qasm3-import pytest`); nothing from it is in the repository except
these outputs.

| file | written by | what it is |
|---|---|---|
| `ours_*.qasm` | `qasm3::export`, through the ignored test `write_the_programs_for_qiskit` (`QEMICORE_INTEROP_FIXTURE_OUT=<dir> cargo test -p qemicore-interop --test qiskit_reads_ours -- --ignored`) | Bell and GHZ(3) with measurement, one second-order Trotter step of a two-qubit Hamiltonian with an identity offset, a measured two-bit phase estimation over a one-qubit Trotter step, every gate of the set with a global phase, and a measure/reset/`if` circuit |
| `qiskit_loads.json` | the script below | per program: whether `loads` parsed it, its qubit and clbit counts, global phase, instruction list (each `if_else` with its condition and block), and — for programs with no reset or control flow — the `Operator` of the circuit with its final measurements removed |

## What Qiskit found

- **Every program parses**, and Qiskit's operator of each unitary part
  equals ours entry by entry to 1e-12 **with no phase between them**:
  `gphase` is carried into Qiskit's global phase (0.3 for
  `ours_all_gates.qasm`, 0.329 = 0.47·0.7 for the Trotter step), and
  `inv @ sx` and `ctrl @ cz` with three operands are read as `sxdg` and a
  doubly controlled Z. The dynamic program reads as our instruction list
  one for one, each `if (c[0]) { g }` as an `if_else` on clbit 0 equal to
  `true` whose block is `g`.
- **The reproducer.** Before 2026-10-18 the exporter wrote a condition as
  `if (c[0] == 1) { … }`. Qiskit refused that file
  (`../qiskit/ours_dynamic.qasm`, written 2026-10-15), recorded under
  `before_2026_10_18`:
  `QASM3ImporterError: "9,4: conditions must be 'bit == const bool' or
  'bitarray == const int', not 'bit == const int'"`.
  The OpenQASM 3 specification (`source/language/types.rst`, read
  2026-10-18 on `main`) says plainly that "it is legal to use a
  `bit`-valued expression as the condition of an `if` statement". It does
  not settle `bit == 1`: `bit` is one of the "special" classical types, and
  "Standard and special classical types may only mix in expressions with
  operators defined for those mixed types, otherwise explicit casts must be
  provided"; no `==` between `bit` and `int` is defined. A reader can reach
  it only through the rule that a scalar `bit` is interchangeable with
  `bool` in an expression, then `bool` promoted to `int` — a reading Qiskit
  does not take. So the old text was at best ambiguous under the
  specification, not merely outside one reader; the exporter now writes
  `if (c[i]) { … }`, the form the specification states, and no
  Qiskit-specific dialect was needed. The reader still takes
  `c[i] == 1` and `c[i] == true`.
- The 2026-10-15 `../qiskit/ours_all_gates.qasm`, which the experimental
  reader `loads_experimental` refused at `ctrl @ cz q[2], q[0], q[1];`, is
  the same text as today's export and is read by `loads`: that refusal was
  the experimental reader's.

What this does not show: that Qiskit's *transpiler* or any device accepts
these programs (that is the adapter's run, `../hardware/`), or that any
other reader (Cirq, pytket, a vendor toolchain) does.

## The script, verbatim

Run as `python -I loads.py crates/qemicore-interop/tests/fixtures/qiskit_loads crates/qemicore-interop/tests/fixtures/qiskit`.

```python
"""Read the OpenQASM 3 programs qemicore exported with Qiskit's full importer.

Run once, offline, as `python -I loads.py <fixtures/qiskit_loads> <fixtures/qiskit>`.
Each `ours_*.qasm` file in the first directory is parsed with `qiskit.qasm3.loads`
(which uses the `qiskit_qasm3_import` package); what Qiskit built is recorded:
its instruction list (with the block of every `if_else`) and, when the circuit
has no control flow or reset, the `Operator` of the circuit with its final
measurements removed. The 2026-10-15 export of the dynamic circuit, in the
second directory, is parsed too, as the reproducer of the refusal that led to
the change of the exporter. Everything goes to `qiskit_loads.json` in the first
directory; the Rust tests read that and never run Python.
"""

import json
import os
import platform
import sys

import numpy
import openqasm3
import qiskit
import qiskit_qasm3_import
from qiskit import qasm3
from qiskit.quantum_info import Operator

OUT = os.path.abspath(sys.argv[1])
OLD = os.path.abspath(sys.argv[2])


def matrix(array):
    return [[[float(z.real), float(z.imag)] for z in row] for row in numpy.asarray(array)]


def param(p):
    try:
        return float(p)
    except Exception:  # noqa: BLE001
        return str(p)


def instruction(qc, inst):
    entry = {
        "name": inst.operation.name,
        "qubits": [qc.find_bit(q).index for q in inst.qubits],
        "clbits": [qc.find_bit(c).index for c in inst.clbits],
    }
    if inst.operation.name == "if_else":
        target, value = inst.operation.condition
        entry["condition"] = {"clbit": qc.find_bit(target).index, "value": value}
        body = inst.operation.blocks[0]
        entry["body"] = [instruction(qc, i) for i in body.data]
        entry["else"] = inst.operation.blocks[1] is not None if len(inst.operation.blocks) > 1 else False
    else:
        entry["params"] = [param(p) for p in inst.operation.params]
    return entry


def describe(qc):
    entry = {
        "num_qubits": qc.num_qubits,
        "num_clbits": qc.num_clbits,
        "global_phase": param(qc.global_phase),
        "instructions": [instruction(qc, i) for i in qc.data],
    }
    names = {i.operation.name for i in qc.data}
    if not names & {"if_else", "reset", "while_loop", "for_loop", "switch_case"}:
        entry["operator"] = matrix(Operator(qc.remove_final_measurements(inplace=False)).data)
    return entry


results = {
    "versions": {
        "qiskit": qiskit.__version__,
        "qiskit_qasm3_import": qiskit_qasm3_import.__version__,
        "openqasm3": openqasm3.__version__,
        "numpy": numpy.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    },
    "programs": {},
    "before_2026_10_18": {},
}


def load(path):
    with open(path) as f:
        text = f.read()
    try:
        qc = qasm3.loads(text)
    except Exception as exc:  # noqa: BLE001
        return {"loads": f"{type(exc).__name__}: {exc}"}
    entry = {"loads": "parsed"}
    entry.update(describe(qc))
    return entry


for file in sorted(os.listdir(OUT)):
    if file.startswith("ours_") and file.endswith(".qasm"):
        results["programs"][file] = load(os.path.join(OUT, file))
for file in ["ours_dynamic.qasm", "ours_all_gates.qasm"]:
    results["before_2026_10_18"][file] = load(os.path.join(OLD, file))

with open(os.path.join(OUT, "qiskit_loads.json"), "w") as f:
    json.dump(results, f, indent=1)
    f.write("\n")

for group in ["programs", "before_2026_10_18"]:
    for file, entry in results[group].items():
        print(group, file, entry["loads"][:200])
```
