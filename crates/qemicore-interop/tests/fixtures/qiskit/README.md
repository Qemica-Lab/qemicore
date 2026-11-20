# Qiskit fixtures

Files written or read by **Qiskit 2.4.2** (NumPy 2.4.6, Python 3.14.4,
macOS arm64), generated once, offline, on **2026-10-15** by the script
below, run from a local installation as

```sh
.venv/bin/python -I generate.py crates/qemicore-interop/tests/fixtures/qiskit
```

No test runs Python: `tests/qiskit_files.rs` reads these files and the
results Qiskit recorded.

| file | written by | what it is |
|---|---|---|
| `qiskit_*.qasm` | `qiskit.qasm3.dumps` | one program per circuit of the script |
| `qiskit_results.json` | the script | per circuit: Qiskit's instruction list, global phase, `Operator` and `Statevector` (unitary circuits), and whether `qasm3.loads_experimental` re-read Qiskit's own text; Qiskit's `STDGATES_INC_GATES` table; and what Qiskit made of the `ours_*` files |
| `ours_all_gates.qasm`, `ours_dynamic.qasm` | `qemicore_interop::qasm3::export` | written before the script ran; every gate of our set with a global phase, and a measure/reset/`if` circuit. The test rebuilds both from the same circuits and requires the same text |

## What Qiskit found

Qiskit → qemicore (verified):

- Every unitary program (Bell, GHZ, QFT(3) as a gate definition and
  decomposed, parameterised rotations bound to values, all of
  `stdgates.inc`, `cu`, barriers, nested and parameterised custom gates,
  named registers) reads to a matrix equal to Qiskit's `Operator` to 1e-12,
  and its first column to Qiskit's `Statevector`, at exactly the global
  phase Qiskit's conventions predict (below).
- 14 gates outside `stdgates.inc` (`sxdg`, `ecr`, `iswap`, `dcx`, `cs`,
  `csdg`, `csx`, `ccz`, `rccx`, `rzz`, `rxx`, `ryy`, `rzx`, `mcx`), which
  Qiskit writes as `gate` definitions, read to Qiskit's operator times −1:
  Qiskit drops the global phase of each definition it writes.
- The measure/reset and `if` programs read as Qiskit's instruction lists.
- `if … else` and an unbound parameter (`input float[64] theta;`) are
  refused by name.

Conventions of Qiskit's exporter, each pinned by a test:

- Qiskit's `UGate`, `U3Gate`, `U2Gate` are the OpenQASM 2 matrix and are
  written `U`, `u3`, `u2`; the OpenQASM 3 specification gives those names
  the global phases `e^{iθ/2}` (U) and `e^{-i(φ+λ)/2}` (u3, u2) relative to
  it. Harmless alone, a relative phase if such a gate is ever controlled.
- A circuit's global phase is not written (`qiskit_global_phase.qasm` has
  no `gphase`); Qiskit's own re-read of it is 0.176 away from the circuit.
- `cu(θ, φ, λ, γ)` means what `stdgates.inc` defines,
  `p(γ-θ/2) c; ctrl @ U(θ, φ, λ) c, t;` — which this reader now follows; it
  refused `cu` before this run because the specification's prose differs.
- Qiskit's `STDGATES_INC_GATES` names the same 32 gates as our `STDGATES`.

Naming, ours against Qiskit's: both use the `stdgates.inc` names for every
gate in it. For the two gates of our set that `stdgates.inc` lacks, we write
`inv @ sx` and `ctrl @ cz`; Qiskit writes `gate sxdg { s; h; s; }` (which
is `e^{iπ/4}·sxdg`) and `gate ccz { h; ccx; h; }` definitions instead.

qemicore → Qiskit (**not verified**): `qasm3.loads` needs the
`qiskit_qasm3_import` package, which is not installed. The experimental
reader `qasm3.loads_experimental` refused both of our files:
`ours_dynamic.qasm` at `reset` ("this statement is not yet handled"), and
`ours_all_gates.qasm` with this console message, its only error:

```
Error: NumGateQubitsError
    ╭─[no file:26:11]
 26 │ctrl @ cz q[2], q[0], q[1];
    │                  ╰──────── Near this point
```

That reader counts `cz`'s two qubits and not the control the modifier adds,
which the specification does add; it also refuses `reset`, `if` and gate
definitions in Qiskit's own output (`loads_experimental` in the results).

## The script, verbatim

```python
"""Write the Qiskit fixtures of qemicore-interop and read the files qemicore wrote.

Run once, offline, as `python -I generate.py <fixtures/qiskit>`. Qiskit builds
small circuits, writes each with `qiskit.qasm3.dumps`, and records the
circuit's own instruction list, operator and statevector. It then parses the
`ours_*.qasm` files that qemicore's exporter wrote (already in the directory)
with the only OpenQASM 3 reader this installation has,
`qiskit.qasm3.loads_experimental`, and records what it built. Everything goes
to files in that directory; the Rust tests read those and never run Python.
"""

import json
import math
import os
import platform
import sys
import traceback
import warnings

import numpy
import qiskit
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, qasm3
from qiskit.circuit import Parameter
from qiskit.circuit.library import (
    CSdgGate,
    CSGate,
    CSXGate,
    DCXGate,
    ECRGate,
    QFTGate,
    RCCXGate,
    U1Gate,
    U2Gate,
    U3Gate,
    iSwapGate,
)
from qiskit.quantum_info import Operator, Statevector

OUT = os.path.abspath(sys.argv[1])


def matrix(array):
    """A complex array as nested [re, im] pairs, full precision."""
    array = numpy.asarray(array)
    if array.ndim == 1:
        return [[float(z.real), float(z.imag)] for z in array]
    return [[[float(z.real), float(z.imag)] for z in row] for row in array]


def param(p):
    try:
        return float(p)
    except Exception:  # noqa: BLE001 - a block or an expression
        return str(p)


def instructions(qc):
    out = []
    for inst in qc.data:
        out.append(
            {
                "name": inst.operation.name,
                "qubits": [qc.find_bit(q).index for q in inst.qubits],
                "clbits": [qc.find_bit(c).index for c in inst.clbits],
                "params": [param(p) for p in inst.operation.params],
            }
        )
    return out


def is_unitary(qc):
    try:
        Operator(qc)
        return True
    except Exception:  # noqa: BLE001
        return False


def describe(qc):
    entry = {
        "num_qubits": qc.num_qubits,
        "num_clbits": qc.num_clbits,
        "global_phase": param(qc.global_phase),
        "instructions": instructions(qc),
    }
    if qc.num_parameters == 0 and is_unitary(qc):
        entry["operator"] = matrix(Operator(qc).data)
        entry["statevector"] = matrix(Statevector.from_instruction(qc).data)
    return entry


def error_text(exc):
    return f"{type(exc).__name__}: {exc}"


# ───────────────────────────── circuits ─────────────────────────────

circuits = {}

qc = QuantumCircuit(2)
qc.h(0)
qc.cx(0, 1)
circuits["bell"] = qc

qc = QuantumCircuit(3)
qc.h(0)
qc.cx(0, 1)
qc.cx(1, 2)
circuits["ghz3"] = qc

qc = QuantumCircuit(3)
qc.append(QFTGate(3), [0, 1, 2])
circuits["qft3_gate"] = qc
circuits["qft3_decomposed"] = qc.decompose()

theta = Parameter("theta")
phi = Parameter("phi")
qc = QuantumCircuit(3)
qc.rx(theta, 0)
qc.ry(phi, 1)
qc.rz(theta + phi, 2)
qc.p(math.pi / 4, 0)
qc.u(theta, phi, 0.5, 1)
qc.append(U1Gate(math.pi / 8), [2])
qc.append(U2Gate(0.3, -0.4), [0])
qc.append(U3Gate(1.1, 2.2, -3.3), [1])
qc.crx(0.3, 0, 1)
qc.cry(-0.7, 1, 2)
qc.crz(1.9, 2, 0)
qc.cp(theta, 1, 2)
circuits["rotations"] = qc.assign_parameters(
    {theta: 0.6180339887498949, phi: -2.0943951023931953}
)

qc = QuantumCircuit(1)
qc.rx(theta, 0)
circuits["parameter_unbound"] = qc

qc = QuantumCircuit(2, 2)
qc.h(0)
qc.cx(0, 1)
qc.measure(0, 0)
qc.reset(0)
qc.x(0)
qc.measure(1, 1)
circuits["measure_reset"] = qc

qc = QuantumCircuit(2, 2)
qc.h(0)
qc.measure(0, 0)
with qc.if_test((qc.clbits[0], 1)):
    qc.x(1)
qc.measure(1, 1)
circuits["conditional"] = qc

qc = QuantumCircuit(2, 1)
qc.h(0)
qc.measure(0, 0)
with qc.if_test((qc.clbits[0], 1)) as else_:
    qc.x(1)
with else_:
    qc.h(1)
circuits["if_else"] = qc

qc = QuantumCircuit(2)
qc.h(0)
qc.barrier()
qc.cx(0, 1)
qc.barrier(0)
circuits["barrier"] = qc

entangle = QuantumCircuit(2, name="entangle")
entangle.h(0)
entangle.cx(0, 1)
a = Parameter("a")
zz = QuantumCircuit(2, name="zzphase")
zz.cx(0, 1)
zz.rz(a, 1)
zz.cx(0, 1)
nested = QuantumCircuit(3, name="nested")
nested.append(entangle.to_gate(), [0, 1])
nested.ccx(0, 1, 2)
qc = QuantumCircuit(3)
qc.append(entangle.to_gate(), [0, 1])
qc.append(zz.to_gate(), [1, 2])
qc.append(nested.to_gate(), [2, 0, 1])
circuits["custom_gates"] = qc.assign_parameters({a: 0.37})

qc = QuantumCircuit(3)
for name in ["x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "id"]:
    getattr(qc, name)(0)
qc.rx(0.11, 1)
qc.ry(0.22, 1)
qc.rz(0.33, 1)
qc.p(0.44, 2)
qc.u(0.55, 0.66, 0.77, 2)
qc.cx(0, 1)
qc.cy(1, 2)
qc.cz(2, 0)
qc.ch(0, 2)
qc.cp(0.88, 1, 0)
qc.crx(0.99, 2, 1)
qc.cry(1.01, 0, 2)
qc.crz(1.12, 1, 2)
qc.swap(0, 1)
qc.ccx(0, 1, 2)
qc.cswap(2, 0, 1)
circuits["stdgates"] = qc

qc = QuantumCircuit(2)
qc.h(0)
qc.h(1)
qc.cu(0.3, 0.5, 0.7, 0.9, 0, 1)
circuits["cu"] = qc

qc = QuantumCircuit(4)
qc.h([0, 1, 2, 3])
qc.sxdg(0)
qc.append(ECRGate(), [0, 1])
qc.append(iSwapGate(), [1, 2])
qc.append(DCXGate(), [2, 3])
qc.append(CSGate(), [0, 2])
qc.append(CSdgGate(), [1, 3])
qc.append(CSXGate(), [3, 0])
qc.ccz(0, 1, 2)
qc.append(RCCXGate(), [1, 2, 3])
qc.rzz(0.4, 0, 3)
qc.rxx(0.2, 1, 2)
qc.ryy(-0.6, 2, 3)
qc.rzx(0.9, 3, 1)
qc.mcx([0, 1, 2], 3)
circuits["extended_gates"] = qc

qc = QuantumCircuit(1, global_phase=0.25)
qc.h(0)
circuits["global_phase"] = qc

ra = QuantumRegister(2, "a")
rb = QuantumRegister(1, "b")
qc = QuantumCircuit(ra, rb)
qc.h(ra[0])
qc.cx(ra[0], rb[0])
qc.ry(0.3, ra[1])
qc.cz(ra[1], rb[0])
circuits["registers"] = qc

# ───────────────────────────── run ─────────────────────────────

results = {
    "versions": {
        "qiskit": qiskit.__version__,
        "numpy": numpy.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
    },
    "stdgates_inc_gates": [],
    "circuits": {},
    "ours": {},
}

for gate in qasm3.STDGATES_INC_GATES:
    try:
        results["stdgates_inc_gates"].append(
            {"name": gate.name, "constructor": getattr(gate.constructor, "__name__", str(gate.constructor))}
        )
    except Exception as exc:  # noqa: BLE001
        results["stdgates_inc_gates"].append({"error": error_text(exc), "repr": repr(gate)})

for name, qc in circuits.items():
    entry = {"file": f"qiskit_{name}.qasm"}
    try:
        text = qasm3.dumps(qc)
        with open(os.path.join(OUT, entry["file"]), "w") as f:
            f.write(text)
        entry.update(describe(qc))
    except Exception as exc:  # noqa: BLE001
        entry["error"] = error_text(exc)
        entry["traceback"] = traceback.format_exc()
        results["circuits"][name] = entry
        continue
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            back = qasm3.loads_experimental(text)
        entry["loads_experimental"] = "parsed"
        if "operator" in entry and is_unitary(back):
            diff = numpy.abs(Operator(back).data - Operator(qc).data).max()
            entry["loads_experimental_operator_max_diff"] = float(diff)
    except Exception as exc:  # noqa: BLE001
        entry["loads_experimental"] = error_text(exc)
    results["circuits"][name] = entry

for file in sorted(os.listdir(OUT)):
    if not (file.startswith("ours_") and file.endswith(".qasm")):
        continue
    with open(os.path.join(OUT, file)) as f:
        text = f.read()
    entry = {}
    try:
        qasm3.loads(text)
        entry["loads"] = "parsed"
    except Exception as exc:  # noqa: BLE001
        entry["loads"] = error_text(exc)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            back = qasm3.loads_experimental(text)
        entry["loads_experimental"] = "parsed"
        entry.update(describe(back))
    except Exception as exc:  # noqa: BLE001
        entry["loads_experimental"] = error_text(exc)
        entry["traceback"] = traceback.format_exc()
    results["ours"][file] = entry

with open(os.path.join(OUT, "qiskit_results.json"), "w") as f:
    json.dump(results, f, indent=1)
    f.write("\n")

for name, entry in results["circuits"].items():
    print(name, entry.get("error", "ok"), entry.get("loads_experimental"))
for file, entry in results["ours"].items():
    print(file, entry["loads"][:80], "|", entry["loads_experimental"][:200])
```
