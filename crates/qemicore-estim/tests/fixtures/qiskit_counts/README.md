# Imported-counts fixture

`xx_plus_yy_counts.json` is a count dictionary produced once by Qiskit 2.4.2
(Python 3.14.4, on 2026-11-16) and written in the `qemicore.sqd-counts/1`
format of `qemicore_estim::sample_diagonalisation::import_counts`. Nothing in
the build or the tests runs Python; `tests/sqd_extensions.rs` reads the file.

It fixes the two conventions the format has to get right against a real
Qiskit output: the key order (`"qubit_0_last"`: the last character of a key
is qubit 0) and the alpha-then-beta register (`"alpha_then_beta"`: qubit `p`
is orbital `p` with alpha spin, qubit `3 + p` with beta spin).

The circuit, on six qubits: `X` on qubits 0, 1 and 3 (alpha orbitals 0 and 1,
beta orbital 0), then `XXPlusYYGate(1.1, 0)` on qubits (1, 2) and
`XXPlusYYGate(2.0, 0)` on qubits (3, 4). The gate moves the excitation between
its two qubits with probability `sin²(θ/2)`, so the four outcomes have the
probabilities `cos²(0.55)·cos²(1) = 0.2122`, `sin²(0.55)·cos²(1) = 0.0798`,
`cos²(0.55)·sin²(1) = 0.5146` and `sin²(0.55)·sin²(1) = 0.1934`, which Qiskit's
`probabilities_dict` reported for the keys `001011`, `001101`, `010011` and
`010101`. The test compares the 4096 sampled counts with the same
probabilities computed by the sector simulator.

Generated with:

```python
"""One-time generator of the imported-counts fixture.

A 6-qubit register in the alpha-then-beta layout (qubit p is orbital p with
alpha spin, qubit 3 + p with beta spin; three orbitals, two alpha electrons
and one beta electron). The circuit fills alpha orbitals 0 and 1 and beta
orbital 0, then moves alpha 1 partly into alpha 2 and beta 0 partly into
beta 1 with number-conserving XX+YY rotations. The counts are Qiskit's own
`Statevector.sample_counts`, written with Qiskit's key order (the last
character of a key is qubit 0).
"""
import json
import sys

import qiskit
from qiskit import QuantumCircuit
from qiskit.circuit.library import XXPlusYYGate
from qiskit.quantum_info import Statevector

out = sys.argv[1]
theta_alpha, theta_beta = 1.1, 2.0
circuit = QuantumCircuit(6)
circuit.x(0)
circuit.x(1)
circuit.x(3)
circuit.append(XXPlusYYGate(theta_alpha, 0.0), [1, 2])
circuit.append(XXPlusYYGate(theta_beta, 0.0), [3, 4])
state = Statevector.from_instruction(circuit)
shots = 4096
state.seed(20261116)
counts = state.sample_counts(shots)
probabilities = {k: float(v) for k, v in state.probabilities_dict().items() if v > 1e-15}
record = {
    "schema": "qemicore.sqd-counts/1",
    "qubits": 6,
    "bit_order": "qubit_0_last",
    "spin_orbitals": "alpha_then_beta",
    "source": (
        f"qiskit {qiskit.__version__} Statevector.sample_counts, {shots} shots, seed 20261116; "
        f"X on qubits 0, 1, 3, then XXPlusYYGate({theta_alpha}, 0) on (1, 2) and "
        f"XXPlusYYGate({theta_beta}, 0) on (3, 4)"
    ),
    "counts": {k: int(v) for k, v in sorted(counts.items())},
}
with open(out, "w") as handle:
    json.dump(record, handle, indent=2)
    handle.write("\n")
print(json.dumps({"probabilities": probabilities, "counts": record["counts"]}, indent=1))
```
