"""Qiskit side of the H2/STO-3G QPE comparison.

    python -I qk.py aer    <qemicore.qasm>   # qemicore's circuit on Aer statevector
    python -I qk.py sv     <qemicore.qasm>   # qemicore's circuit on quantum_info.Statevector
    python -I qk.py native <steps>           # Qiskit-built QPE (PauliEvolutionGate, SuzukiTrotter 2) on Aer

Prints one JSON line: stage seconds, gate count, phase-register distribution near the peak.
"""
import json
import re
from pathlib import Path
import sys
import resource
import time

T0 = time.perf_counter()
import numpy as np  # noqa: E402
from qiskit import QuantumCircuit, qasm2, transpile  # noqa: E402

T_IMPORT = time.perf_counter()
SHOTS = 1 << 20
BITS = 8
SYSTEM = [0, 1, 2, 3]
PHASE = list(range(4, 4 + BITS))
BASIS = ["cx", "rz", "h", "s", "sdg", "t", "tdg", "x", "sx", "swap"]


def from_qemicore(path):
    text = open(path).read()
    text = text.replace("OPENQASM 3.0;", "OPENQASM 2.0;").replace('include "stdgates.inc";', 'include "qelib1.inc";')
    text = re.sub(r"qubit\[(\d+)\] q;", r"qreg q[\1];", text)
    text = re.sub(r"gphase\([^)]*\);\n", "", text)  # global phase: no effect on probabilities
    return qasm2.loads(text, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)


def hamiltonian():
    """Same Jordan-Wigner operator as ref.py (qubit j = bit j, Qiskit's little-endian too)."""
    from qiskit.quantum_info import SparsePauliOp
    import runpy, io, contextlib
    argv, sys.argv = sys.argv, ["ref.py"]
    with contextlib.redirect_stdout(io.StringIO()):
        ns = runpy.run_path(str(Path(__file__).with_name("ref.py")))
    sys.argv = argv
    return SparsePauliOp.from_operator(ns["H"]).simplify(atol=1e-12)


def native(steps):
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.synthesis import SuzukiTrotter
    try:
        from qiskit.circuit.library import phase_estimation as pe_fn
    except ImportError:
        pe_fn = None
    op = hamiltonian()
    evo = QuantumCircuit(4)
    evo.append(PauliEvolutionGate(op, time=1.0, synthesis=SuzukiTrotter(order=2, reps=steps)), range(4))
    pe = pe_fn(BITS, evo) if pe_fn else __import__("qiskit.circuit.library", fromlist=["PhaseEstimation"]).PhaseEstimation(BITS, evo)
    qc = QuantumCircuit(4 + BITS)
    qc.x([0, 1])  # HF: initial basis '1100'
    # phase_estimation lays out evaluation qubits first, then the system register
    qc.compose(pe, qubits=PHASE + SYSTEM, inplace=True)
    return qc, len(op)


def phase_counts(counts):
    """Aer count keys are big-endian over the measured clbits; clbit k = PHASE[k]."""
    out = np.zeros(1 << BITS)
    for key, n in counts.items():
        out[int(key, 2)] += n
    return out


def reversed_bits(dist):
    """Qiskit's phase_estimation reads its register bit-reversed (no swaps in its inverse QFT)."""
    out = np.zeros_like(dist)
    for m in range(len(dist)):
        out[int(format(m, f"0{BITS}b")[::-1], 2)] = dist[m]
    return out


def main():
    mode, arg = sys.argv[1], sys.argv[2]
    stages = {"import": T_IMPORT - T0}
    rss = {}
    mark = lambda name: rss.__setitem__(name, round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20))
    t = time.perf_counter()
    extra = {}
    if mode in ("aer", "sv"):
        qc = from_qemicore(arg)
    else:
        qc, extra["pauli_terms"] = native(int(arg))
    stages["build"] = time.perf_counter() - t
    mark("build")
    if mode == "native":
        t = time.perf_counter()
        qc = transpile(qc, basis_gates=BASIS, optimization_level=1)
        stages["transpile"] = time.perf_counter() - t
        mark("transpile")
    gates = sum(qc.count_ops().values())
    t = time.perf_counter()
    if mode == "sv":
        from qiskit.quantum_info import Statevector
        sv = Statevector(qc)
        stages["simulate"] = time.perf_counter() - t
        mark("simulate")
        t = time.perf_counter()
        probs = sv.probabilities(PHASE)  # index bit k = PHASE[k]
        rng = np.random.default_rng(7)
        dist = np.bincount(rng.choice(len(probs), size=SHOTS, p=probs / probs.sum()), minlength=len(probs))
        stages["sample"] = time.perf_counter() - t
        mark("sample")
    else:
        from qiskit_aer import AerSimulator
        sim = AerSimulator(method="statevector", max_parallel_threads=1, max_parallel_experiments=1,
                           max_parallel_shots=1, statevector_parallel_threshold=64, seed_simulator=7)
        qc = qc.copy()
        qc.add_register(__import__("qiskit").ClassicalRegister(BITS, "m"))
        qc.measure(PHASE, list(range(BITS)))
        tq = transpile(qc, sim, optimization_level=0)
        stages["aer_prepare"] = time.perf_counter() - t
        mark("aer_prepare")
        t = time.perf_counter()
        res = sim.run(tq, shots=SHOTS).result()
        stages["simulate"] = time.perf_counter() - t
        stages["aer_reported"] = res.time_taken
        dist = phase_counts(res.get_counts())
    if mode == "native":
        dist = reversed_bits(dist)
    p = dist / dist.sum()
    print(json.dumps({"mode": mode, "arg": arg, "gates": gates, "stages": stages, "max_rss_mb_after": rss,
                      "peak": {int(m): round(float(p[m]), 4) for m in np.argsort(-p)[:3]},
                      "counts": dist.astype(int).tolist(), **extra}))


if __name__ == "__main__":
    main()
