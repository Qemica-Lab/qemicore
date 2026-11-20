"""Run Qemicore's exported OpenQASM 3 with Qiskit and write the result back.

A thin adapter: it takes the text ``qemicore_interop::qasm3``
exported and the circuit hash ``qemicore_interop::hardware::program_hash``
gave it, loads the text with ``qiskit.qasm3.loads``, transpiles it for the
backend it is handed, runs it, and writes a ``qemicore.hardware-result``
version 1 document, which ``qemicore_interop::hardware::run`` reads. It never
imports ``qemicore``, and Qemicore never imports it: the two meet in files.

The backend is whatever Qiskit object the caller passes. Qiskit's local
``BasicSimulator`` and ``GenericBackendV2`` and the ``StatevectorSampler``
primitive are what the tests use; an IBM Quantum backend from
``qiskit_ibm_runtime`` is submitted through that package's ``SamplerV2``,
imported only when such a backend is passed. No account, token or network
access is touched by this package itself.
"""

from .adapter import (
    CLBIT_ORDER,
    FORMAT_NAME,
    VERSION,
    AdapterError,
    Program,
    calibration,
    check_document,
    load,
    run,
    run_sampler,
    write,
)

__version__ = "0.1.0"

__all__ = [
    "CLBIT_ORDER",
    "FORMAT_NAME",
    "VERSION",
    "AdapterError",
    "Program",
    "__version__",
    "calibration",
    "check_document",
    "load",
    "run",
    "run_sampler",
    "write",
]
