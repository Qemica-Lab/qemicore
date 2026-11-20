"""The adapter: load, transpile, run, and write the hardware-result document.

The document is specified in ``qemicore_interop::hardware`` (Rust); this
module writes version 1 of it and checks, before returning one, the rules
that reader would otherwise refuse the file for, so a bad run fails here,
next to its cause.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import re
from typing import Any, Callable, Sequence

import qiskit
from qiskit import QuantumCircuit, qasm3
from qiskit.transpiler import generate_preset_pass_manager

FORMAT_NAME = "qemicore.hardware-result"
VERSION = 1

#: Qiskit prints a count's key with classical bit 0 last: the key read as a
#: binary number is the outcome.
CLBIT_ORDER = "c0_rightmost"

#: The register Qemicore's exporter declares.
REGISTER = "c"

_HASH = re.compile(r"^[0-9a-f]{64}$")


class AdapterError(ValueError):
    """A program, backend or result the adapter will not turn into a document."""


@dataclasses.dataclass(frozen=True)
class Program:
    """One exported program and the hash Qemicore gave it."""

    text: str
    circuit_hash: str
    name: str | None = None

    def __post_init__(self) -> None:
        if not _HASH.match(self.circuit_hash):
            raise AdapterError(
                f"{self.circuit_hash!r} is not a circuit hash: 64 lower-case hex digits, "
                "as qemicore_interop::hardware::program_hash writes"
            )


def _now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _timestamp(moment: datetime.datetime) -> str:
    text = moment.astimezone(datetime.timezone.utc).isoformat(timespec="milliseconds")
    return text.replace("+00:00", "Z")


def load(program: Program) -> QuantumCircuit:
    """The circuit Qiskit reads from the exported text.

    Qemicore's exporter writes one quantum register ``q`` and at most one
    classical register ``c``; anything else did not come from it.
    """
    try:
        circuit = qasm3.loads(program.text)
    except Exception as exc:  # noqa: BLE001 - the importer's own error types vary
        raise AdapterError(f"Qiskit did not read the program: {type(exc).__name__}: {exc}") from exc
    names = [r.name for r in circuit.cregs]
    if circuit.num_clbits and names != [REGISTER]:
        raise AdapterError(f"the program declares classical registers {names}, not one register `c`")
    return circuit


def _is_runtime(backend: Any) -> bool:
    return type(backend).__module__.startswith("qiskit_ibm_runtime")


def _describe(backend: Any, vendor: str | None, simulator: bool | None) -> dict[str, Any]:
    module = type(backend).__module__
    if vendor is None:
        vendor = "ibm" if _is_runtime(backend) else "qiskit"
    if simulator is None:
        if _is_runtime(backend):
            simulator = bool(backend.configuration().simulator)
        elif module.startswith(("qiskit.providers.basic_provider", "qiskit.providers.fake_provider", "qiskit.primitives")):
            simulator = True
        else:
            raise AdapterError(
                f"cannot tell whether {type(backend).__name__} is a simulator; pass simulator=True or False"
            )
    name = getattr(backend, "name", None) or type(backend).__name__
    if callable(name):
        name = name()
    software = {"qiskit": qiskit.__version__, "qemicore-qiskit": _version()}
    try:
        import qiskit_qasm3_import

        software["qiskit-qasm3-import"] = qiskit_qasm3_import.__version__
    except ImportError:  # pragma: no cover - loads() needs it, so it is there
        pass
    if _is_runtime(backend):
        import qiskit_ibm_runtime

        software["qiskit-ibm-runtime"] = qiskit_ibm_runtime.__version__
    return {"vendor": vendor, "device": str(name), "simulator": simulator, "software": software}


def _version() -> str:
    from . import __version__

    return __version__


def _positive(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if value > 0.0 and value == value and value != float("inf") else None


def calibration(backend: Any) -> dict[str, Any] | None:
    """The calibration a backend's ``Target`` reports, by physical qubit.

    Per qubit: ``t1_s``, ``t2_s``, ``frequency_hz`` from
    ``Target.qubit_properties``, and ``readout_error``/``readout_duration_s``
    from the ``measure`` instruction. Per gate: ``error`` and ``duration_s`` of
    every other instruction on every operand list that has either. ``None``
    when the backend reports none of it (``BasicSimulator``).
    """
    target = getattr(backend, "target", None)
    if target is None or not target.num_qubits:
        return None
    qubits = []
    for q in range(target.num_qubits):
        entry: dict[str, Any] = {"qubit": q}
        props = target.qubit_properties[q] if target.qubit_properties else None
        if props is not None:
            for key, attr in (("t1_s", "t1"), ("t2_s", "t2"), ("frequency_hz", "frequency")):
                value = _positive(getattr(props, attr, None))
                if value is not None:
                    entry[key] = value
        if "measure" in target:
            measure = target["measure"].get((q,))
            if measure is not None:
                if measure.error is not None:
                    entry["readout_error"] = float(measure.error)
                if measure.duration is not None:
                    entry["readout_duration_s"] = float(measure.duration)
        if len(entry) > 1:
            qubits.append(entry)
    gates = []
    for name in sorted(target.operation_names):
        if name == "measure":
            continue
        for qargs, props in target[name].items():
            if qargs is None or props is None:
                continue
            entry = {"gate": name, "qubits": list(qargs)}
            if props.error is not None:
                entry["error"] = float(props.error)
            if props.duration is not None:
                entry["duration_s"] = float(props.duration)
            if len(entry) > 2:
                gates.append(entry)
    gates.sort(key=lambda g: (g["gate"], g["qubits"]))
    if not qubits and not gates:
        return None
    out: dict[str, Any] = {}
    if _is_runtime(backend):
        props = backend.properties()
        if props is not None and getattr(props, "last_update_date", None) is not None:
            out["taken"] = _timestamp(props.last_update_date)
    if qubits:
        out["qubits"] = qubits
    if gates:
        out["gates"] = gates
    return out


def _entry(program: Program, circuit: QuantumCircuit, transpiled: QuantumCircuit | None,
           counts: dict[str, int], shots: int, metadata: dict[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "program": "openqasm3",
        "circuit_hash": program.circuit_hash,
        "qubits": circuit.num_qubits,
        "clbits": circuit.num_clbits,
        "shots": shots,
        "counts": {key: int(value) for key, value in sorted(counts.items())},
    }
    if transpiled is not None and transpiled.layout is not None:
        entry["layout"] = [int(q) for q in transpiled.layout.final_index_layout()]
    if program.name is not None:
        metadata = {"name": program.name, **metadata}
    if metadata:
        entry["metadata"] = metadata
    return entry


def check_document(document: dict[str, Any]) -> None:
    """The rules ``qemicore_interop::hardware`` reads a document by, for counts.

    Raises :class:`AdapterError` for a key that is not ``clbits`` characters
    of ``0``/``1``, a negative or non-integer count, or counts that do not add
    up to ``shots``. The Rust reader checks everything else.
    """
    if document.get("format") != FORMAT_NAME or document.get("version") != VERSION:
        raise AdapterError("not a qemicore.hardware-result version 1 document")
    if not document.get("circuits"):
        raise AdapterError("the document reports no circuit")
    for i, entry in enumerate(document["circuits"]):
        if not _HASH.match(entry["circuit_hash"]):
            raise AdapterError(f"circuit {i}: bad hash {entry['circuit_hash']!r}")
        total = 0
        for key, count in entry["counts"].items():
            if len(key) != entry["clbits"] or set(key) - {"0", "1"}:
                raise AdapterError(f"circuit {i}: the key {key!r} is not {entry['clbits']} bits")
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise AdapterError(f"circuit {i}: the count {count!r} of {key!r}")
            total += count
        if entry["counts"] and total != entry["shots"]:
            raise AdapterError(f"circuit {i}: the counts add up to {total}, shots is {entry['shots']}")


def _document(backend: dict[str, Any], job_id: str | None, submitted: datetime.datetime,
              completed: datetime.datetime, circuits: list[dict[str, Any]],
              cal: dict[str, Any] | None) -> dict[str, Any]:
    document: dict[str, Any] = {
        "format": FORMAT_NAME,
        "version": VERSION,
        "backend": backend,
    }
    if job_id is not None:
        document["job_id"] = str(job_id)
    document["submitted"] = _timestamp(submitted)
    document["completed"] = _timestamp(completed)
    document["clbit_order"] = CLBIT_ORDER
    document["circuits"] = circuits
    if cal is not None:
        document["calibration"] = cal
    check_document(document)
    return document


def run(programs: Sequence[Program], backend: Any, *, shots: int, seed: int | None = None,
        optimization_level: int = 1, vendor: str | None = None, simulator: bool | None = None,
        clock: Callable[[], datetime.datetime] = _now) -> dict[str, Any]:
    """Run the programs on a backend as one job and return the document.

    Each program is loaded with :func:`load` and transpiled for ``backend``
    with Qiskit's preset pass manager at ``optimization_level`` (seeded by
    ``seed``). A ``qiskit_ibm_runtime`` backend is run through that
    package's ``SamplerV2``; any other ``BackendV2`` through its own ``run``,
    with ``seed_simulator=seed``. The calibration is the backend's
    :func:`calibration`.
    """
    if shots < 1:
        raise AdapterError("a run takes at least one shot")
    programs = list(programs)
    if not programs:
        raise AdapterError("no program to run")
    circuits = [load(p) for p in programs]
    for p, c in zip(programs, circuits):
        if not c.num_clbits:
            raise AdapterError(f"{p.name or p.circuit_hash}: a program with no classical bit returns no counts")
    manager = generate_preset_pass_manager(
        optimization_level=optimization_level, backend=backend, seed_transpiler=seed
    )
    transpiled = [manager.run(c) for c in circuits]
    description = _describe(backend, vendor, simulator)
    submitted = clock()
    if _is_runtime(backend):
        from qiskit_ibm_runtime import SamplerV2

        job = SamplerV2(mode=backend).run(transpiled, shots=shots)
        result = job.result()
        counts = [getattr(result[i].data, REGISTER).get_counts() for i in range(len(transpiled))]
    else:
        options: dict[str, Any] = {"shots": shots}
        if seed is not None:
            options["seed_simulator"] = seed
        job = backend.run(transpiled, **options)
        result = job.result()
        counts = [result.get_counts(i) for i in range(len(transpiled))]
    completed = clock()
    entries = []
    for p, c, t, n in zip(programs, circuits, transpiled, counts):
        metadata = {
            "optimization_level": optimization_level,
            "transpiled_depth": t.depth(),
            "transpiled_ops": {k: int(v) for k, v in sorted(t.count_ops().items())},
        }
        if seed is not None:
            metadata["seed"] = seed
        entries.append(_entry(p, c, t, n, shots, metadata))
    return _document(description, job.job_id(), submitted, completed, entries, calibration(backend))


def run_sampler(programs: Sequence[Program], sampler: Any, *, shots: int, vendor: str = "qiskit",
                device: str | None = None, simulator: bool = True,
                clock: Callable[[], datetime.datetime] = _now) -> dict[str, Any]:
    """Run the programs, untranspiled, on a ``BaseSamplerV2`` primitive.

    For a primitive that takes abstract circuits — ``StatevectorSampler``
    locally. A device's sampler needs circuits transpiled for it: use
    :func:`run` with the backend instead.
    """
    if shots < 1:
        raise AdapterError("a run takes at least one shot")
    programs = list(programs)
    circuits = [load(p) for p in programs]
    submitted = clock()
    job = sampler.run(circuits, shots=shots)
    result = job.result()
    completed = clock()
    entries = []
    for i, (p, c) in enumerate(zip(programs, circuits)):
        counts = getattr(result[i].data, REGISTER).get_counts()
        entries.append(_entry(p, c, None, counts, shots, {}))
    description = {
        "vendor": vendor,
        "device": device or type(sampler).__name__,
        "simulator": simulator,
        "software": {"qiskit": qiskit.__version__, "qemicore-qiskit": _version()},
    }
    job_id = job.job_id() if hasattr(job, "job_id") else None
    return _document(description, job_id, submitted, completed, entries, None)


def write(document: dict[str, Any], path: str) -> None:
    """Write a document as JSON, one-space indented, with a final newline."""
    check_document(document)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(document, f, indent=1, allow_nan=False)
        f.write("\n")

