"""The two contractual properties of the bindings.

Run with ``maturin develop`` then ``pytest``, or via the ``bindings`` CI job.
"""

import json
import sys

import qemicore

WATER = {
    "mol": {"geom": "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n"},
    "method": {"method": "RHF", "basis": "STO-3G"},
}

# RHF/STO-3G at exactly the geometry above, as `qemicore run` reports it. The
# first draft of this file used the value for another TOML example, which
# is a different water by 4e-5 Ha -- a reference energy is only a reference for
# the geometry it was computed at, and the two look interchangeable.
WATER_ENERGY = -74.96306315413771


def test_imports_without_a_quantum_framework():
    """**Contract 1.** The module imports in a bare interpreter.

    Independence from Qiskit, Cirq and PennyLane is a claim about
    what a user must install, so the check is that none of them is loaded --
    not merely that none is required. A transitive import would make the claim
    false while every other test still passed.

    Checked in a fresh interpreter: in this one, another test file (the ASE
    shim's, a provider written with numpy) may already have imported numpy,
    and the check would then fail for a reason that is not the package's.
    """
    import subprocess

    assert qemicore.version()
    frameworks = ("pyscf", "psi4", "qiskit", "cirq", "pennylane", "numpy", "scipy", "ase")
    probe = (
        "import sys, qemicore, qemicore.providers; "
        f"print([f for f in {frameworks!r} if f in sys.modules])"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert loaded == "[]", f"importing qemicore pulled in {loaded}"


def test_runs_a_calculation():
    result = qemicore.run(WATER)
    assert result["status"] == "ok"
    assert abs(result["energy"]["total"] - WATER_ENERGY) < 1e-9
    # The schema is the contract, so the document a Python caller sees is the
    # same one `result.json` holds -- not a flattened summary of it.
    assert result["schema"].startswith("result/")
    assert result["symmetry"]["point_group"] == "C2v"


def test_accepts_a_json_string_too():
    from_dict = qemicore.run(WATER)
    from_text = qemicore.run(json.dumps(WATER))
    assert from_dict["energy"]["total"] == from_text["energy"]["total"]
    assert from_dict["run"]["id"] == from_text["run"]["id"], (
        "the container must not reach the run id"
    )


def test_a_progress_sink_written_in_python():
    """**Contract 2.** An extension point implemented on the Python side.

    Rust calling into Python is the direction that has to be designed; Python
    calling Rust is easy. This is the pattern PySCF grew its ecosystem on.
    """
    seen = []
    result = qemicore.run(WATER, progress=seen.append)
    assert result["status"] == "ok"
    assert len(seen) >= 3, f"expected several SCF iterations, saw {len(seen)}"
    assert all("stage" in event for event in seen)
    energies = [e["value"] for e in seen if "value" in e]
    assert abs(energies[-1] - result["energy"]["total"]) < 1e-9, (
        "the last streamed energy must agree with the recorded one"
    )


def test_a_raising_callback_does_not_lose_the_calculation():
    """Telemetry must not be able to throw away a converged result."""

    def explode(_event):
        raise RuntimeError("user callback is broken")

    result = qemicore.run(WATER, progress=explode)
    assert result["status"] == "ok"
    assert abs(result["energy"]["total"] - WATER_ENERGY) < 1e-9


def test_a_failure_is_returned_not_raised():
    result = qemicore.run(
        {"mol": {"geom": "H 0 0 0\n"}, "method": {"method": "RHF", "basis": "no-such-basis"}}
    )
    assert result["status"] == "fail"
    assert result["error"]["code"]
    # And the code is one the published catalogue names, so a caller can branch
    # on failure class without pattern-matching messages.
    assert result["error"]["code"] in {e["code"] for e in qemicore.error_codes()["codes"]}


def test_malformed_input_raises():
    """A document that is not a job at all is a programming error, not a result."""
    import pytest

    with pytest.raises(ValueError):
        qemicore.run({"not": "a job"})
