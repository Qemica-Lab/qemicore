"""The Qiskit adapter against Qiskit's local simulators only.

No account, no network, no device. The programs are the ones
``qemicore_interop`` exported, committed under
``crates/qemicore-interop/tests/fixtures/hardware/`` with their hashes; the
Rust tests there read the documents this adapter wrote from them.

Run with ``python -I -m pytest adapters/qemicore-qiskit/tests`` (or
``python -I -m unittest discover``) in an environment where the package and
its dependencies are installed.
"""

from __future__ import annotations

import datetime
import json
import os
import tempfile
import unittest

from qiskit.primitives import StatevectorSampler
from qiskit.providers.basic_provider import BasicSimulator
from qiskit.providers.fake_provider import GenericBackendV2

import qemicore_qiskit
from qemicore_qiskit import AdapterError, Program

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FIXTURES = os.path.join(REPO, "crates", "qemicore-interop", "tests", "fixtures", "hardware")
SEED = 20261018


def program(name: str) -> Program:
    with open(os.path.join(FIXTURES, "programs.json"), encoding="utf-8") as f:
        manifest = json.load(f)[name]
    with open(os.path.join(FIXTURES, manifest["file"]), encoding="utf-8") as f:
        text = f.read()
    return Program(text=text, circuit_hash=manifest["circuit_hash"], name=name)


def fixed_clock():
    moment = datetime.datetime(2026, 10, 18, 9, 0, 0, tzinfo=datetime.timezone.utc)
    return lambda: moment


class BasicSimulatorRuns(unittest.TestCase):
    def run_both(self, shots: int = 2000) -> dict:
        return qemicore_qiskit.run(
            [program("bell"), program("ghz3")], BasicSimulator(), shots=shots, seed=SEED, clock=fixed_clock()
        )

    def test_bell_and_ghz_give_only_their_two_outcomes(self) -> None:
        document = self.run_both()
        self.assertEqual(document["format"], "qemicore.hardware-result")
        self.assertEqual(document["version"], 1)
        self.assertEqual(document["clbit_order"], "c0_rightmost")
        self.assertEqual(document["backend"]["device"], "basic_simulator")
        self.assertTrue(document["backend"]["simulator"])
        bell, ghz = document["circuits"]
        self.assertEqual(bell["circuit_hash"], program("bell").circuit_hash)
        self.assertEqual(ghz["circuit_hash"], program("ghz3").circuit_hash)
        self.assertEqual(set(bell["counts"]), {"00", "11"})
        self.assertEqual(set(ghz["counts"]), {"000", "111"})
        for entry in (bell, ghz):
            self.assertEqual(sum(entry["counts"].values()), 2000)
            self.assertEqual(entry["shots"], 2000)
            zero = min(entry["counts"].values()) / 2000
            self.assertGreater(zero, 0.45)
        self.assertNotIn("calibration", document)

    def test_qiskit_writes_classical_bit_zero_rightmost(self) -> None:
        # X on qubit 0, every qubit measured into its own bit: c[0] = 1 only.
        # Bell and GHZ read the same in either bit order; this does not.
        document = qemicore_qiskit.run([program("x0")], BasicSimulator(), shots=50, seed=SEED)
        self.assertEqual(document["clbit_order"], "c0_rightmost")
        self.assertEqual(document["circuits"][0]["counts"], {"001": 50})

    def test_a_fixed_seed_gives_the_same_counts(self) -> None:
        first, second = self.run_both(), self.run_both()
        self.assertEqual(
            [c["counts"] for c in first["circuits"]], [c["counts"] for c in second["circuits"]]
        )

    def test_the_document_is_json_and_written_with_a_newline(self) -> None:
        document = self.run_both(shots=100)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "result.json")
            qemicore_qiskit.write(document, path)
            with open(path, encoding="utf-8") as f:
                text = f.read()
        self.assertTrue(text.endswith("}\n"))
        self.assertEqual(json.loads(text), document)
        self.assertEqual(document["submitted"], "2026-10-18T09:00:00.000Z")


class GenericBackendRuns(unittest.TestCase):
    def test_a_device_run_has_a_layout_and_the_backends_calibration(self) -> None:
        backend = GenericBackendV2(num_qubits=5, seed=42)
        document = qemicore_qiskit.run([program("ghz3"), program("x0")], backend, shots=1000, seed=SEED)
        entry, x0 = document["circuits"]
        # Mapped onto other physical qubits or not, c[0] is still rightmost.
        self.assertEqual(x0["counts"], {"001": 1000})
        self.assertEqual(len(entry["layout"]), 3)
        self.assertEqual(len(set(entry["layout"])), 3)
        self.assertEqual(set(entry["counts"]), {"000", "111"})
        self.assertLessEqual(set(entry["metadata"]["transpiled_ops"]), {"cx", "id", "rz", "sx", "x", "measure", "barrier"})
        calibration = document["calibration"]
        self.assertEqual([q["qubit"] for q in calibration["qubits"]], [0, 1, 2, 3, 4])
        for q in calibration["qubits"]:
            self.assertGreater(q["t1_s"], 0)
            self.assertGreater(q["t2_s"], 0)
            self.assertTrue(0 <= q["readout_error"] <= 1)
        self.assertTrue(any(g["gate"] == "cx" for g in calibration["gates"]))


class SamplerRuns(unittest.TestCase):
    def test_the_statevector_sampler_gives_the_same_support(self) -> None:
        document = qemicore_qiskit.run_sampler(
            [program("bell")], StatevectorSampler(seed=SEED), shots=500, clock=fixed_clock()
        )
        (entry,) = document["circuits"]
        self.assertEqual(set(entry["counts"]), {"00", "11"})
        self.assertNotIn("layout", entry)
        self.assertEqual(document["backend"]["device"], "StatevectorSampler")


class Refusals(unittest.TestCase):
    def test_a_hash_that_is_not_one_is_refused(self) -> None:
        with self.assertRaises(AdapterError):
            Program(text="OPENQASM 3.0;", circuit_hash="ABC")

    def test_text_qiskit_cannot_read_is_refused(self) -> None:
        with self.assertRaises(AdapterError):
            qemicore_qiskit.load(Program(text="OPENQASM 3.0;\nnot a statement;", circuit_hash="0" * 64))

    def test_a_program_with_no_classical_bit_is_refused(self) -> None:
        text = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nh q[0];\n'
        with self.assertRaises(AdapterError):
            qemicore_qiskit.run([Program(text=text, circuit_hash="0" * 64)], BasicSimulator(), shots=10)

    def test_counts_that_do_not_add_up_are_refused_before_writing(self) -> None:
        document = BasicSimulatorRuns().run_both(shots=10)
        document["circuits"][0]["shots"] = 11
        with self.assertRaises(AdapterError):
            qemicore_qiskit.check_document(document)

    def test_an_unknown_local_backend_must_say_whether_it_is_a_simulator(self) -> None:
        class Mystery(BasicSimulator):
            pass

        Mystery.__module__ = "somewhere.else"
        with self.assertRaises(AdapterError):
            qemicore_qiskit.run([program("bell")], Mystery(), shots=10)
        document = qemicore_qiskit.run([program("bell")], Mystery(), shots=10, simulator=True)
        self.assertTrue(document["backend"]["simulator"])


if __name__ == "__main__":
    unittest.main()
