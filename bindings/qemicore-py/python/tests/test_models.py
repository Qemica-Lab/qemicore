"""The typed models generated from the Rust JSON Schema.

Standard library only, so it runs in a bare interpreter::

    python3 -I bindings/qemicore-py/python/tests/test_models.py

``cargo test -p py-models-gen`` runs it too. The documents are real: the
time-capsule archive's requests and results, every job in ``doc/examples``
and the documents a current ``qemicore run``/``plan``/``graph`` wrote into
``fixtures/``. The notebook tests need the compiled extension (``maturin
develop``) and are skipped, saying so, without it; everything else exercises
the pure-Python models.
"""

from __future__ import annotations

import dataclasses
import glob
import importlib
import json
import os
import sys
import typing
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(PYTHON, "..", "..", ".."))
FIXTURES = os.path.join(HERE, "fixtures")

sys.path.insert(0, PYTHON)
try:
    import qemicore.models as models

    NATIVE = importlib.import_module("qemicore._qemicore")
except ImportError:
    # No compiled extension: load the models package on its own. It imports
    # nothing from the extension except, lazily, for `run` and the notebook
    # display.
    sys.modules.pop("qemicore", None)
    sys.path.insert(0, os.path.join(PYTHON, "qemicore"))
    import models  # type: ignore[no-redef]

    NATIVE = None

try:
    import tomllib
except ImportError:  # Python 3.10
    tomllib = None


def canonical(document: object) -> str:
    """The comparison form: sorted keys, no whitespace choices."""
    return json.dumps(document, sort_keys=True, ensure_ascii=False, allow_nan=False)


def load(path: str) -> object:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def fixture(name: str) -> object:
    return load(os.path.join(FIXTURES, name))


def capsule_records() -> list[tuple[str, dict]]:
    pattern = os.path.join(REPO, "tests", "fixtures", "capsule", "archive", "*", "*", "*.json")
    records = []
    for path in sorted(glob.glob(pattern)):
        record = load(path)
        if "request" in record:
            records.append((os.path.basename(path), record))
    return records


class RoundTrip(unittest.TestCase):
    """``to_dict(from_dict(d))`` is ``d``, for every real document."""

    def assert_round_trip(self, cls: type, document: object, label: str) -> object:
        model = cls.from_dict(document)
        self.assertEqual(canonical(model.to_dict()), canonical(document), label)
        # Through text too, and the rebuilt model is equal field for field.
        again = cls.from_json(model.to_json())
        self.assertEqual(again, model, label)
        return model

    def test_capsule_requests_and_results(self) -> None:
        records = capsule_records()
        self.assertGreaterEqual(len(records), 10)
        for name, record in records:
            with self.subTest(name):
                self.assert_round_trip(models.JobSpec, record["request"], f"{name} request")
                self.assert_round_trip(models.CalcResult, record["result"], f"{name} result")

    def test_job_examples_json(self) -> None:
        paths = sorted(glob.glob(os.path.join(REPO, "doc", "examples", "*.json")))
        self.assertGreater(len(paths), 40)
        for path in paths:
            with self.subTest(os.path.basename(path)):
                self.assert_round_trip(models.JobSpec, load(path), path)

    @unittest.skipIf(tomllib is None, "tomllib needs Python 3.11")
    def test_job_examples_toml(self) -> None:
        # TOML is a second container for the same document: the
        # table a TOML parser yields is the job dict the models read.
        paths = sorted(glob.glob(os.path.join(REPO, "doc", "examples", "*.toml")))
        self.assertGreater(len(paths), 20)
        for path in paths:
            with self.subTest(os.path.basename(path)):
                with open(path, "rb") as handle:
                    document = tomllib.load(handle)
                self.assert_round_trip(models.JobSpec, document, path)

    def test_current_engine_documents(self) -> None:
        for name in ("h2-mp2", "h2o-frequencies", "unknown-basis"):
            with self.subTest(name):
                self.assert_round_trip(models.JobSpec, fixture(f"{name}.request.json"), name)
                self.assert_round_trip(models.CalcResult, fixture(f"{name}.result.json"), name)
        self.assert_round_trip(models.PlanDocument, fixture("h2-mp2.plan.json"), "plan")
        for name in ("chain", "network"):
            with self.subTest(name):
                self.assert_round_trip(
                    models.GraphResult, fixture(f"{name}.graph-result.json"), name
                )
        self.assert_round_trip(models.GraphPlan, fixture("chain.graph-plan.json"), "graph plan")

    @unittest.skipIf(tomllib is None, "tomllib needs Python 3.11")
    def test_graph_specs(self) -> None:
        for name in ("chain", "network"):
            with self.subTest(name):
                with open(os.path.join(FIXTURES, f"{name}.graph.toml"), "rb") as handle:
                    document = tomllib.load(handle)
                self.assert_round_trip(models.GraphSpec, document, name)


class Typed(unittest.TestCase):
    """The models are typed: annotations resolve, and values come back as types."""

    def test_every_class_has_resolvable_annotations(self) -> None:
        classes = [
            getattr(models, name)
            for name in models.__all__
            if dataclasses.is_dataclass(getattr(models, name))
        ]
        self.assertGreater(len(classes), 700)
        for cls in classes:
            with self.subTest(cls.__name__):
                hints = typing.get_type_hints(cls)
                fields = {f.name for f in dataclasses.fields(cls)}
                self.assertTrue(fields)
                self.assertLessEqual(fields, set(hints))

    def test_field_types_follow_the_schema(self) -> None:
        hints = typing.get_type_hints(models.Energies)
        # `NaN` is written as `null`, so the total is a float or None.
        self.assertEqual(hints["total"], float | None)
        self.assertEqual(typing.get_type_hints(models.JobSpec)["mol"], models.MoleculeSpec)
        self.assertEqual(typing.get_type_hints(models.CalcResult)["warnings"], list[models.Warning] | None)
        severity = typing.get_args(models.Severity)
        self.assertEqual(set(severity), {"info", "warning", "error"})
        # A tagged enum: a base class, one dataclass per variant.
        self.assertTrue(issubclass(models.RespResultComputed, models.RespResult))
        tag = {f.name: f.default for f in dataclasses.fields(models.RespResultComputed)}
        self.assertEqual(tag["status"], "computed")
        self.assertIn("Attributes:", models.MethodSpec.__doc__)

    def test_values_come_back_typed(self) -> None:
        result = models.CalcResult.from_dict(fixture("h2-mp2.result.json"))
        self.assertIsInstance(result.energy, models.Energies)
        self.assertEqual(result.energy.total, fixture("h2-mp2.result.json")["energy"]["total"])
        self.assertIsInstance(result.run, models.RunInfo)
        self.assertEqual(result.status, "ok")

        failed = models.CalcResult.from_dict(fixture("unknown-basis.result.json"))
        self.assertIsInstance(failed.error, models.QError)
        self.assertIsInstance(failed.error, models.QErrorUnsupported)
        self.assertEqual(failed.error.code, "UNSUPPORTED")
        self.assertIsNone(failed.energy.total)


class Contract(unittest.TestCase):
    """Refusals, and the meaning of ``None``."""

    def setUp(self) -> None:
        self.spec = fixture("h2-mp2.request.json")

    def test_an_unknown_key_is_refused_where_the_engine_refuses_it(self) -> None:
        bad = json.loads(json.dumps(self.spec))
        bad["method"]["bassis"] = "STO-3G"
        with self.assertRaises(models.SchemaError) as raised:
            models.JobSpec.from_dict(bad)
        self.assertIn("bassis", str(raised.exception))
        self.assertIn("$/method", str(raised.exception))

    def test_an_unknown_key_is_kept_where_the_engine_ignores_it(self) -> None:
        document = fixture("h2-mp2.result.json")
        document["surplus"] = {"kept": True}
        result = models.CalcResult.from_dict(document)
        self.assertEqual(result.to_dict()["surplus"], {"kept": True})

    def test_a_missing_required_key_is_refused(self) -> None:
        document = fixture("h2-mp2.result.json")
        del document["energy"]["scf"]
        with self.assertRaises(models.SchemaError):
            models.CalcResult.from_dict(document)

    def test_a_wrong_type_or_range_is_refused(self) -> None:
        for path, value in (
            (("energy", "total"), "-1.1"),
            (("diag", "iterations"), -1),
            (("diag", "iterations"), 5.0),
            (("diag", "converged"), 1),
            (("status",), "maybe"),
        ):
            with self.subTest(path=path, value=value):
                document = fixture("h2-mp2.result.json")
                target = document
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(models.SchemaError):
                    models.CalcResult.from_dict(document)

    def test_an_unknown_tag_is_refused(self) -> None:
        document = fixture("unknown-basis.result.json")
        document["error"]["code"] = "NOT_A_CODE"
        with self.assertRaises(models.SchemaError):
            models.CalcResult.from_dict(document)

    def test_none_means_absent_and_the_engine_supplies_the_default(self) -> None:
        # Built in Python, not decoded: `basis` is left to the engine's default.
        spec = models.JobSpec(
            mol=models.MoleculeSpec(geom="H 0 0 0\nH 0 0 0.74\n"),
            method=models.MethodSpec(method="RHF"),
        )
        document = spec.to_dict()
        self.assertEqual(document["method"], {"method": "RHF"})
        self.assertEqual(set(document), {"mol", "method"})

    def test_a_null_the_engine_writes_is_written(self) -> None:
        document = fixture("unknown-basis.result.json")
        self.assertIsNone(document["energy"]["total"])
        result = models.CalcResult.from_dict(document)
        self.assertIn("total", result.to_dict()["energy"])
        self.assertIsNone(result.to_dict()["energy"]["total"])


@unittest.skipIf(
    NATIVE is None or not hasattr(NATIVE, "render_markdown"),
    "the compiled extension with the report renderer is not built (maturin develop)",
)
class Notebook(unittest.TestCase):
    """A result in a notebook is the report on disk, from the same Rust code."""

    def test_a_result_renders_as_the_cli_report(self) -> None:
        for name in ("h2-mp2", "h2o-frequencies", "unknown-basis"):
            with self.subTest(name):
                result = models.CalcResult.from_dict(fixture(f"{name}.result.json"))
                with open(os.path.join(FIXTURES, f"{name}.report.md"), encoding="utf-8") as f:
                    self.assertEqual(result._repr_markdown_(), f.read())

    def test_a_graph_result_renders_as_the_cli_report(self) -> None:
        for name in ("chain", "network"):
            with self.subTest(name):
                result = models.GraphResult.from_dict(fixture(f"{name}.graph-result.json"))
                with open(os.path.join(FIXTURES, f"{name}.graph-report.md"), encoding="utf-8") as f:
                    self.assertEqual(result._repr_markdown_(), f.read())

    def test_a_graph_plan_renders(self) -> None:
        plan = models.GraphPlan.from_dict(fixture("chain.graph-plan.json"))
        text = plan._repr_markdown_()
        self.assertIn("6ac93262", text)

    def test_the_renderer_refuses_a_document_that_is_not_a_result(self) -> None:
        with self.assertRaises(ValueError):
            NATIVE.render_markdown('{"not": "a result"}')

    def test_typed_run_is_the_json_run_underneath(self) -> None:
        spec = models.JobSpec.from_dict(
            {"mol": {"geom": "H 0 0 0\nH 0 0 0.74\n"}, "method": {"method": "RHF", "basis": "STO-3G"}}
        )
        typed = models.run(spec)
        plain = NATIVE.run(spec.to_json())
        self.assertIsInstance(typed, models.CalcResult)
        self.assertEqual(typed.energy.total, plain["energy"]["total"])
        self.assertEqual(typed.run.id, plain["run"]["id"])
        self.assertAlmostEqual(typed.energy.total, -1.1167593, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=1)
