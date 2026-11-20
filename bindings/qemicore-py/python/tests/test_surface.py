"""The agent surface's operations as library calls.

``capabilities``, ``plan``, ``query`` and ``explain`` from Python, each the
workflow's own function, and the store that makes ``query`` and ``explain``
answer for a run made from Python. H2 in STO-3G only.
"""

from __future__ import annotations

import pytest

import qemicore

H2 = {
    "mol": {"geom": "H 0 0 0\nH 0 0 0.74\n"},
    "method": {"method": "RHF", "basis": "STO-3G"},
    "task": {"intent": "surface test", "experiment": "bindings"},
}


def test_capabilities_is_the_manifest():
    document = qemicore.capabilities()
    assert isinstance(document, dict) and document
    # The same document the served tool answers with, minus a session.
    names = {tool["name"] for tool in qemicore.tools()}
    assert {"capabilities", "plan", "run", "query", "explain"} <= names


def test_plan_names_the_run_id_run_will_use():
    """Plan/run consistency, seen from Python: the plan's run id is the
    id the run reports."""
    plan = qemicore.plan(H2)
    assert plan["schema"].startswith("plan")
    assert plan["plan"]["level"] == "RHF/STO-3G"
    assert plan["run_id"] == qemicore.run(H2)["run"]["id"]


def test_plan_is_typed_on_request():
    models = pytest.importorskip("qemicore.models")
    typed = qemicore.plan(H2, typed=True)
    assert isinstance(typed, models.PlanDocument)
    assert typed.run_id == qemicore.plan(H2)["run_id"]
    assert isinstance(qemicore.plan(models.JobSpec.from_dict(H2)), dict)


def test_a_refused_plan_is_a_document_not_an_exception():
    refused = qemicore.plan(
        {"mol": {"geom": "H 0 0 0\n"}, "method": {"method": "RHF", "basis": "no-such-basis"}}
    )
    assert refused["status"] == "fail"
    assert refused["error"]["code"] in {e["code"] for e in qemicore.error_codes()["codes"]}


def test_explain_a_code():
    explained = qemicore.explain("scf_no_conv")
    assert explained["code"] == "SCF_NO_CONV"
    assert explained["meaning"]
    with pytest.raises(KeyError):
        qemicore.explain("NO_SUCH_CODE")


def test_a_stored_run_can_be_queried_and_explained(tmp_path):
    store = tmp_path / "runs.qdb"
    first = qemicore.run(H2, store=str(store))
    assert first["status"] == "ok"
    again = qemicore.run(H2, store=str(store))
    assert again["run"]["cached"] is True
    assert again["energy"]["total"] == first["energy"]["total"]

    rows = qemicore.query(str(store), experiment="bindings")
    assert [row["run_id"] for row in rows] == [first["run"]["id"]]
    assert qemicore.query(str(store), experiment="another") == []
    with pytest.raises(ValueError, match="unknown field"):
        qemicore.query(str(store), no_such_filter=1)

    explained = qemicore.explain(first["run"]["id"], store=str(store))
    assert explained["run_id"] == first["run"]["id"]
    assert explained["asked"]["intent"] == "surface test"
    assert explained["ran"]["level"] == "RHF/STO-3G"
    with pytest.raises(KeyError):
        qemicore.explain("00000000", store=str(store))


def test_a_missing_store_is_not_created_by_reading_it(tmp_path):
    missing = tmp_path / "typo.qdb"
    with pytest.raises(FileNotFoundError):
        qemicore.query(str(missing))
    with pytest.raises(FileNotFoundError):
        qemicore.explain("c0ff15a9", store=str(missing))
    assert not missing.exists()


def test_explain_a_result_in_hand():
    result = qemicore.run(H2)
    explained = qemicore.explain(result)
    assert explained["run_id"] == result["run"]["id"]
    assert explained["ran"]["status"] == "ok"
