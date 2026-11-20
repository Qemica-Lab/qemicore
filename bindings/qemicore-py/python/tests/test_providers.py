"""Python implementations of the engine's decision sites.

Each site is checked for the four things the boundary promises a Python
provider: an admissible proposal is used and recorded with the default it
overrode; an inadmissible one is refused by the never-worse check and the
default used; one that raises falls back with the failure on record; one
without a model card is refused without being called. Everything here runs
in a bare interpreter; the one numpy provider skips without numpy.

Systems are tiny (H2 and water in STO-3G, a two-orbital model).
"""

from __future__ import annotations

import json

import pytest

import qemicore
from qemicore.providers import MODEL_CARD_SCHEMA, Provider, model_card

H2 = {
    "mol": {"geom": "H 0 0 0\nH 0 0 0.74\n"},
    "method": {"method": "RHF", "basis": "STO-3G"},
}
WATER = {
    "mol": {"geom": "3\nwater\nO 0.0 0.0 0.0\nH 0.0 0.757 0.587\nH 0.0 -0.757 0.587\n"},
    "method": {"method": "RHF", "basis": "STO-3G"},
}


def card(default: str) -> dict:
    return model_card(
        model_id="test.provider/1",
        weights_hash="0" * 64,
        runtime="CPython test",
        training_data="none: a fixed rule written for this test",
        validity_domain=["the test systems"],
        out_of_distribution="not measured",
        fallback_conditions=["never-worse refusal", "provider error"],
        deterministic_default=default,
    )


class Counting(Provider):
    """A provider that counts its calls and answers with ``answer``."""

    version = "1"

    def __init__(self, answer, *, with_card=True, default="qemicore.scf.guess.sad"):
        self.id = "test." + type(self).__name__.lower()
        self.model_card = card(default) if with_card else None
        self.answer = answer
        self.calls = 0

    def _respond(self, inputs):
        self.calls += 1
        self.inputs = inputs
        return self.answer(inputs)

    propose = select = plan = estimate = predict = _respond


# -- initial guess ------------------------------------------------------------


def test_the_default_alone_is_recorded_as_the_default():
    guess, record = qemicore.decide_initial_guess(WATER)
    assert record["schema"] == "qemicore.decision/1"
    assert record["site"] == "initial_guess"
    assert record["outcome"] == {"kind": "default"}
    assert record["provider"]["id"] == "qemicore.scf.guess.sad"
    assert len(guess["alpha"]) == 7 and len(guess["alpha"][0]) == 7


def test_an_admissible_python_guess_is_accepted_and_recorded():
    core, _ = qemicore.decide_initial_guess(WATER, fallback="core")
    provider = Counting(lambda inputs: core)
    guess, record = qemicore.decide_initial_guess(WATER, provider)
    assert provider.calls == 1
    assert record["outcome"] == {"kind": "accepted"}, record
    assert guess == core
    identity = record["provider"]
    assert identity["id"] == "test.counting"
    assert identity["kind"] == "external"
    assert identity["model_card"]["model_id"] == "test.provider/1"
    assert len(identity["model_card"]["card_hash"]) == 64
    # The deterministic decision it overrode stays on the record.
    sad, sad_record = qemicore.decide_initial_guess(WATER)
    assert record["default_provider"] == "qemicore.scf.guess.sad"
    assert record["deterministic"]["alpha_hash"] == sad_record["decision"]["alpha_hash"]
    assert record["decision"]["alpha_hash"] != sad_record["decision"]["alpha_hash"]
    # Same inputs, same input hash: the record names what the provider saw.
    assert record["input_hash"] == sad_record["input_hash"]
    # The provider saw the operators, as lists of rows.
    assert provider.inputs["nbf"] == 7
    assert provider.inputs["n_alpha"] == provider.inputs["n_beta"] == 5
    assert len(provider.inputs["overlap"]) == 7


@pytest.mark.parametrize(
    "garbage, reason",
    [
        (lambda core: {"alpha": [[2 * v for v in row] for row in core["alpha"]],
                       "beta": core["beta"]}, "electrons"),
        (lambda core: {"alpha": [[1.0, 2.0], [3.0, 4.0]], "beta": core["beta"]}, "7×7"),
        (lambda core: {"alpha": [[float("nan")] * 7] * 7, "beta": core["beta"]}, "finite"),
    ],
    ids=["twice-the-electrons", "wrong-shape", "not-finite"],
)
def test_garbage_is_refused_by_the_never_worse_check_and_the_default_used(garbage, reason):
    core, _ = qemicore.decide_initial_guess(WATER, fallback="core")
    sad, _ = qemicore.decide_initial_guess(WATER)
    provider = Counting(lambda inputs: garbage(core))
    guess, record = qemicore.decide_initial_guess(WATER, provider)
    assert provider.calls == 1
    assert record["outcome"]["kind"] == "refused", record
    assert reason in record["outcome"]["reason"]
    assert "proposal" in record
    assert guess == sad


def test_a_provider_that_raises_falls_back_with_the_failure_on_record():
    def broken(inputs):
        raise RuntimeError("model weights not found")

    core, _ = qemicore.decide_initial_guess(WATER, fallback="core")
    guess, record = qemicore.decide_initial_guess(WATER, Counting(broken), fallback="core")
    outcome = record["outcome"]
    assert outcome["kind"] == "provider_error"
    assert outcome["code"] == "INTERNAL"
    assert "RuntimeError" in outcome["message"]
    assert "model weights not found" in outcome["message"]
    assert guess == core
    assert record["default_provider"] == "qemicore.scf.guess.core"


def test_a_malformed_answer_is_a_provider_failure_too():
    guess, record = qemicore.decide_initial_guess(WATER, Counting(lambda inputs: 42))
    assert record["outcome"]["kind"] == "provider_error"
    assert "alpha" in record["outcome"]["message"]


def test_a_provider_without_a_model_card_is_refused_unrun():
    provider = Counting(lambda inputs: pytest.fail("must not be called"), with_card=False)
    sad, _ = qemicore.decide_initial_guess(WATER)
    guess, record = qemicore.decide_initial_guess(WATER, provider)
    assert provider.calls == 0
    assert record["outcome"]["kind"] == "refused"
    assert "model card" in record["outcome"]["reason"]
    assert "model_card" not in record["provider"]
    assert guess == sad


def test_a_malformed_model_card_is_an_error_before_anything_runs():
    provider = Counting(lambda inputs: pytest.fail("must not be called"))
    provider.model_card = {"schema": MODEL_CARD_SCHEMA, "model_id": "incomplete"}
    with pytest.raises(ValueError, match="model card"):
        qemicore.decide_initial_guess(WATER, provider)
    provider.model_card = dict(card("x"), schema="something/else")
    with pytest.raises(ValueError, match="schema"):
        qemicore.decide_initial_guess(WATER, provider)
    assert provider.calls == 0


def test_a_provider_needs_an_identity():
    class Anonymous:
        def propose(self, inputs):
            pytest.fail("must not be called")

    with pytest.raises(ValueError, match="`id`"):
        qemicore.decide_initial_guess(WATER, Anonymous())


def test_keyboard_interrupt_is_a_cancellation_not_a_fallback():
    def interrupted(inputs):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        qemicore.decide_initial_guess(WATER, Counting(interrupted))


def test_a_numpy_core_guess_is_accepted():
    """The provider computes the core guess itself from the operators it is
    handed, and returns numpy arrays: ``P = C_occ C_occᵀ`` from the core
    Hamiltonian in the orthogonal basis."""
    np = pytest.importorskip("numpy")

    def core_guess(inputs):
        h = np.asarray(inputs["h_core"])
        x = np.asarray(inputs["x"])
        _, vectors = np.linalg.eigh(x.T @ h @ x)
        c = x @ vectors
        alpha = c[:, : inputs["n_alpha"]] @ c[:, : inputs["n_alpha"]].T
        beta = c[:, : inputs["n_beta"]] @ c[:, : inputs["n_beta"]].T
        return {"alpha": alpha, "beta": beta}

    guess, record = qemicore.decide_initial_guess(WATER, Counting(core_guess))
    assert record["outcome"] == {"kind": "accepted"}, record
    core, _ = qemicore.decide_initial_guess(WATER, fallback="core")
    assert np.allclose(guess["alpha"], core["alpha"], atol=1e-10)


# -- active space ---------------------------------------------------------------


def test_an_active_space_selector_is_judged_like_the_rules():
    request = {"electrons": 2, "orbitals": 2, "rule": "window"}
    default, default_record = qemicore.decide_active_space(H2, request)
    assert default_record["outcome"] == {"kind": "default"}
    assert default["active"] == [0, 1] and default["core"] == []

    same = Counting(lambda inputs: default, default="qemicore.corr.active.rules")
    chosen, record = qemicore.decide_active_space(H2, request, same)
    assert record["outcome"] == {"kind": "accepted"}, record
    assert chosen["active"] == [0, 1]
    assert same.inputs["n_occupied"] == 1 and same.inputs["request"] == request

    smaller = dict(default, active=[0])
    wrong = Counting(lambda inputs: smaller, default="qemicore.corr.active.rules")
    chosen, record = qemicore.decide_active_space(H2, request, wrong)
    assert record["outcome"]["kind"] == "refused"
    assert chosen["active"] == [0, 1]


# -- planner --------------------------------------------------------------------


def test_a_planner_returning_the_deterministic_plan_is_accepted():
    planner = Counting(lambda request: qemicore.plan(request["spec"]),
                       default="qemicore.workflow.plan")
    plan, record = qemicore.decide_plan(H2, planner)
    assert record["site"] == "workflow_plan"
    assert record["outcome"] == {"kind": "accepted"}, record
    assert plan == qemicore.plan(H2)


def test_a_planner_may_not_change_a_pinned_job():
    def overrule(request):
        spec = dict(request["spec"], method=dict(request["spec"]["method"], method="MP2"))
        return qemicore.plan(spec)

    plan, record = qemicore.decide_plan(H2, Counting(overrule, default="qemicore.workflow.plan"))
    assert record["outcome"]["kind"] == "refused"
    assert "pin" in record["outcome"]["reason"]
    assert plan == qemicore.plan(H2)


def test_run_with_a_planner_returns_the_result_and_the_record():
    planner = Counting(lambda request: qemicore.plan(request["spec"]),
                       default="qemicore.workflow.plan")
    result, records = qemicore.run_with_providers(H2, {"planner": planner})
    assert result["status"] == "ok"
    assert result["energy"]["total"] == qemicore.run(H2)["energy"]["total"]
    assert [r["site"] for r in records] == ["workflow_plan"]
    assert records[0]["outcome"] == {"kind": "accepted"}


def test_run_takes_a_python_guess_into_the_scf():
    sad, _ = qemicore.decide_initial_guess(WATER)
    provider = Counting(lambda inputs: sad)
    result, records = qemicore.run_with_providers(WATER, {"initial_guess": provider})
    assert provider.calls == 1
    assert result["status"] == "ok"
    assert [r["site"] for r in records] == ["initial_guess"]
    assert records[0]["outcome"] == {"kind": "accepted"}
    # Who decided is part of the job: another run id, the same state.
    plain = qemicore.run(WATER)
    assert result["run"]["id"] != plain["run"]["id"]
    assert abs(result["energy"]["total"] - plain["energy"]["total"]) < 1e-8


def test_run_takes_a_learned_provider_by_name():
    result, records = qemicore.run_with_providers(WATER, {"initial_guess": "learned:v3"})
    assert result["status"] == "ok"
    assert records[0]["provider"]["id"] == "qemicore.ai.guess.pair-density"


def test_run_refuses_the_removed_learned_guesses():
    # `learned:v1` at initial_guess was removed on 2026-11-18, and
    # `learned:v2` was dropped when the pair-density guess was regenerated
    # as version 3; each is an unknown provider like any other. A name is
    # resolved inside the run, so the refusal is a failed document.
    for removed in ("learned:v1", "learned:v2"):
        result, records = qemicore.run_with_providers(WATER, {"initial_guess": removed})
        assert result["status"] == "fail"
        assert result["error"]["code"] == "UNSUPPORTED"
        assert "no such provider" in json.dumps(result["error"])
        assert len(records) == 0


def test_run_refuses_sites_a_job_does_not_have():
    with pytest.raises(NotImplementedError, match="prepare"):
        qemicore.run_with_providers(H2, {"overlap": Counting(lambda i: None)})
    with pytest.raises(NotImplementedError, match="decide_error_estimate"):
        qemicore.run_with_providers(H2, {"error_estimator": Counting(lambda i: None)})
    with pytest.raises(ValueError, match="unknown provider site"):
        qemicore.run_with_providers(H2, {"guess": Counting(lambda i: None)})


# -- overlap --------------------------------------------------------------------

# The two-site Hubbard model at half filling, t = 1, U = 4: `h = -t` between
# the sites, `(pp|pp) = U` on each. The trial state is one determinant, both
# electrons on site 0 (bits 0 and 1: α and β of orbital 0).
HUBBARD = {
    "one_body": [[0.0, -1.0], [-1.0, 0.0]],
    "two_body": [4.0 if (p == q == r == s) else 0.0
                 for p in range(2) for q in range(2) for r in range(2) for s in range(2)],
    "core_energy": 0.0,
    "alpha": 1,
    "beta": 1,
}
TRIAL = {"orbitals": 2, "determinants": [[0b11, 1.0]]}


def test_an_overlap_estimate_is_accepted_and_sets_the_counts():
    options = {"exact": False}
    report, record = qemicore.decide_overlap(HUBBARD, TRIAL, options=options)
    assert record["outcome"] == {"kind": "default"}
    assert report["qpe"] is None and report["exact"] is None

    estimator = Counting(lambda inputs: 0.25, default="qemicore.stateprep.overlap")
    report, record = qemicore.decide_overlap(HUBBARD, TRIAL, estimator, options)
    assert record["outcome"] == {"kind": "accepted"}, record
    assert report["estimate"] == 0.25
    assert report["qpe"]["kind"] == "estimate"
    assert report["qpe"]["expected_repetitions"] == 4.0
    # The estimator saw the exact statements it may not change.
    assert estimator.inputs["analysis"]["determinants"] == 1


def test_an_overlap_that_is_no_probability_is_refused():
    estimator = Counting(lambda inputs: 1.5, default="qemicore.stateprep.overlap")
    report, record = qemicore.decide_overlap(HUBBARD, TRIAL, estimator, {"exact": False})
    assert record["outcome"]["kind"] == "refused"
    assert "not a probability" in record["outcome"]["reason"]
    assert report["estimate"] is None


# -- error estimator --------------------------------------------------------------

REQUEST = {
    "method": "RHF",
    "basis": "STO-3G",
    "quantity": "atomization energy",
    "system_class": "test molecules",
    "units": "hartree",
    "coverage": 0.9,
}


def prediction(request):
    return {
        "dataset": "test set",
        "reference": "test reference",
        "sample_count": 1000,
        "median": 0.001,
        "half_width": 0.002,
        "rationale": "a fixed interval for this test",
    }


def test_an_error_estimator_is_recorded_under_its_card():
    estimator = Counting(prediction, default="qemicore.uq.empirical")
    out, record = qemicore.decide_error_estimate(REQUEST, estimator)
    assert out["half_width"] == 0.002
    assert out["request"]["method"] == "RHF"
    assert record["implementation"] == "test.counting/1"
    assert len(record["model_hash"]) == 64
    assert record["requested_coverage"] == 0.9


def test_an_error_estimator_without_a_card_is_refused_unrun():
    estimator = Counting(prediction, with_card=False)
    with pytest.raises(ValueError, match="model card"):
        qemicore.decide_error_estimate(REQUEST, estimator)
    assert estimator.calls == 0


def test_an_error_estimator_that_answers_another_question_is_refused():
    def other(request):
        return dict(prediction(request), request=dict(request, coverage=0.5))

    with pytest.raises(ValueError, match="INVALID_INPUT"):
        qemicore.decide_error_estimate(REQUEST, Counting(other))
