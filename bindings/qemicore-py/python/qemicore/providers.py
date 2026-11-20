"""Python implementations of the engine's decision sites.

Five adaptive steps sit behind traits a Python object may implement. Each
has a deterministic default, and a Python implementation is governed as a
learned model would be: it carries a **model card**, its proposal is judged
by the site's never-worse check, and a refused or failed proposal falls back
to the default. Every call returns the decision record beside the decision.

=================  ====================================  ==========================
site               call                                  the provider implements
=================  ====================================  ==========================
initial guess      :func:`qemicore.decide_initial_guess` ``propose(inputs)``
active space       :func:`qemicore.decide_active_space`  ``select(inputs)``
workflow plan      :func:`qemicore.decide_plan`,         ``plan(request)``
                   :func:`qemicore.run_with_providers`
overlap            :func:`qemicore.decide_overlap`       ``estimate(inputs)``
error estimate     :func:`qemicore.decide_error_estimate` ``predict(request)``
=================  ====================================  ==========================

A provider is any object with three attributes and the site's method:

- ``id`` and ``version``: short strings, fixed for the provider's lifetime;
- ``model_card``: a ``dict`` with the six statements of
  ``qemicore.model-card.general/1`` (:func:`model_card` builds one), or
  ``None``. A provider without a card is **refused unrun** and the default
  is used — an uninspectable decision is not one the engine takes.
  The error estimator's boundary has no fallback, so there a missing card
  raises ``ValueError``.

Arguments and answers are plain Python data. A matrix is a list of rows, and
an answer may give a numpy array instead. A provider that raises is a
provider failure: the default is used and the record says
``provider_error`` with the exception's type and message.
``KeyboardInterrupt`` alone propagates, as a cancellation.

Each site calls its provider **once per decision**, with the GIL reacquired
for that one call while the engine runs with it released. ``FockContribution``
is deliberately not implementable here: it would be called on every SCF
iteration, and no boundary governs it — a contribution defines the energy
being minimised, so there is no default to fall back to and no record of the
outside code that shaped the result.

Example: a guess provider that proposes the core-Hamiltonian guess,
which the boundary accepts in place of the job's SAD default::

    import qemicore
    from qemicore.providers import Provider, model_card

    class CoreGuess(Provider):
        id = "example.core-guess"
        version = "1"
        model_card = model_card(
            model_id="example.core-guess/1",
            weights_hash="0" * 64,
            runtime="CPython",
            training_data="none: a fixed rule",
            validity_domain=["closed-shell molecules"],
            out_of_distribution="not measured",
            fallback_conditions=["never-worse refusal", "provider error"],
            deterministic_default="qemicore.scf.guess.sad",
        )

        def propose(self, inputs):
            guess, _ = qemicore.decide_initial_guess(SPEC, fallback="core")
            return guess

    guess, record = qemicore.decide_initial_guess(SPEC, CoreGuess())
    record["outcome"]  # {'kind': 'accepted'}
"""

from __future__ import annotations

import hashlib
import inspect
from typing import Any

MODEL_CARD_SCHEMA = "qemicore.model-card.general/1"
"""Schema of the card a Python provider carries."""

SITES = ("planner", "initial_guess", "active_space", "overlap", "error_estimator")
"""The decision sites, under the names :func:`qemicore.run_with_providers` takes."""


def model_card(
    *,
    model_id: str,
    weights_hash: str,
    runtime: str,
    training_data: str,
    validity_domain: list[str],
    out_of_distribution: str,
    fallback_conditions: list[str],
    deterministic_default: str,
    detail_schema: str | None = None,
) -> dict[str, Any]:
    """A model card in the ``qemicore.model-card.general/1`` shape.

    The six statements every adaptive component makes: its identity and
    content-hashed weights (for a rule written in Python, the hash of its
    source: :func:`source_hash`), what it was fitted to, where it may be
    used, what was measured outside that, when the default runs instead, and
    which deterministic default it replaces. The record of each decision
    refers to the card by its content hash.
    """
    card: dict[str, Any] = {
        "schema": MODEL_CARD_SCHEMA,
        "model_id": model_id,
        "weights_hash": weights_hash,
        "runtime": runtime,
        "training_data": training_data,
        "validity_domain": list(validity_domain),
        "out_of_distribution": out_of_distribution,
        "fallback_conditions": list(fallback_conditions),
        "deterministic_default": deterministic_default,
    }
    if detail_schema is not None:
        card["detail_schema"] = detail_schema
    return card


def source_hash(obj: object) -> str:
    """SHA-256 of the source of ``obj``'s class (or of ``obj`` if it is one).

    For a provider whose "weights" are its code, this is the honest
    ``weights_hash``: it changes when the rule does. It is not the engine's
    content hash, and the card says which hash it is by its value alone, so
    name the algorithm in ``runtime`` if a reader needs to recompute it.
    """
    target = obj if inspect.isclass(obj) or inspect.isfunction(obj) else type(obj)
    return hashlib.sha256(inspect.getsource(target).encode("utf-8")).hexdigest()


class Provider:
    """Optional base class naming the attributes every provider carries.

    Nothing requires it: the engine reads ``id``, ``version`` and
    ``model_card`` from any object, once, when the call starts.
    """

    id: str = ""
    version: str = ""
    model_card: dict[str, Any] | None = None


__all__ = ["MODEL_CARD_SCHEMA", "SITES", "Provider", "model_card", "source_hash"]
