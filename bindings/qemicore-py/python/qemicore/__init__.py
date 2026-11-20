"""Qemicore — computational chemistry for the FTQC era.

The surface is deliberately small: a job document in, a result document out,
both schema-versioned shapes. Nothing here defines a field —
the Rust schema is the single definition, and a hand-written Python mirror of
it would drift from that definition the first time a field was added.

The typed layer, :mod:`qemicore.models`, is therefore *generated* from the
Rust types' JSON Schema by ``tools/py-models-gen`` and gate-checked against
them: dataclasses with typed fields and docstrings, a ``from_dict``/``to_dict``
round trip that reproduces a document, and a notebook display that is the
CLI's own report. It is imported on demand, and the JSON below is still what
crosses into the engine.

    >>> import qemicore
    >>> result = qemicore.run({
    ...     "mol": {"geom": "H 0 0 0\\nH 0 0 0.74\\n"},
    ...     "method": {"method": "RHF", "basis": "STO-3G"},
    ... })
    >>> result["energy"]["total"]
    -1.1167593...

A calculation that fails for a chemical or input reason **returns** a result
whose ``status`` is ``"fail"``; it does not raise. That is the contract:
a refusal is a result, and a caller sweeping ten thousand structures should not
have to wrap each one in ``try``.

**The agent surface** is here as library calls, each the workflow's
own function answering with the document ``qemicore serve`` sends for the same
request: :func:`capabilities`, :func:`plan`, :func:`query`, :func:`explain`
and :func:`tools`.

**Extension points**: the engine's adaptive decisions — the SCF's
initial guess, an active space, the workflow plan, a trial state's overlap,
an error estimate — can be made by a Python object carrying a model card,
behind the engine's never-worse check and with the decision recorded. See
:mod:`qemicore.providers` and the ``decide_*`` functions.

**ASE**: :class:`qemicore.ase.QemicoreCalculator`, imported on demand
because ASE is an optional, LGPL, Python-side extra.
"""

from __future__ import annotations

from typing import Any

from . import _qemicore as _native
from ._qemicore import (
    capabilities,
    decide_active_space,
    decide_error_estimate,
    decide_initial_guess,
    decide_overlap,
    error_codes,
    explain,
    query,
    render_graph_markdown,
    render_graph_plan_markdown,
    render_markdown,
    run,
    run_with_providers,
    tools,
    unit_constants,
    version,
)


def _document(spec: Any) -> Any:
    """A typed model as its JSON text; anything else as given."""
    to_json = getattr(spec, "to_json", None)
    return to_json() if callable(to_json) else spec


def plan(spec: Any, *, typed: bool = False) -> Any:
    """What ``run`` would decide for ``spec``, computing nothing.

    ``spec`` is a job ``dict``, JSON text or a :class:`qemicore.models.JobSpec`.
    The answer is the plan document — level and rationale, memory, cost
    estimate, run id — or, for a job the engine refuses, the failed result
    document ``run`` would return, with its remediations; it does not raise.

    With ``typed=True`` the answer is a :class:`qemicore.models.PlanDocument`
    (or a :class:`qemicore.models.CalcResult` for a refusal).
    """
    document = _native.plan(_document(spec))
    if not typed:
        return document
    from .models import CalcResult, PlanDocument

    model = CalcResult if "status" in document else PlanDocument
    return model.from_dict(document)


def decide_plan(spec: Any, planner: Any = None) -> tuple[Any, Any]:
    """The plan of ``spec`` decided at the planner boundary: ``(plan, record)``.

    ``planner`` is a Python object with ``id``, ``version``, ``model_card``
    and ``plan(request)``, where ``request`` is ``{"spec": job}`` and the
    answer a plan document. It may choose any rung the accuracy contract
    would accept for a job whose level the contract chose; anything else is
    refused and the deterministic plan used. Without a planner the
    deterministic plan is returned, recorded as the default. A job the
    deterministic planner refuses is ``(failed result document, None)``.
    """
    return _native.decide_plan(_document(spec), planner)


__all__ = [
    "capabilities",
    "decide_active_space",
    "decide_error_estimate",
    "decide_initial_guess",
    "decide_overlap",
    "decide_plan",
    "error_codes",
    "explain",
    "plan",
    "query",
    "render_graph_markdown",
    "render_graph_plan_markdown",
    "render_markdown",
    "run",
    "run_with_providers",
    "tools",
    "unit_constants",
    "version",
]
__version__ = version()
