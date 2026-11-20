"""An ASE calculator over the engine: :class:`QemicoreCalculator`.

ASE is LGPL, so it stays a Python-side extra (``pip install qemicore[ase]``)
and is never linked into the Rust core; this module is the only place that
imports it, and ``import qemicore`` does not import this module.

The shim is a translation and nothing more. It writes the job document the
CLI would read, runs it with :func:`qemicore.run`, and converts the result
document back into ASE's units. Every number is the engine's:

- **Positions** go in as Angstrom, which is what a job's ``mol.geom`` holds
 ; the engine converts to Bohr with its own constant.
- **Results** come back in atomic units and are converted with the engine's
  CODATA 2018 constants (:func:`qemicore.unit_constants`): energy
  ``E / HARTREE_PER_EV`` eV, forces ``-g / HARTREE_PER_EV * BOHR_PER_ANGSTROM``
  eV/Å, dipole ``μ / BOHR_PER_ANGSTROM`` e·Å, stress
  ``σ / HARTREE_PER_EV * BOHR_PER_ANGSTROM³`` eV/Å³. ASE's own ``units``
  module uses CODATA 2014 by default; a number from this calculator is the
  engine's number, not ASE's conversion of it.

**Molecules** (no periodic direction) run the molecular engines: ``method``
and ``basis`` as a job names them (``RHF``/``STO-3G`` by default), with the
charge and multiplicity given here. ``energy`` and ``dipole`` come from an
energy job, ``forces`` from a ``gradient`` job of the same request — which
also carries the energy and dipole, so one gradient job answers all three.
The dipole is reported about the coordinate origin, as ASE reports a dipole
(the engine's is about the centre of nuclear charge; for a neutral molecule
the two agree).

**Periodic cells** (``atoms.pbc.any()``) run the plane-wave engine:
``method = "PW-DFT"`` with ``functional`` (``PBE`` by default), the structure
written as POSCAR with the cell and Cartesian positions in Angstrom, and the
``cell`` mapping merged into the job's ``[cell]`` block — it must name
``plane_wave`` with at least ``cutoff_ha``. ``energy`` is the engine's
reported energy (the free energy under smearing); ``forces`` and ``stress``
come from one ``gradient`` job. The stress is ``(1/Ω) dE/dε``, positive under
tension, which is ASE's sign; the engine applies no Pulay correction.

A property the system does not have here — a dipole of a cell, a stress of
a molecule — raises :class:`~ase.calculators.calculator.PropertyNotImplementedError`
naming it, before anything runs. A job the engine refuses raises
:class:`~ase.calculators.calculator.CalculationFailed` with the engine's
code; a refusal of the gradient itself (``UNSUPPORTED``) is
``PropertyNotImplementedError`` for ``forces``.

Results are cached by the content of the request: the job document without
its ``task.prop``, hashed. A geometry revisited — by a line search, a finite
difference, a trajectory that returns — is answered from the cache, and an
energy asked after a gradient job of the same geometry is read from that job.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections import OrderedDict
from typing import Any

import numpy as np
from ase.calculators.calculator import (
    CalculationFailed,
    Calculator,
    PropertyNotImplementedError,
    all_changes,
)

from . import _qemicore

_UNITS = _qemicore.unit_constants()
HARTREE_PER_EV: float = _UNITS["HARTREE_PER_EV"]
"""The engine's Hartree per eV (CODATA 2018)."""
BOHR_PER_ANGSTROM: float = _UNITS["BOHR_PER_ANGSTROM"]
"""The engine's Bohr per Angstrom (CODATA 2018)."""

MOLECULAR_PROPERTIES = ("energy", "free_energy", "forces", "dipole")
"""What a molecular job answers here."""
PERIODIC_PROPERTIES = ("energy", "free_energy", "forces", "stress")
"""What a plane-wave cell job answers here."""

_GRADIENT = frozenset({"forces", "stress"})


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """``extra`` merged into a copy of ``base``, mappings recursively."""
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _number(value: float) -> str:
    """A coordinate as the shortest text that reads back to the same float."""
    return repr(float(value))


class QemicoreCalculator(Calculator):
    """ASE calculator running Qemicore jobs.

    Parameters:
        method: The job's ``method.method``. ``RHF`` for a molecule and
            ``PW-DFT`` for a cell when not given.
        basis: The job's ``method.basis`` for a molecule, ``STO-3G`` when not
            given; not used for a cell (the plane-wave basis is
            ``cell.plane_wave.cutoff_ha``).
        functional: ``method.functional``, for DFT; ``PBE`` for a cell when
            not given.
        charge: Total charge.
        mult: Spin multiplicity ``2S + 1``.
        cell: Mapping merged into the job's ``[cell]`` block for a periodic
            system, e.g. ``{"plane_wave": {"cutoff_ha": 15.0, "kmesh":
            {"divisions": [4, 4, 4]}}}``. ``periodic`` is set from
            ``atoms.pbc``.
        settings: Mapping merged into the whole job document last, e.g.
            ``{"engine": {"convergence": 1e-10}}``.
        cache_size: How many results the content cache keeps.
    """

    implemented_properties = ["energy", "free_energy", "forces", "dipole", "stress"]
    default_parameters: dict[str, Any] = {
        "method": None,
        "basis": None,
        "functional": None,
        "charge": 0,
        "mult": 1,
        "cell": None,
        "settings": None,
    }

    def __init__(self, cache_size: int = 256, **kwargs: Any) -> None:
        Calculator.__init__(self, **kwargs)
        self.cache_size = cache_size
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.result_document: dict[str, Any] | None = None
        """The last result document the engine returned, as ``qemicore.run`` gives it."""
        self.jobs_run = 0
        """How many jobs this calculator has submitted (cache misses)."""

    # -- the request ----------------------------------------------------------

    def supported_properties(self, atoms: Any) -> tuple[str, ...]:
        """The properties this calculator answers for ``atoms``."""
        return PERIODIC_PROPERTIES if bool(np.any(atoms.pbc)) else MOLECULAR_PROPERTIES

    def job(self, atoms: Any, prop: str = "energy") -> dict[str, Any]:
        """The job document this calculator runs for ``atoms``.

        ``prop`` is the job's ``task.prop``: ``energy`` or ``gradient``.
        """
        p = self.parameters
        if bool(np.any(atoms.pbc)):
            spec = self._periodic(atoms)
        else:
            lines = [str(len(atoms)), "ase"]
            for symbol, position in zip(atoms.get_chemical_symbols(), atoms.positions):
                lines.append(" ".join([symbol, *(_number(x) for x in position)]))
            spec = {
                "mol": {
                    "geom": "\n".join(lines) + "\n",
                    "charge": int(p.charge),
                    "mult": int(p.mult),
                },
                "method": {
                    "method": p.method or "RHF",
                    "basis": p.basis or "STO-3G",
                },
            }
            if p.functional:
                spec["method"]["functional"] = p.functional
        spec["task"] = {"prop": prop}
        if p.settings:
            spec = _merge(spec, p.settings)
        return spec

    def _order(self, atoms: Any) -> list[int]:
        """Atom indices grouped by species, in order of first appearance:
        POSCAR lists each species once."""
        symbols = atoms.get_chemical_symbols()
        species = list(dict.fromkeys(symbols))
        return [i for s in species for i, t in enumerate(symbols) if t == s]

    def _periodic(self, atoms: Any) -> dict[str, Any]:
        p = self.parameters
        if p.cell is None or "plane_wave" not in p.cell:
            raise CalculationFailed(
                "qemicore: a periodic system needs cell={'plane_wave': {'cutoff_ha': ...}} "
                "for the plane-wave engine"
            )
        if abs(np.linalg.det(np.asarray(atoms.cell))) < 1e-12:
            raise CalculationFailed("qemicore: a periodic system needs a cell of nonzero volume")
        symbols = atoms.get_chemical_symbols()
        order = self._order(atoms)
        species = list(dict.fromkeys(symbols))
        lines = ["ase", "1.0"]
        for row in np.asarray(atoms.cell):
            lines.append(" ".join(_number(x) for x in row))
        lines.append(" ".join(species))
        lines.append(" ".join(str(symbols.count(s)) for s in species))
        lines.append("Cartesian")
        for i in order:
            lines.append(" ".join(_number(x) for x in atoms.positions[i]))
        cell = _merge({"periodic": [bool(x) for x in atoms.pbc]}, p.cell)
        cell["periodic"] = [bool(x) for x in atoms.pbc]
        return {
            "mol": {
                "geom": "\n".join(lines) + "\n",
                "format": "poscar",
                "charge": int(p.charge),
                "mult": int(p.mult),
            },
            "method": {
                "method": p.method or "PW-DFT",
                "functional": p.functional or "PBE",
            },
            "cell": cell,
        }

    # -- running --------------------------------------------------------------

    def _key(self, spec: dict[str, Any]) -> str:
        request = copy.deepcopy(spec)
        request.get("task", {}).pop("prop", None)
        text = json.dumps(request, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _result(self, atoms: Any, prop: str) -> dict[str, Any]:
        spec = self.job(atoms, prop)
        key = self._key(spec)
        entry = self._cache.get(key, {})
        cached = entry.get("gradient") or (entry.get("energy") if prop == "energy" else None)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        result = _qemicore.run(spec)
        self.jobs_run += 1
        if result.get("status") == "fail":
            error = result.get("error") or {}
            code = error.get("code", "")
            message = error.get("message", "")
            if prop == "gradient" and code == "UNSUPPORTED":
                raise PropertyNotImplementedError(
                    f"qemicore: forces are not available for this job: [{code}] {message}"
                )
            raise CalculationFailed(f"qemicore: [{code}] {message}")
        entry[prop] = result
        self._cache[key] = entry
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return result

    def calculate(
        self,
        atoms: Any = None,
        properties: Any = ("energy",),
        system_changes: Any = tuple(all_changes),
    ) -> None:
        Calculator.calculate(self, atoms, properties, system_changes)
        atoms = self.atoms
        supported = self.supported_properties(atoms)
        refused = [name for name in properties if name not in supported]
        if refused:
            kind = "a periodic cell" if bool(np.any(atoms.pbc)) else "a molecule"
            raise PropertyNotImplementedError(
                f"qemicore: {', '.join(refused)} not available for {kind}; "
                f"this calculator answers {', '.join(supported)}"
            )
        prop = "gradient" if _GRADIENT.intersection(properties) else "energy"
        result = self._result(atoms, prop)
        self.result_document = result

        energy = result["energy"]["total"] / HARTREE_PER_EV
        self.results["energy"] = energy
        self.results["free_energy"] = energy
        periodic = bool(np.any(atoms.pbc))
        gradient = result.get("gradient")
        if gradient is not None:
            g = np.asarray(gradient["components"], dtype=float)
            forces = -g / HARTREE_PER_EV * BOHR_PER_ANGSTROM
            if periodic:
                unsorted = np.empty_like(forces)
                unsorted[self._order(atoms)] = forces
                forces = unsorted
            self.results["forces"] = forces
        elif "forces" in properties:
            raise PropertyNotImplementedError("qemicore: the gradient job returned no gradient")
        if periodic:
            stress = ((result.get("plane_wave") or {}).get("stress") or {}).get(
                "total_ha_per_bohr3"
            )
            if stress is not None:
                s = np.asarray(stress, dtype=float) / HARTREE_PER_EV * BOHR_PER_ANGSTROM**3
                self.results["stress"] = np.array(
                    [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]]
                )
            elif "stress" in properties:
                raise PropertyNotImplementedError(
                    "qemicore: the engine reported no stress for this cell "
                    "(a slab, or a Hubbard term); see the result's warnings"
                )
        else:
            dipole = (result.get("props") or {}).get("dipole")
            if dipole is not None:
                origin = np.asarray(dipole["origin_bohr"], dtype=float)
                about_zero = np.asarray(dipole["au"], dtype=float) + self.parameters.charge * origin
                self.results["dipole"] = about_zero / BOHR_PER_ANGSTROM
            elif "dipole" in properties:
                raise PropertyNotImplementedError(
                    "qemicore: this job's result carries no dipole"
                )


__all__ = [
    "BOHR_PER_ANGSTROM",
    "HARTREE_PER_EV",
    "MOLECULAR_PROPERTIES",
    "PERIODIC_PROPERTIES",
    "QemicoreCalculator",
]
