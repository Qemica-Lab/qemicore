"""The ASE calculator shim: ``qemicore.ase.QemicoreCalculator``.

Skipped, saying so, where ASE is not installed: it is an optional, LGPL,
Python-side extra, and the bindings' own CI job runs a bare interpreter on
purpose. Systems are tiny: H2 and water in STO-3G, and silicon's two-atom
cell at a 3 Ha cutoff at the Gamma point (a few seconds in a debug build).
"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("ase")

from ase import Atoms  # noqa: E402
from ase.calculators.calculator import PropertyNotImplementedError  # noqa: E402
from ase.optimize import BFGS  # noqa: E402

import qemicore  # noqa: E402
from qemicore.ase import BOHR_PER_ANGSTROM, HARTREE_PER_EV, QemicoreCalculator  # noqa: E402

TIGHT = {"engine": {"convergence": 1e-10}}


def h2(distance: float = 0.74) -> Atoms:
    return Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, distance]])


def test_the_units_are_the_engines():
    constants = qemicore.unit_constants()
    assert HARTREE_PER_EV == constants["HARTREE_PER_EV"]
    assert BOHR_PER_ANGSTROM == constants["BOHR_PER_ANGSTROM"]
    # CODATA 2018, as qemicore_common::units states them.
    assert abs(1.0 / HARTREE_PER_EV - 27.211386245988) < 1e-9
    assert abs(1.0 / BOHR_PER_ANGSTROM - 0.529177210903) < 1e-12


def test_the_energy_is_the_engines_energy():
    atoms = h2()
    calc = QemicoreCalculator(method="RHF", basis="STO-3G")
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    direct = qemicore.run(
        {"mol": {"geom": "H 0 0 0\nH 0 0 0.74\n"}, "method": {"method": "RHF", "basis": "STO-3G"}}
    )
    assert energy == direct["energy"]["total"] / HARTREE_PER_EV
    # The job the shim ran is a job document like any other: run directly,
    # it is the same calculation under the same id.
    again = qemicore.run(calc.job(atoms))
    assert calc.result_document["run"]["id"] == again["run"]["id"]


def test_the_cache_answers_a_revisited_geometry():
    atoms = h2()
    calc = QemicoreCalculator(settings=TIGHT)
    atoms.calc = calc
    atoms.get_forces()
    first = atoms.get_potential_energy()
    assert calc.jobs_run == 1, "the gradient job carries the energy"
    atoms.positions[1, 2] += 0.01
    atoms.get_potential_energy()
    atoms.positions[1, 2] -= 0.01
    assert atoms.get_potential_energy() == first
    assert calc.jobs_run == 2


def test_forces_are_the_derivative_of_the_energy():
    """Central differences of the energy, 1e-4 Å, against the analytic force."""
    atoms = h2(0.80)
    atoms.calc = QemicoreCalculator(settings=TIGHT)
    forces = atoms.get_forces()
    assert np.allclose(forces.sum(axis=0), 0.0, atol=1e-10)
    step = 1e-4
    for atom, axis in [(1, 2), (0, 2)]:
        shifted = []
        for sign in (1, -1):
            displaced = atoms.copy()
            displaced.calc = atoms.calc
            displaced.positions[atom, axis] += sign * step
            shifted.append(displaced.get_potential_energy())
        numerical = -(shifted[0] - shifted[1]) / (2 * step)
        assert abs(numerical - forces[atom, axis]) < 1e-5, (numerical, forces[atom, axis])


def test_ase_bfgs_reaches_the_engines_own_minimum():
    atoms = h2(0.74)
    atoms.calc = QemicoreCalculator(settings=TIGHT)
    assert BFGS(atoms, logfile=None).run(fmax=1e-3, steps=50)
    ase_length = atoms.get_distance(0, 1)

    optimised = qemicore.run(
        {
            "mol": {"geom": "H 0 0 0\nH 0 0 0.74\n"},
            "method": {"method": "RHF", "basis": "STO-3G"},
            "task": {"prop": "optimize"},
            "engine": {"convergence": 1e-10},
        }
    )
    assert optimised["opt"]["converged"]
    a, b = (np.asarray(x) for x in optimised["opt"]["geometry"])
    engine_length = np.linalg.norm(a - b) / BOHR_PER_ANGSTROM
    assert abs(ase_length - engine_length) < 5e-4, (ase_length, engine_length)


def test_the_dipole_is_converted_and_about_the_origin():
    water = Atoms(
        "OH2", positions=[[0.0, 0.0, 0.0], [0.0, 0.757, 0.587], [0.0, -0.757, 0.587]]
    )
    water.calc = QemicoreCalculator()
    dipole = water.get_dipole_moment()
    document = water.calc.result_document["props"]["dipole"]
    assert np.allclose(dipole, np.asarray(document["au"]) / BOHR_PER_ANGSTROM, atol=1e-14)

    # A cation: the engine's dipole is about the centre of nuclear charge,
    # ASE's about the origin. Translating the ion moves ASE's by Q·shift.
    ion = Atoms("HeH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.774]])
    ion.calc = QemicoreCalculator(charge=1)
    at_origin = ion.get_dipole_moment()
    ion.translate([0.0, 0.0, 1.0])
    moved = ion.get_dipole_moment()
    assert np.allclose(moved - at_origin, [0.0, 0.0, 1.0], atol=1e-8)


def test_a_property_a_molecule_does_not_have_is_refused_by_name():
    atoms = h2()
    atoms.calc = QemicoreCalculator()
    with pytest.raises(PropertyNotImplementedError, match="stress"):
        atoms.get_stress()


SILICON = dict(
    symbols="Si2",
    cell=[[0.0, 2.715, 2.715], [2.715, 0.0, 2.715], [2.715, 2.715, 0.0]],
    scaled_positions=[[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
    pbc=True,
)
PLANE_WAVE = {"plane_wave": {"cutoff_ha": 3.0, "allow_low_cutoff": True,
                             "kmesh": {"divisions": [1, 1, 1]}}}


def test_a_periodic_cell_runs_the_plane_wave_engine():
    """Silicon at a deliberately tiny cutoff, Gamma only: the shim's job, not
    the engine's accuracy, is under test."""
    atoms = Atoms(**SILICON)
    calc = QemicoreCalculator(cell=PLANE_WAVE)
    atoms.calc = calc
    forces = atoms.get_forces()
    stress = atoms.get_stress()
    energy = atoms.get_potential_energy()
    assert calc.jobs_run == 1

    document = calc.result_document
    assert document["plan"]["level"].startswith("PW-DFT") or document["plane_wave"]
    assert energy == document["energy"]["total"] / HARTREE_PER_EV
    # The diamond structure: no force by symmetry, an isotropic stress.
    assert np.allclose(forces, 0.0, atol=1e-6)
    assert np.allclose(stress[:3], stress[0], rtol=1e-6) and np.allclose(stress[3:], 0.0, atol=1e-8)
    sigma = document["plane_wave"]["stress"]["total_ha_per_bohr3"][0][0]
    assert stress[0] == sigma / HARTREE_PER_EV * BOHR_PER_ANGSTROM**3

    with pytest.raises(PropertyNotImplementedError, match="dipole"):
        atoms.get_dipole_moment()


def test_a_periodic_cell_needs_its_plane_wave_settings():
    from ase.calculators.calculator import CalculationFailed

    atoms = Atoms(**SILICON)
    atoms.calc = QemicoreCalculator()
    with pytest.raises(CalculationFailed, match="plane_wave"):
        atoms.get_potential_energy()
