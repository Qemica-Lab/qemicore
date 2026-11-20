//! Joint relaxation of cell and atoms on a harmonic model with a
//! strain–displacement coupling, against its analytic minimum.
//!
//! The metric model of `cell_support` is quadratic in the logarithmic strains
//! of the three lattice vectors, in the cosines between them and in the
//! fractional separation `t` of its two atoms, and the equilibrium of `t`
//! shifts with the strain. Its minimum is the triclinic cell and the
//! separation written into it, with energy zero. Relaxing the cell with the
//! atoms held and then the atoms with the cell held ends somewhere else, at an
//! energy given by a `3 × 3` linear solve done here; the joint optimization
//! must not.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod cell_support;

use cell_support::{Internal, Mat3, MetricModel, lattice_of, solve3};
use qemicore_common::ctx::Ctx;
use qemicore_opt::cell::{Constraints, Crystal, Parameters, Relaxed, Settings, StepKind, run};

const LENGTHS: [f64; 3] = [7.6, 8.4, 9.9];
const COSINES: [f64; 3] = [0.1, -0.06, 0.14];
const STIFFNESS: [f64; 3] = [0.8, 0.5, 1.1];
const TARGET: [f64; 3] = [0.5, 0.5, 0.45];
const INTERNAL_STIFFNESS: [f64; 3] = [9.0, 11.0, 7.0];
const COUPLING: Mat3 = [[0.6, -0.2, 0.3], [0.1, 0.5, -0.25], [-0.3, 0.2, 0.7]];
const START_SEPARATION: [f64; 3] = [0.47, 0.53, 0.5];

fn model(coupling: Mat3) -> MetricModel {
    MetricModel {
        lengths: LENGTHS,
        stiffness: STIFFNESS,
        cosines: COSINES,
        angle_stiffness: 0.7,
        internal: Some(Internal {
            target: TARGET,
            stiffness: INTERNAL_STIFFNESS,
            coupling,
        }),
        reference_stiffness: 0.0,
    }
}

fn start() -> Crystal {
    Crystal {
        lattice: lattice_of(
            [LENGTHS[0] * 1.04, LENGTHS[1] * 0.97, LENGTHS[2] * 1.03],
            [0.13, -0.02, 0.1],
        ),
        fractional: vec![[0.02, -0.01, 0.03], [0.49, 0.52, 0.53]],
        species: vec![0, 1],
    }
}

fn tight(constraints: Constraints) -> Settings {
    Settings {
        max_force: 1e-10,
        max_stress: 1e-13,
        energy_change: 1e-14,
        max_displacement: 1e-6,
        constraints,
        ..Settings::default()
    }
}

fn separation(relaxed: &Relaxed) -> [f64; 3] {
    [0, 1, 2].map(|k| relaxed.fractional[1][k] - relaxed.fractional[0][k])
}

fn cosines(parameters: &Parameters) -> [f64; 3] {
    parameters.angles.map(f64::cos)
}

fn steps(relaxed: &Relaxed) -> usize {
    relaxed
        .history
        .iter()
        .filter(|s| s.kind == StepKind::Accepted)
        .count()
}

#[test]
fn the_joint_optimization_reaches_the_analytic_minimum() {
    let model = model(COUPLING);
    let crystal = start();
    assert_eq!(
        [0, 1, 2].map(|k| crystal.fractional[1][k] - crystal.fractional[0][k]),
        START_SEPARATION
    );
    let relaxed = run(
        &Ctx::new(),
        &crystal,
        &tight(Constraints::default()),
        model.closure(),
    )
    .unwrap();
    assert!(relaxed.converged);
    for i in 0..3 {
        assert!(
            (relaxed.parameters.lengths[i] - LENGTHS[i]).abs() < 1e-8,
            "length {i}: {}",
            relaxed.parameters.lengths[i]
        );
        assert!((cosines(&relaxed.parameters)[i] - COSINES[i]).abs() < 1e-8);
        assert!((separation(&relaxed)[i] - TARGET[i]).abs() < 1e-9);
    }
    assert!(relaxed.energy.abs() < 1e-16, "energy {}", relaxed.energy);
    // The centroid did not move: the rigid shift is projected out.
    for k in 0..3 {
        let before = crystal.fractional[0][k] + crystal.fractional[1][k];
        let after = relaxed.fractional[0][k] + relaxed.fractional[1][k];
        assert!((before - after).abs() < 1e-12);
    }
    eprintln!("joint: {} steps", steps(&relaxed));
}

#[test]
fn relaxing_the_cell_and_then_the_atoms_is_worse_than_relaxing_them_together() {
    let model = model(COUPLING);
    let crystal = start();

    // Stage one, atoms held. With δ = t − t⁰ fixed, the strains minimise
    // ½ Σ k x² + ½ Σ κ (δ − Γ x)²: (diag k + Γᵀ κ Γ) x = Γᵀ κ δ.
    let delta = [0, 1, 2].map(|k| START_SEPARATION[k] - TARGET[k]);
    let mut matrix = [[0.0; 3]; 3];
    let mut rhs = [0.0; 3];
    for i in 0..3 {
        matrix[i][i] += STIFFNESS[i];
        for k in 0..3 {
            rhs[i] += COUPLING[k][i] * INTERNAL_STIFFNESS[k] * delta[k];
            for j in 0..3 {
                matrix[i][j] += COUPLING[k][i] * INTERNAL_STIFFNESS[k] * COUPLING[k][j];
            }
        }
    }
    let strains = solve3(&matrix, rhs);
    assert!(
        strains.iter().any(|x| x.abs() > 1e-3),
        "the coupling must matter"
    );

    let held_atoms = Constraints {
        fixed_atoms: vec![0, 1],
        ..Constraints::default()
    };
    let cell_first = run(&Ctx::new(), &crystal, &tight(held_atoms), model.closure()).unwrap();
    assert!(cell_first.converged);
    for (held, given) in cell_first.fractional.iter().zip(&crystal.fractional) {
        for k in 0..3 {
            assert!((held[k] - given[k]).abs() < 1e-14);
        }
    }
    assert_eq!(cell_first.constraints.held, ["fixed_atoms"]);
    for i in 0..3 {
        let expected = LENGTHS[i] * strains[i].exp();
        assert!((cell_first.parameters.lengths[i] - expected).abs() < 1e-8);
        assert!((cosines(&cell_first.parameters)[i] - COSINES[i]).abs() < 1e-8);
    }
    assert!(cell_first.constraints.held_force > 1e-3);

    // Stage two, cell held: the atoms go to t⁰ + Γ x and the energy that is
    // left is the strain energy ½ Σ k x².
    let second = Crystal {
        lattice: cell_first.lattice,
        fractional: cell_first.fractional.clone(),
        species: crystal.species.clone(),
    };
    let atoms_second = run(
        &Ctx::new(),
        &second,
        &tight(Constraints::fixed_cell()),
        model.closure(),
    )
    .unwrap();
    assert!(atoms_second.converged);
    assert_eq!(atoms_second.lattice, cell_first.lattice);
    let residual: f64 = (0..3)
        .map(|i| 0.5 * STIFFNESS[i] * strains[i] * strains[i])
        .sum();
    for k in 0..3 {
        let shift: f64 = (0..3).map(|i| COUPLING[k][i] * strains[i]).sum();
        assert!((separation(&atoms_second)[k] - TARGET[k] - shift).abs() < 1e-9);
    }
    assert!((atoms_second.energy - residual).abs() < 1e-12);
    assert!(residual > 1e-6, "sequential residue {residual}");
    assert!(atoms_second.constraints.held_stress > 1e-8);

    // Together: the analytic minimum, energy zero.
    let joint = run(
        &Ctx::new(),
        &crystal,
        &tight(Constraints::default()),
        model.closure(),
    )
    .unwrap();
    assert!(joint.converged);
    assert!(joint.energy.abs() < 1e-16);
    assert!(atoms_second.energy > joint.energy + 1e-6);
    for i in 0..3 {
        assert!((joint.parameters.lengths[i] - LENGTHS[i]).abs() < 1e-8);
        // And the sequential cell is measurably not the right one.
        assert!((atoms_second.parameters.lengths[i] - LENGTHS[i]).abs() > 1e-4);
    }

    // Without the coupling the two routes agree, so the difference above is
    // the coupling's and not an artefact of the staging.
    let plain = MetricModel {
        internal: Some(Internal {
            target: TARGET,
            stiffness: INTERNAL_STIFFNESS,
            coupling: [[0.0; 3]; 3],
        }),
        ..model
    };
    let held_atoms = Constraints {
        fixed_atoms: vec![0, 1],
        ..Constraints::default()
    };
    let uncoupled = run(&Ctx::new(), &crystal, &tight(held_atoms), plain.closure()).unwrap();
    for i in 0..3 {
        assert!((uncoupled.parameters.lengths[i] - LENGTHS[i]).abs() < 1e-8);
    }
    eprintln!(
        "cell first: {} steps; atoms second: {} steps; joint: {} steps",
        steps(&cell_first),
        steps(&atoms_second),
        steps(&joint)
    );
}

#[test]
fn a_single_held_fractional_coordinate_stays_and_the_rest_relax() {
    use qemicore_opt::cell::FixedFractional;
    let plain = MetricModel {
        internal: Some(Internal {
            target: TARGET,
            stiffness: INTERNAL_STIFFNESS,
            coupling: [[0.0; 3]; 3],
        }),
        ..model(COUPLING)
    };
    let crystal = start();
    let constraints = Constraints {
        fixed_atoms: vec![0],
        fixed_fractional: vec![FixedFractional {
            atom: 1,
            axes: [false, false, true],
        }],
        ..Constraints::default()
    };
    let relaxed = run(&Ctx::new(), &crystal, &tight(constraints), plain.closure()).unwrap();
    assert!(relaxed.converged);
    for k in 0..3 {
        assert!((relaxed.fractional[0][k] - crystal.fractional[0][k]).abs() < 1e-14);
    }
    assert!((relaxed.fractional[1][2] - crystal.fractional[1][2]).abs() < 1e-14);
    for k in 0..2 {
        assert!((separation(&relaxed)[k] - TARGET[k]).abs() < 1e-9);
    }
    for i in 0..3 {
        assert!((relaxed.parameters.lengths[i] - LENGTHS[i]).abs() < 1e-8);
    }
    // What is left is the energy of the one coordinate that was held.
    let held = START_SEPARATION[2] - TARGET[2];
    let expected = 0.5 * INTERNAL_STIFFNESS[2] * held * held;
    assert!((relaxed.energy - expected).abs() < 1e-12);
    assert_eq!(
        relaxed.constraints.held,
        ["fixed_atoms", "fixed_fractional"]
    );
    assert_eq!(relaxed.constraints.free_dimension, 12 - 3 - 1);
}
