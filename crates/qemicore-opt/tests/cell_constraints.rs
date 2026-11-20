//! The cell constraints against closed-form constrained minima.
//!
//! The model is the metric model of `cell_support` with right angles at
//! equilibrium: `E = ½ Σ k_i x_i²` in the logarithmic strains
//! `x_i = ln(|a_i|/l_i)` plus an angle term. Each constraint turns that into a
//! small quadratic problem solved here by hand, and the driver's result is
//! compared with the solution, not with itself.
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod cell_support;

use cell_support::{Internal, MetricModel, det, lattice_of};
use qemicore_common::QError;
use qemicore_common::ctx::Ctx;
use qemicore_opt::cell::{
    Constraints, Crystal, Operation, Relaxed, Request, Sample, Settings, StepKind, run,
};

const LENGTHS: [f64; 3] = [7.6, 8.4, 9.9];
const STIFFNESS: [f64; 3] = [0.8, 0.5, 1.1];
/// Starting strains `x_i` of the orthorhombic tests.
const START: [f64; 3] = [0.05, -0.03, 0.04];

fn orthorhombic() -> MetricModel {
    MetricModel {
        lengths: LENGTHS,
        stiffness: STIFFNESS,
        cosines: [0.0; 3],
        angle_stiffness: 0.7,
        internal: None,
        reference_stiffness: 0.0,
    }
}

fn one_atom(lengths: [f64; 3], cosines: [f64; 3]) -> Crystal {
    Crystal {
        lattice: lattice_of(lengths, cosines),
        fractional: vec![[0.0, 0.0, 0.0]],
        species: vec![0],
    }
}

fn strained_start() -> Crystal {
    one_atom([0, 1, 2].map(|i| LENGTHS[i] * START[i].exp()), [0.0; 3])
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

fn strains(relaxed: &Relaxed) -> [f64; 3] {
    [0, 1, 2].map(|i| (relaxed.parameters.lengths[i] / LENGTHS[i]).ln())
}

fn right_angles(relaxed: &Relaxed, tolerance: f64) {
    for angle in relaxed.parameters.angles {
        assert!(
            (angle - std::f64::consts::FRAC_PI_2).abs() < tolerance,
            "angle {angle}"
        );
    }
}

fn steps(relaxed: &Relaxed) -> usize {
    relaxed
        .history
        .iter()
        .filter(|s| s.kind == StepKind::Accepted)
        .count()
}

#[test]
fn fixed_volume_reaches_the_lagrange_minimum_and_never_leaves_the_volume() {
    let model = orthorhombic();
    let crystal = strained_start();
    let volume = det(&crystal.lattice);
    let constraints = Constraints {
        fixed_volume: true,
        ..Constraints::default()
    };
    let relaxed = run(&Ctx::new(), &crystal, &tight(constraints), model.closure()).unwrap();
    assert!(relaxed.converged);
    for record in &relaxed.history {
        assert!((record.volume / volume - 1.0).abs() < 1e-12);
    }
    assert!(relaxed.constraints.volume_drift.unwrap() < 1e-12);
    // Minimise ½ Σ k x² with Σ x = c held (the volume of a right-angled cell
    // is the product of its lengths): x_i = λ / k_i, λ = c / Σ 1/k.
    let total: f64 = START.iter().sum();
    let multiplier = total / STIFFNESS.iter().map(|k| 1.0 / k).sum::<f64>();
    let found = strains(&relaxed);
    for i in 0..3 {
        assert!(
            (found[i] - multiplier / STIFFNESS[i]).abs() < 1e-9,
            "strain {i}: {} against {}",
            found[i],
            multiplier / STIFFNESS[i]
        );
    }
    right_angles(&relaxed, 1e-9);
    let energy = 0.5 * total * multiplier;
    assert!((relaxed.energy - energy).abs() < 1e-13);
    // The stress held back is isotropic, λ/Ω: the multiplier is the pressure
    // times the volume.
    assert!((relaxed.constraints.held_stress - multiplier.abs() / volume).abs() < 1e-11);
    assert!(relaxed.max_stress <= 1e-13);
    eprintln!("fixed volume: {} steps", steps(&relaxed));
}

#[test]
fn fixed_shape_scales_the_cell_uniformly_to_the_best_scale() {
    let model = orthorhombic();
    let crystal = strained_start();
    let constraints = Constraints {
        fixed_shape: true,
        ..Constraints::default()
    };
    let relaxed = run(&Ctx::new(), &crystal, &tight(constraints), model.closure()).unwrap();
    assert!(relaxed.converged);
    // Every x_i shifts by the same t: minimise ½ Σ k (x⁰ + t)².
    let shift =
        -(0..3).map(|i| STIFFNESS[i] * START[i]).sum::<f64>() / STIFFNESS.iter().sum::<f64>();
    let found = strains(&relaxed);
    for i in 0..3 {
        assert!((found[i] - START[i] - shift).abs() < 1e-9);
    }
    // The lattice is the starting lattice times one number, to round-off, at
    // every step of the way.
    let scale = shift.exp();
    for record in &relaxed.history {
        let ratio = record.lattice[0][0] / crystal.lattice[0][0];
        for i in 0..3 {
            for j in 0..3 {
                assert!((record.lattice[i][j] - ratio * crystal.lattice[i][j]).abs() < 1e-12);
            }
        }
    }
    assert!((relaxed.lattice[2][2] / crystal.lattice[2][2] - scale).abs() < 1e-9);
    assert_eq!(relaxed.constraints.held, ["translation", "fixed_shape"]);
    assert_eq!(relaxed.constraints.free_dimension, 1);
    eprintln!("fixed shape: {} steps", steps(&relaxed));
}

fn tetragonal() -> MetricModel {
    MetricModel {
        lengths: [7.5, 7.5, 9.6],
        stiffness: [0.8, 0.8, 1.1],
        cosines: [0.0; 3],
        angle_stiffness: 0.7,
        internal: None,
        reference_stiffness: 0.0,
    }
}

/// The four rotations about `c` of a tetragonal cell, in fractional
/// coordinates: `(x, y, z) → (−y, x, z)` and its powers.
fn fourfold() -> Vec<Operation> {
    let quarter = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let mut out = Vec::new();
    let mut current = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..4 {
        out.push(Operation {
            rotation: current,
            translation: [0.0; 3],
        });
        current = cell_support::product(&quarter, &current);
    }
    out
}

#[test]
fn a_held_c_over_a_keeps_the_ratio_and_relaxes_the_rest() {
    let model = tetragonal();
    // c/a starts 8 per cent above the model's.
    let start = one_atom([7.3, 7.3, 7.3 * (9.6 / 7.5) * 1.08], [0.0; 3]);
    let ratio = start.lattice[2][2] / start.lattice[0][0];
    let excess = (ratio / (9.6 / 7.5)).ln();
    let (ka, kc) = (0.8, 1.1);

    // The ratio alone: b is free and goes to its own equilibrium, and a
    // minimises ½ k_a x² + ½ k_c (x + d)².
    let constraints = Constraints {
        fixed_ratios: vec![[2, 0]],
        ..Constraints::default()
    };
    let relaxed = run(&Ctx::new(), &start, &tight(constraints), model.closure()).unwrap();
    assert!(relaxed.converged);
    let lengths = relaxed.parameters.lengths;
    for record in &relaxed.history {
        let p = qemicore_opt::cell::Parameters::of(&record.lattice);
        assert!((p.lengths[2] / p.lengths[0] / ratio - 1.0).abs() < 1e-12);
    }
    let xa = -kc * excess / (ka + kc);
    assert!(((lengths[0] / 7.5).ln() - xa).abs() < 1e-9);
    assert!((lengths[1] / 7.5).ln().abs() < 1e-9);
    assert!(((lengths[2] / 9.6).ln() - xa - excess).abs() < 1e-9);
    right_angles(&relaxed, 1e-9);
    assert!(
        relaxed
            .constraints
            .held
            .iter()
            .any(|n| n == "fixed_ratio[2,0]")
    );
    assert!(relaxed.constraints.max_violation < 1e-13);

    // With the fourfold axis supplied, a and b move together:
    // minimise k_a x² + ½ k_c (x + d)².
    let constraints = Constraints {
        fixed_ratios: vec![[2, 0]],
        symmetry: fourfold(),
        ..Constraints::default()
    };
    let symmetric = run(&Ctx::new(), &start, &tight(constraints), model.closure()).unwrap();
    assert!(symmetric.converged);
    let lengths = symmetric.parameters.lengths;
    let x = -kc * excess / (2.0 * ka + kc);
    assert!(((lengths[0] / 7.5).ln() - x).abs() < 1e-9);
    assert!((lengths[0] - lengths[1]).abs() < 1e-12);
    assert!((lengths[2] / lengths[0] / ratio - 1.0).abs() < 1e-12);
    assert_eq!(symmetric.constraints.free_dimension, 1);
    eprintln!(
        "c/a: {} steps; with symmetry {}",
        steps(&relaxed),
        steps(&symmetric)
    );
}

#[test]
fn held_angles_stay_while_the_lengths_relax() {
    let model = orthorhombic();
    let cosines = [0.12, -0.07, 0.2];
    let start = one_atom([0, 1, 2].map(|i| LENGTHS[i] * START[i].exp()), cosines);
    let constraints = Constraints {
        fixed_angles: [true; 3],
        ..Constraints::default()
    };
    let relaxed = run(&Ctx::new(), &start, &tight(constraints), model.closure()).unwrap();
    assert!(relaxed.converged);
    for record in &relaxed.history {
        let p = qemicore_opt::cell::Parameters::of(&record.lattice);
        for k in 0..3 {
            assert!((p.angles[k].cos() - cosines[k]).abs() < 1e-12);
        }
    }
    // The angle energy is then a constant and the lengths decouple from it.
    for x in strains(&relaxed) {
        assert!(x.abs() < 1e-9);
    }
    let expected: f64 = cosines.iter().map(|c| 0.5 * 0.7 * c * c).sum();
    assert!((relaxed.energy - expected).abs() < 1e-13);
    assert_eq!(relaxed.constraints.free_dimension, 3);

    // Freed, the same start goes to right angles and zero energy.
    let free = run(
        &Ctx::new(),
        &start,
        &tight(Constraints::default()),
        model.closure(),
    )
    .unwrap();
    right_angles(&free, 1e-8);
    assert!(free.energy.abs() < 1e-16);
}

#[test]
fn a_strain_mask_holds_the_named_components() {
    let model = orthorhombic();
    let crystal = strained_start();
    // Hold zz and the three shears: c keeps its length, a and b relax.
    let constraints = Constraints {
        strain_mask: [false, false, true, true, true, true],
        ..Constraints::default()
    };
    let relaxed = run(&Ctx::new(), &crystal, &tight(constraints), model.closure()).unwrap();
    assert!(relaxed.converged);
    let found = strains(&relaxed);
    assert!(found[0].abs() < 1e-9 && found[1].abs() < 1e-9);
    assert!((found[2] - START[2]).abs() < 1e-14);
    assert_eq!(relaxed.lattice[2], crystal.lattice[2]);
    let energy = 0.5 * STIFFNESS[2] * START[2] * START[2];
    assert!((relaxed.energy - energy).abs() < 1e-14);
    // The held stress is the zz stress of the strained c axis, k x / Ω.
    let expected = STIFFNESS[2] * START[2] / relaxed.volume;
    assert!((relaxed.constraints.held_stress / expected - 1.0).abs() < 1e-8);
    assert_eq!(relaxed.constraints.held, ["translation", "strain_mask"]);
    assert_eq!(relaxed.constraints.free_dimension, 2);
}

/// The tetragonal model with a second atom on the fourfold axis whose height
/// is coupled to the strains, wrapped in a closure that adds components the
/// symmetry forbids: `σ_xx − σ_yy`, `σ_xy`, and in-plane forces.
fn noisy(model: MetricModel) -> impl Fn(&Ctx, &Request<'_>) -> Result<Sample, QError> {
    move |_, request| {
        let mut sample = model.sample(&request.lattice, request.fractional, &request.reference);
        let noise = 2e-5;
        sample.stress[0][0] += noise;
        sample.stress[1][1] -= noise;
        sample.stress[0][1] += 0.5 * noise;
        sample.stress[1][0] += 0.5 * noise;
        sample.forces[1][0] += 1e-3;
        sample.forces[1][1] -= 5e-4;
        sample.forces[0][0] -= 1e-3;
        sample.forces[0][1] += 5e-4;
        Ok(sample)
    }
}

#[test]
fn supplied_symmetry_keeps_a_tetragonal_cell_tetragonal_under_asymmetric_noise() {
    let model = MetricModel {
        internal: Some(Internal {
            target: [0.5, 0.5, 0.46],
            stiffness: [9.0, 9.0, 7.0],
            coupling: [[0.0; 3], [0.0; 3], [0.2, 0.2, 0.3]],
        }),
        ..tetragonal()
    };
    let start = Crystal {
        lattice: lattice_of([7.8, 7.8, 9.3], [0.0; 3]),
        fractional: vec![[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        species: vec![0, 1],
    };
    let constraints = Constraints {
        symmetry: fourfold(),
        ..Constraints::default()
    };
    let relaxed = run(&Ctx::new(), &start, &tight(constraints), noisy(model)).unwrap();
    assert!(relaxed.converged);
    // Tetragonal to round-off at every record, and at the model's minimum.
    for record in &relaxed.history {
        let p = qemicore_opt::cell::Parameters::of(&record.lattice);
        assert!((p.lengths[0] - p.lengths[1]).abs() < 1e-12);
        for angle in p.angles {
            assert!((angle - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        }
    }
    let lengths = relaxed.parameters.lengths;
    assert!((lengths[0] - 7.5).abs() < 1e-8 && (lengths[2] - 9.6).abs() < 1e-8);
    for atom in 0..2 {
        for k in 0..2 {
            assert!((relaxed.fractional[atom][k] - start.fractional[atom][k]).abs() < 1e-14);
        }
    }
    let height = relaxed.fractional[1][2] - relaxed.fractional[0][2];
    assert!((height - 0.46).abs() < 1e-9);
    // The noise was there and was held: it is reported, not hidden.
    assert!(relaxed.constraints.held_stress > 1e-5);
    assert!(relaxed.constraints.held_force > 4e-4);
    assert_eq!(relaxed.constraints.symmetry_operations, 4);
    assert!(relaxed.constraints.symmetry_residual < 1e-12);
    // Free coordinates: a = b, c, and the relative height of the two atoms.
    assert_eq!(relaxed.constraints.free_dimension, 3);

    // The control: without the operations the same closure walks to a cell
    // that is no longer tetragonal, a and b apart by about 0.2 Bohr.
    let loose = Settings {
        max_cycles: 60,
        ..tight(Constraints::default())
    };
    let drifted = run(&Ctx::new(), &start, &loose, noisy(model)).unwrap();
    let p = drifted.parameters;
    assert!(
        (p.lengths[0] - p.lengths[1]).abs() > 1e-2,
        "the control stayed tetragonal: {p:?}"
    );
    eprintln!("symmetry: {} steps", steps(&relaxed));
}

fn refused(start: &Crystal, constraints: Constraints, fragment: &str) {
    let model = tetragonal();
    match run(&Ctx::new(), start, &tight(constraints), model.closure()) {
        Err(QError::InvalidInput { field, message }) => {
            assert_eq!(field, "cell.constraints");
            assert!(message.contains(fragment), "{message:?} lacks {fragment:?}");
        }
        other => panic!("expected a refusal naming {fragment:?}, got {other:?}"),
    }
}

#[test]
fn symmetry_operations_the_structure_does_not_have_are_refused() {
    let tetragonal_start = Crystal {
        lattice: lattice_of([7.8, 7.8, 9.3], [0.0; 3]),
        fractional: vec![[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        species: vec![0, 1],
    };
    let with = |symmetry: Vec<Operation>| Constraints {
        symmetry,
        ..Constraints::default()
    };
    // A generator alone is not a group.
    refused(
        &tetragonal_start,
        with(fourfold()[1..2].to_vec()),
        "do not form a group",
    );
    // A fourfold axis on an orthorhombic lattice is not an isometry.
    let orthorhombic_start = Crystal {
        lattice: lattice_of([7.8, 8.1, 9.3], [0.0; 3]),
        ..tetragonal_start.clone()
    };
    refused(
        &orthorhombic_start,
        with(fourfold()),
        "operation 1 is not an isometry",
    );
    // A matrix that is not integer in the lattice basis.
    let mut broken = fourfold();
    broken[2].rotation[0][0] = -0.5;
    refused(
        &tetragonal_start,
        with(broken),
        "operation 2 is not an integer matrix",
    );
    // A translation that carries one species onto the other's site.
    let mut shifted = fourfold();
    shifted[3].translation = [0.5, 0.5, 0.5];
    refused(
        &tetragonal_start,
        with(shifted),
        "operation 3 does not map atom 0 onto an atom of the same species",
    );
    // With one species the centring translation is a symmetry of the
    // positions, and the full group of eight is accepted; putting the
    // translation on half of the four rotations is not a closed set.
    let one_species = Crystal {
        species: vec![0, 0],
        ..tetragonal_start.clone()
    };
    let mut centred = fourfold();
    centred.extend(fourfold().into_iter().map(|operation| Operation {
        translation: [0.5, 0.5, 0.5],
        ..operation
    }));
    let accepted = run(
        &Ctx::new(),
        &one_species,
        &tight(with(centred)),
        tetragonal().closure(),
    )
    .unwrap();
    assert_eq!(accepted.constraints.symmetry_operations, 8);
    // The two atoms are now equivalent, so only a = b and c are free.
    assert_eq!(accepted.constraints.free_dimension, 2);
    let mut half = fourfold();
    for operation in &mut half[2..] {
        operation.translation = [0.5, 0.5, 0.5];
    }
    refused(&one_species, with(half), "do not form a group");
    // An atom off the axis is not mapped anywhere by a quarter turn.
    let off_axis = Crystal {
        fractional: vec![[0.0, 0.0, 0.0], [0.3, 0.5, 0.5]],
        ..tetragonal_start.clone()
    };
    refused(&off_axis, with(fourfold()), "does not map atom 1");
    // Too many operations.
    let many = vec![fourfold()[0]; qemicore_opt::cell::MAX_OPERATIONS + 1];
    refused(&tetragonal_start, with(many), "exceed the ceiling");
}

#[test]
fn contradictory_constraints_are_refused_by_name() {
    let start = one_atom([7.3, 7.3, 9.9], [0.0; 3]);
    refused(
        &start,
        Constraints {
            fixed_volume: true,
            fixed_shape: true,
            ..Constraints::default()
        },
        "fixed_volume with fixed_shape",
    );
    refused(
        &start,
        Constraints {
            fixed_shape: true,
            fixed_ratios: vec![[2, 0]],
            ..Constraints::default()
        },
        "fixed_shape already holds every ratio",
    );
    refused(
        &start,
        Constraints {
            fixed_shape: true,
            strain_mask: [true, false, false, false, false, false],
            ..Constraints::default()
        },
        "fixed_shape already holds",
    );
    refused(
        &start,
        Constraints {
            fixed_volume: true,
            ..Constraints::fixed_cell()
        },
        "strain_mask holds the whole cell",
    );
    refused(
        &start,
        Constraints {
            fixed_ratios: vec![[2, 0], [0, 2]],
            ..Constraints::default()
        },
        "the same ratio twice",
    );
    refused(
        &start,
        Constraints {
            fixed_ratios: vec![[1, 1]],
            ..Constraints::default()
        },
        "two different lattice vectors",
    );
    refused(
        &start,
        Constraints {
            fixed_ratios: vec![[1, 0], [2, 1], [2, 0]],
            ..Constraints::default()
        },
        "two of them determine the third",
    );
    refused(
        &start,
        Constraints {
            fixed_atoms: vec![1],
            ..Constraints::default()
        },
        "atom 1 is held and the cell has 1 atoms",
    );
    refused(
        &start,
        Constraints {
            fixed_atoms: vec![0, 0],
            ..Constraints::default()
        },
        "held twice",
    );
    // One atom and a held cell: nothing is left to relax.
    refused(
        &start,
        Constraints::fixed_cell(),
        "leave no coordinate free",
    );
    // Under the fourfold axis the angles cannot change, so holding one is
    // already determined by the rest; and with the shears masked the same.
    refused(
        &start,
        Constraints {
            fixed_angles: [false, false, true],
            symmetry: fourfold(),
            ..Constraints::default()
        },
        "contradictory or redundant constraints: among symmetry, translation, fixed_angle[0,1]",
    );
    refused(
        &start,
        Constraints {
            fixed_angles: [true, false, false],
            strain_mask: [false, false, false, true, true, true],
            ..Constraints::default()
        },
        "contradictory or redundant",
    );

    // An external pressure with the volume held would be silently ignored.
    let settings = Settings {
        pressure: 1e-4,
        ..tight(Constraints {
            fixed_volume: true,
            ..Constraints::default()
        })
    };
    let model = tetragonal();
    match run(&Ctx::new(), &start, &settings, model.closure()) {
        Err(QError::InvalidInput { message, .. }) => {
            assert!(message.contains("external pressure with the volume held"));
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}
