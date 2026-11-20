//! Space-group symmetry as constraints of a cell relaxation, against closed
//! forms.
//!
//! The group average of a strain must be the invariant tensor of the point
//! group — isotropic for a cubic group, `diag(t, t, z)` for a hexagonal one —
//! whatever the orientation of the cell; the average of displacements must
//! carry each displacement along its atom's orbit, through a screw axis too;
//! the counts of free coordinates must be those of the character formula and
//! of the relaxation's own projector. A relaxation with and without the
//! operations must reach the same structure from a symmetric start, and a
//! start displaced off the group must find, with the operations left out, the
//! lower-symmetry minimum the symmetric relaxation cannot reach.
#![allow(
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "tests compare exact values, index small fixed tables and keep one scenario per function"
)]

mod cell_support;

use cell_support::{Internal, Mat3, MetricModel, inverse, lattice_of, product, rotation, times};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_opt::cell::{
    Constraints, Crystal, Operation, Relaxed, Request, Sample, Settings, StepKind, Symmetrizer,
    free_coordinates, run,
};

const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn steps(relaxed: &Relaxed) -> usize {
    relaxed
        .history
        .iter()
        .filter(|s| s.kind == StepKind::Accepted)
        .count()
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

/// The closure of a set of generators under composition, translations taken
/// modulo one: `(W₁, w₁)(W₂, w₂) = (W₁W₂, W₁w₂ + w₁)`.
fn group(generators: &[Operation]) -> Vec<Operation> {
    let reduce = |t: [f64; 3]| t.map(|x| x - x.floor());
    let same = |a: &Operation, b: &Operation| {
        a.rotation == b.rotation
            && (0..3).all(|k| {
                let d = a.translation[k] - b.translation[k];
                (d - d.round()).abs() < 1e-12
            })
    };
    let mut out = vec![Operation {
        rotation: IDENTITY,
        translation: [0.0; 3],
    }];
    loop {
        let mut added = false;
        for i in 0..out.len() {
            for g in generators {
                let shifted = times(&out[i].rotation, g.translation);
                let next = Operation {
                    rotation: product(&out[i].rotation, &g.rotation),
                    translation: reduce([0, 1, 2].map(|k| shifted[k] + out[i].translation[k])),
                };
                if !out.iter().any(|o| same(o, &next)) {
                    out.push(next);
                    added = true;
                }
            }
        }
        if !added {
            return out;
        }
        assert!(out.len() <= 192, "the generators do not close");
    }
}

fn point(rotation: Mat3) -> Operation {
    Operation {
        rotation,
        translation: [0.0; 3],
    }
}

/// The 48 signed permutation matrices: the point group m-3m of a cubic cell.
fn cubic() -> Vec<Operation> {
    let permutations = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut out = Vec::new();
    for p in permutations {
        for signs in 0..8 {
            let mut m = [[0.0; 3]; 3];
            for i in 0..3 {
                m[i][p[i]] = if signs >> i & 1 == 1 { -1.0 } else { 1.0 };
            }
            out.push(point(m));
        }
    }
    out
}

/// 6/mmm in the hexagonal basis (`γ = 120°`): the sixfold axis, a mirror
/// through `a`, and the horizontal mirror.
fn hexagonal() -> Vec<Operation> {
    group(&[
        point([[1.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        point([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        point([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]),
    ])
}

/// 4mm in a tetragonal cell: the fourfold axis along `c` and the mirror
/// `x → −x`; no mirror normal to `c`, so `c` is polar.
fn four_mm() -> Vec<Operation> {
    group(&[
        point([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        point([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    ])
}

/// mmm in an orthorhombic cell: the eight diagonal sign matrices.
fn three_mirrors() -> Vec<Operation> {
    group(&[
        point([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        point([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),
        point([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]),
    ])
}

/// A general tensor, not symmetric, with every component different.
const GENERAL: Mat3 = [
    [0.031, -0.017, 0.006],
    [0.011, -0.024, 0.029],
    [-0.013, 0.008, 0.042],
];

#[test]
fn the_projected_strain_of_a_cubic_crystal_is_isotropic_in_any_orientation() {
    let operations = cubic();
    assert_eq!(operations.len(), 48);
    // A cubic cell turned by an arbitrary rotation: the operations stay the
    // signed permutations in the lattice basis, and only their Cartesian
    // form changes.
    let turn = rotation([0.3, -0.5, 0.8], 0.7);
    for lattice in [IDENTITY.map(|v| v.map(|x| 7.1 * x)), {
        let cube = IDENTITY.map(|v| v.map(|x| 7.1 * x));
        cube.map(|v| times(&turn, v))
    }] {
        let crystal = Crystal {
            lattice,
            fractional: vec![[0.0; 3]],
            species: vec![0],
        };
        let symmetrizer = Symmetrizer::new(&crystal, &operations).unwrap();
        let projected = symmetrizer.strain(&GENERAL);
        let third = (GENERAL[0][0] + GENERAL[1][1] + GENERAL[2][2]) / 3.0;
        for i in 0..3 {
            for j in 0..3 {
                let expected = if i == j { third } else { 0.0 };
                assert!(
                    (projected[i][j] - expected).abs() < 1e-14,
                    "({i},{j}): {} against {expected}",
                    projected[i][j]
                );
            }
        }
        // A projector: averaging twice changes nothing.
        let twice = symmetrizer.strain(&projected);
        assert!(cell_support::max_difference(&twice, &projected) < 1e-16);
        assert_eq!(symmetrizer.free_strain(), 1);
        assert_eq!(symmetrizer.free_internal(), 0);
        assert_eq!(symmetrizer.free_translations(), 0);
        assert!(symmetrizer.residual() < 1e-12);
    }
}

#[test]
fn the_projected_strain_of_a_hexagonal_crystal_is_transversely_isotropic() {
    let operations = hexagonal();
    assert_eq!(operations.len(), 24);
    let crystal = Crystal {
        lattice: lattice_of([4.6, 4.6, 7.3], [0.0, 0.0, -0.5]),
        fractional: vec![[0.0; 3]],
        species: vec![0],
    };
    let symmetrizer = Symmetrizer::new(&crystal, &operations).unwrap();
    let projected = symmetrizer.strain(&GENERAL);
    // With c along z the invariant tensors are diag(t, t, z).
    let t = 0.5 * (GENERAL[0][0] + GENERAL[1][1]);
    let expected = [[t, 0.0, 0.0], [0.0, t, 0.0], [0.0, 0.0, GENERAL[2][2]]];
    assert!(cell_support::max_difference(&projected, &expected) < 1e-14);
    assert_eq!(symmetrizer.free_strain(), 2);
    assert_eq!(symmetrizer.free_internal(), 0);
}

#[test]
fn displacements_follow_their_orbit_through_a_screw_axis() {
    // 2₁ along c: (x, y, z) → (−x, −y, z + ½) carries atom 0 onto atom 1 and
    // back, with no atom left in place.
    let screw = Operation {
        rotation: [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        translation: [0.0, 0.0, 0.5],
    };
    let operations = group(&[screw]);
    assert_eq!(operations.len(), 2);
    let crystal = Crystal {
        lattice: lattice_of([6.1, 7.3, 8.2], [0.0; 3]),
        fractional: vec![[0.1, 0.2, 0.3], [-0.1, -0.2, 0.8]],
        species: vec![3, 3],
    };
    let symmetrizer = Symmetrizer::new(&crystal, &operations).unwrap();
    assert_eq!(symmetrizer.images()[1], [1, 0]);
    let d = [[0.3, -0.2, 0.7], [0.05, 0.4, -0.1]];
    let projected = symmetrizer.displacements(&d).unwrap();
    // δ₀' = ½(δ₀ + R δ₁) and δ₁' = R δ₀', R = diag(−1, −1, 1).
    let r = [-1.0, -1.0, 1.0];
    for k in 0..3 {
        let first = 0.5 * (d[0][k] + r[k] * d[1][k]);
        assert!((projected[0][k] - first).abs() < 1e-16);
        assert!((projected[1][k] - r[k] * first).abs() < 1e-16);
    }
    // The three coordinates of atom 0 less the rigid shift along the polar
    // screw axis.
    assert_eq!(symmetrizer.free_translations(), 1);
    assert_eq!(symmetrizer.free_internal(), 2);
    assert_eq!(symmetrizer.free_strain(), 4);
    // Malformed input.
    assert!(matches!(
        symmetrizer.displacements(&d[..1]),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        symmetrizer.displacements(&[[f64::NAN; 3], [0.0; 3]]),
        Err(QError::InvalidInput { .. })
    ));
    assert!(matches!(
        Symmetrizer::new(&crystal, &[]),
        Err(QError::InvalidInput { .. })
    ));
    // Operations the structure does not have are refused as the relaxation
    // refuses them.
    let off = Crystal {
        fractional: vec![[0.1, 0.2, 0.3], [-0.1, -0.2, 0.7]],
        ..crystal
    };
    match Symmetrizer::new(&off, &operations) {
        Err(QError::InvalidInput { message, .. }) => {
            assert!(message.contains("does not map atom 0"), "{message}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// The tetragonal metric model of `cell_constraints.rs` with a second atom on
/// the fourfold axis whose height is coupled to the strains.
fn polar_model() -> MetricModel {
    MetricModel {
        lengths: [7.5, 7.5, 9.6],
        stiffness: [0.8, 0.8, 1.1],
        cosines: [0.0; 3],
        angle_stiffness: 0.7,
        internal: Some(Internal {
            target: [0.5, 0.5, 0.46],
            stiffness: [9.0, 9.0, 7.0],
            coupling: [[0.0; 3], [0.0; 3], [0.2, 0.2, 0.3]],
        }),
        reference_stiffness: 0.0,
    }
}

fn polar_start() -> Crystal {
    Crystal {
        lattice: lattice_of([7.8, 7.8, 9.3], [0.0; 3]),
        fractional: vec![[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        species: vec![0, 1],
    }
}

#[test]
fn with_and_without_the_operations_a_symmetric_start_reaches_the_same_structure() {
    let model = polar_model();
    let start = polar_start();
    let operations = four_mm();
    assert_eq!(operations.len(), 8);
    let symmetric = run(
        &Ctx::new(),
        &start,
        &tight(Constraints {
            symmetry: operations.clone(),
            ..Constraints::default()
        }),
        model.closure(),
    )
    .unwrap();
    let free = run(
        &Ctx::new(),
        &start,
        &tight(Constraints::default()),
        model.closure(),
    )
    .unwrap();
    assert!(symmetric.converged && free.converged);
    // The model's minimum, by construction: a = b = 7.5, c = 9.6, and the
    // height 0.46 at zero strain.
    for relaxed in [&symmetric, &free] {
        let lengths = relaxed.parameters.lengths;
        assert!((lengths[0] - 7.5).abs() < 1e-8 && (lengths[1] - 7.5).abs() < 1e-8);
        assert!((lengths[2] - 9.6).abs() < 1e-8);
        let height = relaxed.fractional[1][2] - relaxed.fractional[0][2];
        assert!((height - 0.46).abs() < 1e-9, "{height}");
    }
    assert!(cell_support::max_difference(&symmetric.lattice, &free.lattice) < 1e-9);
    // The variables: a = b, c and the height, against nine.
    let report = &symmetric.constraints;
    assert_eq!(
        (
            report.free_dimension,
            report.free_internal,
            report.free_strain
        ),
        (3, 1, 2)
    );
    let loose = &free.constraints;
    assert_eq!(
        (loose.free_dimension, loose.free_internal, loose.free_strain),
        (9, 3, 6)
    );
    // The counts of the character formula are the ranks of the projector.
    let symmetrizer = Symmetrizer::new(&start, &operations).unwrap();
    assert_eq!(symmetrizer.free_internal(), report.free_internal);
    assert_eq!(symmetrizer.free_strain(), report.free_strain);
    assert_eq!(symmetrizer.free_translations(), 1);
    // And they are known before the walk.
    let with = tight(Constraints {
        symmetry: operations.clone(),
        ..Constraints::default()
    });
    assert_eq!(
        free_coordinates(&Ctx::new(), &start, &with).unwrap(),
        [1, 2]
    );
    let without = tight(Constraints::default());
    assert_eq!(
        free_coordinates(&Ctx::new(), &start, &without).unwrap(),
        [3, 6]
    );
    // The group held at every structure to round-off.
    assert!(report.symmetry_drift < 1e-12, "{}", report.symmetry_drift);
    assert_eq!(loose.symmetry_drift, 0.0);
    // Symmetric gradients and symmetric steps: the unconstrained walk stays
    // in the symmetric subspace, so it cannot be shorter.
    assert!(steps(&symmetric) <= steps(&free));
    assert!(symmetric.evaluations <= free.evaluations);
    eprintln!(
        "4mm model: {} variables, {} steps, {} evaluations; without the operations {} \
         variables, {} steps, {} evaluations",
        report.free_dimension,
        steps(&symmetric),
        symmetric.evaluations,
        loose.free_dimension,
        steps(&free),
        free.evaluations
    );
}

/// Depth of the double well, Hartree, and the half-separation of its minima
/// in fractional units.
const WELL: f64 = 0.01;
const HALF: f64 = 0.05;

/// The orthorhombic metric model with a double well in the `x` separation
/// of the two atoms: `V = h((u/d)² − 1)²`, `u = s₁ₓ − s₀ₓ − ½`. At `u = 0` the
/// structure has mmm and `V = h` is a maximum along `u`; the minima at
/// `u = ±d` have only the mirrors that keep `x`.
#[allow(clippy::unnecessary_wraps, reason = "the signature the driver calls")]
fn double_well(_: &Ctx, request: &Request<'_>) -> Result<Sample> {
    let model = MetricModel {
        lengths: [7.6, 8.4, 9.9],
        stiffness: [0.8, 0.5, 1.1],
        cosines: [0.0; 3],
        angle_stiffness: 0.7,
        internal: None,
        reference_stiffness: 0.0,
    };
    let mut sample = model.sample(&request.lattice, request.fractional, &request.reference);
    let s = request.fractional;
    let u = s[1][0] - s[0][0] - 0.5;
    let y = (u / HALF).powi(2) - 1.0;
    sample.energy += WELL * y * y;
    // dV/ds₁ₓ = −dV/ds₀ₓ; the fractional derivative becomes a force through
    // ∂E/∂r = A⁻¹ ∂E/∂s. V depends on fractional coordinates only, so it
    // adds no stress.
    let slope = WELL * 2.0 * y * 2.0 * u / (HALF * HALF);
    let cartesian = times(&inverse(&request.lattice), [slope, 0.0, 0.0]);
    for k in 0..3 {
        sample.forces[1][k] -= cartesian[k];
        sample.forces[0][k] += cartesian[k];
    }
    Ok(sample)
}

#[test]
fn a_start_displaced_off_the_group_finds_the_lower_minimum_with_the_operations_left_out() {
    let lattice = lattice_of([7.9, 8.1, 9.6], [0.0; 3]);
    let symmetric_start = Crystal {
        lattice,
        fractional: vec![[0.0; 3], [0.5, 0.5, 0.5]],
        species: vec![0, 0],
    };
    let operations = three_mirrors();
    // With the operations the walk cannot leave u = 0: it ends on the saddle,
    // at the lattice minimum, with energy h.
    let held = run(
        &Ctx::new(),
        &symmetric_start,
        &tight(Constraints {
            symmetry: operations.clone(),
            ..Constraints::default()
        }),
        double_well,
    )
    .unwrap();
    assert!(held.converged);
    assert!((held.energy - WELL).abs() < 1e-12, "{}", held.energy);
    assert_eq!(held.constraints.free_internal, 0);
    assert_eq!(held.constraints.free_strain, 3);
    // Started a little way down the well with the operations left out, the
    // walk finds u = +d and an energy lower by the depth of the well.
    let displaced = Crystal {
        fractional: vec![[0.0; 3], [0.51, 0.5, 0.5]],
        ..symmetric_start.clone()
    };
    let lowered = run(
        &Ctx::new(),
        &displaced,
        &tight(Constraints::default()),
        double_well,
    )
    .unwrap();
    assert!(lowered.converged);
    let u = lowered.fractional[1][0] - lowered.fractional[0][0] - 0.5;
    assert!((u - HALF).abs() < 1e-9, "u = {u}");
    assert!(lowered.energy.abs() < 1e-12, "{}", lowered.energy);
    assert!((held.energy - lowered.energy - WELL).abs() < 1e-12);
    // The lattice minimum is the same in both.
    for k in 0..3 {
        assert!((held.parameters.lengths[k] - lowered.parameters.lengths[k]).abs() < 1e-8);
    }
    // The displaced start does not have the group, and asking for it is
    // refused: it is not symmetrised back onto the saddle.
    match run(
        &Ctx::new(),
        &displaced,
        &tight(Constraints {
            symmetry: operations,
            ..Constraints::default()
        }),
        double_well,
    ) {
        Err(QError::InvalidInput { message, .. }) => {
            assert!(message.contains("does not map atom 1"), "{message}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}
