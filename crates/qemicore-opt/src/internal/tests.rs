use super::*;
use crate::{Constraint, align, rfo};
use qemicore_mol::{Atom, Point};
use qemicore_tensor::dense::Matrix;

// Fixed before numerical comparisons: derivative 2e-7 at both displacement
// sizes, Penrose/projector 2e-8, rigid invariance 1e-10, target 2e-9.
fn molecule(points: &[[f64; 3]]) -> Molecule {
    Molecule::new(
        points
            .iter()
            .map(|p| Atom::new("H", Point::bohr(p[0], p[1], p[2])).unwrap())
            .collect(),
        0,
        if points.len().is_multiple_of(2) { 1 } else { 2 },
    )
    .unwrap()
}

fn fixture() -> Molecule {
    molecule(&[
        [0., 0., 0.],
        [1.4, 0.2, 0.1],
        [2.2, 1.5, -0.2],
        [3.1, 1.8, 1.2],
    ])
}

fn chain(ctx: &Ctx, mol: &Molecule) -> Coordinates {
    Coordinates::from_bonds(ctx, mol, &[[0, 1], [1, 2], [2, 3]]).unwrap()
}

fn close(a: &[f64], b: &[f64], tolerance: f64) {
    assert_eq!(a.len(), b.len());
    for (&a, &b) in a.iter().zip(b) {
        assert!(
            (a - b).abs() <= tolerance,
            "{a} vs {b}, tolerance {tolerance}"
        );
    }
}

fn matrix_close(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            close(&[a.get(i, j)], &[b.get(i, j)], tolerance);
        }
    }
}

#[test]
fn graph_is_canonical_and_keeps_ring_redundancy() {
    let ctx = Ctx::new();
    let mol = fixture();
    let coordinates = chain(&ctx, &mol);
    let reversed = Coordinates::from_bonds(&ctx, &mol, &[[3, 2], [2, 1], [1, 0], [1, 2]]).unwrap();
    assert_eq!(coordinates.primitives(), reversed.primitives());
    assert_eq!(coordinates.primitives.len(), 6);
    let ring = Coordinates::from_bonds(&ctx, &mol, &[[0, 1], [1, 2], [2, 3], [3, 0]]).unwrap();
    assert_eq!(ring.primitives.len(), 12);
    let frame = ring.linearize(&ctx, &mol).unwrap();
    assert_eq!((frame.rank(), frame.missing_degrees()), (6, 0));
}

#[test]
fn analytic_rows_match_two_difference_steps_and_existing_conventions() {
    let ctx = Ctx::new();
    let mol = fixture();
    let coordinates = chain(&ctx, &mol);
    let frame = coordinates.linearize(&ctx, &mol).unwrap();
    for (row, p) in coordinates.primitives().iter().enumerate() {
        let old = match *p {
            Primitive::Bond(atoms) => Constraint::Bond { atoms, target: 1. },
            Primitive::Angle(atoms) => Constraint::Angle { atoms, target: 1. },
            Primitive::Dihedral(atoms) => Constraint::Dihedral { atoms, target: 1. },
            _ => panic!("this fixture has only scalar primitives"),
        };
        close(
            &[p.difference(frame.values()[row], old.value(&mol))],
            &[0.],
            1e-12,
        );
        for h in [1e-4, 5e-5] {
            for column in 0..12 {
                let mut step = vec![0.; 12];
                step[column] = h;
                let plus = coordinates
                    .values(&ctx, &rfo::displace(&mol, &step).unwrap())
                    .unwrap();
                step[column] = -h;
                let minus = coordinates
                    .values(&ctx, &rfo::displace(&mol, &step).unwrap())
                    .unwrap();
                close(
                    &[frame.wilson().get(row, column)],
                    &[p.difference(plus[row], minus[row]) / (2. * h)],
                    2e-7,
                );
            }
        }
    }
}

#[test]
fn penrose_identities_and_gradient_work_hold_with_duplicate_rows() {
    let ctx = Ctx::new();
    let mol = fixture();
    let mut primitives = chain(&ctx, &mol).primitives;
    primitives.extend(primitives.clone());
    let coordinates = Coordinates::new(&ctx, &mol, primitives).unwrap();
    let frame = coordinates.linearize(&ctx, &mol).unwrap();
    assert_eq!((frame.rank(), frame.missing_degrees()), (6, 0));
    let b = frame.wilson();
    let inv = frame.pseudoinverse();
    let px = inv.matmul(b).unwrap();
    let pq = b.matmul(inv).unwrap();
    matrix_close(&b.matmul(&px).unwrap(), b, 2e-8);
    matrix_close(&inv.matmul(&pq).unwrap(), inv, 2e-8);
    assert!(px.is_symmetric(2e-8));
    assert!(pq.is_symmetric(2e-8));
    matrix_close(&px.matmul(&px).unwrap(), &px, 2e-8);
    let gx: Vec<f64> = (0..12).map(|i| (f64::from(i) * 0.71).sin()).collect();
    let dx: Vec<f64> = gx.iter().rev().map(|v| 0.01 * v).collect();
    let dq = frame.internal_step(&dx).unwrap();
    let represented = frame.cartesian_step(&dq).unwrap();
    let gq = frame.internal_gradient(&gx).unwrap();
    close(&[rfo::dot(&gx, &represented)], &[rfo::dot(&gq, &dq)], 2e-8);
    let restored = frame.cartesian_gradient(&gq).unwrap();
    let mut projected = gx;
    crate::project::RigidModes::of(&mol).purge(&mut projected);
    close(&restored, &projected, 2e-8);
}

#[test]
fn rigid_motion_covariance_and_deficient_sets_are_explicit() {
    let ctx = Ctx::new();
    let mol = fixture();
    let coordinates = chain(&ctx, &mol);
    let frame = coordinates.linearize(&ctx, &mol).unwrap();
    let mut moved = mol.clone();
    let (s, c) = 0.43_f64.sin_cos();
    for atom in &mut moved.atoms {
        let p = atom.position;
        atom.position = Point::bohr(c * p.x - s * p.y + 17., s * p.x + c * p.y - 13., p.z + 9.);
    }
    let rotated = coordinates.linearize(&ctx, &moved).unwrap();
    close(frame.values(), rotated.values(), 1e-10);
    for row in 0..6 {
        for a in 0..4 {
            let x = frame.wilson().get(row, 3 * a);
            let y = frame.wilson().get(row, 3 * a + 1);
            close(
                &[
                    rotated.wilson().get(row, 3 * a),
                    rotated.wilson().get(row, 3 * a + 1),
                    rotated.wilson().get(row, 3 * a + 2),
                ],
                &[
                    c * x - s * y,
                    s * x + c * y,
                    frame.wilson().get(row, 3 * a + 2),
                ],
                1e-10,
            );
        }
    }
    for axis in 0..3 {
        let mut translation = vec![0.; 12];
        for a in 0..4 {
            translation[3 * a + axis] = 1.;
        }
        close(&frame.internal_step(&translation).unwrap(), &[0.; 6], 1e-10);
    }
    let partial = Coordinates::from_bonds(&ctx, &mol, &[[0, 1], [2, 3]]).unwrap();
    let partial = partial.linearize(&ctx, &mol).unwrap();
    assert_eq!((partial.rank(), partial.missing_degrees()), (2, 4));
}

#[test]
fn linear_molecules_report_missing_bending_directions() {
    let ctx = Ctx::new();
    let mol = molecule(&[[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]);
    let distances = Coordinates::new(
        &ctx,
        &mol,
        vec![
            Primitive::Bond([0, 1]),
            Primitive::Bond([1, 2]),
            Primitive::Bond([0, 2]),
        ],
    )
    .unwrap();
    let frame = distances.linearize(&ctx, &mol).unwrap();
    assert_eq!((frame.rank(), frame.missing_degrees()), (2, 2));
    assert!(Coordinates::from_bonds(&ctx, &mol, &[[0, 1], [1, 2]]).is_err());
}

#[test]
fn nonlinear_backtransform_attains_full_redundant_target() {
    let ctx = Ctx::new();
    let mol = fixture();
    let coordinates =
        Coordinates::from_bonds(&ctx, &mol, &[[0, 1], [1, 2], [2, 3], [3, 0]]).unwrap();
    let desired = rfo::displace(
        &mol,
        &[
            0.03, -0.02, 0.01, -0.07, 0.06, 0.01, 0.02, -0.06, 0.02, 0.03, 0.02, -0.08,
        ],
    )
    .unwrap();
    let target = coordinates.values(&ctx, &desired).unwrap();
    let original = mol.clone();
    let got = coordinates
        .back_transform(&ctx, &mol, &target, BackTransformSettings::default())
        .unwrap();
    assert_eq!(mol.atoms, original.atoms);
    assert!(got.iterations > 1);
    assert!(got.max_residual <= 1e-9);
    assert_eq!(got.rank, 6);
    for ((p, &a), &b) in coordinates
        .primitives()
        .iter()
        .zip(&target)
        .zip(&got.values)
    {
        close(&[p.difference(a, b)], &[0.], 2e-9);
    }
    let aligned = align::superpose(&ctx, &desired, &got.molecule).unwrap();
    for (a, b) in desired.atoms.iter().zip(&aligned.atoms) {
        close(
            &[a.position.x, a.position.y, a.position.z],
            &[b.position.x, b.position.y, b.position.z],
            2e-9,
        );
    }
    drop(got);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn torsion_crosses_branch_cut_without_a_full_turn() {
    let ctx = Ctx::new();
    let make = |z| molecule(&[[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., -1., z]]);
    let start = make(0.015);
    let desired = make(-0.015);
    let coordinates = chain(&ctx, &start);
    let before = coordinates.values(&ctx, &start).unwrap();
    let target = coordinates.values(&ctx, &desired).unwrap();
    assert!((before[5] - target[5]).abs() > 6.);
    let got = coordinates
        .back_transform(&ctx, &start, &target, BackTransformSettings::default())
        .unwrap();
    assert!(got.iterations < 10);
    assert!(got.max_residual < 1e-9);
    let delta: Vec<f64> = got
        .molecule
        .atoms
        .iter()
        .zip(&start.atoms)
        .flat_map(|(a, b)| {
            [
                a.position.x - b.position.x,
                a.position.y - b.position.y,
                a.position.z - b.position.z,
            ]
        })
        .collect();
    assert!(rfo::norm(&delta) < 0.1);
    // The Wilson derivative itself remains local at the exactly planar branch.
    let planar = make(0.);
    let frame = coordinates.linearize(&ctx, &planar).unwrap();
    for h in [1e-4, 5e-5] {
        let plus = coordinates.values(&ctx, &make(h)).unwrap();
        let minus = coordinates.values(&ctx, &make(-h)).unwrap();
        close(
            &[frame.wilson().get(5, 11)],
            &[wrap(plus[5] - minus[5]) / (2. * h)],
            2e-7,
        );
    }
}

#[test]
fn inconsistent_targets_and_iteration_exhaustion_never_report_success() {
    let ctx = Ctx::new();
    let mol = fixture();
    let duplicate = Coordinates::new(&ctx, &mol, vec![Primitive::Bond([0, 1]); 2]).unwrap();
    assert!(matches!(
        duplicate.back_transform(&ctx, &mol, &[1.5, 1.6], BackTransformSettings::default()),
        Err(QError::Numeric { .. })
    ));
    let coordinates = chain(&ctx, &mol);
    let mut target = coordinates.values(&ctx, &mol).unwrap();
    target[0] += 0.5;
    assert!(matches!(
        coordinates.back_transform(
            &ctx,
            &mol,
            &target,
            BackTransformSettings {
                max_iterations: 1,
                max_step: 0.001,
                ..BackTransformSettings::default()
            }
        ),
        Err(QError::Numeric { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn invalid_inputs_and_geometry_changes_are_refused() {
    let ctx = Ctx::new();
    let mol = fixture();
    for primitives in [
        vec![],
        vec![Primitive::Bond([0, 0])],
        vec![Primitive::Bond([0, 9])],
        vec![Primitive::Angle([0, 1, 1])],
        vec![Primitive::Bond([0, 1]); 513],
    ] {
        assert!(Coordinates::new(&ctx, &mol, primitives).is_err());
    }
    for edges in [vec![[0, 0]], vec![[0, 8]], vec![]] {
        assert!(Coordinates::from_bonds(&ctx, &mol, &edges).is_err());
    }
    let coordinates = chain(&ctx, &mol);
    let mut bad = mol.clone();
    bad.atoms[0].position.x = f64::NAN;
    assert!(coordinates.linearize(&ctx, &bad).is_err());
    bad = mol.clone();
    bad.atoms[0].z = 2;
    assert!(coordinates.values(&ctx, &bad).is_err());
    bad = mol.clone();
    bad.atoms[0].position = bad.atoms[1].position;
    assert!(coordinates.linearize(&ctx, &bad).is_err());
    let frame = coordinates.linearize(&ctx, &mol).unwrap();
    assert!(frame.cartesian_step(&[1.]).is_err());
    assert!(frame.internal_step(&[f64::NAN; 12]).is_err());
    assert!(frame.internal_gradient(&[0.; 11]).is_err());
    assert!(frame.cartesian_gradient(&[f64::INFINITY; 6]).is_err());
    let target = frame.values();
    for settings in [
        BackTransformSettings {
            tolerance: f64::NAN,
            ..BackTransformSettings::default()
        },
        BackTransformSettings {
            max_iterations: 0,
            ..BackTransformSettings::default()
        },
        BackTransformSettings {
            max_step: 0.,
            ..BackTransformSettings::default()
        },
    ] {
        assert!(
            coordinates
                .back_transform(&ctx, &mol, target, settings)
                .is_err()
        );
    }
    for (i, v) in [(0, -1.), (3, 0.), (4, std::f64::consts::PI), (5, f64::NAN)] {
        let mut bad = target.to_vec();
        bad[i] = v;
        assert!(
            coordinates
                .back_transform(&ctx, &mol, &bad, BackTransformSettings::default())
                .is_err()
        );
    }
}

#[test]
fn exact_memory_admission_lifetimes_and_cancellation() {
    let mol = fixture();
    let ctx = Ctx::new();
    let coordinates = chain(&ctx, &mol);
    let exact = Ctx::new().with_memory_limit(LINEARIZATION_BYTES);
    let frame = coordinates.linearize(&exact, &mol).unwrap();
    assert_eq!(exact.memory().used(), OUTPUT_BYTES);
    assert!(matches!(
        coordinates.linearize(&exact, &mol),
        Err(QError::MemoryExceeded { .. })
    ));
    drop(frame);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(LINEARIZATION_BYTES - 1);
    assert!(matches!(
        coordinates.linearize(&short, &mol),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let target = coordinates.values(&ctx, &mol).unwrap();
    let exact = Ctx::new().with_memory_limit(BACK_TRANSFORM_BYTES);
    let got = coordinates
        .back_transform(&exact, &mol, &target, BackTransformSettings::default())
        .unwrap();
    assert_eq!(got.iterations, 0);
    assert_eq!(exact.memory().used(), OUTPUT_BYTES);
    drop(got);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(BACK_TRANSFORM_BYTES - 1);
    assert!(matches!(
        coordinates.back_transform(&short, &mol, &target, BackTransformSettings::default()),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(short.memory().used(), 0);
    let cancelled = Ctx::new();
    cancelled.cancel_token().cancel();
    assert!(matches!(
        coordinates.linearize(&cancelled, &mol),
        Err(QError::Cancelled { .. })
    ));
    assert!(matches!(
        coordinates.back_transform(&cancelled, &mol, &target, BackTransformSettings::default()),
        Err(QError::Cancelled { .. })
    ));
    assert!(matches!(
        Coordinates::from_bonds(&cancelled, &mol, &[[0, 1]]),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(cancelled.memory().used(), 0);
}

#[test]
fn maximum_dense_domain_is_budgeted_and_graph_growth_is_bounded() {
    let points: Vec<_> = (0..32).map(|i| [f64::from(i), 0., 0.]).collect();
    let mol = molecule(&points);
    let ctx = Ctx::new().with_memory_limit(LINEARIZATION_BYTES);
    let coordinates =
        Coordinates::new(&ctx, &mol, vec![Primitive::Bond([0, 1]); MAX_PRIMITIVES]).unwrap();
    let frame = coordinates.linearize(&ctx, &mol).unwrap();
    assert_eq!((frame.wilson().rows(), frame.wilson().cols()), (512, 96));
    assert_eq!(frame.rank(), 1);
    assert_eq!(frame.missing_degrees(), 90);
    drop(frame);
    assert_eq!(ctx.memory().used(), 0);
    let mut points = points;
    points.push([32., 0., 0.]);
    assert!(Coordinates::new(&ctx, &molecule(&points), vec![Primitive::Bond([0, 1])]).is_err());
    let edges: Vec<_> = (0..8)
        .flat_map(|i| ((i + 1)..8).map(move |j| [i, j]))
        .collect();
    assert!(Coordinates::from_bonds(&ctx, &mol, &edges).is_err());
}

#[test]
fn concurrent_jobs_retain_identical_bits() {
    fn compute() -> Vec<u64> {
        let ctx = Ctx::new();
        let mol = fixture();
        let coordinates = chain(&ctx, &mol);
        let frame = coordinates.linearize(&ctx, &mol).unwrap();
        let mut bits = frame
            .values()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        for matrix in [frame.wilson(), frame.pseudoinverse()] {
            for i in 0..matrix.rows() {
                for j in 0..matrix.cols() {
                    bits.push(matrix.get(i, j).to_bits());
                }
            }
        }
        let mut target = frame.values().to_vec();
        target[0] += 0.1;
        target[3] -= 0.03;
        drop(frame);
        let got = coordinates
            .back_transform(&ctx, &mol, &target, BackTransformSettings::default())
            .unwrap();
        for atom in &got.molecule.atoms {
            bits.extend([atom.position.x, atom.position.y, atom.position.z].map(f64::to_bits));
        }
        bits.push(got.max_residual.to_bits());
        drop(got);
        assert_eq!(ctx.memory().used(), 0);
        bits
    }
    let expected = compute();
    for threads in [1, 2, 8] {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads).map(|_| scope.spawn(compute)).collect();
            for handle in handles {
                assert_eq!(handle.join().unwrap(), expected);
            }
        });
    }
}

#[test]
fn diatomic_transform_matches_closed_form_and_preserves_centroid() {
    let ctx = Ctx::new();
    let mol = molecule(&[[0., 0., -0.7], [0., 0., 0.7]]);
    let coordinates = Coordinates::from_bonds(&ctx, &mol, &[[0, 1]]).unwrap();
    let frame = coordinates.linearize(&ctx, &mol).unwrap();
    assert_eq!((frame.rank(), frame.missing_degrees()), (1, 0));
    close(
        &frame.cartesian_step(&[0.2]).unwrap(),
        &[0., 0., -0.1, 0., 0., 0.1],
        1e-12,
    );
    close(
        &frame.internal_gradient(&[0., 0., -2., 0., 0., 2.]).unwrap(),
        &[2.],
        1e-12,
    );
    drop(frame);
    let got = coordinates
        .back_transform(&ctx, &mol, &[1.6], BackTransformSettings::default())
        .unwrap();
    assert_eq!(got.iterations, 1);
    close(&got.values, &[1.6], 1e-12);
    close(
        &[got.molecule.atoms[0].position.z + got.molecule.atoms[1].position.z],
        &[0.],
        1e-12,
    );
}

#[test]
fn rank_switch_is_refused_instead_of_accepting_a_new_subspace() {
    let ctx = Ctx::new();
    let mol = molecule(&[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]);
    let primitives = (0..4)
        .flat_map(|i| ((i + 1)..4).map(move |j| Primitive::Bond([i, j])))
        .collect();
    let coordinates = Coordinates::new(&ctx, &mol, primitives).unwrap();
    let planar = molecule(&[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]]);
    let target = coordinates.values(&ctx, &planar).unwrap();
    let error = coordinates
        .back_transform(
            &ctx,
            &mol,
            &target,
            BackTransformSettings {
                tolerance: 1e-13,
                max_iterations: 200,
                ..BackTransformSettings::default()
            },
        )
        .unwrap_err();
    assert!(
        matches!(error,QError::Numeric {ref message,..} if message.contains("rank changed")),
        "{error:?}"
    );
    assert_eq!(ctx.memory().used(), 0);
}
