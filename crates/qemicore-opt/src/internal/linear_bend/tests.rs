use super::*;
use crate::{internal::Coordinates, project::RigidModes, rfo};
use qemicore_mol::{Atom, Point};
use qemicore_tensor::dense::Matrix;

// Predeclared gates: analytic first derivatives 2e-7 and second derivatives
// 2e-6 at both difference steps; rigid covariance 2e-10; projector 2e-8.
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
fn linear() -> Molecule {
    molecule(&[[0., 0., -1.4], [0., 0., 0.], [0., 0., 2.1]])
}
fn bent() -> Molecule {
    molecule(&[[0.1, -0.2, -1.4], [0.03, 0.1, -0.1], [-0.04, 0.03, 2.1]])
}
fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a} vs {b}; tolerance {tolerance}"
    );
}
fn displaced(mol: &Molecule, column: usize, amount: f64) -> Molecule {
    let mut step = vec![0.; 3 * mol.len()];
    step[column] = amount;
    rfo::displace(mol, &step).unwrap()
}
fn rotate(x: [f64; 3]) -> [f64; 3] {
    let (s, c) = 0.43_f64.sin_cos();
    let (t, d) = (-0.71_f64).sin_cos();
    let y = [c * x[0] - s * x[1], s * x[0] + c * x[1], x[2]];
    [d * y[0] + t * y[2], y[1], -t * y[0] + d * y[2]]
}

#[test]
fn exact_linear_pair_has_two_nonzero_transverse_rows() {
    let ctx = Ctx::new();
    let mol = linear();
    let pair = Pair::new(&ctx, &mol, [0, 1, 2]).unwrap();
    assert_eq!(
        pair.reference_axis().map(f64::to_bits),
        [1., 0., 0.].map(f64::to_bits)
    );
    assert_eq!(pair.atoms(), [0, 1, 2]);
    let got = pair.evaluate(&ctx, &mol).unwrap();
    for value in got.values {
        close(value, 0., 0.);
    }
    assert_eq!(got.axes, [[0., 1., 0.], [-1., 0., 0.]]);
    for (a, weight) in [1. / 1.4, -1. / 1.4 - 1. / 2.1, 1. / 2.1]
        .into_iter()
        .enumerate()
    {
        for k in 0..3 {
            close(
                got.jacobian[0][a][k],
                if k == 1 { weight } else { 0. },
                1e-14,
            );
            close(
                got.jacobian[1][a][k],
                if k == 0 { -weight } else { 0. },
                1e-14,
            );
        }
    }
    // With both stretches, these rows span all FOUR vibrations of a linear
    // triatomic, not the three-dimensional bent-molecule shape space.
    let bond_rows = Coordinates::new(
        &ctx,
        &mol,
        vec![
            crate::internal::Primitive::Bond([0, 1]),
            crate::internal::Primitive::Bond([1, 2]),
        ],
    )
    .unwrap()
    .linearize(&ctx, &mol)
    .unwrap();
    let mut b = Matrix::zeros(4, 9);
    for i in 0..2 {
        for j in 0..9 {
            b.set(i, j, bond_rows.wilson().get(i, j));
            b.set(i + 2, j, got.jacobian[i][j / 3][j % 3]);
        }
    }
    let (inverse, rank) = crate::internal::frame::pseudoinverse(&ctx, &b).unwrap();
    assert_eq!(rank, 4);
    let projector = inverse.matmul(&b).unwrap();
    let rigid = RigidModes::of(&mol);
    assert_eq!(rigid.count(), 5);
    let expected = rigid.projector();
    for i in 0..9 {
        for j in 0..9 {
            close(projector.get(i, j), expected.get(i, j), 2e-8);
        }
    }
}

#[test]
fn equal_bonds_have_signed_chord_bends_without_a_cusp_at_linearity() {
    let ctx = Ctx::new();
    let start = linear();
    let pair = Pair::new(&ctx, &start, [0, 1, 2]).unwrap();
    for delta in [-0.4_f64, -1e-5, 0., 1e-5, 0.4] {
        let (s, c) = (delta / 2.).sin_cos();
        let mol = molecule(&[[0., 1.7 * s, -1.7 * c], [0.; 3], [0., 1.7 * s, 1.7 * c]]);
        let got = pair.values(&ctx, &mol).unwrap();
        close(got[0], 2. * s, 1e-14);
        close(got[1], 0., 1e-14);
    }
    // A direction's arbitrary magnitude, including extreme finite scales,
    // cannot alter the frame or the derivative bits.
    let mol = bent();
    let normal = Pair::with_axis(&ctx, &mol, [0, 1, 2], [1., 2., 0.]).unwrap();
    for scale in [1e-250, 1e250] {
        let scaled = Pair::with_axis(&ctx, &mol, [0, 1, 2], [scale, 2. * scale, 0.]).unwrap();
        assert_eq!(
            normal.evaluate(&ctx, &mol).unwrap(),
            scaled.evaluate(&ctx, &mol).unwrap()
        );
    }
}

#[test]
fn analytic_first_and_second_derivatives_match_two_difference_steps() {
    let ctx = Ctx::new();
    for mol in [linear(), bent()] {
        let pair = Pair::with_axis(&ctx, &mol, [0, 1, 2], [1., 0.3, 0.2]).unwrap();
        let got = pair.evaluate(&ctx, &mol).unwrap();
        let hess = pair.hessians(&ctx, &mol).unwrap();
        for step in [1e-4, 5e-5] {
            for (j, _) in got.jacobian[0].iter().flatten().enumerate() {
                let plus = pair.evaluate(&ctx, &displaced(&mol, j, step)).unwrap();
                let minus = pair.evaluate(&ctx, &displaced(&mol, j, -step)).unwrap();
                for (k, component) in hess.iter().enumerate() {
                    close(
                        got.jacobian[k][j / 3][j % 3],
                        (plus.values[k] - minus.values[k]) / (2. * step),
                        2e-7,
                    );
                    for (i, row) in component.iter().enumerate() {
                        close(
                            row[j],
                            (plus.jacobian[k][i / 3][i % 3] - minus.jacobian[k][i / 3][i % 3])
                                / (2. * step),
                            2e-6,
                        );
                        close(row[j], component[j][i], 2e-12);
                    }
                }
            }
        }
    }
}

#[test]
fn rotating_the_explicit_reference_gives_value_jacobian_and_hessian_covariance() {
    let ctx = Ctx::new();
    let mol = bent();
    let pair = Pair::with_axis(&ctx, &mol, [0, 1, 2], [1., 0.3, 0.2]).unwrap();
    let original = pair.evaluate(&ctx, &mol).unwrap();
    let hess = pair.hessians(&ctx, &mol).unwrap();
    let mut moved = mol.clone();
    for atom in &mut moved.atoms {
        let p = atom.position;
        let q = rotate([p.x, p.y, p.z]);
        atom.position = Point::bohr(q[0] + 13., q[1] - 7., q[2] + 3.);
    }
    let other = Pair::with_axis(&ctx, &moved, [0, 1, 2], rotate(pair.reference_axis())).unwrap();
    let got = other.evaluate(&ctx, &moved).unwrap();
    let second = other.hessians(&ctx, &moved).unwrap();
    let columns = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].map(rotate);
    for k in 0..2 {
        close(original.values[k], got.values[k], 2e-10);
        for a in 0..3 {
            let expected = rotate(original.jacobian[k][a]);
            for i in 0..3 {
                close(got.jacobian[k][a][i], expected[i], 2e-10);
                for b in 0..3 {
                    for j in 0..3 {
                        let mut expected = 0.;
                        for u in 0..3 {
                            for v in 0..3 {
                                expected +=
                                    columns[u][i] * hess[k][3 * a + u][3 * b + v] * columns[v][j];
                            }
                        }
                        close(second[k][3 * a + i][3 * b + j], expected, 2e-10);
                    }
                }
            }
        }
    }
}

#[test]
fn laboratory_frame_rotation_is_explicit_and_bend_norm_is_invariant() {
    let ctx = Ctx::new();
    let mol = bent();
    let pair = Pair::new(&ctx, &mol, [0, 1, 2]).unwrap();
    let first = pair.evaluate(&ctx, &mol).unwrap();
    let axis = [0., 1., 0.];
    let reframed = Pair::with_axis(&ctx, &mol, [0, 1, 2], axis)
        .unwrap()
        .evaluate(&ctx, &mol)
        .unwrap();
    for k in 0..2 {
        let expected: f64 = (0..2)
            .map(|j| dot(reframed.axes[k], first.axes[j]) * first.values[j])
            .sum();
        close(reframed.values[k], expected, 1e-13);
    }
    let mut rotation = [0.; 9];
    for (a, atom) in mol.atoms.iter().enumerate() {
        rotation[3 * a] = -atom.position.y;
        rotation[3 * a + 1] = atom.position.x;
    }
    let changes: [f64; 2] = std::array::from_fn(|k| {
        (0..9)
            .map(|i| first.jacobian[k][i / 3][i % 3] * rotation[i])
            .sum()
    });
    assert!(changes.iter().any(|x| x.abs() > 1e-3));
    close(
        dot(
            [first.values[0], first.values[1], 0.],
            [changes[0], changes[1], 0.],
        ),
        0.,
        1e-12,
    );
    for row in &first.jacobian {
        for k in 0..3 {
            close(row.iter().map(|a| a[k]).sum(), 0., 1e-12);
        }
    }
}

// An independent scalar invariant, using just the two lengths and their dot
// product. No transverse axes or Pair code enter this energy reference.
fn model_energy(mol: &Molecule) -> f64 {
    let x = positions::<f64>(mol, [0, 1, 2]);
    let a = sub(x[0], x[1]);
    let b = sub(x[2], x[1]);
    let r = dot(a, a).sqrt();
    let s = dot(b, b).sqrt();
    let cosine = dot(a, b) / r / s;
    let chord_squared = r * r + s * s - 2. * r * s * cosine;
    0.35 * (2. + 2. * cosine - (s - r).powi(2) * (1. + cosine).powi(2) / chord_squared)
}

#[test]
fn pair_chain_rule_reproduces_independent_invariant_energy_gradient_and_curvature() {
    let ctx = Ctx::new();
    for mol in [linear(), bent()] {
        let pair = Pair::new(&ctx, &mol, [0, 1, 2]).unwrap();
        let got = pair.evaluate(&ctx, &mol).unwrap();
        let hess = pair.hessians(&ctx, &mol).unwrap();
        let energy = 0.35 * got.values.iter().map(|q| q * q).sum::<f64>();
        close(energy, model_energy(&mol), 2e-14);
        for h in [1e-4, 5e-5] {
            for (i, _) in got.jacobian[0].iter().flatten().enumerate() {
                let grad: f64 = (0..2)
                    .map(|k| 0.7 * got.values[k] * got.jacobian[k][i / 3][i % 3])
                    .sum();
                let plus = displaced(&mol, i, h);
                let minus = displaced(&mol, i, -h);
                close(
                    grad,
                    (model_energy(&plus) - model_energy(&minus)) / (2. * h),
                    2e-7,
                );
                for (j, _) in hess[0][i].iter().enumerate() {
                    let analytic: f64 = (0..2)
                        .map(|k| {
                            0.7 * (got.jacobian[k][i / 3][i % 3] * got.jacobian[k][j / 3][j % 3]
                                + got.values[k] * hess[k][i][j])
                        })
                        .sum();
                    let numeric = (model_energy(&displaced(&plus, j, h))
                        - model_energy(&displaced(&plus, j, -h))
                        - model_energy(&displaced(&minus, j, h))
                        + model_energy(&displaced(&minus, j, -h)))
                        / (4. * h * h);
                    close(analytic, numeric, 2e-6);
                }
            }
        }
    }
}

#[test]
fn endpoint_reversal_and_sparse_atom_indices_have_explicit_derivative_order() {
    let ctx = Ctx::new();
    let mut mol = bent();
    mol.atoms
        .insert(1, Atom::new("H", Point::bohr(9., 8., 7.)).unwrap());
    mol.multiplicity = 1;
    let forward = Pair::with_axis(&ctx, &mol, [0, 2, 3], [1., 0., 0.]).unwrap();
    let reverse = Pair::with_axis(&ctx, &mol, [3, 2, 0], [1., 0., 0.]).unwrap();
    let a = forward.evaluate(&ctx, &mol).unwrap();
    let b = reverse.evaluate(&ctx, &mol).unwrap();
    for k in 0..2 {
        let sign = if k == 0 { -1. } else { 1. };
        close(a.values[k], sign * b.values[k], 1e-14);
        for atom in 0..3 {
            for axis in 0..3 {
                close(
                    a.jacobian[k][atom][axis],
                    sign * b.jacobian[k][2 - atom][axis],
                    1e-14,
                );
            }
        }
    }
    assert_eq!(
        forward.values(&ctx, &mol).unwrap().map(f64::to_bits),
        forward
            .values(&ctx, &displaced(&mol, 3, 0.7))
            .unwrap()
            .map(f64::to_bits)
    );
}

#[test]
fn invalid_domains_changed_identity_and_live_cancellation_are_refused() {
    use qemicore_common::ctx::{Progress, ProgressSink};
    struct CancelOnStage(Ctx);
    impl ProgressSink for CancelOnStage {
        fn emit(&self, event: &Progress) {
            if event.stage.ends_with("linear_bend_hessian") {
                self.0.cancel_token().cancel();
            }
        }
    }
    let ctx = Ctx::new();
    let mol = linear();
    for indices in [[0, 0, 2], [0, 1, 3]] {
        assert!(Pair::new(&ctx, &mol, indices).is_err());
    }
    for axis in [[0.; 3], [f64::NAN, 0., 1.], [0., 0., 1.], [1e-8, 0., 1.]] {
        assert!(Pair::with_axis(&ctx, &mol, [0, 1, 2], axis).is_err());
    }
    // Distinct collinear atoms with the vertex between its neighbours: the
    // 32-atom prefix is accepted, so only the count refuses the 33rd.
    let crowded: Vec<[f64; 3]> = (0..33).map(|i| [0., 0., f64::from(i)]).collect();
    assert!(Pair::new(&ctx, &molecule(&crowded[..32]), [0, 1, 2]).is_ok());
    for bad in [
        molecule(&[[0., 0., -1.], [0.; 3], [0., 0., -2.]]),
        molecule(&[[0., 0., -1.], [0.; 3], [1., 0., 0.]]),
        molecule(&[[0.; 3], [0.; 3], [0., 0., 1.]]),
        molecule(&crowded),
    ] {
        assert!(Pair::new(&ctx, &bad, [0, 1, 2]).is_err());
    }
    let pair = Pair::new(&ctx, &mol, [0, 1, 2]).unwrap();
    let mut changed = mol.clone();
    changed.atoms[0].z = 2;
    assert!(pair.values(&ctx, &changed).is_err());
    changed = mol.clone();
    changed.atoms[0].position.x = f64::NAN;
    assert!(pair.evaluate(&ctx, &changed).is_err());
    // The reference must not be silently reselected when its chord turns.
    changed = molecule(&[[-1., 0., 0.], [0.; 3], [2., 0., 0.]]);
    assert!(pair.hessians(&ctx, &changed).is_err());
    let limited = Ctx::new().with_memory_limit(0);
    assert!(pair.hessians(&limited, &mol).is_ok());
    assert_eq!(limited.memory().used(), 0);
    let cancelled = Ctx::new();
    let cancelled = cancelled
        .clone()
        .with_progress(std::sync::Arc::new(CancelOnStage(cancelled)));
    assert!(matches!(
        pair.hessians(&cancelled, &mol),
        Err(qemicore_common::QError::Cancelled { .. })
    ));
    assert_eq!(cancelled.memory().used(), 0);
}

#[test]
fn concurrent_pair_values_rows_and_hessians_have_identical_bits() {
    fn bits() -> Vec<u64> {
        let ctx = Ctx::new();
        let mol = bent();
        let pair = Pair::new(&ctx, &mol, [0, 1, 2]).unwrap();
        let got = pair.evaluate(&ctx, &mol).unwrap();
        let hess = pair.hessians(&ctx, &mol).unwrap();
        got.values
            .into_iter()
            .chain(got.axes.into_iter().flatten())
            .chain(got.jacobian.into_iter().flatten().flatten())
            .chain(hess.into_iter().flatten().flatten())
            .map(f64::to_bits)
            .collect()
    }
    let expected = bits();
    for count in [1, 2, 8] {
        let jobs: Vec<_> = (0..count).map(|_| std::thread::spawn(bits)).collect();
        for job in jobs {
            assert_eq!(expected, job.join().unwrap());
        }
    }
}
