use super::*;
use crate::{internal::Primitive, rfo};
use qemicore_mol::{Atom, Point};

#[test]
fn wrapped_torsion_second_derivatives_are_continuous_across_the_branch_cut() {
    let ctx = Ctx::new();
    let p = Primitive::Dihedral([0, 1, 2, 3]);
    for z in [-1e-7, 0., 1e-7] {
        let mol = molecule(&[[0., 1., 0.], [0., 0., 0.], [1., 0., 0.], [1., -1., z]]);
        let coords = Coordinates::new(&ctx, &mol, vec![p]).unwrap();
        let got = curvature(&ctx, &coords, &mol, &[1.]).unwrap();
        for h in [1e-4, 5e-5] {
            for j in 0..12 {
                let plus = displaced(&mol, j, h);
                let minus = displaced(&mol, j, -h);
                for i in 0..12 {
                    let a = p.evaluate(&plus, Some(i)).unwrap().derivative;
                    let b = p.evaluate(&minus, Some(i)).unwrap().derivative;
                    close(got.matrix.get(i, j), (a - b) / (2. * h), 2e-6);
                }
            }
        }
    }
}

#[test]
fn live_cancellation_releases_curvature_and_nested_transform_reservations() {
    use qemicore_common::ctx::{Detail, Progress, ProgressSink};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Sink {
        watcher: Ctx,
        stage: &'static str,
        calls: AtomicUsize,
    }
    impl ProgressSink for Sink {
        fn emit(&self, p: &Progress) {
            if matches!(p.detail, Detail::Enter) && p.stage.ends_with(self.stage) {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.watcher.cancel_token().cancel();
            }
        }
    }
    let mol = fixture();
    let c = graph(&Ctx::new(), &mol, false);
    let (g, h) = model(&mol);
    let source_ctx = Ctx::new();
    let from = to_internal(&source_ctx, &c, &mol, &g, &h).unwrap();
    for stage in [
        "internal_curvature",
        "internal_hessian_cartesian",
        "internal_hessian_internal",
    ] {
        let watcher = Ctx::new().with_memory_limit(TRANSPORT_BYTES);
        let sink = Arc::new(Sink {
            watcher: watcher.clone(),
            stage,
            calls: AtomicUsize::new(0),
        });
        let ctx = watcher.with_progress(sink.clone());
        let result = if stage == "internal_curvature" {
            curvature(&ctx, &c, &mol, &[1.; 6]).map(|_| ())
        } else {
            transport(&ctx, &mol, &c, &c, &from.gradient, &from.hessian).map(|_| ())
        };
        assert!(matches!(
            result,
            Err(qemicore_common::QError::Cancelled { .. })
        ));
        assert_eq!(sink.calls.load(Ordering::Relaxed), 1);
        assert_eq!(ctx.memory().used(), 0);
    }
}

// Predeclared gates: second derivatives 2e-6 at both finite-difference steps;
// representation changes 2e-8; analytic bond curvature and symmetry 2e-12.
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
fn graph(ctx: &Ctx, mol: &Molecule, ring: bool) -> Coordinates {
    let mut bonds = vec![[0, 1], [1, 2], [2, 3]];
    if ring {
        bonds.push([0, 3]);
    }
    Coordinates::from_bonds(ctx, mol, &bonds).unwrap()
}
fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a} vs {b}; tolerance {tolerance}"
    );
}
fn matrix_close(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    for (&a, &b) in a.as_slice().iter().zip(b.as_slice()) {
        close(a, b, tolerance);
    }
}
fn displaced(mol: &Molecule, column: usize, step: f64) -> Molecule {
    let mut vector = vec![0.; 3 * mol.len()];
    vector[column] = step;
    rfo::displace(mol, &vector).unwrap()
}

#[test]
fn all_primitive_curvatures_match_two_wilson_differences_and_keep_first_channel_bits() {
    let ctx = Ctx::new();
    let mol = fixture();
    let primitives = [
        Primitive::Bond([0, 1]),
        Primitive::Angle([0, 1, 2]),
        Primitive::Dihedral([0, 1, 2, 3]),
        Primitive::ReferencedBend {
            atoms: [0, 1, 2, 3],
            component: 0,
        },
        Primitive::ReferencedBend {
            atoms: [0, 1, 2, 3],
            component: 1,
        },
        Primitive::AxialBend {
            atoms: [0, 1, 2],
            axis: 2,
            component: 0,
        },
        Primitive::AxialBend {
            atoms: [0, 1, 2],
            axis: 2,
            component: 1,
        },
        Primitive::Direction {
            atoms: [0, 2],
            axis: 0,
        },
        Primitive::Direction {
            atoms: [0, 2],
            axis: 1,
        },
        Primitive::Direction {
            atoms: [0, 2],
            axis: 2,
        },
    ];
    for p in primitives {
        let coords = Coordinates::new(&ctx, &mol, vec![p]).unwrap();
        let got = curvature(&ctx, &coords, &mol, &[1.]).unwrap();
        for i in 0..12 {
            for j in 0..12 {
                let mixed = p.mixed(&mol, i, j).unwrap();
                let first = p.evaluate(&mol, Some(i)).unwrap();
                assert_eq!(mixed.value.value.to_bits(), first.value.to_bits());
                assert_eq!(mixed.value.derivative.to_bits(), first.derivative.to_bits());
                close(got.matrix.get(i, j), got.matrix.get(j, i), 2e-12);
                for h in [1e-4, 5e-5] {
                    let plus = p.evaluate(&displaced(&mol, j, h), Some(i)).unwrap();
                    let minus = p.evaluate(&displaced(&mol, j, -h), Some(i)).unwrap();
                    close(
                        got.matrix.get(i, j),
                        (plus.derivative - minus.derivative) / (2. * h),
                        2e-6,
                    );
                }
            }
            for axis in 0..3 {
                close(
                    (0..4).map(|a| got.matrix.get(i, 3 * a + axis)).sum(),
                    0.,
                    2e-12,
                );
            }
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn bond_curvature_has_closed_form_signs_and_weighted_redundancy() {
    let ctx = Ctx::new();
    let mol = fixture();
    let coords = Coordinates::new(
        &ctx,
        &mol,
        vec![Primitive::Bond([0, 1]), Primitive::Bond([1, 0])],
    )
    .unwrap();
    let got = curvature(&ctx, &coords, &mol, &[0.7, 0.3]).unwrap();
    let d = [1.4_f64, 0.2, 0.1];
    let r = d.iter().map(|v| v * v).sum::<f64>().sqrt();
    for i in 0..12 {
        for j in 0..12 {
            let expected = if i < 6 && j < 6 {
                let sign = if i / 3 == j / 3 { 1. } else { -1. };
                sign * (f64::from(i % 3 == j % 3) - d[i % 3] * d[j % 3] / (r * r)) / r
            } else {
                0.
            };
            close(got.matrix.get(i, j), expected, 2e-12);
        }
    }
    let zero = curvature(&ctx, &coords, &mol, &[1., -1.]).unwrap();
    assert!(zero.matrix.as_slice().iter().all(|v| *v == 0.));
}

// Independent rigid-invariant quartic pair model, without primitive AD.
fn model(mol: &Molecule) -> (Vec<f64>, Matrix<f64>) {
    let n = 3 * mol.len();
    let mut gradient = vec![0.; n];
    let mut hessian = Matrix::zeros(n, n);
    for a in 0..mol.len() {
        for b in a + 1..mol.len() {
            let pa = mol.atoms[a].position;
            let pb = mol.atoms[b].position;
            let d = [pa.x - pb.x, pa.y - pb.y, pa.z - pb.z];
            let k = 0.03 * (a + b + 1) as f64;
            let offset = d.iter().map(|v| v * v).sum::<f64>() - 1.7;
            for i in 0..3 {
                gradient[3 * a + i] += k * offset * d[i];
                gradient[3 * b + i] -= k * offset * d[i];
                for j in 0..3 {
                    let v = k * (2. * d[i] * d[j] + offset * f64::from(i == j));
                    for (p, s) in [(a, 1.), (b, -1.)] {
                        for (q, t) in [(a, 1.), (b, -1.)] {
                            hessian.set(
                                3 * p + i,
                                3 * q + j,
                                hessian.get(3 * p + i, 3 * q + j) + s * t * v,
                            );
                        }
                    }
                }
            }
        }
    }
    (gradient, hessian)
}

#[test]
fn off_stationary_hessian_round_trips_need_the_curvature_term() {
    let ctx = Ctx::new();
    let mol = fixture();
    let (g, h) = model(&mol);
    assert!(g.iter().any(|v| v.abs() > 0.1));
    for ring in [false, true] {
        let coords = graph(&ctx, &mol, ring);
        let internal = to_internal(&ctx, &coords, &mol, &g, &h).unwrap();
        assert_eq!(internal.rank, 6);
        assert!(internal.gradient_defect < 2e-8);
        let cart =
            to_cartesian(&ctx, &coords, &mol, &internal.gradient, &internal.hessian).unwrap();
        matrix_close(&cart.hessian, &h, 2e-8);
        for (&a, &b) in cart.gradient.iter().zip(&g) {
            close(a, b, 2e-8);
        }
        let frame = coords.linearize(&ctx, &mol).unwrap();
        let naive = frame
            .wilson()
            .transpose()
            .matmul(&internal.hessian.matmul(frame.wilson()).unwrap())
            .unwrap();
        assert!(
            naive
                .as_slice()
                .iter()
                .zip(h.as_slice())
                .any(|(a, b)| (a - b).abs() > 0.1)
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn transport_between_chain_and_ring_preserves_the_local_cartesian_scalar() {
    let ctx = Ctx::new();
    let mol = fixture();
    let (g, h) = model(&mol);
    let chain = graph(&ctx, &mol, false);
    let ring = graph(&ctx, &mol, true);
    let original = to_internal(&ctx, &chain, &mol, &g, &h).unwrap();
    let moved = transport(
        &ctx,
        &mol,
        &chain,
        &ring,
        &original.gradient,
        &original.hessian,
    )
    .unwrap();
    let cart = to_cartesian(&ctx, &ring, &mol, &moved.gradient, &moved.hessian).unwrap();
    matrix_close(&cart.hessian, &h, 2e-8);
    let back = transport(&ctx, &mol, &ring, &chain, &moved.gradient, &moved.hessian).unwrap();
    matrix_close(&back.hessian, &original.hessian, 2e-8);
    for (&a, &b) in back.gradient.iter().zip(&original.gradient) {
        close(a, b, 2e-8);
    }
}

#[test]
fn redundant_normal_gradient_curvature_is_not_discarded_before_forward_mapping() {
    let ctx = Ctx::new();
    let mol = fixture();
    let coords = graph(&ctx, &mol, true);
    let frame = coords.linearize(&ctx, &mol).unwrap();
    let raw: Vec<_> = (0..coords.primitives().len())
        .map(|i| (i as f64 + 0.4).cos())
        .collect();
    let represented = frame
        .internal_gradient(&frame.cartesian_gradient(&raw).unwrap())
        .unwrap();
    let normal: Vec<_> = raw.iter().zip(represented).map(|(a, b)| a - b).collect();
    let h = Matrix::zeros(normal.len(), normal.len());
    let cart = to_cartesian(&ctx, &coords, &mol, &normal, &h).unwrap();
    assert!(cart.gradient.iter().all(|v| v.abs() < 2e-8));
    assert!(cart.hessian.as_slice().iter().any(|v| v.abs() > 0.01));
    let canonical = to_internal(&ctx, &coords, &mol, &cart.gradient, &cart.hessian).unwrap();
    let restored =
        to_cartesian(&ctx, &coords, &mol, &canonical.gradient, &canonical.hessian).unwrap();
    matrix_close(&restored.hessian, &cart.hessian, 2e-8);
}

#[test]
fn fixed_multiplier_lagrangian_curvature_and_transport_match_gradient_differences() {
    let ctx = Ctx::new();
    let mol = fixture();
    let held = Coordinates::new(
        &ctx,
        &mol,
        vec![
            Primitive::Bond([0, 2]),
            Primitive::Angle([0, 1, 3]),
            Primitive::Dihedral([3, 2, 1, 0]),
        ],
    )
    .unwrap();
    let weights = [0.17, -0.23, 0.11];
    let (mut g, mut h) = model(&mol);
    let c = curvature(&ctx, &held, &mol, &weights).unwrap();
    add(&mut h, &c.matrix, -1.);
    let reaction = |mol: &Molecule| -> Vec<f64> {
        (0..12)
            .map(|i| {
                held.primitives()
                    .iter()
                    .zip(weights)
                    .map(|(p, w)| w * p.evaluate(mol, Some(i)).unwrap().derivative)
                    .sum()
            })
            .collect()
    };
    for (g, r) in g.iter_mut().zip(reaction(&mol)) {
        *g -= r;
    }
    for delta in [1e-4, 5e-5] {
        for j in 0..12 {
            let plus = displaced(&mol, j, delta);
            let minus = displaced(&mol, j, -delta);
            let (gp, _) = model(&plus);
            let (gm, _) = model(&minus);
            let rp = reaction(&plus);
            let rm = reaction(&minus);
            for i in 0..12 {
                close(
                    h.get(i, j),
                    (gp[i] - rp[i] - gm[i] + rm[i]) / (2. * delta),
                    2e-6,
                );
            }
        }
    }
    let chain = graph(&ctx, &mol, false);
    let ring = graph(&ctx, &mol, true);
    let from = to_internal(&ctx, &chain, &mol, &g, &h).unwrap();
    let to = transport(&ctx, &mol, &chain, &ring, &from.gradient, &from.hessian).unwrap();
    let restored = to_cartesian(&ctx, &ring, &mol, &to.gradient, &to.hessian).unwrap();
    matrix_close(&restored.hessian, &h, 2e-8);
}

#[test]
fn framed_axis_changes_and_linear_bent_limits_preserve_physical_models() {
    let ctx = Ctx::new();
    for bend in [0., 1e-5, 0.1, -0.1] {
        let mol = molecule(&[[bend, 0., -1.8], [0., 0., 0.], [0., 0., 2.1]]);
        let from =
            Coordinates::from_bonds_with_linear_bends(&ctx, &mol, &[[0, 1], [1, 2]]).unwrap();
        let primitives = from
            .primitives()
            .iter()
            .map(|p| match *p {
                Primitive::AxialBend {
                    atoms,
                    axis,
                    component,
                } => Primitive::AxialBend {
                    atoms,
                    axis: u8::from(axis == 0),
                    component,
                },
                other => other,
            })
            .collect();
        let to = Coordinates::new(&ctx, &mol, primitives).unwrap();
        let (g, h) = model(&mol);
        let a = to_internal(&ctx, &from, &mol, &g, &h).unwrap();
        let b = transport(&ctx, &mol, &from, &to, &a.gradient, &a.hessian).unwrap();
        let cart = to_cartesian(&ctx, &to, &mol, &b.gradient, &b.hessian).unwrap();
        matrix_close(&cart.hessian, &h, 2e-8);
    }
}

#[test]
fn second_order_admission_rejects_invalid_shapes_domains_and_unrepresented_forces() {
    let ctx = Ctx::new();
    let mol = fixture();
    let coords = graph(&ctx, &mol, false);
    let (g, h) = model(&mol);
    assert!(curvature(&ctx, &coords, &mol, &[]).is_err());
    assert!(curvature(&ctx, &coords, &mol, &[f64::NAN; 6]).is_err());
    assert!(to_internal(&ctx, &coords, &mol, &[1.; 12], &h).is_err());
    assert!(to_internal(&ctx, &coords, &mol, &g, &Matrix::zeros(6, 6)).is_err());
    let mut bad = h.clone();
    bad.set(0, 1, bad.get(0, 1) + 0.1);
    assert!(to_internal(&ctx, &coords, &mol, &g, &bad).is_err());
    bad.set(0, 1, f64::NAN);
    assert!(to_internal(&ctx, &coords, &mol, &g, &bad).is_err());
    let incomplete = Coordinates::new(&ctx, &mol, vec![Primitive::Bond([0, 1])]).unwrap();
    assert!(to_internal(&ctx, &incomplete, &mol, &g, &h).is_err());
    let mut changed = mol.clone();
    changed.atoms[0].z = 2;
    assert!(curvature(&ctx, &coords, &changed, &[1.; 6]).is_err());
    changed = mol.clone();
    changed.atoms[1].position = changed.atoms[0].position;
    assert!(curvature(&ctx, &coords, &changed, &[0.; 6]).is_err());
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn maximum_layout_memory_lifetimes_and_cancellation_are_explicit() {
    let ctx = Ctx::new();
    let points: Vec<_> = (0..32)
        .map(|i| {
            let t = f64::from(i);
            [0.9 * t, (0.8 * t).cos(), (0.8 * t).sin()]
        })
        .collect();
    let mol = molecule(&points);
    let bonds: Vec<_> = (0..31).map(|i| [i, i + 1]).collect();
    let base = Coordinates::from_bonds(&ctx, &mol, &bonds).unwrap();
    let coords = Coordinates::new(
        &ctx,
        &mol,
        base.primitives()
            .iter()
            .copied()
            .cycle()
            .take(512)
            .collect(),
    )
    .unwrap();
    let exact = Ctx::new().with_memory_limit(TRANSFORM_BYTES);
    let result = to_internal(&exact, &coords, &mol, &[0.; 96], &Matrix::zeros(96, 96)).unwrap();
    assert_eq!(result.hessian.rows(), 512);
    assert_eq!(result.rank, 90);
    assert_eq!(exact.memory().used(), OUTPUT_BYTES);
    assert!(to_internal(&exact, &coords, &mol, &[0.; 96], &Matrix::zeros(96, 96)).is_err());
    drop(result);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(TRANSFORM_BYTES - 1);
    assert!(to_internal(&short, &coords, &mol, &[0.; 96], &Matrix::zeros(96, 96)).is_err());
    let small = fixture();
    let c = graph(&ctx, &small, false);
    let (g, h) = model(&small);
    let internal = to_internal(&ctx, &c, &small, &g, &h).unwrap();
    let exact = Ctx::new().with_memory_limit(TRANSPORT_BYTES);
    let moved = transport(
        &exact,
        &small,
        &c,
        &c,
        &internal.gradient,
        &internal.hessian,
    )
    .unwrap();
    assert_eq!(exact.memory().used(), OUTPUT_BYTES);
    drop(moved);
    assert_eq!(exact.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(TRANSPORT_BYTES - 1);
    assert!(
        transport(
            &short,
            &small,
            &c,
            &c,
            &internal.gradient,
            &internal.hessian
        )
        .is_err()
    );
    let exact = Ctx::new().with_memory_limit(CURVATURE_BYTES);
    let output = curvature(&exact, &c, &small, &[1.; 6]).unwrap();
    assert_eq!(exact.memory().used(), CURVATURE_BYTES);
    drop(output);
    assert_eq!(exact.memory().used(), 0);
    exact.cancel_token().cancel();
    assert!(curvature(&exact, &c, &small, &[1.; 6]).is_err());
    assert!(to_internal(&exact, &c, &small, &g, &h).is_err());
}

#[test]
fn second_order_results_are_bitwise_for_one_two_and_eight_concurrent_jobs() {
    fn compute() -> Vec<u64> {
        let ctx = Ctx::new();
        let mol = fixture();
        let c = graph(&ctx, &mol, false);
        let d = graph(&ctx, &mol, true);
        let (g, h) = model(&mol);
        let a = to_internal(&ctx, &c, &mol, &g, &h).unwrap();
        let b = transport(&ctx, &mol, &c, &d, &a.gradient, &a.hessian).unwrap();
        b.gradient
            .iter()
            .chain(b.hessian.as_slice())
            .map(|v| v.to_bits())
            .collect()
    }
    let expected = compute();
    for count in [1, 2, 8] {
        let jobs: Vec<_> = (0..count).map(|_| std::thread::spawn(compute)).collect();
        for job in jobs {
            assert_eq!(job.join().unwrap(), expected);
        }
    }
}
