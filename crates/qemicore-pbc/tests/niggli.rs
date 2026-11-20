//! Independent reduced-cell inequalities, exact basis relations and invariances.
use qemicore_common::{ctx::Ctx, units::Length};
use qemicore_pbc::{
    Lattice,
    niggli::{self, Reduction, Settings},
};

const SETTINGS: Settings = Settings {
    relative_tolerance: 1e-10,
    max_steps: 10_000,
};

fn lattice(v: [[f64; 3]; 3]) -> Lattice {
    Lattice::new(v.map(|r| r.map(Length::bohr))).unwrap()
}

fn from_metric([a, b, c, x, y, z]: [f64; 6]) -> Lattice {
    let ax = a.sqrt();
    let bx = z / (2. * ax);
    let by = (b - bx * bx).sqrt();
    let cx = y / (2. * ax);
    let cy = (x / 2. - bx * cx) / by;
    lattice([
        [ax, 0., 0.],
        [bx, by, 0.],
        [cx, cy, (c - cx * cx - cy * cy).sqrt()],
    ])
}

fn metric(l: &Lattice) -> [f64; 6] {
    let v = l.vectors_bohr();
    let dot = |i: usize, j: usize| (0..3).map(|k| v[i][k] * v[j][k]).sum::<f64>();
    [
        dot(0, 0),
        dot(1, 1),
        dot(2, 2),
        2. * dot(1, 2),
        2. * dot(0, 2),
        2. * dot(0, 1),
    ]
}

fn check(input: &Lattice, r: &Reduction) {
    let u = r.transform;
    let det = i128::from(u[0][0])
        * (i128::from(u[1][1]) * i128::from(u[2][2]) - i128::from(u[1][2]) * i128::from(u[2][1]))
        - i128::from(u[0][1])
            * (i128::from(u[1][0]) * i128::from(u[2][2])
                - i128::from(u[1][2]) * i128::from(u[2][0]))
        + i128::from(u[0][2])
            * (i128::from(u[1][0]) * i128::from(u[2][1])
                - i128::from(u[1][1]) * i128::from(u[2][0]));
    assert_eq!(det, 1);
    assert_eq!(input.is_right_handed(), r.lattice.is_right_handed());
    assert!((input.volume_bohr3() / r.lattice.volume_bohr3() - 1.).abs() < 1e-9);
    let original = input.vectors_bohr();
    let out = r.lattice.vectors_bohr();
    for i in 0..3 {
        for k in 0..3 {
            let reconstructed = (0..3).map(|j| u[i][j] as f64 * original[j][k]).sum::<f64>();
            assert!((reconstructed - out[i][k]).abs() < 1e-10);
        }
    }
    inequalities(metric(&r.lattice), r.metric_tolerance_bohr2);
    let again = niggli::run(&Ctx::new(), &r.lattice, SETTINGS).unwrap();
    assert_eq!(again.steps, 0);
    assert_eq!(again.lattice, r.lattice);
}

// Niggli cone plus its equality-face restrictions, independent of the ordered
// transformation dispatcher. Gates declared before executing the implementation.
fn inequalities([a, b, c, x, y, z]: [f64; 6], e: f64) {
    let eq = |p: f64, q: f64| (p - q).abs() <= e;
    assert!(a > 0. && a <= b + e && b <= c + e);
    assert!(!eq(a, b) || x.abs() <= y.abs() + e);
    assert!(!eq(b, c) || y.abs() <= z.abs() + e);
    assert!((x > e && y > e && z > e) || (x <= e && y <= e && z <= e));
    assert!(x.abs() <= b + e && y.abs() <= a + e && z.abs() <= a + e);
    let body = a + b + x + y + z;
    assert!(body >= -e);
    assert!(!eq(x, b) || z <= 2. * y + e);
    assert!(!eq(y, a) || z <= 2. * x + e);
    assert!(!eq(z, a) || y <= 2. * x + e);
    assert!(!eq(x, -b) || z.abs() <= e);
    assert!(!eq(y, -a) || z.abs() <= e);
    assert!(!eq(z, -a) || y.abs() <= e);
    assert!(body.abs() > e || 2. * (a + y) + z <= e);
}

#[test]
fn metric_faces_and_body_diagonal_reduce_with_all_boundary_rules() {
    for g in [
        [4., 4., 9., 2., 1., 1.],
        [4., 9., 9., 1., 2., 1.],
        [4., 9., 16., 9., 1., 3.],
        [4., 9., 16., 1., 4., 3.],
        [4., 9., 16., 1., 3., 4.],
        [4., 9., 16., -9., -1., -1.],
        [4., 9., 16., -1., -4., -1.],
        [4., 9., 16., -1., -1., -4.],
        [4., 9., 16., -8., -2., -3.],
        [4., 9., 16., -8., -3., -2.],
        [4., 9., 16., -9., -3., -2.],
        [4., 9., 16., 10., 1., 1.],
        [4., 9., 16., 1., 5., 1.],
        [4., 9., 16., 1., 1., 5.],
    ] {
        let input = from_metric(g);
        let result = niggli::run(&Ctx::new(), &input, SETTINGS).unwrap();
        check(&input, &result);
    }
}

#[test]
fn cubic_fcc_bcc_hexagonal_and_generic_metrics_are_reduced() {
    for g in [
        [1., 1., 1., 0., 0., 0.],
        [2., 2., 2., 2., 2., 2.],
        [3., 3., 3., -2., -2., -2.],
        [1., 1., 3., 0., 0., -1.],
        [4., 9., 16., -1., -2., -3.],
        [4., 9., 16., 1., 2., 3.],
    ] {
        let input = from_metric(g);
        let r = niggli::run(&Ctx::new(), &input, SETTINGS).unwrap();
        assert_eq!(r.steps, 0);
        check(&input, &r);
    }
}

#[test]
fn all_metric_sign_patterns_have_a_proper_reduced_basis() {
    for x in [-1., 0., 1.] {
        for y in [-1., 0., 1.] {
            for z in [-1., 0., 1.] {
                let input = from_metric([4., 9., 16., x, y, z]);
                check(&input, &niggli::run(&Ctx::new(), &input, SETTINGS).unwrap());
            }
        }
    }
}

#[test]
fn unimodular_shears_and_permutations_preserve_the_reduced_metric() {
    let base = lattice([[2., 0., 0.], [0.25, 3., 0.], [0.375, 0.5, 4.]]);
    let expected = metric(&niggli::run(&Ctx::new(), &base, SETTINGS).unwrap().lattice);
    for seed in 0..192 {
        let mut vectors = base.vectors_bohr();
        for step in 0..6 {
            let i = (seed + step) % 3;
            let j = (i + 1 + (seed / (step + 1)) % 2) % 3;
            let sign = if (seed + step) % 2 == 0 { 1. } else { -1. };
            let other = vectors[j];
            for (value, component) in vectors[i].iter_mut().zip(other) {
                *value += sign * component;
            }
        }
        if seed % 2 == 0 {
            vectors.swap(0, 1);
        }
        let input = lattice(vectors);
        let r = niggli::run(&Ctx::new(), &input, SETTINGS).unwrap();
        check(&input, &r);
        for (a, b) in metric(&r.lattice).into_iter().zip(expected) {
            assert!((a - b).abs() < 1e-9);
        }
    }
}

#[test]
fn rotation_scaling_handedness_and_high_shear_preserve_lattice_relations() {
    for scale in [1e-3, 1., 1e3] {
        for handedness in [-1., 1.] {
            // Exact Cartesian axis rotation, with determinant +1, followed by a
            // separate handedness reversal. High shear needs >100 basis moves.
            let input = lattice([
                [0., 2. * scale, 0.],
                [-3. * scale, 600. * scale, 0.],
                [0., 0., 4. * scale * handedness],
            ]);
            let r = niggli::run(&Ctx::new(), &input, SETTINGS).unwrap();
            check(&input, &r);
            for (actual, expected) in metric(&r.lattice)
                .into_iter()
                .zip([4., 9., 16., 0., 0., 0.])
            {
                assert!((actual / (scale * scale) - expected).abs() < 1e-9);
            }
        }
    }
}

#[test]
fn explicit_work_limit_invalid_tolerance_cancellation_and_stack_only_storage() {
    let ctx = Ctx::new().with_memory_limit(0);
    let input = lattice([[2., 0., 0.], [20., 3., 0.], [0., 0., 4.]]);
    let r = niggli::run(&ctx, &input, SETTINGS).unwrap();
    assert!(r.steps > 1);
    assert!(
        niggli::run(
            &ctx,
            &input,
            Settings {
                max_steps: r.steps - 1,
                ..SETTINGS
            }
        )
        .is_err()
    );
    assert_eq!(
        niggli::run(
            &ctx,
            &input,
            Settings {
                max_steps: r.steps,
                ..SETTINGS
            }
        )
        .unwrap()
        .transform,
        r.transform
    );
    assert!(
        niggli::run(
            &ctx,
            &r.lattice,
            Settings {
                max_steps: 0,
                ..SETTINGS
            }
        )
        .is_ok()
    );
    for relative_tolerance in [0., -1., 1e-15, 1e-5, f64::NAN, f64::INFINITY] {
        assert!(
            niggli::run(
                &ctx,
                &input,
                Settings {
                    relative_tolerance,
                    ..SETTINGS
                }
            )
            .is_err()
        );
    }
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        niggli::run(&ctx, &input, SETTINGS).unwrap_err().code(),
        "CANCELLED"
    );
}

#[test]
fn reduced_vectors_transform_and_work_are_thread_identical() {
    let calculate = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let input = lattice([[2., 0., 0.], [20., 3., 0.], [5., 7., 4.]]);
                let r = niggli::run(&Ctx::new(), &input, SETTINGS).unwrap();
                (
                    r.lattice.vectors_bohr().map(|v| v.map(f64::to_bits)),
                    r.transform,
                    r.steps,
                    r.relative_volume_residual.to_bits(),
                )
            })
    };
    assert_eq!(calculate(1), calculate(2));
    assert_eq!(calculate(1), calculate(8));
}
