use super::super::{angular_grid, prepare};
use super::*;
use qemicore_basis::{BasisSet, Shell};
use qemicore_mol::Point;
use qemicore_tensor::dual::HyperDual;

fn basis(l: u32, pure: bool) -> BasisSet {
    let mut shell = Shell::new(
        l,
        vec![2.3, 0.4, 0.08],
        &[0.6, -0.2, 0.8],
        Point::bohr(0., 0., 0.),
        0,
    )
    .unwrap();
    shell.pure = pure;
    BasisSet {
        name: "analytic angular fixture".into(),
        shells: vec![shell],
    }
}

fn sampled<R: Real>(shell: &PreparedShell<'_>, radius: f64, offset: [R; 3]) -> [[R; 9]; 6] {
    let mut result = [[R::ZERO; 9]; 6];
    for point in angular_grid(80) {
        let coordinates =
            std::array::from_fn(|i| offset[i] + R::from_f64(radius * point.direction[i]));
        let values = shell.values(coordinates);
        for (row, &value) in result.iter_mut().zip(&values).take(shell.shell.size()) {
            for (target, &harmonic) in row.iter_mut().zip(&point.harmonics) {
                *target += R::from_f64(point.weight * harmonic) * value;
            }
        }
    }
    result
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a:e} != {b:e} (tolerance {tolerance:e})"
    );
}

#[test]
fn contracted_cartesian_and_pure_shells_match_direct_angular_sampling() {
    for l in 0..=2 {
        for pure in [false, true] {
            let basis = basis(l, pure);
            let shells = prepare(&basis);
            let shell = &shells[0];
            for offset in [[0.; 3], [0.3, -0.4, 0.2], [2.2, -1.2, 0.7]] {
                let got = project(&Ctx::new(), shell, 1.3, offset).unwrap();
                let expected = sampled(shell, 1.3, offset);
                for (a, b) in got.iter().flatten().zip(expected.iter().flatten()) {
                    close(*a, *b, 2e-12);
                }
                if offset.iter().all(|v| v.abs().to_bits() == 0) && (pure || l < 2) {
                    let start = usize::try_from(l * l).unwrap();
                    let end = usize::try_from((l + 1) * (l + 1)).unwrap();
                    for row in got.iter().take(shell.shell.size()) {
                        assert!(row[start..end].iter().any(|x| x.abs() > 1e-3));
                        for (m, value) in row.iter().enumerate() {
                            if !(start..end).contains(&m) {
                                close(*value, 0., 2e-14);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn tight_displaced_axial_orbitals_retain_their_small_nonzero_projection() {
    let radius = 10.;
    for alpha in [100., 10_000.] {
        for l in [1, 2] {
            let shell = Shell::new(l, vec![alpha], &[1.], Point::bohr(0., 0., 0.), 0).unwrap();
            let basis = BasisSet {
                name: "tight axial reference".into(),
                shells: vec![shell],
            };
            let prepared = prepare(&basis);
            let shell = &prepared[0];
            let axis_power = i32::try_from(l).unwrap();
            let row = shell
                .components
                .iter()
                .position(|(p, _)| *p == [0, 0, axis_power])
                .unwrap();
            let got = project(&Ctx::new(), shell, radius, [0., 0., radius]).unwrap()[row][0];
            let z = 2. * alpha * radius * radius;
            // With u=1+cos(theta), phi_z^l=(r*u)^l and the weight is exp(-z*u).
            // The upper-endpoint tail exp(-2*z) underflows for both cases.
            let factorial = if l == 2 { 2. } else { 1. };
            let expected = std::f64::consts::PI.sqrt()
                * shell.shell.coefficients[0]
                * shell.components[row].1
                * radius.powi(axis_power)
                * factorial
                / z.powi(axis_power + 1);
            assert!(
                (got - expected).abs() <= 5e-12 * expected.abs(),
                "l={l}, alpha={alpha}: {got:e} != {expected:e}"
            );
            let seeded = [
                HyperDual::directions(0., 0., 0.),
                HyperDual::directions(0., 0., 0.),
                HyperDual::directions(radius, 1., 1.),
            ];
            let differentiated = project(&Ctx::new(), shell, radius, seeded).unwrap()[row][0];
            assert_eq!(differentiated.value.value.to_bits(), got.to_bits());
            // Differentiate q^l exp(-alpha*q^2) at fixed angular coordinate.
            // Each remaining q_z power has its own elementary endpoint integral.
            let integral = |power: u32| {
                std::f64::consts::PI.sqrt()
                    * shell.shell.coefficients[0]
                    * shell.components[row].1
                    * radius.powi(i32::try_from(power).unwrap())
                    * f64::from((1..=power).product::<u32>())
                    / z.powi(i32::try_from(power + 1).unwrap())
            };
            let first = f64::from(l) * integral(l - 1) - 2. * alpha * integral(l + 1);
            let second = if l == 2 { 2. * integral(0) } else { 0. }
                - 2. * alpha * f64::from(2 * l + 1) * integral(l)
                + 4. * alpha * alpha * integral(l + 2);
            close(differentiated.value.derivative, first, 5e-12 * first.abs());
            close(differentiated.derivative.value, first, 5e-12 * first.abs());
            close(
                differentiated.derivative.derivative,
                second,
                5e-12 * second.abs(),
            );
        }
    }
}

#[test]
fn actual_shell_geometry_derivatives_match_the_independent_sampler() {
    let u = [0.3, -0.4, 0.2];
    let v = [-0.1, 0.7, 0.5];
    for l in 0..=2 {
        for pure in [false, true] {
            let basis = basis(l, pure);
            let shells = prepare(&basis);
            for offset in [[0.; 3], [2.1, -1.2, 0.5]] {
                let seeded = std::array::from_fn(|i| HyperDual::directions(offset[i], u[i], v[i]));
                let got = project(&Ctx::new(), &shells[0], 1.3, seeded).unwrap();
                let expected = sampled(&shells[0], 1.3, seeded);
                let plain = project(&Ctx::new(), &shells[0], 1.3, offset).unwrap();
                for ((a, b), c) in got
                    .iter()
                    .flatten()
                    .zip(expected.iter().flatten())
                    .zip(plain.iter().flatten())
                {
                    assert_eq!(a.value.value.to_bits(), c.to_bits());
                    for (x, y) in [
                        (a.value.value, b.value.value),
                        (a.value.derivative, b.value.derivative),
                        (a.derivative.value, b.derivative.value),
                        (a.derivative.derivative, b.derivative.derivative),
                    ] {
                        close(x, y, 2e-11);
                    }
                }
            }
        }
    }
}

#[test]
fn primitive_contraction_is_linear_and_worker_counts_preserve_bits() {
    let basis = basis(2, true);
    let shell = &prepare(&basis)[0];
    let ctx = Ctx::new().with_memory_limit(0);
    // This contraction exercises both raw and shifted primitive branches.
    let offset = [2.2, -1.2, 0.7];
    let got = project(&ctx, shell, 1.3, offset).unwrap();
    let mut sum = [[0.; 9]; 6];
    for (&a, &c) in basis.shells[0]
        .exponents
        .iter()
        .zip(&basis.shells[0].coefficients)
    {
        let mut primitive = basis.clone();
        // These coefficients already include normalization: do not call new().
        primitive.shells[0].exponents = vec![a];
        primitive.shells[0].coefficients = vec![c];
        let contribution = project(&ctx, &prepare(&primitive)[0], 1.3, offset).unwrap();
        for (to, from) in sum.iter_mut().flatten().zip(contribution.iter().flatten()) {
            *to += from;
        }
    }
    for (a, b) in got.iter().flatten().zip(sum.iter().flatten()) {
        close(*a, *b, 2e-14);
    }
    for threads in [1, 2, 8] {
        let repeated = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| project(&ctx, shell, 1.3, offset).unwrap());
        assert_eq!(
            got.map(|r| r.map(f64::to_bits)),
            repeated.map(|r| r.map(f64::to_bits))
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_shells_nonfinite_channels_overflow_and_cancellation_refuse() {
    let ctx = Ctx::new();
    for kind in 0..5 {
        let mut basis = basis(0, false);
        match kind {
            0 => basis.shells[0].coefficients[0] = f64::NAN,
            1 => basis.shells[0].exponents[0] = -1.,
            2 => basis.shells[0].coefficients.clear(),
            3 => basis.shells[0].exponents.clear(),
            _ => basis.shells[0].l = 3,
        }
        assert!(matches!(
            project(&ctx, &prepare(&basis)[0], 1., [0.; 3]),
            Err(QError::InvalidInput { .. })
        ));
    }
    let mut basis = basis(0, false);
    basis.shells[0].coefficients[0] = f64::MAX;
    assert!(matches!(
        project(&ctx, &prepare(&basis)[0], 0., [0.; 3]),
        Err(QError::Numeric { .. })
    ));
    let shell = &prepare(&basis)[0];
    let mut seed = [HyperDual::directions(0., 0., 0.); 3];
    seed[0].derivative.derivative = f64::NAN;
    assert!(matches!(
        project(&ctx, shell, 1., seed),
        Err(QError::InvalidInput { .. })
    ));
    ctx.cancel_token().cancel();
    assert_eq!(
        project(&ctx, shell, 1., [0.; 3]).unwrap_err().code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
