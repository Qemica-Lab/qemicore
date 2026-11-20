use super::*;
use sampled::directional::{Direction, Response};

struct Moving(f64);
impl Basis for Moving {
    type Value = f64;
    fn dimension(&self) -> usize {
        2
    }
    fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash> {
        ctx.check_cancelled()?;
        content_hash(&self.0, "test-moving-polynomial/1")
    }
    fn evaluate_point(
        &self,
        ctx: &Ctx,
        p: [Length; 3],
        v: &mut [f64],
        g: Option<&mut [f64]>,
    ) -> Result<()> {
        ctx.check_cancelled()?;
        let x = p[0].as_bohr();
        v[0] = 1. + self.0 * (0.2 + 0.1 * x);
        v[1] = x + self.0 * (-0.3 * x + 0.2 * x * x);
        if let Some(g) = g {
            g.fill(0.);
            g[0] = self.0 * 0.1;
            g[3] = 1. + self.0 * (-0.3 + 0.4 * x);
        }
        Ok(())
    }
}
fn tangents(points: &[[Length; 3]]) -> (Vec<f64>, Vec<f64>) {
    let mut values = Vec::new();
    let mut gradients = Vec::new();
    for p in points {
        let x = p[0].as_bohr();
        values.extend([0.2 + 0.1 * x, -0.3 * x + 0.2 * x * x]);
        gradients.extend([0.1, 0., 0., -0.3 + 0.4 * x, 0., 0.]);
    }
    (values, gradients)
}
fn response_bits(r: &Response) -> Vec<u64> {
    [r.energy_derivative]
        .into_iter()
        .chain(entries(&r.potential))
        .map(f64::to_bits)
        .collect()
}
fn density_polynomials(p: &Matrix<f64>) -> ([f64; 3], [f64; 4]) {
    let a = p.get(0, 0);
    let b = p.get(0, 1);
    let c = p.get(1, 1);
    (
        [a, 2. * b, c],
        [0.4 * a, 0.2 * a - 0.2 * b, 0.6 * b - 0.6 * c, 0.4 * c],
    )
}
fn polynomial_oracle(p: [&Matrix<f64>; 2], gga: bool) -> f64 {
    let (a, da) = density_polynomials(p[0]);
    let (b, db) = density_polynomials(p[1]);
    let mut energy = 2. * integrate_product(&a, &da)
        + 2. * integrate_product(&b, &db)
        + 0.3 * (integrate_product(&a, &db) + integrate_product(&b, &da));
    if gga {
        let (ga, gb) = ([a[1], 2. * a[2]], [b[1], 2. * b[2]]);
        let (dga, dgb) = (
            [da[1], 2. * da[2], 3. * da[3]],
            [db[1], 2. * db[2], 3. * db[3]],
        );
        energy += 0.8 * (integrate_product(&ga, &dga) + integrate_product(&gb, &dgb))
            + 0.2 * (integrate_product(&ga, &dgb) + integrate_product(&gb, &dga));
    }
    energy
}

#[test]
fn polynomial_product_rule_and_displaced_energy_potential_and_mixed_derivatives() {
    let ctx = Ctx::new();
    let (points, weights) = grid(9);
    let (values, gradients) = tangents(&points);
    let zero = vec![0.; points.len()];
    let [a, b] = densities();
    let direction = Direction {
        values: &values,
        gradients: Some(&gradients),
        weights: &zero,
    };
    for gga in [false, true] {
        let xc = Integrator::new(
            &ctx,
            Box::new(FunctionalPolynomial(gga)),
            &Moving(0.),
            &points,
            &weights,
            0,
        )
        .unwrap();
        let r = xc.directional_response(&ctx, [&a, &b], direction).unwrap();
        assert!((r.energy_derivative - polynomial_oracle([&a, &b], gga)).abs() < 3e-13);
        assert!(r.potential.alpha().is_symmetric(0.));
        assert!(r.potential.beta().is_symmetric(0.));
        for step in [1e-4, 5e-5] {
            let displaced = |t| {
                Integrator::new(
                    &ctx,
                    Box::new(FunctionalPolynomial(gga)),
                    &Moving(t),
                    &points,
                    &weights,
                    0,
                )
                .unwrap()
                .evaluate(&ctx, &a, &b)
                .unwrap()
            };
            let plus = displaced(step);
            let minus = displaced(-step);
            assert!(
                ((plus.energy - minus.energy) / (2. * step) - r.energy_derivative).abs() < 3e-7
            );
            for ((p, m), exact) in entries(&plus.potential)
                .into_iter()
                .zip(entries(&minus.potential))
                .zip(entries(&r.potential))
            {
                assert!(((p - m) / (2. * step) - exact).abs() < 3e-7);
            }
            let energy = |t| {
                xc.directional_response(&ctx, [&a.axpy(t, &b).unwrap(), &b], direction)
                    .unwrap()
                    .energy_derivative
            };
            assert!(
                ((energy(step) - energy(-step)) / (2. * step) - trace(r.potential.alpha(), &b))
                    .abs()
                    < 2e-9
            );
        }
        let closed = xc.directional_response_closed(&ctx, &a, direction).unwrap();
        let open = xc.directional_response(&ctx, [&a, &a], direction).unwrap();
        assert_eq!(response_bits(&closed), response_bits(&open));
    }
}

#[test]
fn signed_and_zero_weight_derivatives_and_empty_rules_are_not_dropped() {
    let ctx = Ctx::new();
    let (points, mut weights) = grid(9);
    weights[2] = 0.;
    weights[4] *= -0.5;
    let [a, b] = densities();
    let values = vec![0.; 18];
    let gradients = vec![0.; 54];
    let mut dw = vec![0.; 9];
    dw[2] = 0.3;
    dw[4] = -0.2;
    for gga in [false, true] {
        let xc = Integrator::new(
            &ctx,
            Box::new(FunctionalPolynomial(gga)),
            &Moving(0.),
            &points,
            &weights,
            0,
        )
        .unwrap();
        let r = xc
            .directional_response(
                &ctx,
                [&a, &b],
                Direction {
                    values: &values,
                    gradients: Some(&gradients),
                    weights: &dw,
                },
            )
            .unwrap();
        let exact = Integrator::new(
            &ctx,
            Box::new(FunctionalPolynomial(gga)),
            &Moving(0.),
            &points,
            &dw,
            0,
        )
        .unwrap()
        .evaluate(&ctx, &a, &b)
        .unwrap();
        assert!((r.energy_derivative - exact.energy).abs() < 3e-14);
        for (got, want) in entries(&r.potential)
            .into_iter()
            .zip(entries(&exact.potential))
        {
            assert!((got - want).abs() < 3e-14);
        }
        let empty = Integrator::new(
            &ctx,
            Box::new(FunctionalPolynomial(gga)),
            &Moving(0.),
            &[] as &[[Length; 3]],
            &[],
            0,
        )
        .unwrap();
        let r = empty
            .directional_response(
                &ctx,
                [&a, &b],
                Direction {
                    values: &[],
                    gradients: Some(&[]),
                    weights: &[],
                },
            )
            .unwrap();
        assert_eq!(r.energy_derivative.abs().to_bits(), 0_f64.to_bits());
        assert!(entries(&r.potential).iter().all(|&x| x == 0.));
    }
}

#[test]
fn exact_short_occupied_memory_output_lifetime_and_worker_identity() {
    let owner = Ctx::new();
    let (points, weights) = grid(513);
    let (values, gradients) = tangents(&points);
    let dw = vec![0.; 513];
    let xc = Integrator::new(
        &owner,
        Box::new(FunctionalPolynomial(true)),
        &Moving(0.),
        &points,
        &weights,
        0,
    )
    .unwrap();
    let [a, b] = densities();
    let direction = Direction {
        values: &values,
        gradients: Some(&gradients),
        weights: &dw,
    };
    let bytes = xc.directional_workspace_bytes(false).unwrap();
    let out = xc.directional_output_bytes(false).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let r = xc.directional_response(&ctx, [&a, &b], direction).unwrap();
    assert_eq!(ctx.memory().used(), out);
    let expected = response_bits(&r);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        xc.directional_response(&ctx, [&a, &b], direction)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        xc.directional_response(&short, [&a, &b], direction)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let got = pool.install(|| {
            response_bits(&xc.directional_response(&ctx, [&a, &b], direction).unwrap())
        });
        assert_eq!(got, expected);
    }
    let r = xc.directional_response(&ctx, [&a, &b], direction).unwrap();
    drop(xc);
    assert_eq!(owner.memory().used(), 0);
    assert_eq!(ctx.memory().used(), out);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_tangents_densities_and_functional_fields_are_refused_and_refunded() {
    let ctx = Ctx::new();
    let (points, weights) = grid(5);
    let (values, gradients) = tangents(&points);
    let dw = vec![0.; 5];
    let [a, b] = densities();
    let direction = Direction {
        values: &values,
        gradients: Some(&gradients),
        weights: &dw,
    };
    let xc = make(&ctx, true);
    let caller = Ctx::new();
    for bad in [
        Direction {
            values: &values[..9],
            ..direction
        },
        Direction {
            gradients: None,
            ..direction
        },
        Direction {
            gradients: Some(&gradients[..29]),
            ..direction
        },
        Direction {
            weights: &dw[..4],
            ..direction
        },
    ] {
        assert_eq!(
            xc.directional_response(&caller, [&a, &b], bad)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let mut bad = values.clone();
    bad[0] = f64::NAN;
    assert_eq!(
        xc.directional_response(
            &caller,
            [&a, &b],
            Direction {
                values: &bad,
                ..direction
            }
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    let mut asymmetric = a.clone();
    asymmetric.set(0, 1, 1.);
    for bad in [asymmetric, Matrix::zeros(1, 1), a.axpy(-2., &a).unwrap()] {
        assert_eq!(
            xc.directional_response(&caller, [&bad, &b], direction)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    for mode in 0..14 {
        let xc = Integrator::new(
            &ctx,
            Box::new(BadKernel { mode, cancel: None }),
            &Moving(0.),
            &points,
            &weights,
            0,
        )
        .unwrap();
        assert_eq!(
            xc.directional_response_closed(&caller, &a, direction)
                .unwrap_err()
                .code(),
            if mode < 12 {
                "NUMERIC"
            } else {
                "INVALID_INPUT"
            }
        );
        assert_eq!(caller.memory().used(), 0);
    }
    assert_eq!(caller.memory().used(), 0);
}

#[test]
fn owner_and_caller_live_cancellation_refund_output_and_scratch() {
    let (points, weights) = grid(513);
    let (values, gradients) = tangents(&points);
    let dw = vec![0.; 513];
    let [a, b] = densities();
    for cancel_owner in [false, true] {
        let owner = Ctx::new();
        let caller = Ctx::new();
        let target = if cancel_owner {
            owner.clone()
        } else {
            caller.clone()
        };
        let xc = Integrator::new(
            &owner,
            Box::new(BadKernel {
                mode: 14,
                cancel: Some(target),
            }),
            &Moving(0.),
            &points,
            &weights,
            0,
        )
        .unwrap();
        assert_eq!(
            xc.directional_response(
                &caller,
                [&a, &b],
                Direction {
                    values: &values,
                    gradients: Some(&gradients),
                    weights: &dw
                }
            )
            .unwrap_err()
            .code(),
            "CANCELLED"
        );
        assert_eq!(caller.memory().used(), 0);
        drop(xc);
        assert_eq!(owner.memory().used(), 0);
    }
}

#[test]
fn unavailable_kernel_and_nonfinite_weight_gradient_directions_are_typed() {
    struct NoKernel;
    impl Functional for NoKernel {
        fn name(&self) -> &'static str {
            "no-directional-kernel"
        }
        fn evaluate(&self, d: &Density) -> Value {
            FunctionalPolynomial(false).evaluate(d)
        }
    }
    let ctx = Ctx::new();
    let caller = Ctx::new();
    let (points, weights) = grid(5);
    let (values, mut gradients) = tangents(&points);
    let mut dw = vec![0.; 5];
    let [a, b] = densities();
    let xc = Integrator::new(&ctx, Box::new(NoKernel), &Moving(0.), &points, &weights, 0).unwrap();
    assert_eq!(
        xc.directional_response(
            &caller,
            [&a, &b],
            Direction {
                values: &values,
                gradients: Some(&gradients),
                weights: &dw
            }
        )
        .unwrap_err()
        .code(),
        "UNSUPPORTED"
    );
    let xc = make(&ctx, true);
    gradients[0] = f64::NAN;
    assert_eq!(
        xc.directional_response(
            &caller,
            [&a, &b],
            Direction {
                values: &values,
                gradients: Some(&gradients),
                weights: &dw
            }
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    gradients[0] = 0.1;
    dw[0] = f64::INFINITY;
    assert_eq!(
        xc.directional_response(
            &caller,
            [&a, &b],
            Direction {
                values: &values,
                gradients: Some(&gradients),
                weights: &dw
            }
        )
        .unwrap_err()
        .code(),
        "INVALID_INPUT"
    );
    assert_eq!(caller.memory().used(), 0);
}
