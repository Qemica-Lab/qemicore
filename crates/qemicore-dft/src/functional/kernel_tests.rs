use super::*;

fn density(x: [f64; 5]) -> Density {
    Density {
        rho_alpha: x[0],
        rho_beta: x[1],
        sigma_aa: x[2],
        sigma_ab: x[3],
        sigma_bb: x[4],
    }
}

fn values(d: &Density) -> [f64; 5] {
    [d.rho_alpha, d.rho_beta, d.sigma_aa, d.sigma_ab, d.sigma_bb]
}

fn close(a: f64, b: f64, relative: f64, absolute: f64, label: &str) {
    assert!(
        (a - b).abs() <= absolute + relative * a.abs().max(b.abs()),
        "{label}: {a:e} versus {b:e}"
    );
}

#[test]
fn all_native_kernel_columns_match_potential_differences_and_symmetry() {
    // Acceptance gates fixed before the first comparison; differences are test-only.
    for functional in functionals() {
        for point in probes()
            .into_iter()
            .filter(|d| d.total() >= 0.01 && d.rho_beta > 0.0 && d.sigma_aa > 0.0)
        {
            let x = values(&point);
            let mut hessian = [[0.0; 5]; 5];
            for j in 0..5 {
                let mut direction = [0.0; 5];
                direction[j] = 1.0;
                let result = functional.linearize(&point, &density(direction)).unwrap();
                let delta = kernel::fields(&result.change);
                // Balance O(h^4) truncation against O(epsilon/h) rounding.
                // A tiny fixed relative step can subtract indistinguishable
                // potentials for the minority-spin gradient invariant.
                let characteristic = match j {
                    2 => point.rho_alpha.powf(8.0 / 3.0),
                    3 => point.total().powf(7.0 / 3.0),
                    4 => point.rho_beta.powf(8.0 / 3.0),
                    _ => x[j].abs(),
                };
                let mut step = f64::EPSILON.powf(0.2) * x[j].abs().max(characteristic);
                // Scale invariant steps by the natural reduced-gradient
                // denominator, not by a tiny invariant alone, but keep both
                // sides inside the ordinary evaluation's smooth branch.
                if j == 2 || j == 4 {
                    step = step.min(x[j] * 0.25);
                }
                if j == 3 {
                    step =
                        step.min((point.sigma_aa + 2.0 * point.sigma_ab + point.sigma_bb) * 0.125);
                }
                let samples = [-2.0, -1.0, 1.0, 2.0].map(|factor| {
                    let mut shifted = x;
                    shifted[j] += factor * step;
                    kernel::fields(&functional.evaluate(&density(shifted)))
                });
                for i in 0..6 {
                    let numeric = (8.0 * (samples[2][i] - samples[1][i])
                        - (samples[3][i] - samples[0][i]))
                        / (12.0 * step);
                    close(
                        delta[i],
                        numeric,
                        2e-6,
                        2e-9,
                        &format!("{} ({i},{j}) {point:?}", functional.name()),
                    );
                    if i > 0 {
                        hessian[i - 1][j] = delta[i];
                    }
                }
            }
            for (i, row) in hessian.iter().enumerate() {
                for (j, column) in hessian.iter().enumerate() {
                    close(row[j], column[i], 2e-10, 2e-11, functional.name());
                }
            }
        }
    }
}

#[test]
fn interior_reference_bits_and_piecewise_empty_spin_outputs_are_preserved() {
    for functional in functionals() {
        for point in probes() {
            let direction = density(values(&point).map(|x| 0.3 * x));
            let result = functional
                .linearize(&point, &direction)
                .unwrap_or_else(|e| panic!("{} {point:?}: {e}", functional.name()));
            let zero = functional.linearize(&point, &Density::default()).unwrap();
            assert!(
                kernel::fields(&zero.change)
                    .iter()
                    .all(|x| x.abs().to_bits() == 0)
            );
            if point.sigma_aa > 0.0 && point.rho_beta > 0.0 {
                for (a, b) in kernel::fields(&result.potential)
                    .iter()
                    .zip(kernel::fields(&functional.evaluate(&point)))
                {
                    assert_eq!(a.to_bits(), b.to_bits(), "{} {point:?}", functional.name());
                }
            }
        }
    }
}

#[test]
fn slater_response_has_the_closed_form_spin_diagonal() {
    let point = density([0.7, 0.3, 0.0, 0.0, 0.0]);
    let result = lda::Slater
        .linearize(&point, &density([0.2, -0.4, 0.0, 0.0, 0.0]))
        .unwrap();
    let scale = 0.738_558_766_382_022_4 * 2.0_f64.cbrt();
    close(
        result.change.v_rho_alpha,
        -(4.0 / 9.0) * scale * point.rho_alpha.powf(-2.0 / 3.0) * 0.2,
        2e-14,
        1e-15,
        "Slater alpha",
    );
    close(
        result.change.v_rho_beta,
        -(4.0 / 9.0) * scale * point.rho_beta.powf(-2.0 / 3.0) * (-0.4),
        2e-14,
        1e-15,
        "Slater beta",
    );
}

#[test]
fn b88_zero_gradient_first_and_second_coefficients_have_exact_limits() {
    for rho in [0.01_f64, 0.4, 2.0, 40.0] {
        let point = density([rho, 0.3, 0.0, 0.0, 0.0]);
        let result = b3lyp::B88Gradient
            .linearize(&point, &density([0.0, 0.0, 1.0, 0.0, 0.0]))
            .unwrap();
        let beta = 0.0042;
        close(
            result.potential.v_sigma_aa,
            -beta / rho.powf(4.0 / 3.0),
            2e-14,
            1e-15,
            "B88 sigma limit",
        );
        close(
            result.change.v_rho_alpha,
            (4.0 / 3.0) * beta / rho.powf(7.0 / 3.0),
            2e-14,
            1e-15,
            "B88 mixed limit",
        );
        close(
            result.change.v_sigma_aa,
            12.0 * beta * beta / rho.powi(4),
            2e-14,
            1e-15,
            "B88 sigma curvature",
        );
        for q in [1e-20, 1e-16, 1e-12, 1e-8] {
            let mut near = point;
            near.sigma_aa = q * rho.powf(8.0 / 3.0);
            let action = b3lyp::B88Gradient
                .linearize(&near, &density([0.0, 0.0, 1.0, 0.0, 0.0]))
                .unwrap();
            close(
                action.change.v_sigma_aa,
                result.change.v_sigma_aa,
                2e-7,
                1e-15,
                "B88 approach to zero",
            );
        }
    }
}

#[test]
fn pbe_zero_gradient_coefficients_match_their_closed_forms() {
    let pi = std::f64::consts::PI;
    for point in [
        density([0.6, 0.4, 0.0, 0.0, 0.0]),
        density([1.0, 0.0, 0.0, 0.0, 0.0]),
    ] {
        let exchange = pbe::PbeExchange
            .linearize(&point, &Density::default())
            .unwrap();
        let r = 2.0 * point.rho_alpha;
        let expected = -2.0 * 0.738_558_766_382_022_4 * 0.219_514_972_764_517_1
            / (4.0 * (3.0 * pi * pi).powf(2.0 / 3.0) * r.powf(4.0 / 3.0));
        close(
            exchange.potential.v_sigma_aa,
            expected,
            2e-14,
            1e-15,
            "PBE exchange limit",
        );
        let correlation = pbe::PbeCorrelation
            .linearize(&point, &Density::default())
            .unwrap();
        let zeta = point.zeta();
        let phi = 0.5 * ((1.0 + zeta).powf(2.0 / 3.0) + (1.0 - zeta).powf(2.0 / 3.0));
        let ks2 = 4.0 * (3.0 * pi * pi * point.total()).cbrt() / pi;
        let expected = 0.066_724_550_603_149_22 * phi / (4.0 * ks2 * point.total());
        close(
            correlation.potential.v_sigma_aa,
            expected,
            2e-14,
            1e-15,
            "PBE correlation limit",
        );
        close(
            correlation.potential.v_sigma_ab,
            2.0 * expected,
            2e-14,
            1e-15,
            "PBE cross-spin limit",
        );
    }
}

#[test]
fn pbe_correlation_retains_positive_cubic_tail_derivatives() {
    // For y=A*t² >> 1, dw/d(t²) ~ 2*(beta/gamma)/(A³*t^6).
    // Thus v_sigma is positive and decays as sigma^-3. An expanded
    // quotient-rule numerator loses this entire signal by cancellation.
    for rho in [0.01_f64, 0.3, 2.0] {
        for sigma in [1e10_f64, 1e12] {
            let point = Density::restricted(rho, sigma);
            let v = pbe::PbeCorrelation.evaluate(&point).v_sigma_aa;
            let doubled = pbe::PbeCorrelation
                .evaluate(&Density::restricted(rho, 2.0 * sigma))
                .v_sigma_aa;
            assert!(v > 0.0 && doubled > 0.0);
            close(doubled / v, 0.125, 2e-6, 0.0, "PBE positive cubic tail");
            let response = pbe::PbeCorrelation
                .linearize(&point, &Density::restricted(0.0, sigma))
                .unwrap();
            close(
                response.change.e,
                v * sigma,
                2e-12,
                0.0,
                "PBE tail energy direction",
            );
            close(
                response.change.v_sigma_aa / v,
                -3.0,
                2e-6,
                0.0,
                "PBE logarithmic tail derivative",
            );
        }
    }
}

#[test]
fn b88_small_gradient_series_joins_the_full_expression_with_correct_curvature() {
    let beta = 0.0042;
    for rho in [0.01_f64, 0.4, 2.0, 40.0] {
        for q in [1e-5_f64, 0.999_999e-4, 1e-4, 1.000_001e-4, 1e-3] {
            let point = density([rho, 0.3, q * rho.powf(8.0 / 3.0), 0.0, 0.0]);
            let response = b3lyp::B88Gradient
                .linearize(&point, &density([0.0, 0.0, 1.0, 0.0, 0.0]))
                .unwrap();
            // Independent derivatives of E=-beta*rho^(4/3)*q/D(q),
            // with D=1+6 beta sqrt(q) asinh(sqrt(q)). No dual arithmetic.
            let x = q.sqrt();
            let root = (1.0 + q).sqrt();
            let g = x * x.asinh();
            let dg = x.asinh() / (2.0 * x) + 1.0 / (2.0 * root);
            let ddg = (x / root - x.asinh()) / (4.0 * q * x) - 1.0 / (4.0 * root * root * root);
            let d = 1.0 + 6.0 * beta * g;
            let dd = 6.0 * beta * dg;
            let ddd = 6.0 * beta * ddg;
            let slope = -beta / rho.powf(4.0 / 3.0) * (d - q * dd) / (d * d);
            let curvature =
                beta / rho.powi(4) * (q * ddd / (d * d) + 2.0 * (d - q * dd) * dd / (d * d * d));
            close(
                response.potential.v_sigma_aa,
                slope,
                2e-12,
                1e-15,
                "B88 series slope",
            );
            close(
                response.change.v_sigma_aa,
                curvature,
                2e-9,
                1e-15,
                "B88 series curvature",
            );
        }
    }
}

fn spatial_density(ga: [f64; 3], gb: [f64; 3]) -> Density {
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    density([0.6, 0.4, dot(ga, ga), dot(ga, gb), dot(gb, gb)])
}

fn gradient_potential(v: Value, ga: [f64; 3], gb: [f64; 3]) -> [f64; 6] {
    std::array::from_fn(|i| {
        if i < 3 {
            2.0 * v.v_sigma_aa * ga[i] + v.v_sigma_ab * gb[i]
        } else {
            2.0 * v.v_sigma_bb * gb[i - 3] + v.v_sigma_ab * ga[i - 3]
        }
    })
}

#[test]
fn physical_gradient_response_includes_uniform_and_opposing_gradient_limits() {
    let da = [0.3, 0.2, 0.1];
    let db = [-0.1, 0.4, 0.2];
    for functional in functionals() {
        for (ga, gb) in [
            ([0.0; 3], [0.0; 3]),
            ([0.25, 0.0, 0.0], [-0.25, 0.0, 0.0]),
            ([0.3, -0.2, 0.1], [-0.1, 0.4, 0.2]),
        ] {
            let point = spatial_density(ga, gb);
            let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
            let direction = density([
                0.0,
                0.0,
                2.0 * dot(ga, da),
                dot(da, gb) + dot(ga, db),
                2.0 * dot(gb, db),
            ]);
            let response = functional.linearize(&point, &direction).unwrap();
            let first = gradient_potential(response.change, ga, gb);
            let second = gradient_potential(response.potential, da, db);
            let h = 1e-5;
            let samples = [-1.0, 1.0].map(|sign| {
                let a = std::array::from_fn(|i| ga[i] + sign * h * da[i]);
                let b = std::array::from_fn(|i| gb[i] + sign * h * db[i]);
                gradient_potential(functional.evaluate(&spatial_density(a, b)), a, b)
            });
            for i in 0..6 {
                close(
                    first[i] + second[i],
                    (samples[1][i] - samples[0][i]) / (2.0 * h),
                    1e-6,
                    1e-7,
                    functional.name(),
                );
            }
        }
    }
}

#[test]
fn mixtures_match_named_kernels_and_every_registered_component() {
    let b3 = mixture::Mixture::new(
        "B3LYP",
        0.2,
        &[
            (0.8, "slater"),
            (0.72, "b88-gradient"),
            (0.19, "vwn5"),
            (0.81, "lyp"),
        ],
    )
    .unwrap();
    let pbe0 = mixture::Mixture::new("PBE0", 0.25, &[(0.75, "pbe-x"), (1.0, "pbe-c")]).unwrap();
    for (named, composed) in [(&b3lyp::B3lyp as &dyn Functional, &b3), (&pbe::Pbe0, &pbe0)] {
        for point in probes() {
            let direction = density(values(&point).map(|x| 0.2 * x));
            let a = named.linearize(&point, &direction).unwrap();
            let b = composed.linearize(&point, &direction).unwrap();
            for (x, y) in kernel::fields(&a.potential)
                .into_iter()
                .chain(kernel::fields(&a.change))
                .zip(
                    kernel::fields(&b.potential)
                        .into_iter()
                        .chain(kernel::fields(&b.change)),
                )
            {
                close(x, y, 2e-12, 2e-13, named.name());
            }
        }
    }
    for name in mixture::COMPONENTS {
        mixture::Mixture::new("component", 0.0, &[(1.0, name)])
            .unwrap()
            .linearize(
                &Density::restricted(0.6, 0.1),
                &Density::restricted(0.2, 0.03),
            )
            .unwrap();
    }
}

#[test]
fn kernel_refuses_invalid_points_singular_spin_directions_and_unknown_implementors() {
    use qemicore_common::QError;
    struct Custom;
    impl Functional for Custom {
        fn name(&self) -> &'static str {
            "PBE"
        }
        fn evaluate(&self, _: &Density) -> Value {
            Value::default()
        }
    }
    let point = Density::restricted(0.6, 0.1);
    assert!(matches!(
        Custom.linearize(&point, &Density::default()),
        Err(QError::Unsupported { .. })
    ));
    for functional in functionals() {
        for bad in [
            density([-0.1, 0.3, 0.0, 0.0, 0.0]),
            density([0.3, 0.3, -0.1, 0.0, 0.1]),
            density([0.3, 0.3, 0.1, 0.2, 0.1]),
            density([0.0, 0.3, 0.1, 0.0, 0.1]),
            density([f64::NAN, 0.3, 0.0, 0.0, 0.0]),
        ] {
            assert!(
                matches!(
                    functional.linearize(&bad, &Density::default()),
                    Err(QError::InvalidInput { .. })
                ),
                "{}",
                functional.name()
            );
        }
        assert!(matches!(
            functional.linearize(&point, &density([f64::INFINITY, 0.0, 0.0, 0.0, 0.0])),
            Err(QError::InvalidInput { .. })
        ));
        assert!(matches!(
            functional.linearize(
                &density([0.6, 0.0, 0.1, 0.0, 0.0]),
                &density([0.0, 1.0, 0.0, 0.0, 0.0])
            ),
            Err(QError::Unsupported { .. })
        ));
    }
    let overflow = mixture::Mixture::new("overflow", 0.0, &[(f64::MAX, "slater")]).unwrap();
    assert!(matches!(
        overflow.linearize(&Density::restricted(100.0, 0.0), &Density::default()),
        Err(QError::Numeric { .. })
    ));
}

#[test]
fn all_component_actions_are_bitwise_thread_deterministic() {
    use rayon::prelude::*;
    let points = probes();
    let functionals = functionals();
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                points
                    .par_iter()
                    .map(|d| {
                        functionals
                            .iter()
                            .map(|f| {
                                let r = f
                                    .linearize(d, &density(values(d).map(|x| 0.2 * x)))
                                    .unwrap();
                                (
                                    kernel::fields(&r.potential).map(f64::to_bits),
                                    kernel::fields(&r.change).map(f64::to_bits),
                                )
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            })
    };
    let serial = run(1);
    assert_eq!(serial, run(2));
    assert_eq!(serial, run(8));
}

#[test]
fn full_kernel_actions_are_linear_and_spin_covariant() {
    let swap = |x: [f64; 5]| [x[1], x[0], x[4], x[3], x[2]];
    let swap_value = |x: [f64; 6]| [x[0], x[2], x[1], x[5], x[4], x[3]];
    for functional in functionals() {
        for point in probes() {
            let x = values(&point);
            let a = std::array::from_fn(|i| x[i] * [0.2, -0.3, 0.7, -0.9, 0.4][i]);
            let b = std::array::from_fn(|i| x[i] * [-0.6, 0.5, -0.4, 0.8, 0.3][i]);
            let direction = std::array::from_fn(|i| 0.3 * a[i] - 0.7 * b[i]);
            let da = kernel::fields(&functional.linearize(&point, &density(a)).unwrap().change);
            let db = kernel::fields(&functional.linearize(&point, &density(b)).unwrap().change);
            let dc = kernel::fields(
                &functional
                    .linearize(&point, &density(direction))
                    .unwrap()
                    .change,
            );
            let ds = swap_value(kernel::fields(
                &functional
                    .linearize(&density(swap(x)), &density(swap(direction)))
                    .unwrap()
                    .change,
            ));
            let na = component_action_magnitudes(functional.as_ref(), &point, &density(a));
            let nb = component_action_magnitudes(functional.as_ref(), &point, &density(b));
            let nc = component_action_magnitudes(functional.as_ref(), &point, &density(direction));
            let ns = swap_value(component_action_magnitudes(
                functional.as_ref(),
                &density(swap(x)),
                &density(swap(direction)),
            ));
            for i in 0..6 {
                // Forward rounding for scaling/adding at most four terms and
                // forming the comparison, measured before XC cancellation.
                // A near-zero total cannot carry the relative accuracy of its
                // large constituents. Primitive tests still use their own scale.
                let linear_roundoff = 16.0 * f64::EPSILON * (nc[i] + 0.3 * na[i] + 0.7 * nb[i]);
                let spin_roundoff = 16.0 * f64::EPSILON * (nc[i] + ns[i]);
                close(
                    dc[i],
                    0.3 * da[i] - 0.7 * db[i],
                    2e-11,
                    1e-12 + linear_roundoff,
                    &format!("{} linearity field {i} at {point:?}", functional.name()),
                );
                close(
                    dc[i],
                    ds[i],
                    2e-11,
                    1e-12 + spin_roundoff,
                    &format!("{} spin exchange field {i} at {point:?}", functional.name()),
                );
            }
        }
    }
}

fn component_action_magnitudes(
    functional: &dyn Functional,
    point: &Density,
    direction: &Density,
) -> [f64; 6] {
    // Test-only decomposition of the explicitly constructed native fixtures;
    // production dispatch never identifies a functional by its display name.
    let terms: Vec<(f64, &dyn Functional)> = match functional.name() {
        "SVWN" => vec![(1.0, &lda::Slater), (1.0, &lda::VwnCorrelation)],
        "B88" => vec![(1.0, &lda::Slater), (1.0, &b3lyp::B88Gradient)],
        "B3LYP-VWN5" => vec![
            (0.8, &lda::Slater),
            (0.72, &b3lyp::B88Gradient),
            (0.19, &lda::VwnCorrelation),
            (0.81, &b3lyp::Lyp),
        ],
        "PBE" => vec![(1.0, &pbe::PbeExchange), (1.0, &pbe::PbeCorrelation)],
        "PBE0" => vec![(0.75, &pbe::PbeExchange), (1.0, &pbe::PbeCorrelation)],
        "PBEx-gradient" => vec![(1.0, &pbe::PbeExchange), (-1.0, &lda::Slater)],
        "PBEx-VWN" => vec![(1.0, &pbe::PbeExchange), (1.0, &lda::VwnCorrelation)],
        _ => return [0.0; 6],
    };
    let mut norm = [0.0; 6];
    for (weight, term) in terms {
        for (out, value) in norm.iter_mut().zip(kernel::fields(
            &term.linearize(point, direction).unwrap().change,
        )) {
            *out += weight.abs() * value.abs();
        }
    }
    norm
}

#[test]
fn zero_density_does_not_discard_nodal_cross_gradient_variation() {
    let point = density([0.0, 0.4, 0.0, 0.0, 0.1]);
    let direction = density([0.0, 0.0, 0.0, 0.2, 0.0]);
    for functional in functionals() {
        let result = functional.linearize(&point, &direction).unwrap();
        assert!(kernel::fields(&result.change).iter().all(|x| x.is_finite()));
    }
    let lyp = b3lyp::Lyp.linearize(&point, &direction).unwrap();
    assert!(lyp.change.e.abs() > 1e-8);
}

#[test]
fn minority_gradient_oracle_is_resolved_at_two_independent_step_scales() {
    // LYP is affine in sigma_bb, so the minority potential's slope is constant
    // along this line. This isolates subtraction error from truncation error.
    let x = [
        0.2925,
        0.007_500_000_000_000_007,
        0.000_855_562_5,
        6.581_250_000_000_005e-6,
        5.625_000_000_000_011e-7,
    ];
    let analytic = b3lyp::Lyp
        .linearize(&density(x), &density([0.0, 0.0, 0.0, 0.0, 1.0]))
        .unwrap()
        .change
        .v_rho_beta;
    for relative_step in [f64::EPSILON.powf(0.2), 0.01] {
        let h = relative_step * x[4];
        let samples = [-2.0, -1.0, 1.0, 2.0].map(|s| {
            let mut displaced = x;
            displaced[4] += s * h;
            b3lyp::Lyp.evaluate(&density(displaced)).v_rho_beta
        });
        let numeric = (8.0 * (samples[2] - samples[1]) - (samples[3] - samples[0])) / (12.0 * h);
        close(
            analytic,
            numeric,
            2e-6,
            2e-9,
            "resolved minority-gradient oracle",
        );
    }
}

fn functionals() -> Vec<Box<dyn Functional>> {
    vec![
        Box::new(lda::Slater),
        Box::new(lda::VwnCorrelation),
        Box::new(lda::Pw92Correlation),
        Box::new(lda::Svwn),
        Box::new(b3lyp::B88Gradient),
        Box::new(b3lyp::B88),
        Box::new(b3lyp::Lyp),
        Box::new(b3lyp::B3lyp),
        Box::new(pbe::PbeExchange),
        Box::new(pbe::PbeCorrelation),
        Box::new(pbe::Pbe),
        Box::new(pbe::Pbe0),
        Box::new(pbe::PbeExchangeGradient),
        Box::new(pbe::PbeExchangeVwn),
    ]
}

fn probes() -> Vec<Density> {
    let mut points = Vec::new();
    for total in [1e-13_f64, 1e-11, 1e-8, 0.01, 0.3, 2.0, 40.0] {
        for zeta in [0.0, 0.4, 0.95, 1.0] {
            for g in [0.0, 0.01, 1.0, 50.0] {
                let a = total * 0.5 * (1.0 + zeta);
                let b = total * 0.5 * (1.0 - zeta);
                points.push(Density {
                    rho_alpha: a,
                    rho_beta: b,
                    sigma_aa: g * a * a,
                    sigma_ab: 0.3 * g * a * b,
                    sigma_bb: g * b * b,
                });
            }
        }
    }
    points
}
