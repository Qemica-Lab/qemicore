use super::*;
use qemicore_tensor::{dual::HyperDual, quadrature::gauss_legendre};
use std::f64::consts::PI;

fn powers() -> Vec<[usize; 3]> {
    (0..=4)
        .flat_map(|x| (0..=4 - x).flat_map(move |y| (0..=4 - x - y).map(move |z| [x, y, z])))
        .collect()
}

// Independent real-space angular quadrature, including explicit derivatives
// of the Gaussian integrand rather than differentiating the tested recurrence.
fn quadrature(a: f64, r: f64, d: [f64; 3], u: [f64; 3], v: [f64; 3]) -> [[f64; 125]; 4] {
    let (nodes, weights) = gauss_legendre(160);
    let mut result = [[0.; 125]; 4];
    let powers = powers();
    let uv: f64 = u.iter().zip(v).map(|(a, b)| a * b).sum();
    for (&z, &weight) in nodes.iter().zip(&weights) {
        for azimuth in 0..320 {
            let phi = 2. * PI * f64::from(azimuth) / 320.;
            let xy = (1. - z * z).sqrt();
            let omega = [xy * phi.cos(), xy * phi.sin(), z];
            let q: [f64; 3] = std::array::from_fn(|i| d[i] + r * omega[i]);
            let qu: f64 = q.iter().zip(u).map(|(a, b)| a * b).sum();
            let qv: f64 = q.iter().zip(v).map(|(a, b)| a * b).sum();
            let g = (-a * q.iter().map(|x| x * x).sum::<f64>()).exp();
            let channels = [
                g,
                -2. * a * qu * g,
                -2. * a * qv * g,
                (4. * a * a * qu * qv - 2. * a * uv) * g,
            ];
            let monomials: [[f64; 5]; 3] = omega.map(|x| [1., x, x * x, x * x * x, x * x * x * x]);
            for &p in &powers {
                let factor = weight
                    * (2. * PI / 320.)
                    * monomials[0][p[0]]
                    * monomials[1][p[1]]
                    * monomials[2][p[2]];
                for (out, channel) in result.iter_mut().zip(channels) {
                    out[index(p)] += factor * channel;
                }
            }
        }
    }
    result
}

fn close(got: f64, expected: f64, tolerance: f64) {
    assert!(
        (got - expected).abs() <= tolerance,
        "{got:e} != {expected:e}, tolerance {tolerance:e}"
    );
}

#[test]
fn centred_closed_moments_and_zero_radius_have_exact_parity() {
    for (a, r, d) in [(0.7, 1.3, [0.; 3]), (1.2, 0., [0.2, -0.3, 0.5])] {
        let moments = gaussian_moments(&Ctx::new(), a, r, d).unwrap();
        let base = 4. * PI * (-a * (r * r + d.iter().map(|x| x * x).sum::<f64>())).exp();
        for p in powers() {
            let expected = if p.iter().any(|n| n % 2 != 0) {
                0.
            } else {
                let numerator = p
                    .iter()
                    .map(|&n| (1..n).step_by(2).product::<usize>())
                    .product::<usize>();
                let denominator = (1..=p.iter().sum::<usize>() + 1)
                    .step_by(2)
                    .product::<usize>();
                base * f64::from(u32::try_from(numerator).unwrap())
                    / f64::from(u32::try_from(denominator).unwrap())
            };
            close(moments.moment(p).unwrap(), expected, 2e-15 * base);
            if expected == 0. {
                close(moments.moment(p).unwrap(), 0., 0.);
            }
        }
    }
}

#[test]
fn all_cartesian_moments_match_independent_angular_integration_across_branches() {
    for (a, r, d) in [
        (0.7, 0.8, [0.3, -0.4, 0.2]),
        (1., 2., [0., 0., 2. - 1e-8]),
        (1., 2., [0., 0., 2. + 1e-8]),
        (2., 2.5, [1.5, -1.2, 1.6]),
        (20., 2., [0., 0., 2.]),
    ] {
        let oracle = quadrature(a, r, d, [0.; 3], [0.; 3]);
        let moments = gaussian_moments(&Ctx::new(), a, r, d).unwrap();
        for p in powers() {
            close(
                moments.moment(p).unwrap(),
                oracle[0][index(p)],
                3e-12 * oracle[0][0],
            );
        }
    }
}

#[test]
fn mixed_geometry_derivatives_survive_coincidence_and_the_evaluation_switch() {
    let u = [0.3, -0.4, 0.2];
    let v = [-0.1, 0.7, 0.5];
    for (a, r, d) in [
        (0.7, 1.2, [0.; 3]),
        (1., 2., [0., 0., 2. - 1e-8]),
        (1., 2., [0., 0., 2. + 1e-8]),
        (2., 2.5, [1.5, -1.2, 1.6]),
    ] {
        let oracle = quadrature(a, r, d, u, v);
        let plain = gaussian_moments(&Ctx::new(), a, r, d).unwrap();
        let seeded = std::array::from_fn(|i| HyperDual::directions(d[i], u[i], v[i]));
        let moments = gaussian_moments(&Ctx::new(), a, r, seeded).unwrap();
        for p in powers() {
            let got = moments.moment(p).unwrap();
            assert_eq!(
                got.value.value.to_bits(),
                plain.moment(p).unwrap().to_bits()
            );
            for (actual, expected) in [
                got.value.value,
                got.value.derivative,
                got.derivative.value,
                got.derivative.derivative,
            ]
            .into_iter()
            .zip(&oracle)
            {
                close(actual, expected[index(p)], 2e-11 * oracle[0][0].max(1.));
            }
        }
    }
}

#[test]
fn distant_tight_shells_do_not_form_growing_exponentials() {
    for (a, r, distance) in [(1e4, 10., 10.), (1000., 7.1, 7.), (1., 1000., 1000.)] {
        let moments = gaussian_moments(&Ctx::new(), a, r, [0., 0., distance]).unwrap();
        let expected = PI / (a * r * distance)
            * ((-a * (r - distance).powi(2)).exp() - (-a * (r + distance).powi(2)).exp());
        let zero = moments.moment([0; 3]).unwrap();
        assert!(zero > 0.);
        close(zero, expected, 5e-13 * expected);
        let trace: f64 = [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
            .map(|p| moments.moment(p).unwrap())
            .iter()
            .sum();
        close(trace, zero, 2e-14 * zero);
        for p in powers() {
            let value = moments.moment(p).unwrap();
            assert!(value.is_finite() && value.abs() <= zero * (1. + 1e-14));
        }
    }
}

fn contracted(m: &Moments<f64>, u: [f64; 3], rank: u32) -> f64 {
    let mut result = 0.;
    for mut code in 0..3_usize.pow(rank) {
        let mut p = [0; 3];
        let mut coefficient = 1.;
        for _ in 0..rank {
            let axis = code % 3;
            code /= 3;
            p[axis] += 1;
            coefficient *= u[axis];
        }
        result += coefficient * m.moment(p).unwrap();
    }
    result
}

#[test]
fn rotations_and_inversion_transform_every_tensor_rank() {
    let rotate = |[x, y, z]: [f64; 3]| [0.6 * x - 0.8 * y, 0.8 * x + 0.6 * y, z];
    for d in [[0.3, -0.4, 0.5], [3., -2., 1.]] {
        let ctx = Ctx::new();
        let m = gaussian_moments(&ctx, 0.7, 2., d).unwrap();
        let rotated = gaussian_moments(&ctx, 0.7, 2., rotate(d)).unwrap();
        let inverted = gaussian_moments(&ctx, 0.7, 2., d.map(|x| -x)).unwrap();
        for u in [[1., 0., 0.], [0.2, 0.7, -0.3], [-0.4, 0.1, 0.8]] {
            for rank in 0..=4 {
                close(
                    contracted(&rotated, rotate(u), rank),
                    contracted(&m, u, rank),
                    2e-13 * m.moment([0; 3]).unwrap(),
                );
            }
        }
        for p in powers() {
            let sign = if p.iter().sum::<usize>() % 2 == 0 {
                1.
            } else {
                -1.
            };
            close(inverted.moment(p).unwrap(), sign * m.moment(p).unwrap(), 0.);
        }
    }
}

#[test]
fn invalid_inputs_nonfinite_nested_channels_overflow_and_cancellation_are_refused() {
    let ctx = Ctx::new().with_memory_limit(0);
    let moments = gaussian_moments(&ctx, 1., 1., [0.; 3]).unwrap();
    assert!(moments.moment([usize::MAX, 0, 0]).is_err());
    assert!(moments.moment([2, 2, 1]).is_err());
    for (a, r, d) in [
        (0., 1., [0.; 3]),
        (f64::NAN, 1., [0.; 3]),
        (1., -1., [0.; 3]),
        (1., f64::INFINITY, [0.; 3]),
        (1., 1., [f64::NAN, 0., 0.]),
    ] {
        assert!(matches!(
            gaussian_moments(&ctx, a, r, d),
            Err(QError::InvalidInput { .. })
        ));
    }
    for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for channel in 0..4 {
            let mut d = [HyperDual::directions(0., 0., 0.); 3];
            match channel {
                0 => d[0].value.value = poison,
                1 => d[0].value.derivative = poison,
                2 => d[0].derivative.value = poison,
                _ => d[0].derivative.derivative = poison,
            }
            assert!(matches!(
                gaussian_moments(&ctx, 1., 1., d),
                Err(QError::InvalidInput { .. })
            ));
        }
    }
    assert!(matches!(
        gaussian_moments(&ctx, 1., 1e200, [1.; 3]),
        Err(QError::Numeric { .. })
    ));
    assert_eq!(ctx.memory().used(), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        gaussian_moments(&ctx, 1., 1., [0.; 3]).unwrap_err().code(),
        "CANCELLED"
    );
}

#[test]
fn worker_counts_preserve_all_moment_bits() {
    let mut previous = None;
    for threads in [1, 2, 8] {
        let got: Vec<_> = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let m = gaussian_moments(&Ctx::new(), 2., 2.5, [1.5, -1.2, 1.6]).unwrap();
                powers()
                    .into_iter()
                    .map(|p| m.moment(p).unwrap().to_bits())
                    .collect()
            });
        if let Some(expected) = &previous {
            assert_eq!(&got, expected);
        }
        previous = Some(got);
    }
}

fn reconstructed<R: Real>(shifted: &ProjectionMoments<R>, powers: [usize; 3]) -> R {
    // Expand raw Omega factors one at a time, independently of the projection's
    // low-degree harmonic polynomial helper.
    let mut axes = [0; 4];
    axes[powers[0]..powers[0] + powers[1]].fill(1);
    let rank: usize = powers.iter().sum();
    axes[powers[0] + powers[1]..rank].fill(2);
    let mut value = R::ZERO;
    for mask in 0..1 << rank {
        let mut moment = [0; 3];
        let mut factor = R::ONE;
        for (bit, &axis) in axes.iter().enumerate().take(rank) {
            if mask & (1 << bit) == 0 {
                factor *= shifted.origin[axis];
            } else {
                moment[axis] += 1;
            }
        }
        value += factor * shifted.moments.moment(moment).unwrap();
    }
    value
}

#[test]
fn shifted_tensors_reconstruct_raw_moments_and_mixed_derivatives() {
    for (a, r, d) in [
        (0.7, 1.2, [0.; 3]),
        (1., 2., [0., 0., 2. - 1e-8]),
        (1., 2., [0., 0., 2. + 1e-8]),
        (2., 2.5, [1.5, -1.2, 1.6]),
        (1e4, 10., [1e-9, -2e-9, 10.]),
    ] {
        let u = [0.3, -0.4, 0.2];
        let v = [-0.1, 0.7, 0.5];
        let seeded = std::array::from_fn(|i| HyperDual::directions(d[i], u[i], v[i]));
        let ctx = Ctx::new().with_memory_limit(0);
        let shifted = projection_moments(&ctx, a, r, seeded).unwrap();
        let plain = projection_moments(&ctx, a, r, d).unwrap();
        let raw = gaussian_moments(&ctx, a, r, seeded).unwrap();
        for (axis, omega) in [0.6, 0., 0.8].into_iter().enumerate() {
            let got = shifted.ao_offset[axis]
                + HyperDual::from_f64(r) * (HyperDual::from_f64(omega) - shifted.origin[axis]);
            let expected = seeded[axis] + HyperDual::from_f64(r * omega);
            for (x, y) in [
                (got.value.value, expected.value.value),
                (got.value.derivative, expected.value.derivative),
                (got.derivative.value, expected.derivative.value),
                (got.derivative.derivative, expected.derivative.derivative),
            ] {
                close(x, y, 2e-13 * y.abs().max(1.));
            }
        }
        let scale = raw.moment([0; 3]).unwrap().value.value;
        for p in powers() {
            assert_eq!(
                shifted.moments.moment(p).unwrap().value.value.to_bits(),
                plain.moments.moment(p).unwrap().to_bits()
            );
            let got = reconstructed(&shifted, p);
            let expected = raw.moment(p).unwrap();
            for (x, y) in [
                (got.value.value, expected.value.value),
                (got.value.derivative, expected.value.derivative),
                (got.derivative.value, expected.derivative.value),
                (got.derivative.derivative, expected.derivative.derivative),
            ] {
                close(x, y, 2e-11 * scale.max(y.abs()));
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
}

/// The scalar one level above the certificates: a third derivative.
type Third = qemicore_tensor::dual::Dual<HyperDual>;

/// Independent reference for the small-argument factors, by the Poisson
/// integral `i_m(z)/z^m = 1/(2^m m!) ∫₀¹ (1 − t²)^m cosh(z t) dt` at `z = √s`,
/// for `m = 0..=top`. Every term is positive, so it is as good at `s = 0` as
/// anywhere, and it shares nothing with the power series under test. The
/// `k`-th derivative in `s` of entry `n` is entry `n + k` over `2^k`.
fn poisson_factors(top: usize, s: f64) -> Vec<f64> {
    let (nodes, weights) = gauss_legendre(32);
    let z = s.sqrt();
    let mut sums = vec![0.0_f64; top + 1];
    for panel in 0..8 {
        for (node, weight) in nodes.iter().zip(&weights) {
            let t = (f64::from(panel) + 0.5 * (node + 1.)) / 8.;
            let mut term = weight / 16. * (z * t).cosh();
            for (m, sum) in sums.iter_mut().enumerate() {
                if m > 0 {
                    term *= (1. - t * t) / (2. * m as f64);
                }
                *sum += term;
            }
        }
    }
    sums
}

/// Independent reference for the large-argument factors: the `order`-th
/// derivative in `z` of `exp(−z) i_n(z)`, by differentiating the same Poisson
/// integral under the integral sign with `u = 1 − t` and panels of width
/// `4/z`, which resolve the endpoint layer at any `z`.
fn scaled_reference(n: usize, order: usize, z: f64) -> f64 {
    let (nodes, weights) = gauss_legendre(32);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let panels = (z / 4.).ceil().max(1.) as usize;
    let mut total = 0.;
    let mut binomial = 1.;
    let mut falling = 1.;
    for j in 0..=order.min(n) {
        if j > 0 {
            binomial *= (order - j + 1) as f64 / j as f64;
            falling *= (n - j + 1) as f64;
        }
        let power = i32::try_from(order - j).unwrap();
        let mut integral = 0.;
        for panel in 0..panels {
            for (node, weight) in nodes.iter().zip(&weights) {
                let u = (panel as f64 + 0.5 * (node + 1.)) / panels as f64;
                integral += weight / (2. * panels as f64)
                    * (u * (2. - u)).powi(i32::try_from(n).unwrap())
                    * ((-u).powi(power) * (-z * u).exp()
                        + (u - 2.).powi(power) * (-z * (2. - u)).exp());
            }
        }
        total += binomial * falling * z.powi(i32::try_from(n - j).unwrap()) * integral;
    }
    let factorial: f64 = (1..=n).map(|i| i as f64).product();
    total / (2_f64.powi(i32::try_from(n).unwrap() + 1) * factorial)
}

/// `|d^k/dz^k exp(−z) i_n(z)| ≤ k!/(2 z^{k+1})`, from the Legendre form
/// `½ ∫ exp(−z(1 − t)) P_n(t) dt` with `|P_n| ≤ 1`. It is also the size of the
/// leading term, so it is the scale the certificate is stated in: unlike the
/// derivative itself it has no zero inside the domain.
fn scaled_scale(order: u32, z: f64) -> f64 {
    let factorial: f64 = (1..=order).map(f64::from).product();
    factorial / (2. * z.powi(i32::try_from(order).unwrap() + 1))
}

fn third(x: f64) -> Third {
    Third {
        value: HyperDual::directions(x, 1., 1.),
        derivative: HyperDual::from_f64(1.),
    }
}

/// The `order`-th derivative of all five factors, at orders zero to three.
fn factor_derivative<F>(order: u32, x: f64) -> [f64; 5]
where
    F: Factors,
{
    use qemicore_tensor::dual::Dual;
    match order {
        0 => F::eval(x),
        1 => F::eval(Dual::variable(x)).map(|v| v.derivative),
        2 => F::eval(HyperDual::directions(x, 1., 1.)).map(|v| v.derivative.derivative),
        _ => F::eval(third(x)).map(|v| v.derivative.derivative.derivative),
    }
}

trait Factors {
    fn eval<R: Real>(x: R) -> [R; 5];
}

struct Series;
impl Factors for Series {
    fn eval<R: Real>(x: R) -> [R; 5] {
        series(x)
    }
}

struct Scaled;
impl Factors for Scaled {
    fn eval<R: Real>(x: R) -> [R; 5] {
        scaled_spherical(x)
    }
}

#[test]
fn small_argument_factors_match_the_poisson_integral_at_every_certified_order() {
    assert_eq!(SERIES_CERTIFICATE.order(), 2);
    let points = [0., 1e-12, 1e-9, 1e-6, 1e-3, 63.999_999, 64.]
        .into_iter()
        .chain((0..400).map(|i| 0.1601 * f64::from(i) + 0.01));
    for s in points {
        let reference = poisson_factors(6, s);
        // Order zero is the value, held to the first-order figure so the
        // difference test below may lean on it.
        for order in 0..=2_u32 {
            let got = factor_derivative::<Series>(order, s);
            for n in 0..5 {
                let want = reference[n + order as usize] / f64::from(1_u32 << order);
                assert!(
                    (got[n] - want).abs() <= SERIES_CERTIFICATE.tolerance(order.max(1)) * want,
                    "order {order} of factor {n} at s={s}: {} != {want}",
                    got[n]
                );
            }
        }
    }
}

#[test]
fn large_argument_factors_match_the_differentiated_integral_at_every_certified_order() {
    assert_eq!(SCALED_SPHERICAL_CERTIFICATE.order(), 2);
    let points = [8.000_001, 8.5, 10., 14., 20., 33., 77., 150., 400., 600.]
        .into_iter()
        .chain((0..200).map(|i| 8. + 0.2503 * f64::from(i)));
    for z in points {
        for order in 0..=2_u32 {
            let got = factor_derivative::<Scaled>(order, z);
            let allowed =
                SCALED_SPHERICAL_CERTIFICATE.tolerance(order.max(1)) * scaled_scale(order, z);
            for (n, got) in got.into_iter().enumerate() {
                let want = scaled_reference(n, order as usize, z);
                assert!(
                    (got - want).abs() <= allowed,
                    "order {order} of factor {n} at z={z}: {got} != {want}"
                );
            }
        }
    }
}

/// Each certified order against a central difference of the order below it.
/// The small-argument factors and all their derivatives are positive and
/// increasing, so on the stencil they are bounded by the independent
/// reference at its right end; the large-argument ones by `scaled_scale` at
/// its left end. Truncation is `h²/6` of the bound two orders up, and each
/// lower-order sample carries at most its certified error, divided by `h`.
#[test]
fn factors_match_a_finite_difference_of_the_next_lower_order() {
    for order in 1..=2_u32 {
        let k = order as usize;
        for s in [0.01, 0.5, 3., 17., 41., 63.9] {
            let h = 1e-3;
            let right = poisson_factors(8, s + h);
            let got = factor_derivative::<Series>(order, s);
            let plus = factor_derivative::<Series>(order - 1, s + h);
            let minus = factor_derivative::<Series>(order - 1, s - h);
            for n in 0..5 {
                let bound = right[n + k + 2] / f64::from(1_u32 << (order + 2));
                let lower = SERIES_CERTIFICATE.tolerance((order - 1).max(1)) * right[n + k - 1]
                    / f64::from(1_u32 << (order - 1));
                let allowed = h * h * bound / 6. + lower / h;
                assert!(allowed < 1e-5 * got[n], "the step leaves a vacuous test");
                let want = (plus[n] - minus[n]) / (2. * h);
                assert!(
                    (got[n] - want).abs() <= allowed,
                    "order {order} of factor {n} at s={s}: {} != {want} ({allowed:e})",
                    got[n]
                );
            }
        }
        for z in [8.1, 9.7, 14., 20., 33., 77., 150., 400.] {
            let h = 1e-3 * z;
            let got = factor_derivative::<Scaled>(order, z);
            let plus = factor_derivative::<Scaled>(order - 1, z + h);
            let minus = factor_derivative::<Scaled>(order - 1, z - h);
            let lower = SCALED_SPHERICAL_CERTIFICATE.tolerance((order - 1).max(1))
                * scaled_scale(order - 1, z - h);
            let allowed = h * h * scaled_scale(order + 2, z - h) / 6. + lower / h;
            assert!(
                allowed < 1e-5 * scaled_scale(order, z),
                "the step leaves a vacuous test"
            );
            for n in 0..5 {
                let want = (plus[n] - minus[n]) / (2. * h);
                assert!(
                    (got[n] - want).abs() <= allowed,
                    "order {order} of factor {n} at z={z}: {} != {want} ({allowed:e})",
                    got[n]
                );
            }
        }
    }
}

#[test]
fn moments_refuse_the_first_uncertified_order_on_both_branches() {
    let ctx = Ctx::new();
    // Coincident, small-argument and large-argument geometry: the refusal is
    // decided by the scalar, before any of it is looked at.
    for (a, r, d) in [
        (0.7, 1.2, [0.; 3]),
        (1., 2., [0.3, -0.2, 0.4]),
        (2., 2.5, [1.5, -1.2, 1.6]),
    ] {
        gaussian_moments(&ctx, a, r, d.map(|x| HyperDual::directions(x, 1., 0.))).unwrap();
        for refused in [
            gaussian_moments(&ctx, a, r, d.map(third)).unwrap_err(),
            projection_moments(&ctx, a, r, d.map(third))
                .err()
                .expect("the shifted moments are built on the raw ones"),
        ] {
            assert_eq!(refused.code(), "UNSUPPORTED");
            let text = refused.to_string();
            assert!(text.contains("analytic_angular::series"), "{text}");
            assert!(text.contains("through derivative order 2"), "{text}");
        }
    }
    // A cancelled or malformed request at an uncertified order is still the
    // order's refusal.
    assert_eq!(
        gaussian_moments(&ctx, -1., 1., [third(0.); 3])
            .unwrap_err()
            .code(),
        "UNSUPPORTED"
    );
}
