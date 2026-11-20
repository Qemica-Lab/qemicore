//! Nested native dual arithmetic, without finite-difference runtime machinery.
use qemicore_tensor::{
    dual::{Dual, HyperDual, Real},
    reduce::{dot_real, sum_real},
    scalar::Scalar,
};

fn near(a: f64, b: f64, tolerance: f64) {
    assert!(
        (a - b).abs() <= tolerance,
        "{a} != {b}, tolerance {tolerance}"
    );
}
fn bits(x: HyperDual) -> [u64; 4] {
    [
        x.value.value,
        x.value.derivative,
        x.derivative.value,
        x.derivative.derivative,
    ]
    .map(f64::to_bits)
}
fn polynomial<T: Real>(x: T, y: T) -> T {
    x.powi(2) * y.powi(3) + x / y
}

#[test]
fn independent_directions_and_curved_input_maps_obey_the_mixed_chain_rule() {
    let (x, y) = (1.3_f64, 0.9_f64);
    let u = [0.7, -0.2];
    let v = [-0.4, 0.9];
    let gradient = [
        2. * x * y.powi(3) + 1. / y,
        3. * x * x * y * y - x / (y * y),
    ];
    let hessian = [
        [2. * y.powi(3), 6. * x * y * y - 1. / (y * y)],
        [
            6. * x * y * y - 1. / (y * y),
            6. * x * x * y + 2. * x / y.powi(3),
        ],
    ];
    for curvature in [[0., 0.], [0.3, -0.8]] {
        let mut a = HyperDual::directions(x, u[0], v[0]);
        let mut b = HyperDual::directions(y, u[1], v[1]);
        a.derivative.derivative = curvature[0];
        b.derivative.derivative = curvature[1];
        let result = polynomial(a, b);
        assert_eq!(result.value.value.to_bits(), polynomial(x, y).to_bits());
        near(
            result.value.derivative,
            gradient[0] * u[0] + gradient[1] * u[1],
            1e-13,
        );
        near(
            result.derivative.value,
            gradient[0] * v[0] + gradient[1] * v[1],
            1e-13,
        );
        let expected = u[0] * (hessian[0][0] * v[0] + hessian[0][1] * v[1])
            + u[1] * (hessian[1][0] * v[0] + hessian[1][1] * v[1])
            + gradient[0] * curvature[0]
            + gradient[1] * curvature[1];
        near(result.derivative.derivative, expected, 1e-13);
    }
}

#[test]
fn elementary_second_derivatives_match_closed_forms_and_keep_value_bits() {
    for x in [0.4_f64, 1.3, 2.1] {
        let evaluate = |kind, x: HyperDual| match kind {
            0 => x.exp(),
            1 => x.ln(),
            2 => x.sqrt(),
            3 => x.sin_cos().0,
            4 => x.sin_cos().1,
            5 => x.powi(3),
            6 => x.powf(1.7),
            7 => HyperDual::ONE / x,
            _ => x.abs(),
        };
        let values = [
            x.exp(),
            x.ln(),
            x.sqrt(),
            x.sin_cos().0,
            x.sin_cos().1,
            x.powi(3),
            x.powf(1.7),
            1. / x,
            x.abs(),
        ];
        let seconds = [
            x.exp(),
            -1. / (x * x),
            -0.25 / (x * x.sqrt()),
            -x.sin(),
            -x.cos(),
            6. * x,
            1.7 * 0.7 * x.powf(-0.3),
            2. / x.powi(3),
            0.,
        ];
        for kind in 0..values.len() {
            let result = evaluate(kind, HyperDual::directions(x, 1., 1.));
            assert_eq!(result.value.value.to_bits(), values[kind].to_bits());
            near(result.derivative.derivative, seconds[kind], 2e-13);
        }
    }
}

#[test]
fn nesting_beyond_two_levels_propagates_third_and_fourth_derivatives() {
    let x = Dual::variable(HyperDual::directions(1.25, 1., 1.));
    let third = x.powi(4);
    near(third.derivative.derivative.derivative, 30., 0.);
    let fourth = Dual::variable(x).powi(4);
    near(fourth.derivative.derivative.derivative.derivative, 24., 0.);
    assert_eq!(<Dual as Scalar>::SIZE, 16);
    assert_eq!(HyperDual::SIZE, 32);
    assert_eq!(<Dual<HyperDual> as Scalar>::SIZE, 64);
}

#[test]
fn zero_powers_minimum_integer_and_branch_conventions_are_explicit() {
    let x = HyperDual::directions(0., 1., 1.);
    assert_eq!(bits(x.powi(0)), bits(HyperDual::ONE));
    assert_eq!(bits(x.powf(0.)), bits(HyperDual::ONE));
    near(x.powf(2.).derivative.derivative, 2., 0.);
    let x = HyperDual::directions(1., 1., 1.);
    let power = x.powi(i32::MIN);
    let n = f64::from(i32::MIN);
    near(
        power.derivative.derivative,
        n * (n - 1.),
        2e-15 * (n * (n - 1.)).abs(),
    );
    let a = HyperDual::directions(2., -10., 30.);
    let b = HyperDual::directions(2., 20., -40.);
    assert_eq!(bits(a.max(b)), bits(a));
    assert_eq!(bits(a.min(b)), bits(a));
    assert!(HyperDual::directions(1., 1e6, 1e6) < a);
    // At the abs kink this is the existing symmetric-zero convention, not
    // a claim that a classical derivative exists there.
    near(
        HyperDual::directions(0., 1., 1.)
            .abs()
            .derivative
            .derivative,
        0.,
        0.,
    );
}

#[test]
fn fused_values_and_fixed_reductions_keep_all_channels_reproducible() {
    let e = 2.0_f64.powi(-27);
    let a = HyperDual::directions(1. + e, 1., 0.);
    let b = HyperDual::directions(1. - e, 0., 1.);
    let fused = a.mul_add(b, HyperDual::from_f64(-1.));
    assert_eq!(
        fused.value.value.to_bits(),
        (1. + e).mul_add(1. - e, -1.).to_bits()
    );
    near(fused.derivative.derivative, 1., 0.);
    let values: Vec<_> = (0..2051)
        .map(|i| {
            let x = f64::from(i % 19) / 11.;
            polynomial(
                HyperDual::directions(x, 0.7, -0.3),
                HyperDual::directions(1.2, -0.2, 0.4),
            )
        })
        .collect();
    let reverse: Vec<_> = values.iter().copied().rev().collect();
    let expected = [bits(sum_real(&values)), bits(dot_real(&values, &reverse))];
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let result = pool.install(|| [bits(sum_real(&values)), bits(dot_real(&values, &reverse))]);
        assert_eq!(result, expected);
    }
    for (channel, &expected_bits) in expected[0].iter().enumerate() {
        let coefficients: Vec<_> = values
            .iter()
            .map(|x| match channel {
                0 => x.value.value,
                1 => x.value.derivative,
                2 => x.derivative.value,
                _ => x.derivative.derivative,
            })
            .collect();
        assert_eq!(sum_real(&coefficients).to_bits(), expected_bits);
    }
}
