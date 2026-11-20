//! Independent derivatives and legacy bits for scalar-generic orbital rotations.
use qemicore_tensor::{
    dense::Matrix,
    dual::{Dual, HyperDual, Real},
    linalg::expm_skew,
    scalar::Scalar,
};

fn channels(v: HyperDual) -> [f64; 4] {
    [
        v.value.value,
        v.value.derivative,
        v.derivative.value,
        v.derivative.derivative,
    ]
}

fn seed(value: f64, x: f64, y: f64, xy: f64) -> HyperDual {
    let mut v = HyperDual::directions(value, x, y);
    v.derivative.derivative = xy;
    v
}

fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol * (1. + b.abs()), "{a} != {b}");
}

fn skew<T: Real>(v: [T; 3]) -> Matrix<T> {
    let [x, y, z] = v;
    Matrix::from_col_major(3, 3, vec![T::ZERO, z, -y, -z, T::ZERO, x, y, -x, T::ZERO]).unwrap()
}

#[test]
fn plane_rotations_match_closed_form_first_and_mixed_derivatives() {
    let boundary = 0.5 / 2_f64.sqrt();
    for angle in [
        0.,
        1e-14,
        -0.2,
        boundary * (1. - 1e-8),
        boundary * (1. + 1e-8),
        0.7,
        10.,
        100.,
    ] {
        let t = seed(angle, 2., -0.7, 0.3);
        let k =
            Matrix::from_col_major(2, 2, vec![HyperDual::ZERO, t, -t, HyperDual::ZERO]).unwrap();
        let actual = expm_skew(&k).unwrap();
        let (s, c) = angle.sin_cos();
        let sin = [s, 2. * c, -0.7 * c, 0.3 * c + 1.4 * s];
        let cos = [c, -2. * s, 0.7 * s, -0.3 * s + 1.4 * c];
        for (&got, want) in actual
            .as_slice()
            .iter()
            .zip([cos, sin, sin.map(|x| -x), cos])
        {
            for (a, b) in channels(got).into_iter().zip(want) {
                near(a, b, 2e-12);
            }
        }
    }
}

#[test]
fn zero_generator_keeps_noncommuting_mixed_products() {
    let x = skew([1., 2., -1.]);
    let y = skew([-0.5, 1., 3.]);
    let z = skew([0.1, -0.2, 0.3]);
    let k = Matrix::from_col_major(
        3,
        3,
        (0..9)
            .map(|i| seed(0., x.as_slice()[i], y.as_slice()[i], z.as_slice()[i]))
            .collect(),
    )
    .unwrap();
    let actual = expm_skew(&k).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            // d_xy exp(K) at K=0 is Z + (XY + YX)/2, not XY alone.
            let mut mixed = z.get(i, j);
            for p in 0..3 {
                mixed += 0.5 * (x.get(i, p) * y.get(p, j) + y.get(i, p) * x.get(p, j));
            }
            let expected = [f64::from(u8::from(i == j)), x.get(i, j), y.get(i, j), mixed];
            for (a, b) in channels(actual.get(i, j)).into_iter().zip(expected) {
                near(a, b, 2e-14);
            }
        }
    }
}

#[test]
fn noncommuting_rotations_match_rodrigues_and_two_step_differences() {
    let v = [
        seed(0.3, 1., -0.2, 0.1),
        seed(-0.8, 0.4, 0.7, -0.3),
        seed(0.6, -0.5, 0.9, 0.2),
    ];
    let k = skew(v);
    let actual = expm_skew(&k).unwrap();
    let q = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    let theta = q.sqrt();
    let (s, c) = theta.sin_cos();
    for i in 0..3 {
        for j in 0..3 {
            let expected = c * HyperDual::from_f64(f64::from(u8::from(i == j)))
                + (HyperDual::ONE - c) * v[i] * v[j] / q
                + s / theta * k.get(i, j);
            for (a, b) in channels(actual.get(i, j))
                .into_iter()
                .zip(channels(expected))
            {
                near(a, b, 2e-12);
            }
        }
    }
    for h in [1e-4, 5e-5] {
        let displaced = |t: f64| {
            expm_skew(&skew(v.map(|a| {
                let [base, x, y, xy] = channels(a);
                Dual {
                    value: base + t * y,
                    derivative: x + t * xy,
                }
            })))
            .unwrap()
        };
        let plus = displaced(h);
        let minus = displaced(-h);
        for ((a, p), m) in actual
            .as_slice()
            .iter()
            .zip(plus.as_slice())
            .zip(minus.as_slice())
        {
            near(
                a.derivative.derivative,
                (p.derivative - m.derivative) / (2. * h),
                2e-8,
            );
        }
    }
    let gram = actual.transpose().matmul(&actual).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let expected = [f64::from(u8::from(i == j)), 0., 0., 0.];
            for (a, b) in channels(gram.get(i, j)).into_iter().zip(expected) {
                near(a, b, 2e-12);
            }
        }
    }
}

// Literal column-major f64 reference for the pre-port 18-term algorithm.
// Deliberately does not call Matrix arithmetic or the reduction entry points.
fn legacy(k: &[f64], n: usize) -> Vec<f64> {
    let product = |a: &[f64], b: &[f64]| {
        let mut out = vec![0.; n * n];
        for j in 0..n {
            for i in 0..n {
                for p in 0..n {
                    out[i + j * n] += a[i + p * n] * b[p + j * n];
                }
            }
        }
        out
    };
    let mut norm = k.iter().fold(0_f64, |sum, v| sum + v * v).sqrt();
    let mut squares = 0_i32;
    while norm > 0.5 && squares < 64 {
        norm *= 0.5;
        squares += 1;
    }
    let a: Vec<_> = k.iter().map(|v| v * 2_f64.powi(-squares)).collect();
    let mut result = vec![0.; n * n];
    for i in 0..n {
        result[i + i * n] = 1.;
    }
    let mut term = result.clone();
    for m in 1..=18 {
        term = product(&term, &a)
            .into_iter()
            .map(|v| v * (1. / f64::from(m)))
            .collect();
        for (r, t) in result.iter_mut().zip(&term) {
            *r += 1. * t;
        }
    }
    for _ in 0..squares {
        result = product(&result, &result);
    }
    result
}

#[test]
fn supported_f64_bits_and_all_dual_channels_are_worker_independent() {
    for magnitude in [0., 1e-10, 0.3, 1., 10., 100.] {
        let input = skew([
            seed(magnitude, 0.2, 0.1, 0.3),
            seed(-0.7 * magnitude, 0.4, -0.6, 0.8),
            seed(0.5 * magnitude, -0.9, 0.2, -0.4),
        ]);
        let plain =
            Matrix::from_col_major(3, 3, input.as_slice().iter().map(|x| x.value()).collect())
                .unwrap();
        let expected: Vec<_> = legacy(plain.as_slice(), 3)
            .into_iter()
            .map(f64::to_bits)
            .collect();
        let mut reference = None;
        for workers in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let (value, dual) =
                pool.install(|| (expm_skew(&plain).unwrap(), expm_skew(&input).unwrap()));
            assert_eq!(
                value
                    .as_slice()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                expected
            );
            assert_eq!(
                dual.as_slice()
                    .iter()
                    .map(|v| v.value().to_bits())
                    .collect::<Vec<_>>(),
                expected
            );
            let bits: Vec<_> = dual
                .as_slice()
                .iter()
                .flat_map(|&v| channels(v).map(f64::to_bits))
                .collect();
            if let Some(previous) = &reference {
                assert_eq!(&bits, previous);
            } else {
                reference = Some(bits);
            }
        }
    }
}

#[test]
fn tiled_norm_rotations_keep_all_channels_at_every_worker_count() {
    // 34^2 entries cross the fixed reduction tile used to select scaling.
    let n = 34;
    let angle = 0.5 / 34_f64.sqrt();
    let mut input = Matrix::zeros(n, n);
    for i in (0..n).step_by(2) {
        let t = seed(angle, 0.7, -0.3, 0.2);
        input.set(i + 1, i, t);
        input.set(i, i + 1, -t);
    }
    let (s, c) = angle.sin_cos();
    let sin = [s, 0.7 * c, -0.3 * c, 0.2 * c + 0.21 * s];
    let cos = [c, -0.7 * s, 0.3 * s, -0.2 * s + 0.21 * c];
    let mut reference = None;
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let actual = pool.install(|| expm_skew(&input).unwrap());
        for i in 0..n {
            for j in 0..n {
                let expected = if i == j {
                    cos
                } else if i / 2 != j / 2 {
                    [0.; 4]
                } else if i > j {
                    sin
                } else {
                    sin.map(|v| -v)
                };
                for (a, b) in channels(actual.get(i, j)).into_iter().zip(expected) {
                    near(a, b, 2e-12);
                }
            }
        }
        let bits: Vec<_> = actual
            .as_slice()
            .iter()
            .flat_map(|&v| channels(v).map(f64::to_bits))
            .collect();
        if let Some(previous) = &reference {
            assert_eq!(&bits, previous);
        } else {
            reference = Some(bits);
        }
    }
}

#[test]
fn empty_shapes_value_refusals_and_scaling_ceiling_are_explicit() {
    assert_eq!(
        expm_skew(&Matrix::<HyperDual>::zeros(0, 0)).unwrap(),
        Matrix::zeros(0, 0)
    );
    assert_eq!(
        expm_skew(&Matrix::<Dual>::zeros(2, 3)).unwrap_err().code(),
        "NUMERIC"
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e20, 1e300] {
        let matrix = skew([bad, 0., 0.]);
        assert_eq!(expm_skew(&matrix).unwrap_err().code(), "NUMERIC");
        let dual = skew([Dual::variable(bad), Dual::constant(0.), Dual::constant(0.)]);
        assert_eq!(expm_skew(&dual).unwrap_err().code(), "NUMERIC");
    }
    assert_eq!(
        expm_skew(&Matrix::<HyperDual>::identity(2))
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    // Validation is value-only; a nonfinite seed is not silently zeroed.
    let result = expm_skew(&skew([
        Dual {
            value: 0.1,
            derivative: f64::NAN,
        },
        Dual::constant(0.),
        Dual::constant(0.),
    ]))
    .unwrap();
    assert!(result.as_slice().iter().all(|x| x.value.is_finite()));
    assert!(result.as_slice().iter().any(|x| x.derivative.is_nan()));
}
