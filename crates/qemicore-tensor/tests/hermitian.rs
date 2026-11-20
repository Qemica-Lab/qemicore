//! Independent complex spectral and conjugation identities.
use qemicore_common::{QError, ctx::Ctx};
use qemicore_tensor::{complex::Complex as C, dense::Matrix, hermitian as h, linalg};

fn mag(z: C) -> f64 {
    z.re.hypot(z.im)
}
fn two(a: f64, b: f64, z: C) -> Matrix<C> {
    Matrix::from_col_major(2, 2, vec![C::real(a), z.conj(), z, C::real(b)]).unwrap()
}
fn spectral(n: usize) -> (Matrix<C>, Vec<f64>) {
    let d: Vec<_> = (0..n).map(|i| i as f64 / 3. - 1.2).collect();
    let mut a = Matrix::zeros(n, n);
    for j in 0..n {
        for i in 0..=j {
            let mut z = C::ZERO;
            for (k, &e) in d.iter().enumerate() {
                let phase = std::f64::consts::TAU * (i as f64 - j as f64) * k as f64 / n as f64;
                let (s, c) = phase.sin_cos();
                z += C::new(c, s).scale(e / n as f64);
            }
            if i == j {
                z.im = 0.;
            }
            a.set(i, j, z);
            a.set(j, i, z.conj());
        }
    }
    (a, d)
}
fn check(a: &Matrix<C>, values: &[f64], v: &Matrix<C>, tol: f64) {
    let ctx = Ctx::new();
    let av = h::matmul(&ctx, a, v).unwrap();
    let gram = h::matmul(&ctx, &h::adjoint(&ctx, v).unwrap(), v).unwrap();
    for i in 0..a.rows() {
        for (j, &value) in values.iter().enumerate() {
            assert!(mag(av.get(i, j) - v.get(i, j).scale(value)) < tol);
            assert!(mag(gram.get(i, j) - C::real(f64::from(i == j))) < 2e-13);
        }
    }
}

#[test]
fn complex_two_by_two_matches_closed_form_across_extreme_scales() {
    let ctx = Ctx::new();
    for (a, b, z) in [
        (1_f64, 2_f64, C::new(0.3, -0.4)),
        (2., 1., C::new(-0.4, 0.3)),
        (1., 1., C::I),
    ] {
        let expected = [
            0.5 * (a + b) - 0.5 * (a - b).hypot(2. * mag(z)),
            0.5 * (a + b) + 0.5 * (a - b).hypot(2. * mag(z)),
        ];
        for scale in [1e-200, 1., 1e200] {
            let matrix = two(a * scale, b * scale, z.scale(scale));
            let (values, v) = h::eigh(&ctx, &matrix).unwrap();
            for i in 0..2 {
                assert!((values[i] / scale - expected[i]).abs() < 2e-14);
            }
            check(
                &two(a, b, z),
                &values.iter().map(|x| x / scale).collect::<Vec<_>>(),
                &v,
                2e-13,
            );
        }
    }
}

#[test]
fn fourier_spectrum_reconstruction_and_phases_are_worker_independent() {
    let (a, expected) = spectral(17);
    let ctx = Ctx::new();
    let (values, v) = h::eigh(&ctx, &a).unwrap();
    check(&a, &values, &v, 2e-13);
    for (&x, &y) in values.iter().zip(&expected) {
        assert!((x - y).abs() < 2e-13);
    }
    for j in 0..v.cols() {
        let mut pivot = 0;
        for i in 1..v.rows() {
            if mag(v.get(i, j)) > mag(v.get(pivot, j)) {
                pivot = i;
            }
        }
        assert!(v.get(pivot, j).re > 0. && v.get(pivot, j).im.abs() < 2e-14);
    }
    let bits = |(d, v): (Vec<f64>, Matrix<C>)| {
        d.into_iter()
            .chain(v.as_slice().iter().flat_map(|z| [z.re, z.im]))
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    };
    let reference = bits((values, v));
    for threads in [1, 2, 8] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| bits(h::eigh(&ctx, &a).unwrap()));
        assert_eq!(actual, reference);
    }
}

#[test]
fn empty_degenerate_and_real_limit_spectra_are_well_defined() {
    let ctx = Ctx::new();
    let (d, v) = h::eigh(&ctx, &Matrix::zeros(0, 0)).unwrap();
    assert!(d.is_empty());
    assert_eq!(v.rows(), 0);
    let repeated = Matrix::identity(4);
    let (d, v) = h::eigh(&ctx, &repeated).unwrap();
    assert_eq!(d, vec![1.; 4]);
    assert_eq!(v, repeated);
    let mut a = Matrix::zeros(7, 7);
    let mut real = Matrix::zeros(7, 7);
    for i in 0..7 {
        for j in 0..7 {
            let x = if i == j {
                i as f64 - 2.
            } else {
                0.1 / (1. + (i + j) as f64)
            };
            a.set(i, j, C::real(x));
            real.set(i, j, x);
        }
    }
    let (values, v) = h::eigh(&ctx, &a).unwrap();
    check(&a, &values, &v, 1e-13);
    let (expected, _) = linalg::eigh(&ctx, &real).unwrap();
    for (a, b) in values.iter().zip(expected) {
        assert!((a - b).abs() < 2e-13);
    }
}

#[test]
fn adjoint_product_and_congruence_match_literal_complex_algebra() {
    let ctx = Ctx::new();
    let a = two(1., 2., C::new(0.3, -0.4));
    let x = Matrix::from_col_major(2, 1, vec![C::new(0.7, 0.1), C::new(-0.2, 0.5)]).unwrap();
    let ax = h::matmul(&ctx, &a, &x).unwrap();
    let mut expected = C::ZERO;
    for i in 0..2 {
        for j in 0..2 {
            expected += x.get(i, 0).conj() * a.get(i, j) * x.get(j, 0);
        }
    }
    let got = h::congruence(&ctx, &a, &x).unwrap();
    assert!((got.get(0, 0).re - expected.re).abs() < 2e-15);
    assert_eq!(got.get(0, 0).im.abs().to_bits(), 0_f64.to_bits());
    let explicit = h::matmul(&ctx, &h::adjoint(&ctx, &x).unwrap(), &ax).unwrap();
    assert!(mag(explicit.get(0, 0) - got.get(0, 0)) < 2e-15);
}

#[test]
fn malformed_hermitian_inputs_and_exact_quota_fail_without_leaks() {
    let a = two(1., 2., C::I);
    let quote = h::eigh_workspace_bytes(2).unwrap();
    let ctx = Ctx::new().with_memory_limit(quote);
    assert!(h::eigh(&ctx, &a).is_ok());
    assert_eq!(ctx.memory().used(), 0);
    let short = Ctx::new().with_memory_limit(quote - 1);
    assert_eq!(h::eigh(&short, &a).unwrap_err().code(), "MEM_EXCEEDED");
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(h::eigh(&ctx, &a).unwrap_err().code(), "MEM_EXCEEDED");
    drop(held);
    for case in 0..3 {
        let mut bad = a.clone();
        match case {
            0 => bad.set(0, 0, C::new(1., 1e-20)),
            1 => bad.set(0, 1, C::ZERO),
            _ => bad.set(0, 0, C::real(f64::NAN)),
        }
        assert!(h::eigh(&ctx, &bad).is_err());
    }
    assert!(h::eigh_workspace_bytes(usize::MAX).is_err());
    ctx.cancel_token().cancel();
    assert!(matches!(h::eigh(&ctx, &a), Err(QError::Cancelled { .. })));
}
