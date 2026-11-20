//! Independent channel rules and legacy arithmetic for the shared dense kernels.
use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_tensor::{
    complex::Complex,
    dense::Matrix,
    dual::{Dual, HyperDual},
    reduce::TILE,
    scalar::Scalar,
};

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= 2e-12 * (1. + b.abs()), "{a} != {b}");
}
fn channels(x: HyperDual) -> [f64; 4] {
    [
        x.value.value,
        x.value.derivative,
        x.derivative.value,
        x.derivative.derivative,
    ]
}
fn seed(i: usize) -> HyperDual {
    let t = i as f64 + 1.;
    let mut x = HyperDual::directions(t / 7., (t - 3.) / 11., (2. - t) / 13.);
    x.derivative.derivative = t / 17.;
    x
}
fn product(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0],
        a[1] * b[0] + a[0] * b[1],
        a[2] * b[0] + a[0] * b[2],
        a[3] * b[0] + a[2] * b[1] + a[1] * b[2] + a[0] * b[3],
    ]
}
fn check(actual: HyperDual, expected: [f64; 4]) {
    for (a, b) in channels(actual).into_iter().zip(expected) {
        near(a, b);
    }
}

#[test]
fn scalar_identity_and_transpose_preserve_layout_without_conjugation() {
    let a = Matrix::from_col_major(2, 3, (0..6).map(seed).collect()).unwrap();
    let t = a.transpose();
    assert_eq!((t.rows(), t.cols()), (3, 2));
    for i in 0..2 {
        for j in 0..3 {
            assert_eq!(
                channels(a.get(i, j)).map(f64::to_bits),
                channels(t.get(j, i)).map(f64::to_bits)
            );
        }
    }
    assert_eq!(a, t.transpose());
    assert_eq!(a.matmul(&Matrix::identity(3)).unwrap(), a);
    let complex = Matrix::from_col_major(1, 2, vec![Complex::I, Complex::new(2., -3.)]).unwrap();
    assert_eq!(complex.transpose().as_slice(), complex.as_slice());
    assert_eq!(Matrix::<Complex>::identity(2).get(1, 1), Complex::ONE);
    assert_eq!(
        Matrix::<f32>::identity(2).get(0, 0).to_bits(),
        1_f32.to_bits()
    );
}

#[test]
fn rectangular_products_include_both_first_and_all_mixed_channels() {
    let a = Matrix::from_col_major(2, 3, (0..6).map(seed).collect()).unwrap();
    let b = Matrix::from_col_major(3, 4, (7..19).map(seed).collect()).unwrap();
    let c = a.matmul(&b).unwrap();
    for i in 0..2 {
        for j in 0..4 {
            let mut expected = [0.; 4];
            for k in 0..3 {
                let term = product(channels(a.get(i, k)), channels(b.get(k, j)));
                for (sum, value) in expected.iter_mut().zip(term) {
                    *sum += value;
                }
            }
            check(c.get(i, j), expected);
        }
    }
}

#[test]
fn affine_combinations_differentiate_the_scale_and_both_matrices() {
    let a = Matrix::from_col_major(2, 3, (0..6).map(seed).collect()).unwrap();
    let b = Matrix::from_col_major(2, 3, (6..12).map(seed).collect()).unwrap();
    let scale = seed(13);
    let c = a.axpy(scale, &b).unwrap();
    for ((a, b), c) in a.as_slice().iter().zip(b.as_slice()).zip(c.as_slice()) {
        let mut expected = product(channels(scale), channels(*b));
        for (v, add) in expected.iter_mut().zip(channels(*a)) {
            *v += add;
        }
        check(*c, expected);
        assert_eq!(
            c.value.value.to_bits(),
            (a.value.value + scale.value.value * b.value.value).to_bits()
        );
    }
}

#[test]
fn norms_follow_independent_gradient_and_mixed_chain_rules() {
    let a = Matrix::from_col_major(2, 3, (0..6).map(seed).collect()).unwrap();
    let mut q = [0.; 4];
    for &a in a.as_slice() {
        let [v, x, y, xy] = channels(a);
        for (sum, term) in q
            .iter_mut()
            .zip([v * v, 2. * v * x, 2. * v * y, 2. * (x * y + v * xy)])
        {
            *sum += term;
        }
    }
    check(a.norm_squared(), q);
    let norm = q[0].sqrt();
    check(
        a.norm(),
        [
            norm,
            q[1] / (2. * norm),
            q[2] / (2. * norm),
            q[3] / (2. * norm) - q[1] * q[2] / (4. * norm.powi(3)),
        ],
    );
}

// Independent literal implementation of the published tile/tree order. Do not
// call the reduction API: these tests must detect a change to its legacy order.
fn tiled(values: &[f64]) -> f64 {
    fn tree(v: &[f64]) -> f64 {
        match v.len() {
            0 => 0.,
            1 => v[0],
            n => tree(&v[..n / 2]) + tree(&v[n / 2..]),
        }
    }
    let partials: Vec<_> = values
        .chunks(1024)
        .map(|v| v.iter().fold(0., |s, &x| s + x))
        .collect();
    tree(&partials)
}

#[test]
fn legacy_value_and_dual_product_bits_survive_tiles_and_worker_counts() {
    assert_eq!(TILE, 1024);
    for n in [0, 1, 1023, 1024, 1025, 3079, 5123] {
        let values: Vec<f64> = (0..2 * n)
            .map(|i| [1e16, 1., -1e16, 0.1, -0., -0.3, 7.][i % 7])
            .collect();
        let av = Matrix::from_col_major(2, n, values.clone()).unwrap();
        let ad = Matrix::from_col_major(
            2,
            n,
            values
                .iter()
                .enumerate()
                .map(|(i, &value)| Dual {
                    value,
                    derivative: (i % 11) as f64 / 7.,
                })
                .collect(),
        )
        .unwrap();
        let bd = Matrix::from_col_major(
            n,
            3,
            (0..n * 3)
                .map(|i| Dual {
                    value: (i % 13) as f64 / 5.,
                    derivative: (i % 17) as f64 / 3.,
                })
                .collect(),
        )
        .unwrap();
        let bv =
            Matrix::from_col_major(n, 3, bd.as_slice().iter().map(|v| v.value).collect()).unwrap();
        for workers in [1, 2, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let (v, d) = pool.install(|| (av.matmul(&bv).unwrap(), ad.matmul(&bd).unwrap()));
            for i in 0..2 {
                for j in 0..3 {
                    let expected = tiled(
                        &(0..n)
                            .map(|k| av.get(i, k) * bv.get(k, j))
                            .collect::<Vec<_>>(),
                    );
                    let derivative = tiled(
                        &(0..n)
                            .map(|k| {
                                let (a, b) = (ad.get(i, k), bd.get(k, j));
                                a.derivative * b.value + a.value * b.derivative
                            })
                            .collect::<Vec<_>>(),
                    );
                    assert_eq!(v.get(i, j).to_bits(), expected.to_bits());
                    assert_eq!(d.get(i, j).value.to_bits(), expected.to_bits());
                    assert_eq!(d.get(i, j).derivative.to_bits(), derivative.to_bits());
                }
            }
            let square = tiled(&values.iter().map(|v| v * v).collect::<Vec<_>>());
            assert_eq!(
                pool.install(|| av.norm_squared()).to_bits(),
                square.to_bits()
            );
            assert_eq!(
                pool.install(|| av.norm()).to_bits(),
                square.sqrt().to_bits()
            );
        }
    }
}

#[test]
fn nested_channels_are_bitwise_independent_of_worker_count() {
    let a = Matrix::from_col_major(2, 3079, (0..6158).map(seed).collect()).unwrap();
    let b = Matrix::from_col_major(3079, 3, (0..9237).map(seed).collect()).unwrap();
    let mut reference = None;
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let bits = pool.install(|| {
            let c = a.matmul(&b).unwrap();
            let d = c.axpy(seed(7), &c.transpose().transpose()).unwrap();
            let mut bits: Vec<_> = d
                .as_slice()
                .iter()
                .flat_map(|&v| channels(v).map(f64::to_bits))
                .collect();
            bits.extend(channels(d.norm()).map(f64::to_bits));
            bits
        });
        if let Some(ref previous) = reference {
            assert_eq!(&bits, previous);
        } else {
            reference = Some(bits);
        }
    }
}

#[test]
fn empty_shapes_and_nondifferentiable_zero_norm_are_explicit() {
    let a = Matrix::<HyperDual>::zeros(2, 0);
    let b = Matrix::<HyperDual>::zeros(0, 3);
    assert_eq!(a.matmul(&b).unwrap(), Matrix::zeros(2, 3));
    assert_eq!(channels(a.norm()).map(f64::to_bits), [0; 4]);
    assert_eq!(channels(a.norm_squared()).map(f64::to_bits), [0; 4]);
    assert_eq!((a.transpose().rows(), a.transpose().cols()), (0, 2));
    let z = Matrix::from_col_major(1, 1, vec![HyperDual::directions(0., 1., 1.)]).unwrap();
    check(z.norm_squared(), [0., 0., 0., 2.]);
    assert!(z.norm().value.derivative.is_nan());
    assert!(z.norm().derivative.value.is_nan());
    assert_eq!(z.norm().value.value.to_bits(), 0_f64.to_bits());
    // Empty shapes must not loop over, or allocate scratch for, a huge axis.
    let wide = Matrix::<HyperDual>::zeros(0, usize::MAX);
    let tall = wide.transpose();
    assert_eq!(tall.transpose(), wide);
    assert_eq!(wide.matmul(&tall).unwrap(), Matrix::zeros(0, 0));
}

#[test]
fn shape_and_byte_overflow_are_refused_before_allocation() {
    let a = Matrix::<HyperDual>::zeros(2, 3);
    assert_eq!(a.matmul(&a).unwrap_err().code(), "NUMERIC");
    assert_eq!(
        a.axpy(HyperDual::ONE, &Matrix::zeros(3, 2))
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(
        Matrix::<HyperDual>::from_col_major(usize::MAX, 2, vec![])
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    assert_eq!(
        Matrix::<HyperDual>::from_col_major(2, 3, vec![])
            .unwrap_err()
            .code(),
        "NUMERIC"
    );
    for (r, c) in [
        (usize::MAX, 2),
        (usize::MAX / size_of::<HyperDual>() + 1, 1),
        (isize::MAX as usize / size_of::<HyperDual>() + 1, 1),
    ] {
        assert_eq!(
            Matrix::<HyperDual>::zeros_budgeted(&Ctx::new(), r, c)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
    }
    assert_eq!(
        Matrix::<HyperDual>::zeros_budgeted(&Ctx::new(), usize::MAX, 0)
            .unwrap()
            .as_slice()
            .len(),
        0
    );
}

#[test]
fn generic_budget_checks_use_all_channels_and_preserve_caller_accounting() {
    let n = usize::try_from(MemoryBudget::THRESHOLD).unwrap() / size_of::<HyperDual>() + 1;
    let bytes = (n * size_of::<HyperDual>()) as u64;
    let exact = Ctx::new().with_memory_limit(bytes);
    assert_eq!(
        Matrix::<HyperDual>::zeros_budgeted(&exact, n, 1)
            .unwrap()
            .as_slice()
            .len(),
        n
    );
    assert_eq!(exact.memory().used(), 0); // This API checks, not reserves.
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        Matrix::<HyperDual>::zeros_budgeted(&short, n, 1)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    exact.memory().reserve(1).unwrap();
    assert_eq!(
        Matrix::<HyperDual>::zeros_budgeted(&exact, n, 1)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(exact.memory().used(), 1);
    exact.memory().release(1);
}
