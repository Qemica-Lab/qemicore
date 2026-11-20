use super::super::tests::{inputs, near, tangents};
use super::*;
use qemicore_tensor::dual::Real;

#[test]
fn scalar_mixed_response_matches_independent_generalized_quadratic_root() {
    let ctx = Ctx::new();
    let v = [1.3, 0.8, -2.1, -3.4];
    let a = [0.2, -0.1, 0.3, 0.7];
    let b = [-0.1, 0.3, -0.2, 0.4];
    let ab = [0.04, -0.03, 0.07, -0.02];
    let matrices = |x: [f64; 4]| x.map(|v| Matrix::from_col_major(1, 1, vec![v]).unwrap());
    let base = matrices(v);
    let da = matrices(a);
    let db = matrices(b);
    let dab = matrices(ab);
    let r = Reference::new(&ctx, &base[0], &base[1], &base[2], &base[3]).unwrap();
    let got = r
        .mixed(&ctx, da.each_ref(), db.each_ref(), dab.each_ref())
        .unwrap();
    let [s, t, v, w] = std::array::from_fn(|i| combine(v[i], a[i], b[i], ab[i]));
    let c2 = HyperDual::from_f64(SPEED_OF_LIGHT_AU.powi(2));
    let lower = w / (HyperDual::from_f64(4.) * c2) - t;
    let aa = s * t / (HyperDual::from_f64(2.) * c2);
    let bb = -(v * t / (HyperDual::from_f64(2.) * c2) + s * lower);
    let cc = v * lower - t * t;
    let energy =
        -HyperDual::from_f64(2.) * cc / (bb + (bb * bb - HyperDual::from_f64(4.) * aa * cc).sqrt());
    let expected = s * energy;
    assert!(
        (got.hcore.get(0, 0).derivative.derivative - expected.derivative.derivative).abs() < 1e-10
    );
}

#[test]
fn curved_nonorthogonal_basis_motion_matches_first_response_rebuilds() {
    let a = inputs();
    let k = Matrix::from_col_major(2, 2, vec![0.1, 0.3, -0.2, 0.4]).unwrap();
    let l = Matrix::from_col_major(2, 2, vec![-0.2, 0.1, 0.4, -0.1]).unwrap();
    let m = Matrix::from_col_major(2, 2, vec![0.05, -0.02, 0.03, 0.01]).unwrap();
    let d = |q: &Matrix<f64>| {
        a.each_ref().map(|a| {
            q.transpose()
                .matmul(a)
                .unwrap()
                .axpy(1., &a.matmul(q).unwrap())
                .unwrap()
        })
    };
    let da = d(&k);
    let db = d(&l);
    let dab = std::array::from_fn(|i| {
        d(&m)[i]
            .axpy(
                1.,
                &k.transpose().matmul(&a[i]).unwrap().matmul(&l).unwrap(),
            )
            .unwrap()
            .axpy(
                1.,
                &l.transpose().matmul(&a[i]).unwrap().matmul(&k).unwrap(),
            )
            .unwrap()
    });
    check(&a, &da, &db, &dab);
}

#[test]
fn maximum_domain_mixed_response_fits_and_all_channels_are_worker_identical() {
    let n = crate::relativistic::x2c::MAX_AOS;
    let ctx = Ctx::new().with_memory_limit((9 << 20) + MIXED_BYTES);
    let s = Matrix::identity(n);
    let t = scale(&s, 0.5);
    let v = scale(&s, -1.);
    let w = scale(&s, -2.);
    let r = Reference::new(&ctx, &s, &t, &v, &w).unwrap();
    let zero = Matrix::square(n);
    let got = r
        .mixed(
            &ctx,
            [&zero, &zero, &s, &scale(&t, 2.)],
            [&zero; 4],
            [&zero; 4],
        )
        .unwrap();
    near(&channel(&got.hcore, 1), &s, 1e-9);
    near(&channel(&got.hcore, 3), &zero, 1e-12);
    assert_eq!(ctx.memory().used(), (9 << 20) + OUTPUT_BYTES);
    drop(got);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
    let run = |workers| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let a = inputs();
                let d = tangents();
                let r = Reference::new(&ctx, &a[0], &a[1], &a[2], &a[3]).unwrap();
                let got = r
                    .mixed(&ctx, d.each_ref(), d.each_ref(), d.each_ref())
                    .unwrap();
                let mut bits = Vec::new();
                for matrix in [
                    &got.hcore,
                    &got.overlap,
                    &got.large_component,
                    &got.small_component,
                ] {
                    for i in 0..matrix.rows() {
                        for j in 0..matrix.cols() {
                            let x = matrix.get(i, j);
                            bits.extend(
                                [
                                    x.value.value,
                                    x.value.derivative,
                                    x.derivative.value,
                                    x.derivative.derivative,
                                ]
                                .map(f64::to_bits),
                            );
                        }
                    }
                }
                bits.extend(got.metric_residuals.map(f64::to_bits));
                bits
            })
    };
    let one = run(1);
    assert_eq!(one, run(2));
    assert_eq!(one, run(8));
}

fn channel(m: &Matrix<HyperDual>, k: usize) -> Matrix<f64> {
    let mut out = Matrix::zeros(m.rows(), m.cols());
    for i in 0..m.rows() {
        for j in 0..m.cols() {
            let v = m.get(i, j);
            out.set(
                i,
                j,
                [
                    v.value.value,
                    v.value.derivative,
                    v.derivative.value,
                    v.derivative.derivative,
                ][k],
            );
        }
    }
    out
}

fn check(
    a: &[Matrix<f64>; 4],
    da: &[Matrix<f64>; 4],
    db: &[Matrix<f64>; 4],
    dab: &[Matrix<f64>; 4],
) {
    let ctx = Ctx::new();
    let r = Reference::new(&ctx, &a[0], &a[1], &a[2], &a[3]).unwrap();
    let got = r
        .mixed(&ctx, da.each_ref(), db.each_ref(), dab.each_ref())
        .unwrap();
    assert_eq!(channel(&got.hcore, 0), r.hamiltonian().hcore);
    let swapped = r
        .mixed(&ctx, db.each_ref(), da.each_ref(), dab.each_ref())
        .unwrap();
    near(&channel(&got.hcore, 3), &channel(&swapped.hcore, 3), 1e-10);
    for (k, d) in [(1, da), (2, db)] {
        let first = r.directional(&ctx, &d[0], &d[1], &d[2], &d[3]).unwrap();
        assert_eq!(channel(&got.hcore, k), first.hcore);
        assert_eq!(channel(&got.large_component, k), first.large_component);
        assert_eq!(channel(&got.small_component, k), first.small_component);
    }
    for step in [2e-4, 1e-4] {
        let plus: [_; 4] = std::array::from_fn(|i| a[i].axpy(step, &db[i]).unwrap());
        let minus: [_; 4] = std::array::from_fn(|i| a[i].axpy(-step, &db[i]).unwrap());
        let ap: [_; 4] = std::array::from_fn(|i| da[i].axpy(step, &dab[i]).unwrap());
        let am: [_; 4] = std::array::from_fn(|i| da[i].axpy(-step, &dab[i]).unwrap());
        let rp = Reference::new(&ctx, &plus[0], &plus[1], &plus[2], &plus[3]).unwrap();
        let rm = Reference::new(&ctx, &minus[0], &minus[1], &minus[2], &minus[3]).unwrap();
        let p = rp
            .directional(&ctx, &ap[0], &ap[1], &ap[2], &ap[3])
            .unwrap();
        let m = rm
            .directional(&ctx, &am[0], &am[1], &am[2], &am[3])
            .unwrap();
        for (actual, p, m) in [
            (&got.hcore, &p.hcore, &m.hcore),
            (&got.overlap, &p.overlap, &m.overlap),
            (&got.large_component, &p.large_component, &m.large_component),
            (&got.small_component, &p.small_component, &m.small_component),
        ] {
            near(
                &channel(actual, 3),
                &scale(&p.axpy(-1., m).unwrap(), 0.5 / step),
                5e-6,
            );
        }
    }
    assert!(got.metric_residuals.iter().all(|r| *r < 1e-9));
}

#[test]
fn mixed_affine_curved_and_each_input_match_independent_first_response_differences() {
    let a = inputs();
    let da = tangents();
    let db = da.each_ref().map(|m| scale(&m.transpose(), -0.7));
    let dab = da.each_ref().map(|m| scale(m, 0.3));
    let zero = std::array::from_fn(|_| Matrix::square(2));
    check(&a, &da, &db, &zero);
    check(&a, &da, &db, &dab);
    for i in 0..4 {
        for j in 0..4 {
            let x = std::array::from_fn(|k| {
                if k == i {
                    da[k].clone()
                } else {
                    Matrix::square(2)
                }
            });
            let y = std::array::from_fn(|k| {
                if k == j {
                    db[k].clone()
                } else {
                    Matrix::square(2)
                }
            });
            check(&a, &x, &y, &zero);
        }
    }
}

#[test]
fn within_branch_degeneracy_and_pure_input_curvature_need_no_eigenvector_derivative() {
    let identity = Matrix::identity(2);
    let a = [
        identity.clone(),
        identity.clone(),
        scale(&identity, -2.),
        scale(&identity, -4.),
    ];
    let d = tangents();
    let zero = std::array::from_fn(|_| Matrix::square(2));
    check(&a, &d, &d, &zero);
    check(&a, &zero, &zero, &d);
}

#[test]
fn mixed_uniform_potential_shift_is_the_overlap_derivative() {
    let ctx = Ctx::new();
    let a = inputs();
    let b = tangents();
    let zero = Matrix::square(2);
    let r = Reference::new(&ctx, &a[0], &a[1], &a[2], &a[3]).unwrap();
    let t = scale(&a[1], 2.);
    let dt = scale(&b[1], 2.);
    let got = r
        .mixed(
            &ctx,
            [&zero, &zero, &a[0], &t],
            b.each_ref(),
            [&zero, &zero, &b[0], &dt],
        )
        .unwrap();
    near(&channel(&got.hcore, 3), &b[0], 1e-9);
    near(&channel(&got.large_component, 3), &zero, 1e-10);
    near(&channel(&got.small_component, 3), &zero, 1e-9);
}

#[test]
fn mixed_response_owned_admission_invalid_channels_and_cancellation() {
    let ctx = Ctx::new();
    let a = inputs();
    let d = tangents();
    let r = Reference::new(&ctx, &a[0], &a[1], &a[2], &a[3]).unwrap();
    let low = Ctx::new().with_memory_limit(MIXED_BYTES - 1);
    assert_eq!(
        r.mixed(&low, d.each_ref(), d.each_ref(), d.each_ref())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    let root = Ctx::new().with_memory_limit(MIXED_BYTES);
    let work = root.reserve_memory(MIXED_BYTES).unwrap();
    let got = r
        .mixed(&work, d.each_ref(), d.each_ref(), d.each_ref())
        .unwrap();
    assert_eq!(work.memory().used(), OUTPUT_BYTES);
    assert_eq!(
        r.mixed(&work, d.each_ref(), d.each_ref(), d.each_ref())
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(got);
    assert_eq!(work.memory().used(), 0);
    for k in 0..3 {
        let mut bad = d.clone();
        bad[0].set(0, 0, f64::NAN);
        let mut seeds = [d.each_ref(); 3];
        seeds[k] = bad.each_ref();
        assert_eq!(
            r.mixed(&work, seeds[0], seeds[1], seeds[2])
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    work.cancel_token().cancel();
    assert_eq!(
        r.mixed(&work, d.each_ref(), d.each_ref(), d.each_ref())
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    drop(work);
    assert_eq!(root.memory().used(), 0);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn mixed_shapes_symmetry_overflow_and_raw_overlap_channels_are_checked() {
    let ctx = Ctx::new();
    let a = inputs();
    let d = tangents();
    let r = Reference::new(&ctx, &a[0], &a[1], &a[2], &a[3]).unwrap();
    let work = Ctx::new();
    for k in 0..3 {
        for bad in [
            Matrix::square(1),
            Matrix::from_col_major(2, 2, vec![0., 0.1, 0.2, 0.]).unwrap(),
        ] {
            let mut ds = d.clone();
            ds[1] = bad;
            let mut all = [d.each_ref(); 3];
            all[k] = ds.each_ref();
            assert_eq!(
                r.mixed(&work, all[0], all[1], all[2]).unwrap_err().code(),
                "INVALID_INPUT"
            );
            assert_eq!(work.memory().used(), 0);
        }
    }
    let huge = d.each_ref().map(|d| scale(d, 1e300));
    assert!(
        r.mixed(&work, huge.each_ref(), huge.each_ref(), huge.each_ref())
            .is_err()
    );
    assert_eq!(work.memory().used(), 0);
    let mut almost = d.clone();
    almost[0].set(0, 1, almost[0].get(1, 0) + 1e-14);
    let got = r
        .mixed(&work, almost.each_ref(), d.each_ref(), d.each_ref())
        .unwrap();
    assert_eq!(channel(&got.overlap, 1), almost[0]);
}
