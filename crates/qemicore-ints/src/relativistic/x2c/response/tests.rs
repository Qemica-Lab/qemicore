use super::*;

fn matrix(data: &[f64], n: usize) -> Matrix<f64> {
    Matrix::from_col_major(n, n, data.to_vec()).unwrap()
}
pub(super) fn inputs() -> [Matrix<f64>; 4] {
    [
        matrix(&[1.2, 0.17, 0.17, 0.9], 2),
        matrix(&[0.8, 0.12, 0.12, 1.4], 2),
        matrix(&[-2.1, 0.21, 0.21, -1.3], 2),
        matrix(&[-3.2, 0.4, 0.4, -2.7], 2),
    ]
}
pub(super) fn tangents() -> [Matrix<f64>; 4] {
    [
        matrix(&[0.1, -0.13, -0.13, -0.2], 2),
        matrix(&[0.2, 0.09, 0.09, -0.1], 2),
        matrix(&[-0.3, 0.11, 0.11, 0.2], 2),
        matrix(&[0.7, -0.4, -0.4, 0.3], 2),
    ]
}
pub(super) fn near(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    let error = a.axpy(-1., b).unwrap().max_abs();
    assert!(error < tolerance, "{error:e} >= {tolerance:e}");
}
fn check_differences(a: &[Matrix<f64>; 4], da: &[Matrix<f64>; 4]) {
    let ctx = Ctx::new();
    let r = Reference::new(&ctx, &a[0], &a[1], &a[2], &a[3]).unwrap();
    let got = r.directional(&ctx, &da[0], &da[1], &da[2], &da[3]).unwrap();
    let old = decouple(&ctx, &a[0], &a[1], &a[2], &a[3]).unwrap();
    assert_eq!(r.hamiltonian().hcore, old.hcore);
    assert!(got.metric_residual < 1e-9);
    for step in [2e-4, 1e-4] {
        let plus: [_; 4] = std::array::from_fn(|i| a[i].axpy(step, &da[i]).unwrap());
        let minus: [_; 4] = std::array::from_fn(|i| a[i].axpy(-step, &da[i]).unwrap());
        let hp = decouple(&ctx, &plus[0], &plus[1], &plus[2], &plus[3]).unwrap();
        let hm = decouple(&ctx, &minus[0], &minus[1], &minus[2], &minus[3]).unwrap();
        near(
            &got.hcore,
            &scale(&hp.hcore.axpy(-1., &hm.hcore).unwrap(), 0.5 / step),
            5e-6,
        );
        near(
            &got.large_component,
            &scale(
                &hp.renormalization.axpy(-1., &hm.renormalization).unwrap(),
                0.5 / step,
            ),
            2e-7,
        );
        let xp = hp.decoupling.matmul(&hp.renormalization).unwrap();
        let xm = hm.decoupling.matmul(&hm.renormalization).unwrap();
        near(
            &got.small_component,
            &scale(&xp.axpy(-1., &xm).unwrap(), 0.5 / step),
            5e-6,
        );
    }
}

#[test]
fn scalar_response_matches_generalized_hellmann_feynman_identity() {
    let ctx = Ctx::new();
    let a = [1.3, 0.8, -2.1, -3.4].map(|x| matrix(&[x], 1));
    let da = [0.2, -0.1, 0.3, 0.7].map(|x| matrix(&[x], 1));
    let r = Reference::new(&ctx, &a[0], &a[1], &a[2], &a[3]).unwrap();
    let got = r.directional(&ctx, &da[0], &da[1], &da[2], &da[3]).unwrap();
    let h = r.hamiltonian();
    let large = h.renormalization.get(0, 0);
    let small = h.decoupling.get(0, 0) * large;
    let energy = h.hcore.get(0, 0) / 1.3;
    let expected = large * large * 0.3
        + 2. * large * small * (-0.1)
        + small * small * (0.7 / (4. * SPEED_OF_LIGHT_AU.powi(2)) + 0.1)
        - energy
            * (large * large * 0.2 + small * small * (-0.1) / (2. * SPEED_OF_LIGHT_AU.powi(2)))
        + energy * 0.2;
    assert!((got.hcore.get(0, 0) - expected).abs() < 1e-11);
    check_differences(&a, &da);
}

#[test]
fn every_input_and_joint_direction_matches_two_step_redecoupling() {
    let a = inputs();
    let da = tangents();
    check_differences(&a, &da);
    for selected in 0..4 {
        let seed = std::array::from_fn(|i| {
            if i == selected {
                da[i].clone()
            } else {
                Matrix::square(2)
            }
        });
        check_differences(&a, &seed);
    }
}

#[test]
fn branch_degeneracy_does_not_require_canonical_eigenvector_derivatives() {
    let a = [
        Matrix::identity(2),
        Matrix::identity(2),
        scale(&Matrix::identity(2), -2.),
        scale(&Matrix::identity(2), -4.),
    ];
    check_differences(&a, &tangents());
}

#[test]
fn constant_potential_shift_has_no_decoupling_response() {
    let ctx = Ctx::new();
    let [s, t, v, w] = inputs();
    let r = Reference::new(&ctx, &s, &t, &v, &w).unwrap();
    let zero = Matrix::square(2);
    let got = r
        .directional(&ctx, &zero, &zero, &s, &scale(&t, 2.))
        .unwrap();
    near(&got.hcore, &s, 1e-10);
    near(&got.large_component, &zero, 1e-12);
    near(&got.small_component, &zero, 1e-10);
}

#[test]
fn nonorthogonal_basis_motion_is_differentiated_including_both_metrics() {
    let a = inputs();
    let k = matrix(&[0.1, 0.3, -0.2, 0.4], 2);
    let da = std::array::from_fn(|i| {
        k.transpose()
            .matmul(&a[i])
            .unwrap()
            .axpy(1., &a[i].matmul(&k).unwrap())
            .unwrap()
    });
    check_differences(&a, &da);
}

#[test]
fn response_is_linear_and_bitwise_across_threads() {
    let run = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                let a = inputs();
                let da = tangents();
                let r = Reference::new(&ctx, &a[0], &a[1], &a[2], &a[3]).unwrap();
                let got = r.directional(&ctx, &da[0], &da[1], &da[2], &da[3]).unwrap();
                let doubled = da.each_ref().map(|x| scale(x, 2.));
                let two = r
                    .directional(&ctx, &doubled[0], &doubled[1], &doubled[2], &doubled[3])
                    .unwrap();
                near(&two.hcore, &scale(&got.hcore, 2.), 1e-12);
                let zero = Matrix::square(2);
                let z = r.directional(&ctx, &zero, &zero, &zero, &zero).unwrap();
                assert_eq!(z.hcore.max_abs().to_bits(), 0_f64.to_bits());
                (0..2)
                    .flat_map(|i| (0..2).map(move |j| (i, j)))
                    .map(|(i, j)| got.hcore.get(i, j).to_bits())
                    .collect::<Vec<_>>()
            })
    };
    let one = run(1);
    for threads in [2, 8] {
        assert_eq!(run(threads), one);
    }
}

#[test]
fn reference_and_direction_reservations_and_invalid_tangents_are_enforced() {
    let a = inputs();
    let da = tangents();
    let low = Ctx::new().with_memory_limit(PREPARE_BYTES - 1);
    assert_eq!(
        Reference::new(&low, &a[0], &a[1], &a[2], &a[3])
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(low.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(PREPARE_BYTES);
    let r = Reference::new(&ctx, &a[0], &a[1], &a[2], &a[3]).unwrap();
    assert_eq!(ctx.memory().used(), 9 << 20);
    let work = Ctx::new().with_memory_limit(DIRECTION_BYTES);
    let got = r
        .directional(&work, &da[0], &da[1], &da[2], &da[3])
        .unwrap();
    assert_eq!(work.memory().used(), OUTPUT_BYTES);
    assert_eq!(
        r.directional(&work, &da[0], &da[1], &da[2], &da[3])
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(got);
    assert_eq!(work.memory().used(), 0);
    let bad = Matrix::square(1);
    assert_eq!(
        r.directional(&work, &bad, &da[1], &da[2], &da[3])
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let mut bad = da[0].clone();
    bad.set(0, 0, f64::NAN);
    assert!(r.directional(&work, &bad, &da[1], &da[2], &da[3]).is_err());
    bad = da[0].clone();
    bad.set(0, 1, 0.8);
    assert!(r.directional(&work, &bad, &da[1], &da[2], &da[3]).is_err());
    work.cancel_token().cancel();
    assert_eq!(
        r.directional(&work, &da[0], &da[1], &da[2], &da[3])
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn maximum_size_degenerate_reference_fits_the_advertised_workspace() {
    let n = super::super::MAX_AOS;
    let s = Matrix::identity(n);
    let t = scale(&s, 0.5);
    let v = scale(&s, -1.);
    let w = scale(&s, -2.);
    let ctx = Ctx::new().with_memory_limit((9 << 20) + DIRECTION_BYTES);
    let r = Reference::new(&ctx, &s, &t, &v, &w).unwrap();
    let zero = Matrix::square(n);
    let got = r
        .directional(&ctx, &zero, &zero, &s, &scale(&t, 2.))
        .unwrap();
    near(&got.hcore, &s, 1e-9);
    assert_eq!(ctx.memory().used(), 10 << 20);
    drop(got);
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
}
