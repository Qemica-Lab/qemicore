use super::*;
use cp::directional as moving;

fn derivative_invariants(
    ctx: &Ctx,
    r: cp::Reference<'_>,
    ds: &Matrix<C>,
    answer: &moving::Response,
) {
    for (spin, ch) in answer.channels().iter().enumerate() {
        let c = r.coefficients[spin];
        let dc = &ch.coefficients;
        let norm = h::matmul(
            ctx,
            &h::adjoint(ctx, c).unwrap(),
            &h::matmul(ctx, r.overlap, dc).unwrap(),
        )
        .unwrap();
        let norm = add(&norm, &h::adjoint(ctx, &norm).unwrap(), 1.);
        let norm = add(&norm, &h::congruence(ctx, ds, c).unwrap(), 1.);
        close(&norm, &Matrix::square(c.cols()), 3e-12);
        let mut p = Matrix::square(c.rows());
        for i in 0..p.rows() {
            for j in 0..p.cols() {
                p.set(
                    i,
                    j,
                    (0..r.occupied[spin])
                        .fold(C::ZERO, |s, k| s + c.get(i, k) * c.get(j, k).conj()),
                );
            }
        }
        let mul = |a: &Matrix<C>, b: &Matrix<C>| h::matmul(ctx, a, b).unwrap();
        let dp = &ch.density;
        let identity = add(
            &add(&mul(&mul(dp, r.overlap), &p), &mul(&mul(&p, ds), &p), 1.),
            &mul(&mul(&p, r.overlap), dp),
            1.,
        );
        close(&identity, dp, 4e-12);
        assert!((trace(dp, r.overlap) + trace(&p, ds)).abs() < 3e-12);
        h::validate(ctx, dp).unwrap();
        h::validate(ctx, &ch.fock).unwrap();
        h::validate(ctx, &ch.mo_fock).unwrap();
    }
    for spin in 0..if r.restricted { 1 } else { 2 } {
        for i in 0..r.occupied[spin] {
            for a in r.occupied[spin]..r.coefficients[spin].cols() {
                let mut z = answer.channels()[spin].mo_fock.get(a, i);
                if r.restricted {
                    z += answer.channels()[1].mo_fock.get(a, i);
                }
                assert!(z.abs() < 2e-10, "transported stationarity {z:?}");
            }
        }
    }
}

#[test]
fn independent_complex_metric_connection_and_static_limit() {
    let ctx = Ctx::new();
    let s = Matrix::identity(2);
    let f = two(-1., 2., C::ZERO);
    let ds = two(0.13, -0.08, C::new(0.07, 0.11));
    let v = two(0.2, -0.3, C::new(0.09, -0.04));
    let zero = Factor::new(s.clone(), 0.);
    let r = reference(&s, [&f; 2], [&s; 2], [1; 2], true);
    let result = moving::run(
        &ctx,
        r,
        moving::Perturbation {
            overlap: &ds,
            fock_explicit: [&v; 2],
        },
        &zero,
        None,
        cp::Settings::default(),
    )
    .unwrap();
    let connection = ds.get(1, 0).scale(-0.5);
    let k = (v.get(1, 0) + connection).scale(1. / 3.);
    let mut dc = scale(&ds, -0.5);
    dc.set(1, 0, connection - k);
    dc.set(0, 1, connection.conj() + k.conj());
    close(&result.channels()[0].coefficients, &dc, 2e-14);
    close(
        &result.channels()[0].density,
        &two(-0.13, 0., dc.get(1, 0).conj()),
        2e-14,
    );
    close(&result.channels()[0].fock, &v, 2e-14);
    derivative_invariants(&ctx, r, &ds, &result);
    let none = Matrix::square(2);
    let limit = moving::run(
        &ctx,
        r,
        moving::Perturbation {
            overlap: &none,
            fock_explicit: [&v; 2],
        },
        &zero,
        None,
        cp::Settings::default(),
    )
    .unwrap();
    let static_ = cp::run(
        &ctx,
        r,
        &zero,
        std::slice::from_ref(&v),
        None,
        cp::Settings::default(),
    )
    .unwrap();
    close(
        &limit.channels()[0].density,
        &static_.densities()[0][0],
        2e-14,
    );
}

#[test]
fn complex_interacting_moving_metric_matches_reconverged_hf_and_hybrid() {
    let ctx = Ctx::new();
    let (s, core, b) = data();
    let provider = Factor::new(b, 0.3);
    let ds = two(0.06, -0.04, C::new(0.02, -0.03));
    let dh = two(0.11, -0.09, C::new(-0.03, 0.08));
    let kernel = Probe::new(10);
    for use_kernel in [false, true] {
        for closed in [true, false] {
            let solve = |s: &Matrix<C>, core: &Matrix<C>| {
                let h = ham(s, core, &provider);
                let settings = scf::Settings {
                    convergence: 1e-12,
                    ..settings()
                };
                let term = use_kernel.then_some(&kernel as &dyn FockContribution<C>);
                if closed {
                    scf::run_rhf(&ctx, h, 1, settings, None, term)
                } else {
                    scf::run_uhf(&ctx, h, [1, 0], settings, None, term)
                }
                .unwrap()
            };
            let state = solve(&s, &core);
            let r = from_state(&s, &state, closed);
            let before = kernel.exchanges.load(Ordering::Relaxed);
            let result = moving::run(
                &ctx,
                r,
                moving::Perturbation {
                    overlap: &ds,
                    fock_explicit: [&dh; 2],
                },
                &provider,
                use_kernel.then_some(&kernel as &dyn FockResponse<C>),
                cp::Settings::default(),
            )
            .unwrap();
            assert_eq!(
                kernel.exchanges.load(Ordering::Relaxed),
                before + usize::from(use_kernel)
            );
            derivative_invariants(&ctx, r, &ds, &result);
            for step in [1e-4, 5e-5] {
                let plus = solve(&add(&s, &ds, step), &add(&core, &dh, step));
                let minus = solve(&add(&s, &ds, -step), &add(&core, &dh, -step));
                for spin in 0..2 {
                    let fd = |a: &Matrix<C>, b: &Matrix<C>| scale(&add(a, b, -1.), 0.5 / step);
                    close(
                        &result.channels()[spin].density,
                        &fd(&plus.channels[spin].density, &minus.channels[spin].density),
                        2e-8,
                    );
                    close(
                        &result.channels()[spin].fock,
                        &fd(&plus.channels[spin].fock, &minus.channels[spin].fock),
                        2e-8,
                    );
                    let c = r.coefficients[spin];
                    let dc = &result.channels()[spin].coefficients;
                    // Compare in the returned transport gauge, not the SCF eigensolver's phase convention.
                    let fp =
                        h::congruence(&ctx, &plus.channels[spin].fock, &add(c, dc, step)).unwrap();
                    let fm = h::congruence(&ctx, &minus.channels[spin].fock, &add(c, dc, -step))
                        .unwrap();
                    close(&result.channels()[spin].mo_fock, &fd(&fp, &fm), 2e-8);
                }
            }
        }
    }
}

#[test]
fn pure_complex_basis_motion_is_covariant_including_noncanonical_blocks() {
    let ctx = Ctx::new();
    let n = 4;
    let s = Matrix::identity(n);
    let mut f = Matrix::square(n);
    for (i, e) in [-1., -0.7, 0.4, 1.2].into_iter().enumerate() {
        f.set(i, i, C::real(e));
    }
    for (i, j, z) in [(0, 1, C::new(0.1, 0.07)), (2, 3, C::new(-0.09, 0.04))] {
        f.set(i, j, z);
        f.set(j, i, z.conj());
    }
    let a = Matrix::from_col_major(
        n,
        n,
        (0..n * n)
            .map(|i| C::new((i % 7) as f64 * 0.013 - 0.02, (i % 5) as f64 * 0.017 - 0.03))
            .collect(),
    )
    .unwrap();
    let adj = h::adjoint(&ctx, &a).unwrap();
    let ds = add(&a, &adj, 1.);
    let df = add(
        &h::matmul(&ctx, &adj, &f).unwrap(),
        &h::matmul(&ctx, &f, &a).unwrap(),
        1.,
    );
    // Assemble exact Hermiticity of the analytically paired derivative.
    let mut df = df;
    for i in 0..n {
        df.set(i, i, C::real(df.get(i, i).re));
        for j in 0..i {
            df.set(i, j, df.get(j, i).conj());
        }
    }
    let provider = Factor::new(s.clone(), 0.);
    let r = reference(&s, [&f; 2], [&s; 2], [2; 2], true);
    let result = moving::run(
        &ctx,
        r,
        moving::Perturbation {
            overlap: &ds,
            fock_explicit: [&df; 2],
        },
        &provider,
        None,
        cp::Settings::default(),
    )
    .unwrap();
    let mut p = Matrix::square(n);
    p.set(0, 0, C::ONE);
    p.set(1, 1, C::ONE);
    let expected = scale(
        &add(
            &h::matmul(&ctx, &a, &p).unwrap(),
            &h::matmul(&ctx, &p, &adj).unwrap(),
            1.,
        ),
        -1.,
    );
    close(&result.channels()[0].density, &expected, 2e-12);
    derivative_invariants(&ctx, r, &ds, &result);
}

#[test]
fn moving_metric_empty_full_spins_and_shared_asymmetric_drives() {
    let ctx = Ctx::new();
    let s = Matrix::identity(2);
    let f = two(-1., 1., C::ZERO);
    let ds = two(0.03, -0.07, C::new(-0.02, 0.06));
    let a = two(0.1, 0.2, C::new(0.05, -0.03));
    let b = two(-0.2, 0.1, C::new(-0.02, 0.04));
    let provider = Factor::new(s.clone(), 0.);
    for occ in [[0, 0], [2, 2], [2, 0]] {
        let r = reference(&s, [&f; 2], [&s; 2], occ, false);
        let result = moving::run(
            &ctx,
            r,
            moving::Perturbation {
                overlap: &ds,
                fock_explicit: [&a, &b],
            },
            &provider,
            None,
            cp::Settings::default(),
        )
        .unwrap();
        derivative_invariants(&ctx, r, &ds, &result);
        for (spin, &occupied) in occ.iter().enumerate() {
            close(
                &result.channels()[spin].density,
                &scale(&ds, if occupied == 2 { -1. } else { 0. }),
                2e-14,
            );
        }
    }
    let r = reference(&s, [&f; 2], [&s; 2], [1; 2], true);
    let kernel = Kernel::new();
    let result = moving::run(
        &ctx,
        r,
        moving::Perturbation {
            overlap: &ds,
            fock_explicit: [&a, &b],
        },
        &provider,
        Some(&kernel),
        cp::Settings::default(),
    )
    .unwrap();
    derivative_invariants(&ctx, r, &ds, &result);
    close(
        &result.channels()[0].coefficients,
        &result.channels()[1].coefficients,
        2e-14,
    );
    assert!(result.channels()[0].mo_fock.get(1, 0).abs() > 1e-3);
}

#[test]
fn moving_metric_quotas_retained_ownership_cancellation_and_worker_bits() {
    let s = Matrix::identity(2);
    let f = two(-1., 1., C::ZERO);
    let ds = two(0.1, -0.2, C::new(0.04, 0.02));
    let v = two(0.2, -0.3, C::new(0.03, -0.02));
    let r = reference(&s, [&f; 2], [&s; 2], [1; 2], true);
    let p = moving::Perturbation {
        overlap: &ds,
        fock_explicit: [&v; 2],
    };
    let settings = cp::Settings::default();
    let mut provider = Factor::new(s.clone(), 0.);
    provider.retain = true;
    let mut kernel = Kernel::new();
    kernel.mode = 6;
    let peak = moving::workspace_bytes(2, 1 << 20, settings).unwrap();
    let mut bits = None;
    for limit in [0, peak - 1] {
        let ctx = Ctx::new().with_memory_limit(limit);
        assert_eq!(
            moving::run(&ctx, r, p, &provider, Some(&kernel), settings)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for workers in [1, 2, 8] {
        let ctx = Ctx::new().with_memory_limit(peak);
        let held = ctx.reserve_memory(1).unwrap();
        assert!(moving::run(&ctx, r, p, &provider, Some(&kernel), settings).is_err());
        drop(held);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let result = pool
            .install(|| moving::run(&ctx, r, p, &provider, Some(&kernel), settings))
            .unwrap();
        assert_eq!(
            ctx.memory().used(),
            moving::output_bytes(2).unwrap() + 2 * (1 << 20)
        );
        let actual: Vec<_> = result
            .channels()
            .iter()
            .flat_map(|c| [&c.coefficients, &c.density, &c.fock, &c.mo_fock])
            .flat_map(Matrix::as_slice)
            .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
            .collect();
        if let Some(ref expected) = bits {
            assert_eq!(expected, &actual);
        } else {
            bits = Some(actual);
        }
        drop(result);
        assert_eq!(ctx.memory().used(), 2 * (1 << 20));
        provider.held.lock().unwrap().take();
        kernel.held.lock().unwrap().take();
        assert_eq!(ctx.memory().used(), 0);
    }
    for mode in [7, 8] {
        let ctx = Ctx::new();
        let mut kernel = Kernel::new();
        kernel.mode = mode;
        let err = moving::run(&ctx, r, p, &provider, Some(&kernel), settings).unwrap_err();
        assert_eq!(
            err.code(),
            if mode == 7 {
                "MEM_EXCEEDED"
            } else {
                "CANCELLED"
            }
        );
        provider.held.lock().unwrap().take();
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn moving_metric_refuses_incomplete_frames_bad_derivatives_and_affine_callbacks() {
    let ctx = Ctx::new();
    let s = Matrix::identity(2);
    let f = two(-1., 1., C::ZERO);
    let zero = Matrix::square(2);
    let provider = Factor::new(s.clone(), 0.);
    let r = reference(&s, [&f; 2], [&s; 2], [1; 2], true);
    let p = moving::Perturbation {
        overlap: &zero,
        fock_explicit: [&zero; 2],
    };
    let settings = cp::Settings::default();
    let c = Matrix::from_col_major(2, 1, vec![C::ONE, C::ZERO]).unwrap();
    assert!(
        moving::run(
            &ctx,
            cp::Reference {
                coefficients: [&c; 2],
                ..r
            },
            p,
            &provider,
            None,
            settings
        )
        .is_err()
    );
    for bad in [
        two(0., 0., C::real(f64::NAN)),
        Matrix::square(1),
        Matrix::from_col_major(2, 2, vec![C::I, C::ZERO, C::ZERO, C::ZERO]).unwrap(),
    ] {
        for direction in [
            moving::Perturbation { overlap: &bad, ..p },
            moving::Perturbation {
                fock_explicit: [&bad; 2],
                ..p
            },
        ] {
            assert!(moving::run(&ctx, r, direction, &provider, None, settings).is_err());
            assert_eq!(ctx.memory().used(), 0);
        }
    }
    for mode in 1..=5 {
        let mut kernel = Kernel::new();
        kernel.mode = mode;
        assert!(moving::run(&ctx, r, p, &provider, Some(&kernel), settings).is_err());
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(moving::output_bytes(usize::MAX).is_err());
    assert!(moving::workspace_bytes(2, u64::MAX, settings).is_err());
    ctx.cancel_token().cancel();
    assert_eq!(
        moving::run(&ctx, r, p, &provider, None, settings)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
