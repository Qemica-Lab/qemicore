use super::*;
use qemicore_dft::xc::XcPotential;

fn entries(v: &XcPotential<C>) -> Vec<C> {
    v.alpha()
        .as_slice()
        .iter()
        .chain(v.beta().as_slice())
        .copied()
        .collect()
}
fn bits(v: &XcPotential<C>) -> Vec<u64> {
    entries(v)
        .iter()
        .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
        .collect()
}
fn displaced(p: &Matrix<C>, d: &Matrix<C>, h: f64) -> Matrix<C> {
    // Build from the upper triangle to preserve the exact input contract.
    matrix(
        p.get(0, 0).re + h * d.get(0, 0).re,
        p.get(1, 1).re + h * d.get(1, 1).re,
        p.get(0, 1) + d.get(0, 1).scale(h),
    )
}
fn trace(a: &Matrix<C>, b: &Matrix<C>) -> f64 {
    let mut value = 0.;
    for i in 0..2 {
        for j in 0..2 {
            value += (a.get(i, j) * b.get(j, i)).re;
        }
    }
    value
}
fn make(ctx: &Ctx, gga: bool) -> ComplexIntegrator {
    let (p, w) = grid(65);
    ComplexIntegrator::new(ctx, Box::new(Polynomial(gga)), &Waves::default(), &p, &w, 0).unwrap()
}

#[test]
fn complex_fourier_hessian_all_hermitian_directions_and_reciprocity() {
    let ctx = Ctx::new();
    let [a, b] = densities();
    for gga in [false, true] {
        let xc = make(&ctx, gga);
        for spin in 0..2 {
            for slot in 0..4 {
                let mut d = [Matrix::zeros(2, 2), Matrix::zeros(2, 2)];
                d[spin] = match slot {
                    0 => matrix(1., 0., C::ZERO),
                    1 => matrix(0., 1., C::ZERO),
                    2 => matrix(0., 0., C::ONE),
                    _ => matrix(0., 0., C::new(0., 1.)),
                };
                let action = xc.response(&ctx, [&a, &b], [&d[0], &d[1]]).unwrap();
                hermitian(action.alpha());
                hermitian(action.beta());
                assert!(
                    (trace(action.alpha(), &d[0]) + trace(action.beta(), &d[1])
                        - 2. * oracle(&d[0], &d[1], gga))
                    .abs()
                        < 3e-12
                );
                for h in [1e-4, 5e-5] {
                    let plus = xc
                        .evaluate(&ctx, &displaced(&a, &d[0], h), &displaced(&b, &d[1], h))
                        .unwrap();
                    let minus = xc
                        .evaluate(&ctx, &displaced(&a, &d[0], -h), &displaced(&b, &d[1], -h))
                        .unwrap();
                    for ((p, m), v) in entries(&plus.potential)
                        .iter()
                        .zip(entries(&minus.potential))
                        .zip(entries(&action))
                    {
                        assert!(((*p - m).scale(0.5 / h) - v).abs() < 3e-9);
                    }
                }
            }
        }
        let u = xc.response(&ctx, [&a, &b], [&a, &b]).unwrap();
        let v = xc.response(&ctx, [&a, &b], [&b, &a]).unwrap();
        assert!(
            (trace(u.alpha(), &b) + trace(u.beta(), &a)
                - trace(v.alpha(), &a)
                - trace(v.beta(), &b))
            .abs()
                < 3e-12
        );
        assert_eq!(
            bits(&xc.response_closed(&ctx, &a, &b).unwrap()),
            bits(&xc.response(&ctx, [&a, &a], [&b, &b]).unwrap())
        );
    }
}

#[test]
fn complex_response_phase_covariance_and_real_limit() {
    let ctx = Ctx::new();
    let (p, mut w) = grid(65);
    let [a, b] = densities();
    for (p, w) in p.iter().zip(&mut w) {
        *w *= 0.2 + 0.7 * p[0].as_bohr().sin();
    }
    let phases = [C::new(0.8, 0.6), C::new(0.6, -0.8)];
    let transform = |p: &Matrix<C>| {
        matrix(
            p.get(0, 0).re,
            p.get(1, 1).re,
            phases[0].conj() * p.get(0, 1) * phases[1],
        )
    };
    let original = ComplexIntegrator::new(
        &ctx,
        Box::new(Polynomial(true)),
        &Waves::default(),
        &p,
        &w,
        0,
    )
    .unwrap();
    let shifted = ComplexIntegrator::new(
        &ctx,
        Box::new(Polynomial(true)),
        &Waves {
            phases,
            ..Waves::default()
        },
        &p,
        &w,
        0,
    )
    .unwrap();
    let base = original.response(&ctx, [&a, &b], [&b, &a]).unwrap();
    let shift = shifted
        .response(
            &ctx,
            [&transform(&a), &transform(&b)],
            [&transform(&b), &transform(&a)],
        )
        .unwrap();
    for (p, q) in [(base.alpha(), shift.alpha()), (base.beta(), shift.beta())] {
        for (a, b) in transform(p).as_slice().iter().zip(q.as_slice()) {
            assert!((*a - *b).abs() < 3e-13);
        }
    }
    let (x, w) = qemicore_tensor::quadrature::gauss_legendre(7);
    let p: Vec<_> = x
        .into_iter()
        .map(|x| [Length::bohr(x), Length::bohr(0.), Length::bohr(0.)])
        .collect();
    let a = Matrix::from_col_major(2, 2, vec![0.8, 0.1, 0.1, 0.4]).unwrap();
    let b = Matrix::from_col_major(2, 2, vec![0.3, -0.04, -0.04, 0.2]).unwrap();
    let lift = |p: &Matrix<f64>| {
        Matrix::from_col_major(2, 2, p.as_slice().iter().copied().map(C::real).collect()).unwrap()
    };
    for gga in [false, true] {
        let real =
            Integrator::<f64>::new(&ctx, Box::new(Polynomial(gga)), &RealLine, &p, &w, 0).unwrap();
        let complex =
            ComplexIntegrator::new(&ctx, Box::new(Polynomial(gga)), &Lift, &p, &w, 0).unwrap();
        let r = real.response(&ctx, [&a, &b], [&b, &a]).unwrap();
        let c = complex
            .response(&ctx, [&lift(&a), &lift(&b)], [&lift(&b), &lift(&a)])
            .unwrap();
        for (&r, c) in r
            .alpha()
            .as_slice()
            .iter()
            .chain(r.beta().as_slice())
            .zip(entries(&c))
        {
            assert!((C::real(r) - c).abs() < 3e-13);
        }
    }
}

#[test]
fn native_complex_response_at_uniform_density_keeps_gga_gradient_variation() {
    let ctx = Ctx::new();
    let (p, w) = grid(65);
    let a = matrix(0.7, 0., C::ZERO);
    let b = matrix(0.3, 0., C::ZERO);
    let da = matrix(0.04, -0.01, C::new(0.02, -0.03));
    let db = matrix(-0.01, 0.02, C::new(-0.01, 0.01));
    for f in [
        Box::new(Svwn) as Box<dyn Functional>,
        Box::new(Pbe),
        Box::new(Pbe0),
    ] {
        let d = Density {
            rho_alpha: 0.7,
            rho_beta: 0.3,
            ..Density::default()
        };
        let local = f
            .linearize(
                &d,
                &Density {
                    rho_alpha: 0.03,
                    rho_beta: 0.01,
                    ..Density::default()
                },
            )
            .unwrap();
        let xc = ComplexIntegrator::new(&ctx, f, &Waves::default(), &p, &w, 0).unwrap();
        let response = xc.response(&ctx, [&a, &b], [&da, &db]).unwrap();
        // The density variation's constant Fourier component fixes both diagonal
        // entries independently; oscillatory and gradient parts integrate to zero.
        for (v, expected) in [
            (response.alpha(), local.change.v_rho_alpha),
            (response.beta(), local.change.v_rho_beta),
        ] {
            for i in 0..2 {
                assert!((v.get(i, i).re - TAU * expected).abs() < 3e-13);
            }
        }
        for h in [1e-3, 5e-4] {
            let plus = xc
                .evaluate(&ctx, &displaced(&a, &da, h), &displaced(&b, &db, h))
                .unwrap();
            let minus = xc
                .evaluate(&ctx, &displaced(&a, &da, -h), &displaced(&b, &db, -h))
                .unwrap();
            for ((p, m), v) in entries(&plus.potential)
                .iter()
                .zip(entries(&minus.potential))
                .zip(entries(&response))
            {
                assert!(((*p - m).scale(0.5 / h) - v).abs() < 2e-8);
            }
        }
    }
}

#[test]
fn complex_response_multi_mib_quotas_and_worker_identity() {
    let owner = Ctx::new();
    // PointTerm storage is smaller than four complex basis-value tables;
    // use enough points to exceed two MiB in the transient response too.
    let (p, w) = grid(32769);
    let [a, b] = densities();
    let xc = ComplexIntegrator::new(
        &owner,
        Box::new(Polynomial(true)),
        &Waves::default(),
        &p,
        &w,
        0,
    )
    .unwrap();
    let bytes = xc.response_workspace_bytes(false).unwrap();
    assert!(bytes > 2 * (1 << 20));
    let mut expected = None;
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let actual = pool.install(|| bits(&xc.response(&Ctx::new(), [&a, &b], [&b, &a]).unwrap()));
        if let Some(e) = &expected {
            assert_eq!(e, &actual);
        } else {
            expected = Some(actual);
        }
    }
    for closed in [false, true] {
        let bytes = xc.response_workspace_bytes(closed).unwrap();
        for short in [true, false] {
            let work = Ctx::new().with_memory_limit(bytes - u64::from(short));
            let result = if closed {
                xc.response_closed(&work, &a, &b)
            } else {
                xc.response(&work, [&a, &b], [&b, &a])
            };
            if short {
                assert_eq!(result.unwrap_err().code(), "MEM_EXCEEDED");
            } else {
                result.unwrap();
            }
            assert_eq!(work.memory().used(), 0);
        }
        let work = Ctx::new().with_memory_limit(bytes);
        let _occupied = work.reserve_memory(1).unwrap();
        let result = if closed {
            xc.response_closed(&work, &a, &b)
        } else {
            xc.response(&work, [&a, &b], [&b, &a])
        };
        assert_eq!(result.unwrap_err().code(), "MEM_EXCEEDED");
        assert_eq!(work.memory().used(), 1);
    }
}

#[test]
fn complex_response_hermitian_refusals_empty_rules_and_cancellation() {
    let owner = Ctx::new();
    let [a, b] = densities();
    let xc = make(&owner, true);
    for (i, j, z) in [
        (0, 0, C::new(0.8, 1e-15)),
        (0, 1, C::ONE),
        (0, 0, C::real(f64::NAN)),
    ] {
        let mut bad = a.clone();
        bad.set(i, j, z);
        assert_eq!(
            xc.response(&Ctx::new(), [&a, &b], [&bad, &a])
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            xc.response(&Ctx::new(), [&bad, &b], [&b, &a])
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
    }
    let empty: Vec<[Length; 3]> = vec![];
    let zero = ComplexIntegrator::new(
        &owner,
        Box::new(Polynomial(true)),
        &Waves::default(),
        &empty,
        &[],
        0,
    )
    .unwrap();
    assert!(
        entries(&zero.response(&Ctx::new(), [&a, &b], [&b, &a]).unwrap())
            .iter()
            .all(|&x| x == C::ZERO)
    );
    let caller = Ctx::new();
    caller.cancel_token().cancel();
    assert_eq!(
        xc.response(&caller, [&a, &b], [&b, &a]).unwrap_err().code(),
        "CANCELLED"
    );
    owner.cancel_token().cancel();
    assert_eq!(
        xc.response(&Ctx::new(), [&a, &b], [&b, &a])
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}
