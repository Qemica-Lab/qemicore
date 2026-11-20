use super::*;
use qemicore_dft::{functional::kernel::LinearizedValue, xc::XcPotential};

#[path = "response/relaxed.rs"]
mod relaxed;

#[path = "response/moving_metric.rs"]
mod moving_metric;

#[path = "response/directional.rs"]
mod directional;

fn entries(v: &XcPotential) -> Vec<f64> {
    v.alpha()
        .as_slice()
        .iter()
        .chain(v.beta().as_slice())
        .copied()
        .collect()
}
fn trace(a: &Matrix<f64>, b: &Matrix<f64>) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(a, b)| a * b)
        .sum()
}

#[test]
fn shared_fock_response_trait_preserves_spin_factors_and_admission() {
    use qemicore_scf::fock::FockResponse;
    let ctx = Ctx::new();
    let [a, b] = densities();
    let xc = make(&ctx, true);
    let callback: &dyn FockResponse = &xc;
    assert_eq!(
        callback.response_workspace_bytes().unwrap(),
        xc.response_workspace_bytes(false).unwrap()
    );
    let expected = xc.response(&ctx, [&a, &b], [&b, &a]).unwrap();
    let actual = callback.response(&ctx, [&a, &b], [&b, &a]).unwrap();
    for (a, b) in [
        (actual.alpha(), expected.alpha()),
        (actual.beta(), expected.beta()),
    ] {
        assert_eq!(
            a.as_slice().iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.as_slice().iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
    let short = Ctx::new().with_memory_limit(callback.response_workspace_bytes().unwrap() - 1);
    assert_eq!(
        callback
            .response(&short, [&a, &b], [&b, &a])
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    let caller = Ctx::new();
    caller.cancel_token().cancel();
    assert_eq!(
        callback
            .response(&caller, [&a, &b], [&b, &a])
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn independent_polynomial_hessian_and_two_step_potential_differences() {
    let ctx = Ctx::new();
    let [a, b] = densities();
    for gga in [false, true] {
        let xc = make(&ctx, gga);
        for spin in 0..2 {
            for slot in 0..3 {
                let mut d = [Matrix::zeros(2, 2), Matrix::zeros(2, 2)];
                match slot {
                    0 => d[spin].set(0, 0, 1.),
                    1 => d[spin].set(1, 1, 1.),
                    _ => {
                        d[spin].set(0, 1, 1.);
                        d[spin].set(1, 0, 1.);
                    }
                }
                let action = xc.response(&ctx, [&a, &b], [&d[0], &d[1]]).unwrap();
                let curvature = trace(action.alpha(), &d[0]) + trace(action.beta(), &d[1]);
                assert!((curvature - 2. * oracle(&d[0], &d[1], gga)).abs() < 3e-13);
                for h in [1e-4, 5e-5] {
                    let plus = xc
                        .evaluate(&ctx, &a.axpy(h, &d[0]).unwrap(), &b.axpy(h, &d[1]).unwrap())
                        .unwrap();
                    let minus = xc
                        .evaluate(
                            &ctx,
                            &a.axpy(-h, &d[0]).unwrap(),
                            &b.axpy(-h, &d[1]).unwrap(),
                        )
                        .unwrap();
                    for ((p, m), exact) in entries(&plus.potential)
                        .iter()
                        .zip(entries(&minus.potential))
                        .zip(entries(&action))
                    {
                        assert!(((p - m) / (2. * h) - exact).abs() < 3e-10);
                    }
                }
            }
        }
        let closed = xc.response_closed(&ctx, &a, &b).unwrap();
        let open = xc.response(&ctx, [&a, &a], [&b, &b]).unwrap();
        assert_eq!(
            entries(&closed)
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            entries(&open)
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        let u = xc.response(&ctx, [&a, &b], [&a, &b]).unwrap();
        let v = xc.response(&ctx, [&a, &b], [&b, &a]).unwrap();
        assert!(
            (trace(u.alpha(), &b) + trace(u.beta(), &a)
                - trace(v.alpha(), &a)
                - trace(v.beta(), &b))
            .abs()
                < 3e-13
        );
    }
}

#[test]
fn response_worker_bits_signed_rules_empty_rules_and_admission() {
    let ctx = Ctx::new();
    let (points, mut weights) = grid(9);
    weights[2] *= -0.5;
    weights[4] = 0.;
    let xc = Integrator::new(
        &ctx,
        Box::new(FunctionalPolynomial(true)),
        &Polynomial::default(),
        &points,
        &weights,
        0,
    )
    .unwrap();
    let [a, b] = densities();
    let expected = entries(&xc.response(&ctx, [&a, &b], [&b, &a]).unwrap());
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let actual = pool.install(|| entries(&xc.response(&ctx, [&a, &b], [&b, &a]).unwrap()));
        assert_eq!(
            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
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
    let points: Vec<[Length; 3]> = vec![];
    let empty = Integrator::new(
        &ctx,
        Box::new(FunctionalPolynomial(true)),
        &Polynomial::default(),
        &points,
        &[],
        0,
    )
    .unwrap();
    assert!(
        entries(&empty.response(&ctx, [&a, &b], [&b, &a]).unwrap())
            .iter()
            .all(|&x| x == 0.)
    );
}

struct BadKernel {
    mode: usize,
    cancel: Option<Ctx>,
}
impl Functional for BadKernel {
    fn name(&self) -> &'static str {
        "checked-response"
    }
    fn needs_gradient(&self) -> bool {
        true
    }
    fn evaluate(&self, d: &Density) -> Value {
        FunctionalPolynomial(true).evaluate(d)
    }
    fn linearize(&self, d: &Density, delta: &Density) -> Result<LinearizedValue> {
        if let Some(ctx) = &self.cancel {
            ctx.cancel_token().cancel();
        }
        let mut v = FunctionalPolynomial(true).linearize(d, delta)?;
        let out = if self.mode < 6 {
            &mut v.potential
        } else {
            &mut v.change
        };
        match self.mode % 6 {
            0 => out.e = f64::NAN,
            1 => out.v_rho_alpha = f64::INFINITY,
            2 => out.v_rho_beta = f64::NAN,
            3 => out.v_sigma_aa = f64::NAN,
            4 => out.v_sigma_ab = f64::NAN,
            _ => out.v_sigma_bb = f64::NAN,
        }
        if self.mode == 12 {
            v = FunctionalPolynomial(true).linearize(d, delta)?;
            v.change.v_rho_beta += 1.;
        }
        if self.mode == 13 {
            v = FunctionalPolynomial(true).linearize(d, delta)?;
            v.potential.v_sigma_bb += 1.;
        }
        if self.mode == 14 {
            v = FunctionalPolynomial(true).linearize(d, delta)?;
        }
        Ok(v)
    }
}

#[test]
fn response_refuses_all_nonfinite_kernel_fields_closed_mismatch_and_invalid_matrices() {
    let ctx = Ctx::new();
    let (p, w) = grid(5);
    let [a, b] = densities();
    for mode in 0..14 {
        let xc = Integrator::new(
            &ctx,
            Box::new(BadKernel { mode, cancel: None }),
            &Polynomial::default(),
            &p,
            &w,
            0,
        )
        .unwrap();
        assert_eq!(
            xc.response_closed(&ctx, &a, &b).unwrap_err().code(),
            if mode < 12 {
                "NUMERIC"
            } else {
                "INVALID_INPUT"
            }
        );
    }
    let xc = make(&ctx, true);
    let mut asymmetric = b.clone();
    asymmetric.set(0, 1, 0.1);
    let mut nonfinite = b.clone();
    nonfinite.set(0, 0, f64::NAN);
    for bad in [asymmetric, nonfinite, Matrix::zeros(1, 1)] {
        assert_eq!(
            xc.response(&ctx, [&a, &b], [&bad, &b]).unwrap_err().code(),
            "INVALID_INPUT"
        );
        assert_eq!(
            xc.response(&ctx, [&bad, &b], [&a, &b]).unwrap_err().code(),
            "INVALID_INPUT"
        );
    }
    let negative = a.axpy(-2., &a).unwrap();
    assert_eq!(
        xc.response(&ctx, [&negative, &b], [&a, &b])
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    let huge = Matrix::from_col_major(2, 2, vec![1e308; 4]).unwrap();
    assert!(xc.response(&ctx, [&a, &b], [&huge, &huge]).is_err());
}

#[test]
fn response_cancellation_during_kernel_call_refunds_owner_and_caller_quotas() {
    let (p, w) = grid(513);
    let [a, b] = densities();
    for cancel_owner in [false, true] {
        let owner = Ctx::new();
        let caller = Ctx::new();
        let target = if cancel_owner {
            owner.clone()
        } else {
            caller.clone()
        };
        let xc = Integrator::new(
            &owner,
            Box::new(BadKernel {
                mode: 14,
                cancel: Some(target),
            }),
            &Polynomial::default(),
            &p,
            &w,
            0,
        )
        .unwrap();
        let retained = owner.memory().used();
        assert_eq!(
            xc.response(&caller, [&a, &b], [&b, &a]).unwrap_err().code(),
            "CANCELLED"
        );
        assert_eq!(caller.memory().used(), 0);
        assert_eq!(owner.memory().used(), retained);
        drop(xc);
        assert_eq!(owner.memory().used(), 0);
    }
}
