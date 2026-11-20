use super::*;
use crate::driver::{density_from_coefficients, diagonalize, trace_product};
use qemicore_ints::{Repulsion, eri_index};
use qemicore_tensor::linalg;

mod fixture;
mod guards;
use fixture::{Fixture, Kernel, diagonal, near, oracle, symmetric};

// Independent self-consistency iteration, not the production response solver.
fn reconverge(fixture: &Fixture, t: f64) -> ([Matrix<f64>; 2], [Matrix<f64>; 2]) {
    let ctx = Ctx::new();
    let s = fixture.c.axpy(t, &fixture.ds).unwrap();
    let x = linalg::sqrt_inv_sym(&ctx, &s, 1e-12).unwrap();
    let h = [
        fixture.h[0].axpy(t, &fixture.dh[0]).unwrap(),
        fixture.h[1].axpy(t, &fixture.dh[1]).unwrap(),
    ];
    let mut p = fixture.density();
    for _ in 0..200 {
        let f = oracle(&h, fixture.eri.as_dense().unwrap(), &p, &fixture.kernel, t);
        let next = std::array::from_fn(|spin| {
            let (_, c) = diagonalize(&ctx, &f[spin], &x).unwrap();
            density_from_coefficients(&c, fixture.occupied[spin], 4, 1.0)
        });
        let change = next
            .iter()
            .zip(&p)
            .map(|(a, b)| a.axpy(-1.0, b).unwrap().max_abs())
            .fold(0.0_f64, f64::max);
        p = next;
        if change < 2e-14 {
            return (p, f);
        }
    }
    panic!("independent KS fixed point did not converge");
}

fn identities(f: &Fixture, r: &Response<'_>) {
    let p = f.density();
    for (spin, ch) in r.spin.iter().enumerate() {
        near(
            &ch.coefficients
                .transpose()
                .axpy(1.0, &ch.coefficients)
                .unwrap()
                .axpy(1.0, &f.ds)
                .unwrap(),
            &Matrix::zeros(4, 4),
            2e-13,
        );
        assert!((trace_product(&ch.density, &f.c) + trace_product(&p[spin], &f.ds)).abs() < 2e-12);
        let defect = ch
            .density
            .matmul(&p[spin])
            .unwrap()
            .axpy(1.0, &p[spin].matmul(&ch.density).unwrap())
            .unwrap()
            .axpy(
                1.0,
                &p[spin].matmul(&f.ds).unwrap().matmul(&p[spin]).unwrap(),
            )
            .unwrap()
            .axpy(-1.0, &ch.density)
            .unwrap();
        near(&defect, &Matrix::zeros(4, 4), 2e-12);
        for a in f.occupied[spin]..4 {
            for i in 0..f.occupied[spin] {
                assert!(ch.mo_fock.get(a, i).abs() < 2e-9);
            }
        }
    }
}

#[test]
fn moving_metric_hybrid_and_nonlinear_xc_match_independent_reconvergence() {
    // Fixed before execution: both steps must agree within 2e-7, not best-of-two.
    for exchange in [0.0, 0.25, 1.0] {
        let f = Fixture::new(Kernel {
            exchange,
            ..Kernel::default()
        });
        let ctx = Ctx::new();
        let r = solve_uks(&ctx, f.reference(), f.perturbation(), &f.kernel).unwrap();
        identities(&f, &r);
        assert!(r.residual <= super::super::TOLERANCE);
        for step in [1e-4, 5e-5] {
            let (pp, fp) = reconverge(&f, step);
            let (pm, fm) = reconverge(&f, -step);
            for spin in 0..2 {
                near(
                    &r.spin[spin].density,
                    &soscf::scaled(&pp[spin].axpy(-1.0, &pm[spin]).unwrap(), 0.5 / step),
                    2e-7,
                );
                near(
                    &r.spin[spin].fock,
                    &soscf::scaled(&fp[spin].axpy(-1.0, &fm[spin]).unwrap(), 0.5 / step),
                    2e-7,
                );
            }
        }
        assert_eq!(ctx.memory().used(), output_bytes(4).unwrap());
        drop(r);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn shared_restricted_response_and_hf_limits() {
    let c = Matrix::identity(2);
    let f = diagonal(&[-1.0, 2.0]);
    let ds = symmetric(2, 0.1);
    let dv = symmetric(2, -0.2);
    let eri = Repulsion::Dense(vec![0.0; 16]);
    let reference = hf::Reference {
        overlap: &c,
        fock: &f,
        coefficients: &c,
        occupied: 1,
        repulsion: &eri,
    };
    let perturbation = hf::Perturbation {
        overlap: &ds,
        fock_explicit: &dv,
    };
    let ctx = Ctx::new();
    let kernel = Kernel {
        coupling: [[0.4, 0.7], [-0.1, 0.6]],
        quadratic: 0.0,
        exchange: 0.0,
    };
    let r = solve_rks(&ctx, reference, perturbation, &kernel).unwrap();
    near(&r.spin[0].density, &r.spin[1].density, 1e-14);
    near(&r.spin[0].coefficients, &r.spin[1].coefficients, 1e-14);
    // Direct scalar inversion of the shared equation includes XC acting on
    // the metric density, which has off-diagonal -S'_10/2 and diagonal -S'_00.
    let sum: f64 = kernel.coupling.iter().flatten().sum();
    let drive = 2.0 * dv.get(1, 0) - ds.get(1, 0) * (1.0 + 0.5 * sum);
    let k = -drive / (6.0 + sum);
    assert!((r.spin[0].coefficients.get(1, 0) - (k - 0.5 * ds.get(1, 0))).abs() < 2e-13);
    assert!((r.spin[0].mo_fock.get(1, 0) + r.spin[1].mo_fock.get(1, 0)).abs() < 2e-12);
    let kernel = Kernel::hf();
    let ks = solve_rks(&ctx, reference, perturbation, &kernel).unwrap();
    let rhf = hf::solve(&ctx, reference, perturbation).unwrap();
    near(
        &ks.spin[0].density.axpy(1.0, &ks.spin[1].density).unwrap(),
        &rhf.density,
        2e-12,
    );
    let fixture = Fixture::new(kernel);
    let ks = solve_uks(
        &ctx,
        fixture.reference(),
        fixture.perturbation(),
        &fixture.kernel,
    )
    .unwrap();
    let uhf = hf::unrestricted::solve(
        &ctx,
        fixture.reference(),
        hf::unrestricted::Perturbation {
            overlap: &fixture.ds,
            fock_explicit: fixture.df.each_ref(),
        },
    )
    .unwrap();
    for s in 0..2 {
        near(&ks.spin[s].density, &uhf.spin[s].density, 2e-10);
    }
}

fn bits(r: &Response<'_>) -> Vec<u64> {
    r.spin
        .iter()
        .flat_map(|s| [&s.coefficients, &s.density, &s.fock, &s.mo_fock])
        .flat_map(Matrix::as_slice)
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn gauge_covariance_linearity_fitted_provider_and_thread_bits() {
    let f = Fixture::new(Kernel::default());
    let ctx = Ctx::new();
    let base = solve_uks(&ctx, f.reference(), f.perturbation(), &f.kernel).unwrap();
    let mut gauge = [Matrix::identity(4), Matrix::identity(4)];
    for (spin, first, angle) in [(0, 0, 0.4_f64), (0, 2, -0.3), (1, 1, 0.6)] {
        let (s, c) = angle.sin_cos();
        gauge[spin].set(first, first, c);
        gauge[spin].set(first + 1, first + 1, c);
        gauge[spin].set(first + 1, first, s);
        gauge[spin].set(first, first + 1, -s);
    }
    let rotated = solve_uks(
        &ctx,
        Reference {
            coefficients: gauge.each_ref(),
            ..f.reference()
        },
        f.perturbation(),
        &f.kernel,
    )
    .unwrap();
    for (s, gauge) in gauge.iter().enumerate() {
        near(&rotated.spin[s].density, &base.spin[s].density, 2e-10);
        near(
            &rotated.spin[s].coefficients,
            &base.spin[s].coefficients.matmul(gauge).unwrap(),
            2e-10,
        );
    }
    let ds = soscf::scaled(&f.ds, -0.4);
    let df = f.df.each_ref().map(|x| soscf::scaled(x, -0.4));
    let scaled = solve_uks(
        &ctx,
        f.reference(),
        Perturbation {
            overlap: &ds,
            fock_explicit: df.each_ref(),
        },
        &f.kernel,
    )
    .unwrap();
    for s in 0..2 {
        near(
            &scaled.spin[s].density,
            &soscf::scaled(&base.spin[s].density, -0.4),
            2e-10,
        );
    }
    let b = symmetric(4, 0.13);
    let fitted = Repulsion::Fitted(qemicore_ints::df::Fitted {
        nbf: 4,
        naux: 1,
        naux_offered: 1,
        b: b.as_slice().to_vec(),
    });
    let r = solve_uks(
        &ctx,
        Reference {
            repulsion: &fitted,
            ..f.reference()
        },
        f.perturbation(),
        &f.kernel,
    )
    .unwrap();
    for s in 0..2 {
        near(&r.spin[s].density, &base.spin[s].density, 2e-10);
    }
    for threads in [1, 2, 8] {
        let got = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let ctx = Ctx::new();
                bits(&solve_uks(&ctx, f.reference(), f.perturbation(), &f.kernel).unwrap())
            });
        assert_eq!(got, bits(&base));
    }
}

#[test]
fn admission_cancellation_and_reference_refusals_release_every_reservation() {
    let f = Fixture::new(Kernel::default());
    let bytes = workspace_bytes(4, &f.kernel).unwrap();
    assert_eq!(
        bytes,
        super::estimate_workspace_bytes(4, f.kernel.response_workspace_bytes().unwrap()).unwrap()
    );
    assert!(super::estimate_workspace_bytes(4, u64::MAX).is_err());
    let ctx = Ctx::new().with_memory_limit(bytes);
    let r = solve_uks(&ctx, f.reference(), f.perturbation(), &f.kernel).unwrap();
    assert_eq!(ctx.memory().used(), output_bytes(4).unwrap());
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        solve_uks(&ctx, f.reference(), f.perturbation(), &f.kernel)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new();
    ctx.cancel_token().cancel();
    assert_eq!(
        solve_uks(&ctx, f.reference(), f.perturbation(), &f.kernel)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let ctx = Ctx::new();
    for matrix in [Matrix::zeros(4, 3), soscf::scaled(&f.c, 0.9)] {
        assert!(
            solve_uks(
                &ctx,
                Reference {
                    coefficients: [&matrix; 2],
                    ..f.reference()
                },
                f.perturbation(),
                &f.kernel
            )
            .is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let bad_f = f.f[0].axpy(0.1, &f.ds).unwrap();
    assert!(
        solve_uks(
            &ctx,
            Reference {
                fock: [&bad_f, &f.f[1]],
                ..f.reference()
            },
            f.perturbation(),
            &f.kernel
        )
        .is_err()
    );
    for value in [f64::NAN, 0.3] {
        let mut ds = f.ds.clone();
        ds.set(0, 1, value);
        assert!(
            solve_uks(
                &ctx,
                f.reference(),
                Perturbation {
                    overlap: &ds,
                    ..f.perturbation()
                },
                &f.kernel
            )
            .is_err()
        );
    }
    assert_eq!(ctx.memory().used(), 0);
    assert!(workspace_bytes(0, &f.kernel).is_err());
    assert!(workspace_bytes(usize::MAX, &f.kernel).is_err());
}

#[test]
fn empty_and_fully_occupied_channels_keep_metric_transport() {
    let ctx = Ctx::new();
    for occupied in [[0, 0], [4, 0], [4, 4], [1, 0]] {
        let mut f = Fixture::new(Kernel::default());
        f.occupied = occupied;
        let r = solve_uks(&ctx, f.reference(), f.perturbation(), &f.kernel).unwrap();
        identities(&f, &r);
        if occupied[1] == 0 {
            near(&r.spin[1].density, &Matrix::zeros(4, 4), 1e-15);
        }
        if occupied[0] == 4 {
            near(&r.spin[0].density, &soscf::scaled(&f.ds, -1.0), 2e-13);
        }
        if occupied[0] == 4 || occupied[0] == 0 {
            assert_eq!(r.iterations, 0);
        }
    }
}
