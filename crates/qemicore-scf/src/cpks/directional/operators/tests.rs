use super::*;
use crate::{
    fock::{Contribution, Density, Evaluated, FockContribution},
    soscf,
};
use qemicore_common::QError;
use qemicore_ints::{Repulsion, eri_index};
use qemicore_tensor::{
    mean_field::{SpinPair, TwoElectron},
    operator::matrix_bytes,
};
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

fn matrix(a: f64, b: f64, c: f64) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, vec![a, b, b, c]).unwrap()
}
fn near(a: &Matrix<f64>, b: &Matrix<f64>, tolerance: f64) {
    let defect = a.axpy(-1., b).unwrap().max_abs();
    assert!(defect < tolerance, "defect {defect}, tolerance {tolerance}");
}
fn bits(r: &Response<'_>) -> Vec<u64> {
    r.spin
        .iter()
        .flat_map(|s| [&s.coefficients, &s.density, &s.fock, &s.mo_fock])
        .flat_map(Matrix::as_slice)
        .map(|x| x.to_bits())
        .chain([r.residual.to_bits()])
        .collect()
}

// Direct separable contractions, not a Repulsion adapter or dense conversion.
struct Factor {
    b: Matrix<f64>,
    scratch: u64,
    mode: u8,
    retained: Mutex<Option<Ctx>>,
}
impl Factor {
    fn new() -> Self {
        Self {
            b: matrix(0.2, 0., 0.3),
            scratch: 0,
            mode: 0,
            retained: Mutex::new(None),
        }
    }
    fn input(&self) -> Interaction<'_> {
        Interaction {
            operator: self,
            extra_workspace_bytes: 0,
        }
    }
    fn dense(&self) -> Repulsion {
        let mut eri = vec![0.; 16];
        for p in 0..2 {
            for q in 0..2 {
                for r in 0..2 {
                    for s in 0..2 {
                        eri[eri_index(2, p, q, r, s)] = self.b.get(p, q) * self.b.get(r, s);
                    }
                }
            }
        }
        Repulsion::Dense(eri)
    }
}
impl TwoElectron for Factor {
    type Value = f64;
    fn build_g(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        let (j, k) = self.build_jk(ctx, p)?;
        j.axpy(-0.5, &k)
    }
    fn build_j(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        Ok(self.build_jk(ctx, p)?.0)
    }
    fn build_jk(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        ctx.check_cancelled()?;
        let _scratch = if self.scratch == 0 {
            None
        } else {
            Some(ctx.reserve_memory(self.scratch)?)
        };
        match self.mode {
            1 => *self.retained.lock().unwrap() = Some(ctx.clone()),
            2 => {
                ctx.cancel_token().cancel();
                ctx.check_cancelled()?;
            }
            3 => {
                return Err(QError::Unsupported {
                    what: "test-provider".into(),
                    hint: None,
                });
            }
            _ => {}
        }
        let trace: f64 = self
            .b
            .as_slice()
            .iter()
            .zip(p.as_slice())
            .map(|(a, b)| a * b)
            .sum();
        Ok((
            soscf::scaled(&self.b, trace),
            self.b.matmul(p)?.matmul(&self.b)?,
        ))
    }
    fn build_jk_pair(&self, ctx: &Ctx, a: &Matrix<f64>, b: &Matrix<f64>) -> Result<SpinPair<f64>> {
        let (ja, ka) = self.build_jk(ctx, a)?;
        let (jb, kb) = self.build_jk(ctx, b)?;
        Ok((ja, ka, jb, kb))
    }
    fn build_exchange_general(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        Ok(self.build_jk(ctx, p)?.1)
    }
}

mod callback {
    use super::*;
    pub(super) struct Kernel {
        pub coupling: [[f64; 2]; 2],
        pub exchange: f64,
        pub mode: u8,
        pub fractions: AtomicUsize,
        pub estimates: AtomicUsize,
        pub retained: Mutex<Option<Ctx>>,
    }
    impl Kernel {
        pub(super) fn new(coupling: [[f64; 2]; 2]) -> Self {
            Self {
                coupling,
                exchange: 0.25,
                mode: 0,
                fractions: AtomicUsize::new(0),
                estimates: AtomicUsize::new(0),
                retained: Mutex::new(None),
            }
        }
    }
    impl FockContribution for Kernel {
        fn name(&self) -> &'static str {
            "directional-operator-test"
        }
        fn exact_exchange(&self) -> f64 {
            self.fractions.fetch_add(1, Ordering::SeqCst);
            self.exchange
        }
        fn evaluate(&self, _: &Ctx, _: &Density<'_>) -> Result<Evaluated> {
            panic!("response must not reconverge SCF")
        }
    }
    impl FockResponse for Kernel {
        fn response_workspace_bytes(&self) -> Result<u64> {
            self.estimates.fetch_add(1, Ordering::SeqCst);
            Ok(1 << 20)
        }
        fn response(
            &self,
            ctx: &Ctx,
            _: [&Matrix<f64>; 2],
            p: [&Matrix<f64>; 2],
        ) -> Result<Contribution> {
            let _scratch = ctx.reserve_memory((1 << 20) + u64::from(self.mode == 6))?;
            ctx.check_cancelled()?;
            let mut a = soscf::scaled(p[0], self.coupling[0][0]).axpy(self.coupling[0][1], p[1])?;
            let b = soscf::scaled(p[0], self.coupling[1][0]).axpy(self.coupling[1][1], p[1])?;
            match self.mode {
                1 => *self.retained.lock().unwrap() = Some(ctx.clone()),
                2 => ctx.cancel_token().cancel(),
                3 => a = Matrix::zeros(1, 1),
                4 => a.set(0, 1, 1.),
                5 => a.set(0, 0, 0.1),
                7 => a.set(0, 0, f64::NAN),
                _ => {}
            }
            Ok(Contribution::Unrestricted { alpha: a, beta: b })
        }
    }
}
use callback::Kernel;

struct Fixture {
    c: Matrix<f64>,
    f: [Matrix<f64>; 2],
    ds: Matrix<f64>,
    df: [Matrix<f64>; 2],
    factor: Factor,
}
impl Fixture {
    fn new() -> Self {
        Self {
            c: Matrix::identity(2),
            f: [matrix(-1., 0., 2.), matrix(-0.5, 0., 1.5)],
            ds: matrix(0.1, 0.2, -0.15),
            df: [matrix(0.2, 0.3, -0.1), matrix(-0.1, -0.2, 0.3)],
            factor: Factor::new(),
        }
    }
    fn reference(&self) -> Reference<'_> {
        Reference {
            overlap: &self.c,
            fock: self.f.each_ref(),
            coefficients: [&self.c; 2],
            occupied: [1, 1],
            interaction: self.factor.input(),
        }
    }
    fn perturbation(&self) -> Perturbation<'_> {
        Perturbation {
            overlap: &self.ds,
            fock_explicit: self.df.each_ref(),
        }
    }
}

#[test]
fn independent_coupled_and_shared_metric_oracles_use_non_repulsion_provider() {
    let f = Fixture::new();
    let ctx = Ctx::new();
    for coupling in [
        [[0.4, 0.2], [0.2, 0.6]],
        [[0.4, 0.7], [-0.1, 0.6]],
        [[-4., 0.2], [0.2, 0.6]],
    ] {
        let kernel = Kernel::new(coupling);
        let r = solve_uks(&ctx, f.reference(), f.perturbation(), &kernel).unwrap();
        let m = [
            [3. - 0.25 * 0.06 + coupling[0][0], coupling[0][1]],
            [coupling[1][0], 2. - 0.25 * 0.06 + coupling[1][1]],
        ];
        let drive: [f64; 2] = std::array::from_fn(|s| {
            f.df[s].get(1, 0)
                - 0.5
                    * f.ds.get(1, 0)
                    * (f.f[s].get(0, 0) + f.f[s].get(1, 1) + coupling[s][0] + coupling[s][1]
                        - 0.25 * 0.06)
        });
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        let rotations = [
            (-m[1][1] * drive[0] + m[0][1] * drive[1]) / det,
            (m[1][0] * drive[0] - m[0][0] * drive[1]) / det,
        ];
        for (s, k) in rotations.into_iter().enumerate() {
            near(&r.spin[s].density, &matrix(-0.1, k - 0.1, 0.), 2e-13);
            assert!(r.spin[s].mo_fock.get(1, 0).abs() < 2e-12);
            near(
                &r.spin[s]
                    .coefficients
                    .transpose()
                    .axpy(1., &r.spin[s].coefficients)
                    .unwrap(),
                &soscf::scaled(&f.ds, -1.),
                2e-13,
            );
        }
        let r = solve_rks(
            &ctx,
            RestrictedReference {
                overlap: &f.c,
                fock: &f.f[0],
                coefficients: &f.c,
                occupied: 1,
                interaction: f.factor.input(),
            },
            RestrictedPerturbation {
                overlap: &f.ds,
                fock_explicit: &f.df[0],
            },
            &kernel,
        )
        .unwrap();
        let sum: f64 = coupling.iter().flatten().sum();
        let k = -(2. * 0.3 - 0.2 * (1. + 0.5 * sum - 0.25 * 0.06)) / (6. + sum - 2. * 0.25 * 0.06);
        for spin in &r.spin {
            near(&spin.density, &matrix(-0.1, k - 0.1, 0.), 2e-13);
        }
        assert!((r.spin[0].mo_fock.get(1, 0) + r.spin[1].mo_fock.get(1, 0)).abs() < 2e-12);
    }
}

#[test]
fn native_route_parity_and_worker_bits_include_every_output_and_history() {
    let f = Fixture::new();
    let ctx = Ctx::new();
    let eri = f.factor.dense();
    let kernel = Kernel::new([[0.4, 0.7], [-0.1, 0.6]]);
    let old = super::super::Reference {
        overlap: &f.c,
        fock: f.f.each_ref(),
        coefficients: [&f.c; 2],
        occupied: [1, 1],
        repulsion: &eri,
    };
    let native = super::super::solve_uks(&ctx, old, f.perturbation(), &kernel).unwrap();
    let r = solve_uks(&ctx, old.into(), f.perturbation(), &kernel).unwrap();
    assert_eq!(bits(&native), bits(&r));
    assert_eq!(native.iterations, r.iterations);
    let old = hf::Reference {
        overlap: &f.c,
        fock: &f.f[0],
        coefficients: &f.c,
        occupied: 1,
        repulsion: &eri,
    };
    let perturbation = RestrictedPerturbation {
        overlap: &f.ds,
        fock_explicit: &f.df[0],
    };
    let native = super::super::solve_rks(&ctx, old, perturbation, &kernel).unwrap();
    let r = solve_rks(
        &ctx,
        RestrictedReference {
            overlap: &f.c,
            fock: &f.f[0],
            coefficients: &f.c,
            occupied: 1,
            interaction: Interaction {
                operator: &eri,
                extra_workspace_bytes: 0,
            },
        },
        perturbation,
        &kernel,
    )
    .unwrap();
    assert_eq!(bits(&native), bits(&r));
    assert_eq!(native.iterations, r.iterations);
    let mut previous = None;
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let got = pool.install(|| {
            let ctx = Ctx::new();
            let r = solve_uks(&ctx, f.reference(), f.perturbation(), &kernel).unwrap();
            (bits(&r), r.iterations)
        });
        if let Some(p) = &previous {
            assert_eq!(p, &got);
        } else {
            previous = Some(got);
        }
    }
}

#[test]
fn metric_covariance_and_empty_full_channels_preserve_transport() {
    let f = Fixture::new();
    let ctx = Ctx::new();
    let kernel = Kernel::new([[0.; 2]; 2]);
    let base = solve_uks(&ctx, f.reference(), f.perturbation(), &kernel).unwrap();
    let t = matrix(0.8, 0., 1.2);
    let inv = matrix(1. / 0.8, 0., 1. / 1.2);
    let map = |m: &Matrix<f64>| t.matmul(m).unwrap().matmul(&t).unwrap();
    let mapped = Factor {
        b: map(&f.factor.b),
        ..Factor::new()
    };
    let s = map(&f.c);
    let fock = f.f.each_ref().map(map);
    let df = f.df.each_ref().map(map);
    let ds = map(&f.ds);
    let r = solve_uks(
        &ctx,
        Reference {
            overlap: &s,
            fock: fock.each_ref(),
            coefficients: [&inv; 2],
            interaction: mapped.input(),
            ..f.reference()
        },
        Perturbation {
            overlap: &ds,
            fock_explicit: df.each_ref(),
        },
        &kernel,
    )
    .unwrap();
    for spin in 0..2 {
        near(&map(&r.spin[spin].density), &base.spin[spin].density, 2e-13);
        near(
            &t.matmul(&r.spin[spin].coefficients).unwrap(),
            &base.spin[spin].coefficients,
            2e-13,
        );
        near(&r.spin[spin].fock, &map(&base.spin[spin].fock), 2e-13);
    }
    for occupied in [[0, 0], [2, 0], [2, 2], [1, 0]] {
        let r = solve_uks(
            &ctx,
            Reference {
                occupied,
                ..f.reference()
            },
            f.perturbation(),
            &kernel,
        )
        .unwrap();
        for (spin, o) in occupied.into_iter().enumerate() {
            if o == 0 {
                near(&r.spin[spin].density, &Matrix::zeros(2, 2), 1e-15);
            }
            if o == 2 {
                near(&r.spin[spin].density, &soscf::scaled(&f.ds, -1.), 2e-13);
            }
        }
        if occupied[0] != 1 {
            assert_eq!(r.iterations, 0);
        }
    }
}

#[test]
fn exact_short_occupied_quotas_output_lifetime_and_metadata_capture() {
    let f = Fixture::new();
    let kernel = Kernel::new([[0.; 2]; 2]);
    let bytes = workspace_bytes(2, 1 << 20, 0).unwrap();
    let ctx = Ctx::new().with_memory_limit(bytes);
    let r = solve_uks(&ctx, f.reference(), f.perturbation(), &kernel).unwrap();
    assert_eq!(kernel.fractions.load(Ordering::SeqCst), 1);
    assert_eq!(kernel.estimates.load(Ordering::SeqCst), 1);
    assert_eq!(ctx.memory().used(), output_bytes(2).unwrap());
    assert_eq!(
        solve_uks(&ctx, f.reference(), f.perturbation(), &kernel)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(r);
    assert_eq!(ctx.memory().used(), 0);
    let held = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        solve_uks(&ctx, f.reference(), f.perturbation(), &kernel)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    drop(held);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert_eq!(
        solve_uks(&short, f.reference(), f.perturbation(), &kernel)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(short.memory().used(), 0);
    for (n, k, e) in [
        (0, 0, 0),
        (usize::MAX, 0, 0),
        (2, u64::MAX, 0),
        (2, 0, u64::MAX),
    ] {
        assert!(workspace_bytes(n, k, e).is_err());
    }
}

#[test]
fn provider_callback_regions_and_retained_contexts_are_independently_funded() {
    let mut f = Fixture::new();
    let kernel = Kernel::new([[0.; 2]; 2]);
    f.factor.scratch = (1 << 20) + 1;
    let ctx = Ctx::new();
    assert_eq!(
        solve_uks(&ctx, f.reference(), f.perturbation(), &kernel)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    let extra = f.factor.scratch - (8 * matrix_bytes::<f64>(2).unwrap() + 4096);
    let reference = Reference {
        interaction: Interaction {
            extra_workspace_bytes: extra,
            ..f.factor.input()
        },
        ..f.reference()
    };
    drop(solve_uks(&ctx, reference, f.perturbation(), &kernel).unwrap());
    let mut kernel = Kernel::new([[0.; 2]; 2]);
    kernel.mode = 6;
    assert_eq!(
        solve_uks(&ctx, reference, f.perturbation(), &kernel)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 0);
    f.factor.scratch = 0;
    for provider in [false, true] {
        let mut kernel = Kernel::new([[0.; 2]; 2]);
        f.factor.mode = u8::from(provider);
        kernel.mode = u8::from(!provider);
        let r = solve_uks(&ctx, f.reference(), f.perturbation(), &kernel).unwrap();
        assert!(ctx.memory().used() > output_bytes(2).unwrap());
        drop(r);
        assert!(ctx.memory().used() > 0);
        drop(f.factor.retained.lock().unwrap().take());
        drop(kernel.retained.lock().unwrap().take());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn invalid_metric_and_reference_refund_every_region() {
    let f = Fixture::new();
    let kernel = Kernel::new([[0.; 2]; 2]);
    let ctx = Ctx::new();
    for c in [Matrix::zeros(2, 1), matrix(0.9, 0., 1.)] {
        assert_eq!(
            solve_uks(
                &ctx,
                Reference {
                    coefficients: [&c; 2],
                    ..f.reference()
                },
                f.perturbation(),
                &kernel
            )
            .unwrap_err()
            .code(),
            "INVALID_INPUT"
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let bad = matrix(1., f64::NAN, 1.);
    assert!(
        solve_uks(
            &ctx,
            Reference {
                overlap: &bad,
                ..f.reference()
            },
            f.perturbation(),
            &kernel
        )
        .is_err()
    );
    assert!(
        solve_uks(
            &ctx,
            Reference {
                occupied: [3, 0],
                ..f.reference()
            },
            f.perturbation(),
            &kernel
        )
        .is_err()
    );
    let moving = matrix(-1., 0.1, 2.);
    assert!(
        solve_uks(
            &ctx,
            Reference {
                fock: [&moving; 2],
                ..f.reference()
            },
            f.perturbation(),
            &kernel
        )
        .is_err()
    );
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn malformed_callbacks_and_live_cancellation_refund_every_region() {
    let mut f = Fixture::new();
    let kernel = Kernel::new([[0.; 2]; 2]);
    let ctx = Ctx::new();
    for mode in [2, 3, 4, 5, 7] {
        let ctx = Ctx::new();
        let mut kernel = Kernel::new([[0.; 2]; 2]);
        kernel.mode = mode;
        assert_eq!(
            solve_uks(&ctx, f.reference(), f.perturbation(), &kernel)
                .unwrap_err()
                .code(),
            if mode == 2 { "CANCELLED" } else { "NUMERIC" }
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for mode in [2, 3] {
        let ctx = Ctx::new();
        f.factor.mode = mode;
        assert_eq!(
            solve_uks(&ctx, f.reference(), f.perturbation(), &kernel)
                .unwrap_err()
                .code(),
            if mode == 2 {
                "CANCELLED"
            } else {
                "UNSUPPORTED"
            }
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    for exchange in [f64::NAN, -0.1, 1.1] {
        let mut kernel = Kernel::new([[0.; 2]; 2]);
        kernel.exchange = exchange;
        assert_eq!(
            solve_uks(&ctx, f.reference(), f.perturbation(), &kernel)
                .unwrap_err()
                .code(),
            "INVALID_INPUT"
        );
        assert_eq!(kernel.estimates.load(Ordering::SeqCst), 0);
    }
    ctx.cancel_token().cancel();
    assert_eq!(
        solve_uks(&ctx, f.reference(), f.perturbation(), &kernel)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
    assert_eq!(ctx.memory().used(), 0);
}
