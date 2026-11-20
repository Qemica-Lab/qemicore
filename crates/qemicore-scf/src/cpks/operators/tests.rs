use super::*;
use crate::{
    cpks,
    fock::{Contribution, Density, Evaluated, FockContribution},
    soscf,
};
use qemicore_common::QError;
use qemicore_ints::{Repulsion, eri_index};
use qemicore_tensor::mean_field::SpinPair;
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};

fn diagonal(a: f64, b: f64) -> Matrix<f64> {
    Matrix::from_col_major(2, 2, vec![a, 0., 0., b]).unwrap()
}
fn perturbation() -> [Matrix<f64>; 1] {
    [Matrix::from_col_major(2, 2, vec![0., 0.3, 0.3, 0.]).unwrap()]
}
fn bits(r: &Response) -> Vec<u64> {
    r.tensor
        .iter()
        .flatten()
        .map(|x| x.to_bits())
        .chain([r.residual.to_bits()])
        .collect()
}

struct Factor {
    b: Matrix<f64>,
    required: u64,
    mode: u8,
    retained: Mutex<Option<Ctx>>,
}
impl Factor {
    fn new(b: Matrix<f64>) -> Self {
        Self {
            b,
            required: 0,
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
        let _scratch = if self.required == 0 {
            None
        } else {
            Some(ctx.reserve_memory(self.required)?)
        };
        if self.mode == 1 {
            *self.retained.lock().unwrap() = Some(ctx.clone());
        }
        if self.mode == 2 {
            ctx.cancel_token().cancel();
            ctx.check_cancelled()?;
        }
        if self.mode == 3 {
            return Err(QError::Unsupported {
                what: "test-provider".into(),
                hint: None,
            });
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

// Test-only callback: no scientific method or public contribution is registered.
mod fixture {
    use super::*;
    pub(super) struct Kernel {
        pub(super) coupling: [[f64; 2]; 2],
        pub(super) exchange: f64,
        pub(super) mode: u8,
        pub(super) retained: Mutex<Option<Ctx>>,
        pub(super) estimates: AtomicUsize,
    }
    impl Kernel {
        pub(super) fn new(coupling: [[f64; 2]; 2]) -> Self {
            Self {
                coupling,
                exchange: 0.25,
                mode: 0,
                retained: Mutex::new(None),
                estimates: AtomicUsize::new(0),
            }
        }
    }
    impl FockContribution for Kernel {
        fn name(&self) -> &'static str {
            "supplied-response-test"
        }
        fn exact_exchange(&self) -> f64 {
            self.exchange
        }
        fn evaluate(&self, _: &Ctx, _: &Density<'_>) -> Result<Evaluated> {
            Ok(Evaluated {
                energy: 0.,
                fock: None,
            })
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
            d: [&Matrix<f64>; 2],
        ) -> Result<Contribution> {
            ctx.check_cancelled()?;
            let _scratch = ctx.reserve_memory((1 << 20) + u64::from(self.mode == 6))?;
            if self.mode == 7 {
                *self.retained.lock().unwrap() = Some(ctx.clone());
            }
            if self.mode == 5 {
                ctx.cancel_token().cancel();
                ctx.check_cancelled()?;
            }
            let mut a = soscf::scaled(d[0], self.coupling[0][0]).axpy(self.coupling[0][1], d[1])?;
            let b = soscf::scaled(d[0], self.coupling[1][0]).axpy(self.coupling[1][1], d[1])?;
            match self.mode {
                1 => a = Matrix::zeros(1, 1),
                2 => a.set(0, 1, 1.),
                3 => a.set(0, 0, 0.1),
                4 => a.set(0, 0, f64::NAN),
                _ => {}
            }
            Ok(Contribution::Unrestricted { alpha: a, beta: b })
        }
    }
}
use fixture::Kernel;

#[test]
fn coupled_spin_oracles_and_shared_closed_rotations_use_actual_provider() {
    let ctx = Ctx::new();
    let c = Matrix::identity(2);
    let fa = diagonal(-1., 2.);
    let fb = diagonal(-0.5, 1.5);
    let v = perturbation();
    let factor = Factor::new(diagonal(0.2, 0.3));
    for coupling in [
        [[0.4, 0.2], [0.2, 0.6]],
        [[0.4, 0.7], [-0.1, 0.6]],
        [[-4., 0.2], [0.2, 0.6]],
    ] {
        let k = Kernel::new(coupling);
        let got = solve_uks(&ctx, [&fa, &fb], [&c; 2], [1, 1], factor.input(), &v, &k).unwrap();
        let a = 2. * (3. - 0.25 * 0.06 + coupling[0][0]);
        let b = 2. * coupling[0][1];
        let cc = 2. * coupling[1][0];
        let d = 2. * (2. - 0.25 * 0.06 + coupling[1][1]);
        let expected = 0.36 * (a + d - b - cc) / (a * d - b * cc);
        assert!((got.tensor[0][0] - expected).abs() < 2e-13);
        assert!(got.residual <= cpks::TOLERANCE);
        let dense = factor.dense();
        let same_provider = Interaction {
            operator: &dense,
            extra_workspace_bytes: 0,
        };
        let native = cpks::solve_uks(&ctx, [&fa, &fb], [&c; 2], [1, 1], &dense, &v, &k).unwrap();
        // Factorized B*P*B and dense ERI products associate differently. Require
        // the independent tolerance across providers, and every bit/history
        // through the old/new interfaces when the provider itself is identical.
        assert!((got.tensor[0][0] - native.tensor[0][0]).abs() < 2e-13);
        let shared = solve_uks(&ctx, [&fa, &fb], [&c; 2], [1, 1], same_provider, &v, &k).unwrap();
        assert_eq!(bits(&shared), bits(&native));
        assert_eq!(shared.iterations, native.iterations);
        let r = solve_rks(&ctx, &fa, &c, 1, factor.input(), &v, &k).unwrap();
        let expected = 0.36 / (3. - 0.25 * 0.06 + 0.5 * coupling.iter().flatten().sum::<f64>());
        assert!((r.tensor[0][0] - expected).abs() < 2e-13);
        assert_eq!(
            bits(&solve_rks(&ctx, &fa, &c, 1, same_provider, &v, &k).unwrap()),
            bits(&cpks::solve_rks(&ctx, &fa, &c, 1, &dense, &v, &k).unwrap())
        );
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn metric_covariance_rectangular_frames_and_empty_full_spin_limits() {
    let ctx = Ctx::new();
    let f = diagonal(-1., 2.);
    let c = Matrix::identity(2);
    let v = perturbation();
    let factor = Factor::new(diagonal(0.2, 0.3));
    let k = Kernel::new([[0.; 2]; 2]);
    let base = solve_rks(&ctx, &f, &c, 1, factor.input(), &v, &k).unwrap();
    let t = diagonal(0.8, 1.2);
    let inv = diagonal(1. / 0.8, 1. / 1.2);
    let map = |m: &Matrix<f64>| t.matmul(m).unwrap().matmul(&t).unwrap();
    let mapped = Factor::new(map(&factor.b));
    let got = solve_rks(&ctx, &map(&f), &inv, 1, mapped.input(), &[map(&v[0])], &k).unwrap();
    assert!((base.tensor[0][0] - got.tensor[0][0]).abs() < 2e-13);
    let one = solve_uks(&ctx, [&f; 2], [&c; 2], [1, 0], factor.input(), &v, &k).unwrap();
    assert!((2. * one.tensor[0][0] - base.tensor[0][0]).abs() < 2e-13);
    for occupation in [[0, 0], [2, 2]] {
        let r = solve_uks(&ctx, [&f; 2], [&c; 2], occupation, factor.input(), &v, &k).unwrap();
        assert_eq!(r.tensor, vec![vec![0.]]);
        assert_eq!(r.iterations, vec![0]);
    }
    let c = Matrix::from_col_major(2, 1, vec![1., 0.]).unwrap();
    assert_eq!(
        solve_rks(&ctx, &f, &c, 1, factor.input(), &v, &k)
            .unwrap()
            .tensor,
        vec![vec![0.]]
    );
}

#[test]
fn exact_short_occupied_and_separate_callback_provider_quotas() {
    let c = Matrix::identity(2);
    let f = diagonal(-1., 2.);
    let v = perturbation();
    let factor = Factor::new(diagonal(0.2, 0.3));
    let k = Kernel::new([[0.4, 0.2], [0.2, 0.6]]);
    let bytes = workspace_bytes(2, 1, 1 << 20, 0).unwrap();
    for short in [true, false] {
        let ctx = Ctx::new().with_memory_limit(bytes - u64::from(short));
        let r = solve_rks(&ctx, &f, &c, 1, factor.input(), &v, &k);
        if short {
            assert_eq!(r.unwrap_err().code(), "MEM_EXCEEDED");
        } else {
            r.unwrap();
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    let ctx = Ctx::new().with_memory_limit(bytes);
    let occupied = ctx.reserve_memory(1).unwrap();
    assert_eq!(
        solve_rks(&ctx, &f, &c, 1, factor.input(), &v, &k)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    assert_eq!(ctx.memory().used(), 1);
    drop(occupied);
    let mut hungry = Factor::new(diagonal(0.2, 0.3));
    hungry.required = (1 << 20) + 1;
    assert_eq!(
        solve_rks(&Ctx::new(), &f, &c, 1, hungry.input(), &v, &k)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    // Extra bytes augment the unrounded eight-matrix/4096-byte base,
    // not the already rounded one-MiB region. Cross that boundary exactly.
    let extra = hungry.required - (8 * matrix_bytes::<f64>(2).unwrap() + 4096);
    assert_eq!(workspace_bytes(2, 1, 1 << 20, extra - 1).unwrap(), bytes);
    assert_eq!(
        workspace_bytes(2, 1, 1 << 20, extra).unwrap(),
        bytes + (1 << 20)
    );
    solve_rks(
        &Ctx::new(),
        &f,
        &c,
        1,
        Interaction {
            extra_workspace_bytes: extra,
            ..hungry.input()
        },
        &v,
        &k,
    )
    .unwrap();
    let mut bad = Kernel::new([[0.; 2]; 2]);
    bad.mode = 6;
    assert_eq!(
        solve_rks(&Ctx::new(), &f, &c, 1, factor.input(), &v, &bad)
            .unwrap_err()
            .code(),
        "MEM_EXCEEDED"
    );
    for (n, p, k, e) in [
        (0, 1, 0, 0),
        (2, 0, 0, 0),
        (usize::MAX, 1, 0, 0),
        (2, 1, u64::MAX, 0),
        (2, 1, 0, u64::MAX),
    ] {
        assert!(workspace_bytes(n, p, k, e).is_err());
    }
}

#[test]
fn retained_contexts_keep_parent_funding_and_metadata_is_captured_once() {
    let c = Matrix::identity(2);
    let f = diagonal(-1., 2.);
    let v = perturbation();
    for retain_provider in [false, true] {
        let ctx = Ctx::new();
        let mut factor = Factor::new(diagonal(0.2, 0.3));
        let mut k = Kernel::new([[0.; 2]; 2]);
        if retain_provider {
            factor.mode = 1;
        } else {
            k.mode = 7;
        }
        solve_rks(&ctx, &f, &c, 1, factor.input(), &v, &k).unwrap();
        assert_eq!(k.estimates.load(Ordering::SeqCst), 1);
        assert!(ctx.memory().used() > 0);
        drop(factor.retained.lock().unwrap().take());
        drop(k.retained.lock().unwrap().take());
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn malformed_inputs_callbacks_and_live_cancellation_are_typed_and_refunded() {
    let c = Matrix::identity(2);
    let f = diagonal(-1., 2.);
    let v = perturbation();
    let factor = Factor::new(diagonal(0.2, 0.3));
    for mode in 1..=5 {
        let ctx = Ctx::new();
        let mut k = Kernel::new([[0.; 2]; 2]);
        k.mode = mode;
        assert_eq!(
            solve_rks(&ctx, &f, &c, 1, factor.input(), &v, &k)
                .unwrap_err()
                .code(),
            if mode == 5 { "CANCELLED" } else { "NUMERIC" }
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let k = Kernel::new([[0.; 2]; 2]);
    for mode in [2, 3] {
        let ctx = Ctx::new();
        let mut bad = Factor::new(diagonal(0.2, 0.3));
        bad.mode = mode;
        assert_eq!(
            solve_rks(&ctx, &f, &c, 1, bad.input(), &v, &k)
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
    let ctx = Ctx::new();
    let mut moving = f.clone();
    moving.set(0, 1, 0.1);
    moving.set(1, 0, 0.1);
    assert!(solve_rks(&ctx, &moving, &c, 1, factor.input(), &v, &k).is_err());
    assert!(solve_rks(&ctx, &f, &c, 3, factor.input(), &v, &k).is_err());
    assert!(solve_rks(&ctx, &f, &c, 1, factor.input(), &[Matrix::zeros(1, 1)], &k).is_err());
    let mut bad = Kernel::new([[0.; 2]; 2]);
    bad.exchange = f64::NAN;
    assert_eq!(
        solve_rks(&ctx, &f, &c, 1, factor.input(), &v, &bad)
            .unwrap_err()
            .code(),
        "INVALID_INPUT"
    );
    assert_eq!(bad.estimates.load(Ordering::SeqCst), 0);
    ctx.cancel_token().cancel();
    assert_eq!(
        solve_rks(&ctx, &f, &c, 1, factor.input(), &v, &k)
            .unwrap_err()
            .code(),
        "CANCELLED"
    );
}

#[test]
fn worker_identity_preserves_raw_tensor_and_solver_history() {
    let f = diagonal(-1., 2.);
    let c = Matrix::identity(2);
    let v = perturbation();
    let factor = Factor::new(diagonal(0.2, 0.3));
    let k = Kernel::new([[0.4, 0.7], [-0.1, 0.6]]);
    let mut previous = None;
    for workers in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let r = pool.install(|| {
            solve_uks(
                &Ctx::new(),
                [&f; 2],
                [&c; 2],
                [1, 1],
                factor.input(),
                &v,
                &k,
            )
            .unwrap()
        });
        if let Some(p) = &previous {
            assert_eq!(p, &(bits(&r), r.iterations.clone()));
        } else {
            previous = Some((bits(&r), r.iterations));
        }
    }
}
