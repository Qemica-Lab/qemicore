use super::*;
use crate::{cphf, finite_basis as fb, rohf::Convention};
use qemicore_common::units::Energy;
use qemicore_ints::Repulsion;
use qemicore_mol::Occupation;
use qemicore_tensor::mean_field::SpinPair;
use std::sync::atomic::{AtomicUsize, Ordering};

fn diagonal(values: &[f64]) -> Matrix<f64> {
    let mut out = Matrix::square(values.len());
    for (i, &value) in values.iter().enumerate() {
        out.set(i, i, value);
    }
    out
}

// A genuinely non-Repulsion, separable operator. No four-index data are stored.
struct Factor {
    b: Matrix<f64>,
    calls: AtomicUsize,
    mode: u8,
}
impl Factor {
    fn new(mode: u8) -> Self {
        Self {
            b: diagonal(&[0.2, 0.3, 0.1, 0.4]),
            calls: AtomicUsize::new(0),
            mode,
        }
    }
    fn check(&self, ctx: &Ctx) -> Result<()> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if self.mode == 1 {
            assert!(ctx.memory().used() > 0);
            return Err(QError::Numeric {
                operation: "test-provider".into(),
                message: "intentional response refusal".into(),
            });
        }
        if self.mode == 2 {
            assert!(ctx.memory().used() > 0);
            ctx.cancel_token().cancel();
        }
        ctx.check_cancelled()
    }
    fn dense(&self) -> Repulsion {
        let n = self.b.rows();
        let mut values = vec![0.; n.pow(4)];
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        values[qemicore_ints::eri_index(n, p, q, r, s)] =
                            self.b.get(p, q) * self.b.get(r, s);
                    }
                }
            }
        }
        Repulsion::Dense(values)
    }
}
impl TwoElectron for Factor {
    type Value = f64;
    fn build_g(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        let (j, k) = self.build_jk(ctx, p)?;
        j.axpy(-0.5, &k)
    }
    fn build_j(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.check(ctx)?;
        let trace = crate::driver::trace_product(&self.b, p);
        Ok(soscf::scaled(&self.b, trace))
    }
    fn build_jk(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        Ok((self.build_j(ctx, p)?, self.b.matmul(p)?.matmul(&self.b)?))
    }
    fn build_jk_pair(&self, ctx: &Ctx, a: &Matrix<f64>, b: &Matrix<f64>) -> Result<SpinPair<f64>> {
        let (ja, ka) = self.build_jk(ctx, a)?;
        let (jb, kb) = self.build_jk(ctx, b)?;
        Ok((ja, ka, jb, kb))
    }
    fn build_exchange_general(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.check(ctx)?;
        self.b.matmul(p)?.matmul(&self.b)
    }
}

struct Reference {
    fock: [Matrix<f64>; 2],
    coefficients: [Matrix<f64>; 2],
    density: Matrix<f64>,
}

fn reference(
    ctx: &Ctx,
    provider: &dyn TwoElectron<Value = f64>,
    core: &Matrix<f64>,
    kind: u8,
) -> Reference {
    let overlap = Matrix::identity(4);
    let ham = fb::Hamiltonian {
        overlap: &overlap,
        core,
        interaction: provider,
        constant: Energy::hartree(0.),
    };
    let settings = fb::Settings {
        convergence: 1e-12,
        max_iterations: 200,
        ..Default::default()
    };
    if kind == 0 {
        let r = fb::run_rhf(ctx, ham, 2, settings, None).unwrap();
        let f = core
            .axpy(1., &provider.build_g(ctx, &r.density).unwrap())
            .unwrap();
        return Reference {
            fock: [f.clone(), f],
            coefficients: [r.coefficients.clone(), r.coefficients],
            density: r.density,
        };
    }
    let occupation = Occupation { alpha: 2, beta: 1 };
    let (a, b, coefficients) = if kind == 1 {
        let r = fb::run_uhf(ctx, ham, occupation, settings, None).unwrap();
        (
            r.alpha.density,
            r.beta.density,
            [r.alpha.coefficients, r.beta.coefficients],
        )
    } else {
        let convention = if kind == 2 {
            Convention::Roothaan
        } else {
            Convention::Davidson
        };
        let r = fb::run_rohf(ctx, ham, occupation, settings, convention, None).unwrap();
        (
            r.density_alpha,
            r.density_beta,
            [r.coefficients.clone(), r.coefficients],
        )
    };
    let (ja, ka, jb, kb) = provider.build_jk_pair(ctx, &a, &b).unwrap();
    let total = core.axpy(1., &ja.axpy(1., &jb).unwrap()).unwrap();
    Reference {
        fock: [total.axpy(-1., &ka).unwrap(), total.axpy(-1., &kb).unwrap()],
        coefficients,
        density: a.axpy(1., &b).unwrap(),
    }
}

fn response_bits(r: &Response) -> (Vec<Vec<u64>>, Vec<usize>, u64) {
    (
        r.tensor
            .iter()
            .map(|row| row.iter().map(|v| v.to_bits()).collect())
            .collect(),
        r.iterations.clone(),
        r.residual.to_bits(),
    )
}

fn perturbations() -> [Matrix<f64>; 2] {
    let mut a = Matrix::square(4);
    let mut b = Matrix::square(4);
    for (i, j, x, y) in [(0, 1, 0.3, 0.1), (0, 2, 0.7, -0.2), (1, 3, -0.4, 0.5)] {
        for (r, c) in [(i, j), (j, i)] {
            a.set(r, c, x);
            b.set(r, c, y);
        }
    }
    [a, b]
}

fn solve(
    ctx: &Ctx,
    r: &Reference,
    kind: u8,
    p: &dyn TwoElectron<Value = f64>,
    v: &[Matrix<f64>],
) -> Result<Response> {
    let f = [&r.fock[0], &r.fock[1]];
    let c = [&r.coefficients[0], &r.coefficients[1]];
    match kind {
        0 => solve_rhf(ctx, f[0], c[0], 2, p, v),
        1 => solve_uhf(ctx, f, c, [2, 1], p, v),
        _ => solve_rohf(ctx, f, c[0], [2, 1], p, v),
    }
}

#[test]
fn native_container_dispatch_keeps_response_bits_and_legacy_validation() {
    let ctx = Ctx::new();
    let eri = Factor::new(0).dense();
    let core = diagonal(&[-2., -1., 0.5, 1.4]);
    let v = perturbations();
    for kind in 0..4 {
        let r = reference(&ctx, &eri, &core, kind);
        let f = [&r.fock[0], &r.fock[1]];
        let c = [&r.coefficients[0], &r.coefficients[1]];
        let expected = match kind {
            0 => cphf::solve(&ctx, f[0], c[0], 2, &eri, &v, 1.),
            1 => open_shell::solve_uhf(&ctx, f, c, [2, 1], &eri, &v),
            _ => open_shell::solve_rohf(&ctx, f, c[0], [2, 1], &eri, &v),
        }
        .unwrap();
        let actual = solve(&ctx, &r, kind, &eri, &v).unwrap();
        assert_eq!(response_bits(&actual), response_bits(&expected));
        assert!(
            open_shell::solve_uhf(&ctx, f, c, [2, 1], &Repulsion::Dense(vec![0.; 3]), &v).is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn supplied_factor_responses_match_independent_field_scf_in_all_spin_conventions() {
    let ctx = Ctx::new();
    let provider = Factor::new(0);
    let core = diagonal(&[-2., -1., 0.5, 1.4]);
    let v = perturbations();
    for kind in 0..4 {
        let r = reference(&ctx, &provider, &core, kind);
        let actual = solve(&ctx, &r, kind, &provider, &v).unwrap();
        for step in [1e-4, 5e-5] {
            for (k, perturbation) in v.iter().enumerate() {
                let plus = reference(
                    &ctx,
                    &provider,
                    &core.axpy(step, perturbation).unwrap(),
                    kind,
                );
                let minus = reference(
                    &ctx,
                    &provider,
                    &core.axpy(-step, perturbation).unwrap(),
                    kind,
                );
                for (l, measured) in v.iter().enumerate() {
                    let finite = -(crate::driver::trace_product(&plus.density, measured)
                        - crate::driver::trace_product(&minus.density, measured))
                        / (2. * step);
                    assert!(
                        (actual.tensor[k][l] - finite).abs() < 2e-7,
                        "kind {kind}, ({k},{l}), step {step}: {} vs {finite}",
                        actual.tensor[k][l]
                    );
                }
            }
        }
        assert_eq!(ctx.memory().used(), 0);
    }
    assert!(provider.calls.load(Ordering::Relaxed) > 0);
}

#[test]
fn exact_short_held_and_provider_failure_cancelled_paths_release_response_storage() {
    let v = perturbations();
    let bytes = workspace_bytes(4, v.len()).unwrap();
    for kind in 0..4 {
        let good = Factor::new(0);
        let r = reference(&Ctx::new(), &good, &diagonal(&[-2., -1., 0.5, 1.4]), kind);
        let exact = Ctx::new().with_memory_limit(bytes);
        solve(&exact, &r, kind, &good, &v).unwrap();
        assert_eq!(exact.memory().used(), 0);
        for held in [false, true] {
            let ctx = Ctx::new().with_memory_limit(if held { bytes } else { bytes - 1 });
            let owner = held.then(|| ctx.reserve_memory(1).unwrap());
            let before = good.calls.load(Ordering::Relaxed);
            assert_eq!(
                solve(&ctx, &r, kind, &good, &v).unwrap_err().code(),
                "MEM_EXCEEDED"
            );
            assert_eq!(good.calls.load(Ordering::Relaxed), before);
            drop(owner);
            assert_eq!(ctx.memory().used(), 0);
        }
        for mode in [1, 2] {
            let provider = Factor::new(mode);
            let ctx = Ctx::new().with_memory_limit(bytes);
            let error = solve(&ctx, &r, kind, &provider, &v).unwrap_err();
            if mode == 1 {
                assert!(
                    matches!(error, QError::Numeric { operation, .. } if operation == "test-provider")
                );
            } else {
                assert_eq!(error.code(), "CANCELLED");
            }
            assert!(provider.calls.load(Ordering::Relaxed) > 0);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
}

#[test]
fn malformed_nonstationary_and_pre_cancelled_inputs_never_call_the_provider() {
    let v = perturbations();
    for kind in 0..4 {
        for case in 0..5 {
            let mut r = reference(
                &Ctx::new(),
                &Factor::new(0),
                &diagonal(&[-2., -1., 0.5, 1.4]),
                kind,
            );
            let provider = Factor::new(0);
            let ctx = Ctx::new();
            match case {
                0 => r.coefficients[0] = Matrix::zeros(3, 3),
                1 => r.fock[0].set(0, 0, f64::NAN),
                2 => r.fock[0].set(0, 3, 0.1),
                3 => {
                    r.fock[0].set(0, 3, 0.1);
                    r.fock[0].set(3, 0, 0.1);
                }
                _ => ctx.cancel_token().cancel(),
            }
            assert!(solve(&ctx, &r, kind, &provider, &v).is_err());
            assert_eq!(provider.calls.load(Ordering::Relaxed), 0);
            assert_eq!(ctx.memory().used(), 0);
        }
    }
    for (n, p) in [(0, 1), (4, 0), (usize::MAX, 1), (4, usize::MAX)] {
        assert!(workspace_bytes(n, p).is_err());
    }
}

#[test]
fn thread_bits_and_empty_response_channels_preserve_native_limits() {
    let provider = Factor::new(0);
    let core = diagonal(&[-2., -1., 0.5, 1.4]);
    let v = perturbations();
    for kind in 0..4 {
        let r = reference(&Ctx::new(), &provider, &core, kind);
        let expected = solve(&Ctx::new(), &r, kind, &provider, &v).unwrap();
        for threads in [1, 2, 8] {
            let actual = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| solve(&Ctx::new(), &r, kind, &provider, &v).unwrap());
            assert_eq!(response_bits(&actual), response_bits(&expected));
        }
    }
    let ctx = Ctx::new();
    let c = Matrix::identity(4);
    for occupied in [0, 4] {
        let r = solve_rhf(&ctx, &core, &c, occupied, &provider, &v).unwrap();
        assert_eq!(r.tensor, vec![vec![0.; 2]; 2]);
        assert_eq!(r.iterations, vec![0; 2]);
    }
    let zero = [Matrix::zeros(4, 4)];
    let r = solve_uhf(&ctx, [&core; 2], [&c; 2], [1, 0], &provider, &zero).unwrap();
    assert_eq!(r.iterations, vec![0]);
    assert_eq!(ctx.memory().used(), 0);
}
