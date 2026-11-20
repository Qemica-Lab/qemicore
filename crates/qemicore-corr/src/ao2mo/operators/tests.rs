use super::*;
use qemicore_tensor::mean_field::SpinPair;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Provider {
    n: usize,
    fault: u8,
    calls: AtomicUsize,
}

impl Provider {
    fn new(n: usize, fault: u8) -> Self {
        Self {
            n,
            fault,
            calls: AtomicUsize::new(0),
        }
    }
}

fn integral(p: usize, q: usize, r: usize, s: usize) -> f64 {
    ((p + q + 1) * (r + s + 1)) as f64 / 100.
}

impl TwoElectron for Provider {
    type Value = f64;

    fn build_j(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        assert_eq!((p.rows(), p.cols()), (self.n, self.n));
        for i in 0..self.n {
            for j in 0..self.n {
                assert_eq!(p.get(i, j).to_bits(), p.get(j, i).to_bits());
            }
        }
        if self.fault == 4 {
            return Err(numeric("provider failure"));
        }
        if self.fault == 5 {
            ctx.memory().check(ctx.memory().limit() + 1)?;
        }
        if self.fault == 6 {
            ctx.cancel_token().cancel();
        }
        let mut out = Matrix::square(if self.fault == 1 { self.n + 1 } else { self.n });
        for i in 0..self.n {
            for j in 0..self.n {
                let mut value = 0.;
                for r in 0..self.n {
                    for s in 0..self.n {
                        value += integral(i, j, r, s) * p.get(s, r);
                    }
                }
                out.set(i, j, value);
            }
        }
        if self.fault == 2 {
            out.set(0, 0, f64::NAN);
        }
        if self.fault == 3 {
            out.set(0, 1, 100.);
        }
        Ok(out)
    }

    fn build_g(&self, _: &Ctx, _: &Matrix<f64>) -> Result<Matrix<f64>> {
        panic!("transform must use only Coulomb probes")
    }
    fn build_jk(&self, _: &Ctx, _: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        panic!("transform must use only Coulomb probes")
    }
    fn build_jk_pair(&self, _: &Ctx, _: &Matrix<f64>, _: &Matrix<f64>) -> Result<SpinPair<f64>> {
        panic!("transform must use only Coulomb probes")
    }
    fn build_exchange_general(&self, _: &Ctx, _: &Matrix<f64>) -> Result<Matrix<f64>> {
        panic!("transform must use only Coulomb probes")
    }
}

fn frame(n: usize, m: usize, shift: f64) -> Matrix<f64> {
    let mut c = Matrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            c.set(i, j, ((i * m + j) as f64 + shift).sin());
        }
    }
    c
}

fn set(c: &Matrix<f64>, occupied: usize, active: usize) -> OrbitalSet<'_> {
    OrbitalSet {
        coefficients: c,
        occupied,
        active,
    }
}

fn explicit(bra: OrbitalSet<'_>, ket: OrbitalSet<'_>, indices: [usize; 4]) -> f64 {
    let [i, a, j, b] = indices;
    let ca = bra.coefficients;
    let cb = ket.coefficients;
    let mut value = 0.;
    for mu in 0..ca.rows() {
        for nu in 0..ca.rows() {
            for rho in 0..ca.rows() {
                for sigma in 0..ca.rows() {
                    value += ca.get(mu, bra.active + i)
                        * ca.get(nu, bra.occupied + a)
                        * cb.get(rho, ket.active + j)
                        * cb.get(sigma, ket.occupied + b)
                        * integral(mu, nu, rho, sigma);
                }
            }
        }
    }
    value
}

#[test]
fn mixed_pruned_frozen_frames_match_independent_integral_sums() {
    let ctx = Ctx::new();
    let ca = frame(4, 3, 0.3);
    let cb = frame(4, 4, 1.7);
    let provider = Provider::new(4, 0);
    for (oa, fa, ob, fb) in [(1, 0, 2, 0), (2, 1, 3, 1), (2, 0, 1, 0)] {
        let (bra, ket) = (set(&ca, oa, fa), set(&cb, ob, fb));
        let owner = occupied_virtual_pair(&ctx, &provider, bra, ket, Settings::default()).unwrap();
        let g = owner.view();
        assert_eq!(
            (g.nocc, g.nvir, g.nocc_ket, g.nvir_ket),
            (oa - fa, 3 - oa, ob - fb, 4 - ob)
        );
        for i in 0..g.nocc {
            for a in 0..g.nvir {
                for j in 0..g.nocc_ket {
                    for b in 0..g.nvir_ket {
                        assert!(
                            (g.get(i, a, j, b) - explicit(bra, ket, [i, a, j, b])).abs() < 2e-13
                        );
                    }
                }
            }
        }
        assert_eq!(ctx.memory().used(), 1 << 20);
        drop(owner);
        assert_eq!(ctx.memory().used(), 0);
    }
}

#[test]
fn dense_and_fitted_providers_match_their_existing_transforms() {
    use crate::ao2mo::{fitted_tests::fixture, occupied_virtual_pair as dense_transform};
    use qemicore_ints::repulsion::Repulsion;

    let (fitted, dense, c, n) = fixture();
    let beta = frame(n, n - 1, 0.7);
    let ctx = Ctx::new();
    let bra = set(&c, 3, 1);
    let ket = set(&beta, 2, 0);
    let reference = dense_transform(&ctx, &dense, bra, ket).unwrap();
    let fitted_reference =
        crate::ao2mo::occupied_virtual_fitted_pair(&ctx, &fitted, bra, ket).unwrap();
    for interaction in [Repulsion::Dense(dense), Repulsion::Fitted(fitted)] {
        let owner =
            occupied_virtual_pair(&ctx, &interaction, bra, ket, Settings::default()).unwrap();
        for ((&got, &expected), &ri) in owner
            .view()
            .data
            .iter()
            .zip(&reference.data)
            .zip(&fitted_reference.data)
        {
            assert!((got - expected).abs() < 2e-11);
            assert!((got - ri).abs() < 2e-11);
        }
    }
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn empty_blocks_do_not_call_the_provider() {
    let c = frame(3, 3, 0.2);
    let ctx = Ctx::new();
    let provider = Provider::new(3, 4);
    for (oa, fa, ob, fb) in [(0, 0, 1, 0), (1, 1, 1, 0), (3, 0, 1, 0), (1, 0, 3, 0)] {
        let owner = occupied_virtual_pair(
            &ctx,
            &provider,
            set(&c, oa, fa),
            set(&c, ob, fb),
            Settings::default(),
        )
        .unwrap();
        assert!(owner.view().data.is_empty());
    }
    assert_eq!(provider.calls.load(Ordering::Relaxed), 0);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn admission_retention_provider_isolation_and_cancellation() {
    let c = frame(3, 3, 0.2);
    let orbitals = set(&c, 1, 0);
    let settings = Settings::default();
    let bytes = workspace_bytes(orbitals, orbitals, settings).unwrap();
    let provider = Provider::new(3, 0);
    let short = Ctx::new().with_memory_limit(bytes - 1);
    assert!(matches!(
        occupied_virtual_pair(&short, &provider, orbitals, orbitals, settings),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(provider.calls.load(Ordering::Relaxed), 0);
    let exact = Ctx::new().with_memory_limit(bytes);
    let owner = occupied_virtual_pair(&exact, &provider, orbitals, orbitals, settings).unwrap();
    assert_eq!(exact.memory().used(), 1 << 20);
    assert!(matches!(
        occupied_virtual_pair(&exact, &provider, orbitals, orbitals, settings),
        Err(QError::MemoryExceeded { .. })
    ));
    drop(owner);
    assert_eq!(exact.memory().used(), 0);
    let greedy = Provider::new(3, 5);
    assert!(matches!(
        occupied_virtual_pair(&exact, &greedy, orbitals, orbitals, settings),
        Err(QError::MemoryExceeded { .. })
    ));
    assert_eq!(exact.memory().used(), 0);
    exact.cancel_token().cancel();
    assert!(matches!(
        occupied_virtual_pair(&exact, &provider, orbitals, orbitals, settings),
        Err(QError::Cancelled { .. })
    ));
    assert!(
        workspace_bytes(
            orbitals,
            orbitals,
            Settings {
                provider_workspace_bytes: u64::MAX
            }
        )
        .is_err()
    );
}

#[test]
fn invalid_frames_and_bad_provider_outputs_are_refused_without_leaks() {
    let ctx = Ctx::new();
    let c = frame(3, 3, 0.2);
    let orbitals = set(&c, 1, 0);
    let settings = Settings::default();
    for fault in [1, 2, 3, 4, 6] {
        let ctx = Ctx::new();
        assert!(
            occupied_virtual_pair(&ctx, &Provider::new(3, fault), orbitals, orbitals, settings)
                .is_err()
        );
        assert_eq!(ctx.memory().used(), 0);
    }
    let provider = Provider::new(3, 0);
    for bad in [set(&c, 4, 0), set(&c, 1, 2)] {
        assert!(occupied_virtual_pair(&ctx, &provider, bad, orbitals, settings).is_err());
    }
    let other = frame(2, 2, 0.5);
    assert!(occupied_virtual_pair(&ctx, &provider, orbitals, set(&other, 1, 0), settings).is_err());
    let mut nonfinite = c.clone();
    nonfinite.set(0, 0, f64::NAN);
    assert!(
        occupied_virtual_pair(&ctx, &provider, set(&nonfinite, 1, 0), orbitals, settings).is_err()
    );
    assert_eq!(provider.calls.load(Ordering::Relaxed), 0);
    assert_eq!(ctx.memory().used(), 0);
}

#[test]
fn native_transform_is_thread_identical() {
    let c = frame(4, 4, 0.3);
    let provider = Provider::new(4, 0);
    let mut previous = None;
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let bits = pool.install(|| {
            let ctx = Ctx::new();
            let owner = occupied_virtual_pair(
                &ctx,
                &provider,
                set(&c, 2, 0),
                set(&c, 2, 1),
                Settings::default(),
            )
            .unwrap();
            owner
                .view()
                .data
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        });
        if let Some(old) = previous.replace(bits.clone()) {
            assert_eq!(old, bits);
        }
    }
}
