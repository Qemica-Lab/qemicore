//! Dispatch sentinels, not a physical interaction or a numerical reference.
use super::*;
use qemicore_common::QError;
use qemicore_tensor::workspace::Reservation;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Default)]
struct Recorder {
    calls: AtomicUsize,
}

impl Recorder {
    fn seen(&self, ctx: &Ctx, id: usize) -> Result<Matrix<f64>> {
        assert_eq!(ctx.memory().limit(), 2 << 20);
        assert!(ctx.scope().ends_with("/provider"));
        ctx.memory().check(2 << 20)?;
        self.calls.fetch_or(1 << id, Ordering::Relaxed);
        let mut out = Matrix::identity(2);
        out.set(0, 0, id as f64);
        Ok(out)
    }
}

fn hint(orbitals: Orbitals<'_>, scale: f64) {
    assert_eq!(orbitals.occupied, 1);
    assert_eq!(orbitals.scale.to_bits(), scale.to_bits());
    assert_eq!(orbitals.coefficients.get(0, 0).to_bits(), 2.0_f64.to_bits());
}

impl TwoElectron for Recorder {
    type Value = f64;
    fn supports_density_differences(&self) -> bool {
        true
    }
    fn build_g(&self, ctx: &Ctx, _p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.seen(ctx, 0)
    }
    fn build_j(&self, ctx: &Ctx, _p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.seen(ctx, 1)
    }
    fn build_jk(&self, ctx: &Ctx, _p: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        let m = self.seen(ctx, 2)?;
        Ok((m.clone(), m))
    }
    fn build_jk_pair(&self, ctx: &Ctx, a: &Matrix<f64>, b: &Matrix<f64>) -> Result<SpinPair<f64>> {
        assert_ne!(a.get(0, 0).to_bits(), b.get(0, 0).to_bits());
        let m = self.seen(ctx, 3)?;
        Ok((m.clone(), m.clone(), m.clone(), m))
    }
    fn build_g_from_orbitals(
        &self,
        ctx: &Ctx,
        _p: &Matrix<f64>,
        o: Orbitals<'_>,
    ) -> Result<Matrix<f64>> {
        hint(o, 0.5);
        self.seen(ctx, 4)
    }
    fn build_jk_from_orbitals(
        &self,
        ctx: &Ctx,
        _p: &Matrix<f64>,
        o: Orbitals<'_>,
    ) -> Result<(Matrix<f64>, Matrix<f64>)> {
        hint(o, 0.5);
        let m = self.seen(ctx, 5)?;
        Ok((m.clone(), m))
    }
    fn build_jk_pair_from_orbitals(
        &self,
        ctx: &Ctx,
        a: &Matrix<f64>,
        b: &Matrix<f64>,
        oa: Orbitals<'_>,
        ob: Orbitals<'_>,
    ) -> Result<SpinPair<f64>> {
        hint(oa, 0.5);
        hint(ob, 0.75);
        assert_ne!(a.get(0, 0).to_bits(), b.get(0, 0).to_bits());
        let m = self.seen(ctx, 6)?;
        Ok((m.clone(), m.clone(), m.clone(), m))
    }
    fn build_exchange_general(&self, ctx: &Ctx, _p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.seen(ctx, 7)
    }
    fn build_exchange_antisymmetric(&self, ctx: &Ctx, _p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.seen(ctx, 8)
    }
    fn response_blocks(
        &self,
        ctx: &Ctx,
        occupied: &Matrix<f64>,
        _virtual: &Matrix<f64>,
    ) -> Result<Option<ResponseBlocks<f64>>> {
        assert_eq!(occupied.get(0, 0).to_bits(), 2.0_f64.to_bits());
        self.seen(ctx, 9)?;
        Ok(None)
    }
}

fn marker(m: &Matrix<f64>, expected: f64) {
    assert_eq!(m.get(0, 0).to_bits(), expected.to_bits());
}

#[test]
fn every_specialized_callback_and_hint_is_forwarded_without_fallback() {
    let caller = Ctx::new().with_memory_limit(16 << 20);
    let recorder = Recorder::default();
    let provider = Provider::new(&caller, &recorder, 2 << 20);
    let mut p = Matrix::zeros(2, 2);
    p.set(0, 0, 2.);
    let mut b = p.clone();
    b.set(0, 0, 3.);
    let mut c = Matrix::identity(2);
    c.set(0, 0, 2.);
    let orbitals = Orbitals {
        coefficients: &c,
        occupied: 1,
        scale: 0.5,
    };
    let beta_orbitals = Orbitals {
        scale: 0.75,
        ..orbitals
    };
    assert!(provider.supports_density_differences());
    marker(&provider.build_g(&caller, &p).unwrap(), 0.);
    marker(&provider.build_j(&caller, &p).unwrap(), 1.);
    let (j, k) = provider.build_jk(&caller, &p).unwrap();
    marker(&j, 2.);
    marker(&k, 2.);
    let (ja, ka, jb, kb) = provider.build_jk_pair(&caller, &p, &b).unwrap();
    for m in [&ja, &ka, &jb, &kb] {
        marker(m, 3.);
    }
    marker(
        &provider
            .build_g_from_orbitals(&caller, &p, orbitals)
            .unwrap(),
        4.,
    );
    let (j, k) = provider
        .build_jk_from_orbitals(&caller, &p, orbitals)
        .unwrap();
    marker(&j, 5.);
    marker(&k, 5.);
    let (ja, ka, jb, kb) = provider
        .build_jk_pair_from_orbitals(&caller, &p, &b, orbitals, beta_orbitals)
        .unwrap();
    for m in [&ja, &ka, &jb, &kb] {
        marker(m, 6.);
    }
    marker(&provider.build_exchange_general(&caller, &p).unwrap(), 7.);
    marker(
        &provider
            .build_exchange_antisymmetric(&caller, &Matrix::zeros(2, 2))
            .unwrap(),
        8.,
    );
    assert!(provider.response_blocks(&caller, &c, &p).unwrap().is_none());
    assert_eq!(recorder.calls.load(Ordering::Relaxed), (1 << 10) - 1);
    assert_eq!(caller.memory().used(), 0);
}

#[test]
fn callbacks_share_one_provider_budget_and_preserve_both_cancellation_sources() {
    let caller = Ctx::new().with_memory_limit(16 << 20);
    let recorder = Recorder::default();
    let provider = Provider::new(&caller, &recorder, 2 << 20);
    let p = Matrix::identity(2);
    {
        let _held = Reservation::new(&provider.ctx, 1 << 20).unwrap();
        assert!(matches!(
            provider.build_j(&caller, &p),
            Err(QError::MemoryExceeded { .. })
        ));
        assert_eq!(recorder.calls.load(Ordering::Relaxed), 0);
    }
    marker(&provider.build_j(&caller, &p).unwrap(), 1.);
    {
        // Blocks that do not fit are declined, not a failed run.
        let _held = Reservation::new(&provider.ctx, 1 << 20).unwrap();
        let mut c = Matrix::identity(2);
        c.set(0, 0, 2.);
        assert!(provider.response_blocks(&caller, &c, &p).unwrap().is_none());
        assert_eq!(recorder.calls.load(Ordering::Relaxed), 1 << 1);
    }
    let other = Ctx::new();
    other.cancel_token().cancel();
    assert!(matches!(
        provider.build_g(&other, &p),
        Err(QError::Cancelled { .. })
    ));
    caller.cancel_token().cancel();
    assert!(matches!(
        provider.build_g(&Ctx::new(), &p),
        Err(QError::Cancelled { .. })
    ));
    assert_eq!(recorder.calls.load(Ordering::Relaxed), 1 << 1);
    assert_eq!(provider.ctx.memory().used(), 0);
    assert_eq!(caller.memory().used(), 0);
}
