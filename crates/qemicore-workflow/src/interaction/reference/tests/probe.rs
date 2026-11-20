//! Forward every contraction/hint unchanged while counting actual provider calls.
use super::*;
use qemicore_common::QError;
use qemicore_tensor::mean_field::{Orbitals, SpinPair};
use std::sync::atomic::{AtomicUsize, Ordering};

pub(super) struct Probe<'a> {
    pub inner: &'a dyn TwoElectron<Value = f64>,
    pub calls: AtomicUsize,
    pub fail: bool,
}

impl<'a> Probe<'a> {
    pub(super) fn new(inner: &'a dyn TwoElectron<Value = f64>) -> Self {
        Self {
            inner,
            calls: AtomicUsize::new(0),
            fail: false,
        }
    }
    pub(super) fn take_calls(&self) -> usize {
        self.calls.swap(0, Ordering::Relaxed)
    }
    fn enter(&self) -> Result<()> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if self.fail {
            Err(QError::Numeric {
                operation: "retained-reference-test-provider".into(),
                message: "intentional provider refusal".into(),
            })
        } else {
            Ok(())
        }
    }
}

impl TwoElectron for Probe<'_> {
    type Value = f64;
    fn supports_density_differences(&self) -> bool {
        self.inner.supports_density_differences()
    }
    fn build_g(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.enter()?;
        self.inner.build_g(ctx, p)
    }
    fn build_j(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.enter()?;
        self.inner.build_j(ctx, p)
    }
    fn build_jk(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        self.enter()?;
        self.inner.build_jk(ctx, p)
    }
    fn build_jk_pair(&self, ctx: &Ctx, a: &Matrix<f64>, b: &Matrix<f64>) -> Result<SpinPair<f64>> {
        self.enter()?;
        self.inner.build_jk_pair(ctx, a, b)
    }
    fn build_g_from_orbitals(
        &self,
        ctx: &Ctx,
        p: &Matrix<f64>,
        o: Orbitals<'_>,
    ) -> Result<Matrix<f64>> {
        self.enter()?;
        self.inner.build_g_from_orbitals(ctx, p, o)
    }
    fn build_jk_from_orbitals(
        &self,
        ctx: &Ctx,
        p: &Matrix<f64>,
        o: Orbitals<'_>,
    ) -> Result<(Matrix<f64>, Matrix<f64>)> {
        self.enter()?;
        self.inner.build_jk_from_orbitals(ctx, p, o)
    }
    fn build_jk_pair_from_orbitals(
        &self,
        ctx: &Ctx,
        a: &Matrix<f64>,
        b: &Matrix<f64>,
        oa: Orbitals<'_>,
        ob: Orbitals<'_>,
    ) -> Result<SpinPair<f64>> {
        self.enter()?;
        self.inner.build_jk_pair_from_orbitals(ctx, a, b, oa, ob)
    }
    fn build_exchange_general(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.enter()?;
        self.inner.build_exchange_general(ctx, p)
    }
    fn build_exchange_antisymmetric(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.enter()?;
        self.inner.build_exchange_antisymmetric(ctx, p)
    }
}
