//! Keep provider admission separate without changing contraction dispatch.
use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{
    dense::Matrix,
    mean_field::{Orbitals, ResponseBlocks, SpinPair, TwoElectron},
};

pub(crate) struct Provider<'a> {
    inner: &'a dyn TwoElectron<Value = f64>,
    ctx: Ctx,
}

impl<'a> Provider<'a> {
    pub(crate) fn funded(
        ctx: &Ctx,
        inner: &'a dyn TwoElectron<Value = f64>,
        bytes: u64,
    ) -> Result<Self> {
        Ok(Self {
            inner,
            ctx: ctx.child("provider").reserve_memory(bytes)?,
        })
    }

    pub(super) fn new(ctx: &Ctx, inner: &'a dyn TwoElectron<Value = f64>, bytes: u64) -> Self {
        Self {
            inner,
            ctx: ctx.child("provider").with_memory_limit(bytes),
        }
    }

    fn context(&self, caller: &Ctx) -> Result<&Ctx> {
        // All normal callers share the token. Check both nevertheless: this
        // adapter must never erase cancellation from a different caller scope.
        caller.check_cancelled()?;
        self.ctx.check_cancelled()?;
        Ok(&self.ctx)
    }
}

impl TwoElectron for Provider<'_> {
    type Value = f64;

    fn supports_density_differences(&self) -> bool {
        self.inner.supports_density_differences()
    }

    fn build_g(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.inner.build_g(self.context(ctx)?, p)
    }

    fn build_j(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.inner.build_j(self.context(ctx)?, p)
    }

    fn build_jk(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        self.inner.build_jk(self.context(ctx)?, p)
    }

    fn build_jk_pair(&self, ctx: &Ctx, a: &Matrix<f64>, b: &Matrix<f64>) -> Result<SpinPair<f64>> {
        self.inner.build_jk_pair(self.context(ctx)?, a, b)
    }

    fn build_g_from_orbitals(
        &self,
        ctx: &Ctx,
        p: &Matrix<f64>,
        orbitals: Orbitals<'_>,
    ) -> Result<Matrix<f64>> {
        self.inner
            .build_g_from_orbitals(self.context(ctx)?, p, orbitals)
    }

    fn build_jk_from_orbitals(
        &self,
        ctx: &Ctx,
        p: &Matrix<f64>,
        orbitals: Orbitals<'_>,
    ) -> Result<(Matrix<f64>, Matrix<f64>)> {
        self.inner
            .build_jk_from_orbitals(self.context(ctx)?, p, orbitals)
    }

    fn build_jk_pair_from_orbitals(
        &self,
        ctx: &Ctx,
        a: &Matrix<f64>,
        b: &Matrix<f64>,
        oa: Orbitals<'_>,
        ob: Orbitals<'_>,
    ) -> Result<SpinPair<f64>> {
        self.inner
            .build_jk_pair_from_orbitals(self.context(ctx)?, a, b, oa, ob)
    }

    fn build_exchange_general(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.inner.build_exchange_general(self.context(ctx)?, p)
    }

    fn build_exchange_antisymmetric(&self, ctx: &Ctx, p: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.inner
            .build_exchange_antisymmetric(self.context(ctx)?, p)
    }

    /// The blocks are an option, not an operation the SCF needs: a caller
    /// that is declined answers its stability classes by the density route.
    /// The provider's region is sized for the builds (`regions`), so blocks
    /// that do not fit it are declined, as they were before this adapter
    /// forwarded them, rather than failing the run. When they fit, the
    /// analysis is the one the unwrapped interaction gives.
    fn response_blocks(
        &self,
        ctx: &Ctx,
        occupied: &Matrix<f64>,
        virtual_: &Matrix<f64>,
    ) -> Result<Option<ResponseBlocks<f64>>> {
        match self
            .inner
            .response_blocks(self.context(ctx)?, occupied, virtual_)
        {
            Err(QError::MemoryExceeded { .. }) => Ok(None),
            held => held,
        }
    }
}

#[cfg(test)]
mod tests;
