//! Internal density binding; partition and geometric interpretation stay shared.
use super::{Ctx, Gaussian, Grid, Matrix, Result};
use qemicore_tensor::basis::Basis;

pub(super) trait Source {
    fn functions(&self) -> usize;
    fn label(&self) -> &'static str;
    fn has_spin(&self) -> bool;
    fn sample_total(&self, ctx: &Ctx, grid: &Grid, output: &mut [f64]) -> Result<()>;
    fn sample_spin(&self, ctx: &Ctx, grid: &Grid, output: &mut [f64]) -> Result<()>;
}

pub(super) struct GaussianSource<'a> {
    pub gaussian: Gaussian<'a>,
    pub density: &'a Matrix<f64>,
    pub spins: Option<(&'a Matrix<f64>, &'a Matrix<f64>)>,
}

impl Source for GaussianSource<'_> {
    fn functions(&self) -> usize {
        self.gaussian.dimension()
    }
    fn label(&self) -> &'static str {
        "scf-spin-summed"
    }
    fn has_spin(&self) -> bool {
        self.spins.is_some()
    }
    fn sample_total(&self, ctx: &Ctx, grid: &Grid, output: &mut [f64]) -> Result<()> {
        super::sample(ctx, &self.gaussian, self.density, grid, output)
    }
    fn sample_spin(&self, ctx: &Ctx, grid: &Grid, output: &mut [f64]) -> Result<()> {
        let (alpha, beta) = self
            .spins
            .ok_or_else(|| super::invalid("missing spin density"))?;
        let difference = super::spin_difference(ctx, alpha, beta)?;
        super::sample(ctx, &self.gaussian, &difference, grid, output)
    }
}
