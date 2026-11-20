//! Typed borrowed interaction retained across the classical and resource consumers.
use super::{Ctx, DoubleFactorized, Matrix, Result, TwoElectron, thc};

/// Original spectral factors or an explicit transported view. This interface
/// deliberately has no eigenvalue/cost-summary accessor: a nonorthogonal AO
/// view must be reconstructed in the actual resource frame before costing.
pub(super) trait SpectralProvider: TwoElectron<Value = f64> {
    fn factor_count(&self) -> usize;
    fn reconstruct(&self, ctx: &Ctx, index: usize) -> Result<Matrix<f64>>;
}

impl SpectralProvider for DoubleFactorized<'_> {
    fn factor_count(&self) -> usize {
        self.summary().eigenvalues.len()
    }

    fn reconstruct(&self, ctx: &Ctx, index: usize) -> Result<Matrix<f64>> {
        self.reconstruct_factor(ctx, index)
    }
}

impl SpectralProvider for qemicore_resource::encoding::spectral_transport::Transformed<'_, '_> {
    fn factor_count(&self) -> usize {
        self.weights().len()
    }

    fn reconstruct(&self, ctx: &Ctx, index: usize) -> Result<Matrix<f64>> {
        self.reconstruct_factor(ctx, index)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Model<'fit, 'ctx> {
    Spectral(&'fit dyn SpectralProvider),
    Thc(&'fit thc::Factorization<'ctx>),
    SelectedThc {
        fit: &'fit thc::Factorization<'ctx>,
        ao: &'fit thc::transport::Transformed<'ctx, 'fit>,
        back: &'fit Matrix<f64>,
    },
}

impl Model<'_, '_> {
    pub(super) fn provider(&self) -> &dyn TwoElectron<Value = f64> {
        match self {
            Self::Spectral(value) => *value,
            Self::Thc(value) => *value,
            Self::SelectedThc { ao, .. } => *ao,
        }
    }

    pub(super) fn factor_count(&self) -> usize {
        match self {
            Self::Spectral(value) => value.factor_count(),
            Self::Thc(value) => value.mixing().cols(),
            Self::SelectedThc { ao, .. } => ao.mixing().cols(),
        }
    }

    pub(super) fn reconstruct(&self, ctx: &Ctx, index: usize) -> Result<Matrix<f64>> {
        match self {
            Self::Spectral(value) => value.reconstruct(ctx, index),
            Self::Thc(value) => value.reconstruct_factor(ctx, index),
            Self::SelectedThc { ao, .. } => ao.reconstruct_factor(ctx, index),
        }
    }
}
