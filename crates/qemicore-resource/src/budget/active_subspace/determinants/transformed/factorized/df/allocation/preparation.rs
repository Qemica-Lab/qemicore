use super::super::super::uniform as native;
use super::{AngleBits, Ctx, Evidence, Matrix, Result, finite, invalid};
use crate::encoding::{DoubleFactors, uniform_encoding as point};

/// Exact compact aliases and branch-specific controls; no point probability proof.
#[derive(Clone, Debug, PartialEq)]
pub struct Preparation {
    /// Actual root preparation and inclusive probability endpoints.
    pub root: native::Prepared,
    /// Compact alias row labels, including one-body zero and original factor labels.
    pub labels: Vec<usize>,
    /// Exact root alias counts, including zero-weight nonempty rows.
    pub counts: Vec<u128>,
    /// Exact common root alias denominator.
    pub denominator: u128,
    /// Enclosed conditionals in compact root-output order.
    pub branches: Vec<native::Branch>,
    /// Root failure contribution, Hartree.
    pub root_upper_ha: f64,
    /// Actual-root-weighted conditional failure contribution, Hartree.
    pub conditional_upper_ha: f64,
    /// Uniform-only bound; excludes source DF error and prior.
    pub operator_norm_upper_ha: f64,
}
pub(super) fn workspace_bytes(n: usize, factors: usize) -> Result<u64> {
    Ok(point::double_workspace_bytes(n, factors)?
        + native::workspace_bytes(factors + 1)?
        + 512 * (factors as u64 + 1))
}
pub(super) fn analyze(
    ctx: &Ctx,
    corrected: &Matrix<f64>,
    factors: &DoubleFactors,
    base: &Evidence,
    angles: AngleBits,
) -> Result<Preparation> {
    finite::stage(ctx, "df_enclosed_allocation_preparation")?;
    let point = point::double(
        ctx,
        corrected,
        factors,
        base.settings().coefficient_bits,
        angles,
    )?;
    if point.coefficients.lambda.as_hartree().to_bits() != base.lambda_ha().to_bits()
        || factors.rank != base.retained_factors()
        || factors.eigenvectors != base.eigenvectors()
        || corrected.rows() != base.orbitals()
    {
        return Err(invalid(
            "preparation differs from actual source-bound DF operator",
        ));
    }
    let conditional: Vec<_> = point
        .preparation
        .branches
        .iter()
        .map(|b| native::Control::from_prepared(&b.preparation))
        .collect();
    let e = native::run_nested(
        ctx,
        base.lambda_ha(),
        native::Control::from_prepared(&point.preparation.root),
        &point.coefficients.root,
        &conditional,
    )?;
    Ok(Preparation {
        root: e.root(),
        labels: point.coefficients.root_labels.clone(),
        counts: point.coefficients.root.counts().to_vec(),
        denominator: point.coefficients.root.denominator(),
        branches: e.branches().to_vec(),
        root_upper_ha: e.root_upper_ha(),
        conditional_upper_ha: e.conditional_upper_ha(),
        operator_norm_upper_ha: e.operator_norm_upper_ha(),
    })
}
