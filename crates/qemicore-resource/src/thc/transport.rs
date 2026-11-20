//! Explicit orbital-frame transport of a retained THC interaction, without fitting.
//!
//! With source-by-target coefficients C, X' = C^T X and W'_l = C^T W_l C.
//! The mixing matrix and core stay borrowed from the source fit. One-body terms,
//! constants, frozen-core folding and physical basis/overlap checks are caller-owned.
use super::{Factorization, contract, finite, invalid, numeric, reserve, size, synthesize};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, reduce, workspace::Reservation};

/// Transported coefficient tensor, not a newly optimized or normalized fit.
///
/// Rectangular transformations may produce dependent or zero leaf columns;
/// all source columns are retained. There is no product-metric truncation or
/// copied fit residual/bound in the new norm. The caller asserts the ordered
/// basis mapping. Encoding as canonical fermionic modes additionally requires
/// target orbitals orthonormal in the source overlap metric; this view does not
/// receive that metric and cannot establish that physical condition.
///
/// The real [`qemicore_tensor::mean_field::TwoElectron`] interface uses the
/// same validation and contractions as an original fit, including signed
/// symmetric densities and arbitrary general exchange. Its workspace excludes
/// the retained source and view. No normalization or fitter rank gate is added.
/// This interface does not select a rank or validate a physical basis mapping.
///
/// Only transformed leaves are owned and charged until drop; source mixing/core
/// remain borrowed and charged to the source owner. Returned contraction and
/// reconstructed matrices follow admission-only ownership.
#[derive(Debug)]
pub struct Transformed<'ctx, 'source> {
    leaves: Matrix<f64>,
    mixing: &'source Matrix<f64>,
    core: &'source Matrix<f64>,
    _storage: Reservation<'ctx>,
}

/// Total construction admission beyond the live source and caller coefficients.
/// Retained leaves and temporary reductions occupy separately rounded MiB regions.
/// Only the retained region remains charged after construction. Source factors
/// and caller-owned coefficient storage are additional.
/// # Errors
/// Refuses zero dimensions and checked-size/isize overflow.
pub fn workspace_bytes(source_orbitals: usize, target_orbitals: usize, rank: usize) -> Result<u64> {
    if source_orbitals == 0 || target_orbitals == 0 || rank == 0 {
        return Err(invalid("orbital transport requires positive dimensions"));
    }
    let retained = rounded(matrix_bytes(target_orbitals, rank)?)?;
    // Bounds simultaneous partial/tree reductions, without a coefficient transpose.
    let scratch = matrix_bytes(source_orbitals, 4)?
        .checked_add(4096)
        .ok_or_else(numeric)?;
    retained
        .checked_add(rounded(scratch)?)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(numeric)
}

fn rounded(bytes: u64) -> Result<u64> {
    bytes
        .checked_add((1 << 20) - 1)
        .map(|v| (v >> 20) << 20)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(numeric)
}

fn matrix_bytes(rows: usize, cols: usize) -> Result<u64> {
    rows.checked_mul(cols)
        .and_then(|v| v.checked_mul(8))
        .filter(|&v| isize::try_from(v).is_ok())
        .and_then(|v| u64::try_from(v).ok())
        .ok_or_else(numeric)
}

pub(super) fn new<'ctx, 'source>(
    ctx: &'ctx Ctx,
    source: &'source Factorization<'_>,
    coefficients: &Matrix<f64>,
) -> Result<Transformed<'ctx, 'source>> {
    ctx.check_cancelled()?;
    let n = source.leaves().rows();
    let m = source.leaves().cols();
    if coefficients.rows() != n || !coefficients.all_finite() {
        return Err(invalid(
            "transport coefficients must be finite and match source rows",
        ));
    }
    let bytes = workspace_bytes(n, coefficients.cols(), m)?;
    ctx.memory().check(bytes)?;
    let retained = rounded(matrix_bytes(coefficients.cols(), m)?)?;
    let storage = reserve(ctx, retained)?;
    let _scratch = reserve(ctx, bytes - retained)?;
    let mut leaves = Matrix::zeros(coefficients.cols(), m);
    for j in 0..m {
        for i in 0..coefficients.cols() {
            ctx.check_cancelled()?;
            leaves.set(
                i,
                j,
                reduce::dot(coefficients.column(i), source.leaves().column(j)),
            );
        }
    }
    ctx.check_cancelled()?;
    finite(&leaves)?;
    Ok(Transformed {
        leaves,
        mixing: source.mixing(),
        core: source.core(),
        _storage: storage,
    })
}

impl Transformed<'_, '_> {
    /// Transformed leaves, without Euclidean renormalization or column removal.
    pub fn leaves(&self) -> &Matrix<f64> {
        &self.leaves
    }

    /// Unchanged source mixing coefficients in original factor order.
    pub fn mixing(&self) -> &Matrix<f64> {
        self.mixing
    }

    /// Unchanged positive-semidefinite source core, in Hartree.
    pub fn core(&self) -> &Matrix<f64> {
        self.core
    }

    /// Reconstruct one transformed original-order factor without four-index storage.
    /// # Errors
    /// Refuses an invalid index, memory exhaustion, cancellation or nonfinite output.
    pub fn reconstruct_factor(&self, ctx: &Ctx, index: usize) -> Result<Matrix<f64>> {
        ctx.check_cancelled()?;
        if index >= self.mixing.cols() {
            return Err(invalid("factor index is out of range"));
        }
        let _scratch = reserve(ctx, size(self.leaves.rows(), self.leaves.cols(), 1, 0)?)?;
        let factor = synthesize(ctx, &self.leaves, self.mixing.column(index))?;
        finite(&factor)?;
        Ok(factor)
    }

    /// General finite-density Coulomb and exchange in the transformed basis.
    /// Uses the original native THC contraction arithmetic, with transformed leaves.
    /// # Errors
    /// Refuses malformed/nonfinite density, memory exhaustion, cancellation or overflow.
    pub fn contract(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        contract(ctx, &self.leaves, self.core, density)
    }
}
