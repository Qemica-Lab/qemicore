//! Explicit congruence of retained spectral factors, not a target eigenspectrum.
//!
//! For source-by-target C, columns become V_l=C^T U_l with source weights f_l
//! unchanged. Thus W'_l=V_l diag(f_l) V_l^T=C^T W_l C. No eigensolve, refit,
//! normalization or truncation is performed. Source bounds stay source-frame
//! quantities. Target one-body terms, constants and overlap checks are caller-owned.
use super::{DoubleFactorized, spectral_invalid, spectral_numeric, spectral_operator};
use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::{dense::Matrix, reduce, workspace::Reservation};

/// Owned transformed columns borrowing original-order source weights.
///
/// Columns can be nonorthogonal, dependent or zero, and can outnumber target
/// orbitals. They are not a target DF rotation/eigenvalue cost summary. Costing
/// that representation requires diagonalizing the actual target factors, not
/// reusing source eigenvalues as though the map preserved orthonormality.
/// Empty factors and every retained source column keep their positions.
/// The source owner remains borrowed for this view's lifetime.
#[derive(Debug)]
pub struct Transformed<'ctx, 'source> {
    orbitals: usize,
    columns: Vec<Matrix<f64>>,
    weights: &'source [Vec<f64>],
    _storage: Reservation<'ctx>,
}

fn overflow() -> qemicore_common::QError {
    spectral_invalid("spectral transport workspace overflow")
}

fn rounded(value: usize) -> Result<u64> {
    u64::try_from(value)
        .ok()
        .and_then(|v| v.checked_add((1 << 20) - 1))
        .map(|v| (v >> 20) << 20)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)
}

fn regions(source: usize, target: usize, count: usize, columns: usize) -> Result<(u64, u64)> {
    if source == 0 || target == 0 || count == 0 {
        return Err(spectral_invalid(
            "positive dimensions and valid source factor ranks required",
        ));
    }
    // Inputs are caller-owned, but the advertised shape must still describe a
    // representable coefficient matrix, including when every source factor is empty.
    source
        .checked_mul(target)
        .and_then(|v| v.checked_mul(8))
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)?;
    let owned = target
        .checked_mul(columns)
        .and_then(|v| v.checked_mul(8))
        .and_then(|v| {
            count
                .checked_mul(size_of::<Matrix<f64>>())
                .and_then(|h| v.checked_add(h))
        })
        .and_then(|v| v.checked_add(4096))
        .ok_or_else(overflow)?;
    // Ordered native dot reductions, without a full coefficient transpose.
    let scratch = source
        .checked_mul(32)
        .and_then(|v| v.checked_add(4096))
        .ok_or_else(overflow)?;
    Ok((rounded(owned)?, rounded(scratch)?))
}

/// Construction peak beyond live source factors and caller-owned coefficients.
/// Ranks are the original retained column counts, including zeros for empty factors.
/// Only the separately rounded column/metadata region stays charged on return.
/// # Errors
/// Refuses invalid shapes/ranks, checked-size overflow and unrepresentable storage.
pub fn workspace_bytes(source: usize, target: usize, ranks: &[usize]) -> Result<u64> {
    if ranks.iter().any(|&r| r > source) {
        return Err(spectral_invalid("retained rank exceeds source dimension"));
    }
    let columns = ranks
        .iter()
        .try_fold(0_usize, |sum, &r| sum.checked_add(r))
        .ok_or_else(overflow)?;
    let (owned, scratch) = regions(source, target, ranks.len(), columns)?;
    owned
        .checked_add(scratch)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(overflow)
}

pub(super) fn new<'ctx, 'source>(
    ctx: &'ctx Ctx,
    source: &'source DoubleFactorized<'_>,
    coefficients: &Matrix<f64>,
) -> Result<Transformed<'ctx, 'source>> {
    ctx.check_cancelled()?;
    let n = source.orbitals();
    if coefficients.rows() != n || !coefficients.all_finite() {
        return Err(spectral_invalid(
            "finite transport coefficients matching source rows required",
        ));
    }
    // Avoid allocating an unadmitted rank vector merely to price construction.
    let count = source.rotations().len();
    let column_count = source.summary().eigenvectors;
    let target = coefficients.cols();
    let (owned, scratch) = regions(n, target, count, column_count)?;
    ctx.memory().check(
        owned
            .checked_add(scratch)
            .filter(|&v| isize::try_from(v).is_ok())
            .ok_or_else(overflow)?,
    )?;
    let storage = Reservation::new(ctx, owned)?;
    let _scratch = Reservation::new(ctx, scratch)?;
    let mut columns = Vec::with_capacity(count);
    for rotation in source.rotations() {
        ctx.check_cancelled()?;
        let mut mapped = Matrix::zeros(target, rotation.cols());
        for j in 0..rotation.cols() {
            for i in 0..target {
                ctx.check_cancelled()?;
                mapped.set(
                    i,
                    j,
                    reduce::dot(coefficients.column(i), rotation.column(j)),
                );
            }
        }
        if !mapped.all_finite() {
            return Err(spectral_numeric("nonfinite transported spectral columns"));
        }
        columns.push(mapped);
    }
    ctx.check_cancelled()?;
    Ok(Transformed {
        orbitals: target,
        columns,
        weights: &source.summary().eigenvalues,
        _storage: storage,
    })
}

impl Transformed<'_, '_> {
    /// Target spatial dimension, including zero operators.
    pub fn orbitals(&self) -> usize {
        self.orbitals
    }

    /// Transformed columns, without normalization or a target eigenspectrum claim.
    pub fn columns(&self) -> &[Matrix<f64>] {
        &self.columns
    }

    /// Borrowed source weights in original factor/column order, not target eigenvalues.
    pub fn weights(&self) -> &[Vec<f64>] {
        self.weights
    }

    /// Reconstruct one actual target factor; returned storage is caller-owned.
    /// # Errors
    /// Refuses invalid index/nonfinite output and propagates memory/cancellation errors.
    pub fn reconstruct_factor(&self, ctx: &Ctx, index: usize) -> Result<Matrix<f64>> {
        spectral_operator::reconstruct(ctx, self.orbitals, &self.columns, self.weights, index)
    }

    /// General finite-density contraction using the original ordered spectral kernel.
    /// Returned matrices are admission-only; retained view/source storage is additional.
    /// # Errors
    /// Refuses malformed density, overflow/nonfinite output, memory exhaustion or cancellation.
    pub fn coulomb_exchange(
        &self,
        ctx: &Ctx,
        density: &Matrix<f64>,
    ) -> Result<(Matrix<f64>, Matrix<f64>)> {
        spectral_operator::contract(ctx, self.orbitals, &self.columns, self.weights, density)
    }

    pub(super) fn kernel_workspace_bytes(&self) -> Result<u64> {
        let rank = self.weights.iter().map(Vec::len).max().unwrap_or(0);
        spectral_operator::workspace_bytes(self.orbitals, rank).map(|v| v.0)
    }
}
