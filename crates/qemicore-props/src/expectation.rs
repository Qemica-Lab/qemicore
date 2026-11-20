//! Representation-independent one-body matrix elements and density traces.
//!
//! Coefficients expand ket functions. Matrix elements are `bra† A ket` and a
//! coefficient density `P = C occupation C†` contracts as `Tr(P A)`, namely
//! `sum_mu,nu P_mu,nu A_nu,mu`. No inverse metric, normalization, Hermiticity,
//! positivity or real projection is implicit. General transition densities and
//! non-Hermitian operators retain their full complex result.
//!
//! Action-based entry points never request a dense operator matrix. Provider
//! storage/workspace and caller-owned vectors/densities are additional to the
//! shape-only scratch reported here. Gaussian actions currently construct a
//! matrix: molecular consumers can explicitly build it once and use
//! [`density_matrix`] instead of repeating that work for every column.

use std::ops::{Add, Mul};

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{
    basis::SampleScalar,
    dense::Matrix,
    operator::{self, OneBody},
    reduce,
    scalar::Scalar,
    workspace::Reservation,
};

use crate::field::FieldScalar;

/// Additional scratch for an orbital or transition matrix element (one vector).
///
/// # Errors
/// Refuses zero dimensions and allocation-size overflow.
pub fn orbital_workspace_bytes<S: SampleScalar>(dimension: usize) -> Result<u64> {
    workspace_bytes::<S>(dimension, 1)
}

/// Additional scratch for a streamed density trace (two vectors, not a matrix).
///
/// # Errors
/// Refuses zero dimensions and allocation-size overflow.
pub fn density_workspace_bytes<S: SampleScalar>(dimension: usize) -> Result<u64> {
    workspace_bytes::<S>(dimension, 2)
}

fn workspace_bytes<S: SampleScalar>(dimension: usize, vectors: usize) -> Result<u64> {
    if dimension == 0 {
        return Err(invalid("operator dimension must be positive"));
    }
    dimension
        .checked_mul(size_of::<S>())
        .filter(|&n| isize::try_from(n).is_ok())
        .and_then(|n| n.checked_mul(vectors))
        .and_then(|n| n.checked_add(256 + (1 << 20) - 1))
        .and_then(|n| u64::try_from((n >> 20) << 20).ok())
        .ok_or_else(|| invalid("expectation workspace size overflow"))
}

/// Compute `bra† A ket`, preserving imaginary and derivative components.
/// Both vectors use the operator's ordered basis; no overlap inverse is used.
///
/// # Errors
/// Refuses malformed/nonfinite vectors, exhausted scratch, nonfinite provider
/// output/arithmetic and cancellation. No partial scalar is returned.
pub fn matrix_element<O: OneBody + ?Sized>(
    ctx: &Ctx,
    operator: &O,
    bra: &[O::Value],
    ket: &[O::Value],
) -> Result<O::Value>
where
    O::Value: FieldScalar,
{
    operator::validate_vectors(ctx, operator.dimension(), ket, bra)?;
    validate_values(ctx, bra)?;
    let _memory = Reservation::new(
        ctx,
        orbital_workspace_bytes::<O::Value>(operator.dimension())?,
    )?;
    let mut applied = vec![O::Value::ZERO; operator.dimension()];
    operator.apply(ctx, ket, &mut applied)?;
    validate_output(ctx, &applied)?;
    let value = reduce::try_sum_in_order(
        O::Value::ZERO,
        bra.iter().zip(&applied).enumerate().map(|(i, (&b, &a))| {
            if i.is_multiple_of(256) {
                ctx.check_cancelled()?;
            }
            finite(b.conjugate() * a)
        }),
    )?;
    ctx.check_cancelled()?;
    finite(value)
}

/// Compute the unnormalized orbital matrix element `c† A c`.
///
/// # Errors
/// Propagates the validation, resource and numerical errors of [`matrix_element`].
pub fn orbital<O: OneBody + ?Sized>(
    ctx: &Ctx,
    operator: &O,
    coefficients: &[O::Value],
) -> Result<O::Value>
where
    O::Value: FieldScalar,
{
    matrix_element(ctx, operator, coefficients, coefficients)
}

/// Compute `Tr(P A)` without constructing an operator matrix. Applies the
/// operator to each ordered unit vector, streaming one column at a time into
/// the fixed mu/nu serial contraction. This costs `dimension()` applications;
/// it is not a speedup claim. Provider-owned work is additional to two vectors.
/// Density need not be Hermitian; no imaginary or derivative component is lost.
///
/// # Errors
/// Refuses mismatched/nonfinite density, exhausted scratch, nonfinite provider
/// output/arithmetic and cancellation. No partial scalar is returned.
pub fn density<O: OneBody + ?Sized>(
    ctx: &Ctx,
    operator: &O,
    density: &Matrix<O::Value>,
) -> Result<O::Value> {
    let n = operator.dimension();
    validate_matrix(ctx, n, density)?;
    let _memory = Reservation::new(ctx, density_workspace_bytes::<O::Value>(n)?)?;
    let mut unit = vec![O::Value::ZERO; n];
    let mut column = vec![O::Value::ZERO; n];
    let value = reduce::try_sum_in_order(
        O::Value::ZERO,
        (0..n)
            .flat_map(|mu| (0..n).map(move |nu| (mu, nu)))
            .map(|(mu, nu)| {
                if nu == 0 {
                    ctx.check_cancelled()?;
                    if mu > 0 {
                        unit[mu - 1] = O::Value::ZERO;
                    }
                    unit[mu] = O::Value::ONE;
                    operator.apply(ctx, &unit, &mut column)?;
                    validate_output(ctx, &column)?;
                }
                if nu.is_multiple_of(256) {
                    ctx.check_cancelled()?;
                }
                finite(density.get(mu, nu) * column[nu])
            }),
    )?;
    ctx.check_cancelled()?;
    finite(value)
}

/// Allocation-free `Tr(P A)` for an explicitly materialized operator matrix.
/// Fixed mu/nu serial order matches the ordinary molecular dipole, quadrupole
/// and octupole contractions for native symmetric integrals. No Hermiticity or
/// normalization is assumed; matrix/input storage remains caller-owned.
///
/// # Errors
/// Refuses empty/mismatched/nonfinite matrices, nonfinite arithmetic and
/// cancellation. No partial scalar is returned.
pub fn density_matrix<S>(ctx: &Ctx, density: &Matrix<S>, operator: &Matrix<S>) -> Result<S>
where
    S: SampleScalar + Add<Output = S> + Mul<Output = S>,
{
    let n = operator.rows();
    validate_matrix(ctx, n, operator)?;
    validate_matrix(ctx, n, density)?;
    let value = reduce::try_sum_in_order(
        S::ZERO,
        (0..n)
            .flat_map(|mu| (0..n).map(move |nu| (mu, nu)))
            .map(|(mu, nu)| {
                if nu.is_multiple_of(256) {
                    ctx.check_cancelled()?;
                }
                finite(density.get(mu, nu) * operator.get(nu, mu))
            }),
    )?;
    ctx.check_cancelled()?;
    finite(value)
}

fn validate_matrix<S: SampleScalar>(ctx: &Ctx, n: usize, matrix: &Matrix<S>) -> Result<()> {
    ctx.check_cancelled()?;
    if n == 0 || matrix.rows() != n || matrix.cols() != n {
        return Err(invalid(
            "density and operator must match a positive dimension",
        ));
    }
    validate_values(ctx, matrix.as_slice())
}

fn validate_values<S: SampleScalar>(ctx: &Ctx, values: &[S]) -> Result<()> {
    for chunk in values.chunks(256) {
        ctx.check_cancelled()?;
        if chunk.iter().any(|v| !v.is_finite()) {
            return Err(invalid("expectation inputs must be finite"));
        }
    }
    Ok(())
}

fn validate_output<S: SampleScalar>(ctx: &Ctx, values: &[S]) -> Result<()> {
    for chunk in values.chunks(256) {
        ctx.check_cancelled()?;
        for &value in chunk {
            finite(value)?;
        }
    }
    Ok(())
}

fn finite<S: SampleScalar>(value: S) -> Result<S> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(QError::Numeric {
            operation: "one-body expectation".into(),
            message: "nonfinite provider output or expectation arithmetic".into(),
        })
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "props.expectation".into(),
        message: message.into(),
    }
}
