//! Representation-independent one-body matrix actions.
//!
//! `A_mu,nu = <phi_mu | A | phi_nu>` and `y_mu = sum_nu A_mu,nu c_nu`.
//! No inverse overlap is applied: in a nonorthogonal basis this is the covariant
//! matrix action used in `H c = E S c`, not expansion coefficients of `A psi`.
//! Operators may be matrix-free. Dense materialization is an explicit request,
//! never a prerequisite for implementing or applying an operator.

use crate::{basis::SampleScalar, dense::Matrix, reduce, scalar::Scalar, workspace::Reservation};
use qemicore_common::{QError, Result, ctx::Ctx, hash::ContentHash};
use std::ops::{Add, Mul};

/// One operator in one ordered basis, independent of its representation family.
/// Implementors must keep their strictly positive dimension and basis fixed.
pub trait OneBody: Sync {
    /// Coefficient/action scalar; complex or derivative components stay intact.
    type Value: SampleScalar + Add<Output = Self::Value> + Mul<Output = Self::Value>;
    /// Ordered function count.
    fn dimension(&self) -> usize;
    /// Identity shared with the corresponding basis sampler. This is NOT an
    /// operator cache key: physical parameters and operator choice also matter.
    ///
    /// # Errors
    /// Propagates cancellation, admission and identity-serialization failures.
    fn basis_hash(&self, ctx: &Ctx) -> Result<ContentHash>;
    /// Apply to one coefficient vector, without an inverse metric. On success,
    /// overwrite every output element, independent of its previous contents.
    ///
    /// # Errors
    /// Refuses malformed/nonfinite inputs, nonfinite arithmetic, exhausted
    /// resources and cancellation. Discard partial output after an error.
    fn apply(&self, ctx: &Ctx, input: &[Self::Value], output: &mut [Self::Value]) -> Result<()>;
    /// Explicitly construct the covariant matrix in column-major order.
    /// Default: apply to the ordered unit vectors. Implementors may override
    /// this to preserve an existing exact dense construction/arithmetic path.
    /// Returned storage is admission-checked, not lifetime-reserved; its owner
    /// must budget simultaneous matrices. Operator-owned memory is additional.
    ///
    /// # Errors
    /// Propagates dimension/size, memory, cancellation and application failures.
    fn matrix(&self, ctx: &Ctx) -> Result<Matrix<Self::Value>> {
        materialize(ctx, self)
    }
}

/// Shape-only peak for explicit materialization, excluding provider-owned data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Materialization {
    /// Returned dense coefficient matrix, admission-checked but not reserved.
    pub matrix_bytes: u64,
    /// Two vector buffers and bounded overhead, sized in MiB classes.
    pub scratch_bytes: u64,
    /// Additional simultaneous output and scratch storage, reserved until return.
    pub peak_bytes: u64,
}

/// Plan explicit materialization without allocating or inspecting resources.
///
/// # Errors
/// Refuses zero dimensions and checked-size overflow.
pub fn materialization<S: SampleScalar>(dimension: usize) -> Result<Materialization> {
    let matrix_bytes = matrix_bytes::<S>(dimension)?;
    let scratch_bytes = dimension
        .checked_mul(size_of::<S>())
        .and_then(|n| n.checked_mul(2))
        .and_then(|n| n.checked_add((1 << 20) + 255))
        .and_then(|n| u64::try_from((n >> 20) << 20).ok())
        .ok_or_else(|| invalid("operator scratch size overflow"))?;
    let peak_bytes = matrix_bytes
        .checked_add(scratch_bytes)
        .ok_or_else(|| invalid("operator peak size overflow"))?;
    Ok(Materialization {
        matrix_bytes,
        scratch_bytes,
        peak_bytes,
    })
}

/// Explicit dense materialization through ordered unit-vector applications.
/// Checks and reserves the output-plus-scratch peak before allocating either.
/// The reservation releases on return; the returned matrix then follows the
/// existing admission-only ownership policy. Provider workspace is additional.
///
/// # Errors
/// Refuses invalid/overflowing dimensions and propagates operator, memory,
/// cancellation and nonfinite-output failures. No partial matrix is returned.
pub fn materialize<O: OneBody + ?Sized>(ctx: &Ctx, operator: &O) -> Result<Matrix<O::Value>> {
    ctx.check_cancelled()?;
    let n = operator.dimension();
    let plan = materialization::<O::Value>(n)?;
    ctx.memory().check(plan.peak_bytes)?;
    let _storage = Reservation::new(ctx, plan.peak_bytes)?;
    let mut matrix = Matrix::square(n);
    let mut input = vec![O::Value::ZERO; n];
    let mut output = vec![O::Value::ZERO; n];
    for column in 0..n {
        ctx.check_cancelled()?;
        if column > 0 {
            input[column - 1] = O::Value::ZERO;
        }
        input[column] = O::Value::ONE;
        operator.apply(ctx, &input, &mut output)?;
        for (row, &value) in output.iter().enumerate() {
            if row.is_multiple_of(256) {
                ctx.check_cancelled()?;
            }
            matrix.set(row, column, finite(value)?);
        }
    }
    ctx.check_cancelled()?;
    Ok(matrix)
}

/// Dense square-matrix storage, excluding headers and provider scratch.
///
/// # Errors
/// Refuses zero dimensions and checked-size overflow.
pub fn matrix_bytes<S: SampleScalar>(dimension: usize) -> Result<u64> {
    if dimension == 0 {
        return Err(invalid("operator dimension must be positive"));
    }
    dimension
        .checked_mul(dimension)
        .and_then(|n| n.checked_mul(size_of::<S>()))
        .filter(|&bytes| isize::try_from(bytes).is_ok())
        .and_then(|n| u64::try_from(n).ok())
        .ok_or_else(|| invalid("operator matrix size overflow"))
}

/// Common vector validation, before any output write or expensive preparation.
///
/// # Errors
/// Refuses zero/mismatched dimensions, nonfinite input and cancellation.
pub fn validate_vectors<S: SampleScalar>(
    ctx: &Ctx,
    dimension: usize,
    input: &[S],
    output: &[S],
) -> Result<()> {
    ctx.check_cancelled()?;
    if dimension == 0 || input.len() != dimension || output.len() != dimension {
        return Err(invalid(
            "operator vectors must match its positive dimension",
        ));
    }
    for chunk in input.chunks(256) {
        ctx.check_cancelled()?;
        if chunk.iter().any(|v| !v.is_finite()) {
            return Err(invalid("operator input must be finite"));
        }
    }
    Ok(())
}

/// Allocation-free dense action in fixed row/column order. No Hermiticity or
/// positivity is inferred. Matrix and input are validated before output writes.
///
/// # Errors
/// Refuses invalid dimensions/nonfinite input and propagates cancellation and
/// nonfinite arithmetic. Discard partial output after an application error.
pub fn dense_apply<S>(ctx: &Ctx, matrix: &Matrix<S>, input: &[S], output: &mut [S]) -> Result<()>
where
    S: SampleScalar + Add<Output = S> + Mul<Output = S>,
{
    validate_vectors(ctx, matrix.rows(), input, output)?;
    if matrix.cols() != matrix.rows() {
        return Err(invalid("operator matrix must be square"));
    }
    for chunk in matrix.as_slice().chunks(256) {
        ctx.check_cancelled()?;
        if chunk.iter().any(|v| !v.is_finite()) {
            return Err(invalid("operator matrix must be finite"));
        }
    }
    for (row, out) in output.iter_mut().enumerate() {
        ctx.check_cancelled()?;
        *out = finite(reduce::try_sum_in_order(
            S::ZERO,
            input.iter().enumerate().map(|(column, &value)| {
                if column.is_multiple_of(256) {
                    ctx.check_cancelled()?;
                }
                finite(matrix.get(row, column) * value)
            }),
        )?)?;
    }
    ctx.check_cancelled()
}

/// Allocation-free diagonal action with coefficients supplied by index.
/// The getter's owned storage is its responsibility; it is called exactly once
/// per element, in increasing order, and may propagate a typed refusal.
///
/// # Errors
/// Refuses malformed/nonfinite input, nonfinite coefficients/arithmetic and
/// cancellation. Discard partial output after an application/getter error.
pub fn diagonal_apply<S>(
    ctx: &Ctx,
    input: &[S],
    output: &mut [S],
    diagonal: impl Fn(usize) -> Result<S>,
) -> Result<()>
where
    S: SampleScalar + Mul<Output = S>,
{
    validate_vectors(ctx, input.len(), input, output)?;
    for (i, (&value, out)) in input.iter().zip(output).enumerate() {
        if i.is_multiple_of(256) {
            ctx.check_cancelled()?;
        }
        *out = finite(finite(diagonal(i)?)? * value)?;
    }
    ctx.check_cancelled()
}

fn finite<S: SampleScalar>(value: S) -> Result<S> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(QError::Numeric {
            operation: "one-body operator".into(),
            message: "nonfinite operator arithmetic".into(),
        })
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "basis.operator".into(),
        message: message.into(),
    }
}
