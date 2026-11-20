//! Representation-independent orbital amplitudes and density fields.
//!
//! A coefficient column means `psi = sum_mu phi_mu C_mu`. A density matrix
//! means `P_mu,nu = sum_i occupation_i C_mu,i conj(C_nu,i)`, so its field is
//! `sum_mu,nu P_mu,nu phi_mu conj(phi_nu)`, NOT `phi† P phi`.
//! This distinction matters for complex plane waves. Densities may be signed
//! (e.g. spin differences); no positivity, normalization or convergence is
//! certified. Coefficients must refer to the supplied ordered basis.
//!
//! Output buffers and input positions/matrices belong to the caller. Only one
//! basis-sized sampling row is allocated here, reserved in fixed MiB classes.
//! No atom list, integral engine, Gaussian shell or electronic result is needed.

use std::ops::{Add, Mul};

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{
    basis::{Basis, Position, SampleScalar},
    complex::Complex,
    dense::Matrix,
    dual::Dual,
    reduce,
    scalar::Scalar,
    workspace::Reservation,
};

/// Scalars supporting orbital contraction and a real density channel.
pub trait FieldScalar: SampleScalar + Add<Output = Self> + Mul<Output = Self> {
    /// Real density value, including a derivative channel for dual scalars.
    type Density: SampleScalar + Add<Output = Self::Density>;
    /// Complex conjugation (the identity for real/dual values).
    #[must_use]
    fn conjugate(self) -> Self;
    /// Real component, used only after validating Hermitian input and finiteness.
    #[must_use]
    fn real_part(self) -> Self::Density;
    /// Initial orbital accumulator. Real values preserve Rust's serial sum
    /// convention, including an all-negative-zero orbital.
    #[must_use]
    fn orbital_zero() -> Self;
}

impl FieldScalar for f64 {
    type Density = f64;
    fn conjugate(self) -> Self {
        self
    }
    fn real_part(self) -> Self {
        self
    }
    fn orbital_zero() -> Self {
        -0.0
    }
}

impl FieldScalar for Complex {
    type Density = f64;
    fn conjugate(self) -> Self {
        self.conj()
    }
    fn real_part(self) -> f64 {
        self.re
    }
    fn orbital_zero() -> Self {
        Self::ZERO
    }
}

impl FieldScalar for Dual {
    type Density = Dual;
    fn conjugate(self) -> Self {
        self
    }
    fn real_part(self) -> Self {
        self
    }
    fn orbital_zero() -> Self {
        Self {
            value: -0.0,
            derivative: 0.0,
        }
    }
}

/// Additional working storage for either field evaluator, excluding all
/// caller-owned buffers. Independent of point count and thread count.
///
/// # Errors
/// Refuses zero dimensions and checked-size overflow.
pub fn workspace_bytes<S: SampleScalar>(dimension: usize) -> Result<u64> {
    if dimension == 0 {
        return Err(invalid("basis must contain functions"));
    }
    let bytes = dimension
        .checked_mul(size_of::<S>())
        .and_then(|n| n.checked_add(256))
        .and_then(|n| n.checked_add((1 << 20) - 1))
        .ok_or_else(|| invalid("field workspace size overflow"))?;
    u64::try_from((bytes >> 20) << 20).map_err(|_| invalid("field workspace size overflow"))
}

/// Sample one orbital without dropping its imaginary or derivative component.
/// Coefficients have exactly one value per ordered basis function.
///
/// # Errors
/// Refuses shape mismatches, nonfinite inputs/output, exhausted scratch memory
/// and cancellation. Input validation precedes writes. If a provider or numeric
/// failure occurs during sampling, callers must discard the partial output.
pub fn orbital_into<B: Basis + ?Sized, P: Position>(
    ctx: &Ctx,
    basis: &B,
    coefficients: &[B::Value],
    points: &[P],
    output: &mut [B::Value],
) -> Result<()>
where
    B::Value: FieldScalar,
{
    let bytes = validate(ctx, basis, points, output.len())?;
    if coefficients.len() != basis.dimension() {
        return Err(invalid(
            "orbital coefficients must match the basis dimension",
        ));
    }
    for chunk in coefficients.chunks(256) {
        ctx.check_cancelled()?;
        if chunk.iter().any(|c| !c.is_finite()) {
            return Err(invalid("orbital coefficients must be finite"));
        }
    }
    sample(ctx, basis, points, output, bytes, |row| {
        reduce::try_sum_in_order(
            B::Value::orbital_zero(),
            coefficients
                .iter()
                .zip(row)
                .enumerate()
                .map(|(i, (&c, &phi))| {
                    if i.is_multiple_of(256) {
                        ctx.check_cancelled()?;
                    }
                    finite(c * phi)
                }),
        )
    })
}

/// Sample a Hermitian density matrix using the coefficient convention above.
/// The matrix must be exactly Hermitian, including derivative channels; this
/// routine neither silently symmetrizes it nor invents a tolerance or density
/// normalization. For real inputs the established cube contraction's mu/nu
/// order and left-associated multiplications are retained bit for bit.
///
/// # Errors
/// Refuses shape mismatches, non-Hermitian/nonfinite inputs, nonfinite output,
/// exhausted scratch memory and cancellation. Discard partial output after a
/// sampling/provider failure; input validation occurs before any output write.
pub fn density_into<B: Basis + ?Sized, P: Position>(
    ctx: &Ctx,
    basis: &B,
    density: &Matrix<B::Value>,
    points: &[P],
    output: &mut [<B::Value as FieldScalar>::Density],
) -> Result<()>
where
    B::Value: FieldScalar,
{
    let bytes = validate(ctx, basis, points, output.len())?;
    let n = basis.dimension();
    if density.rows() != n || density.cols() != n {
        return Err(invalid("density matrix must match the basis dimension"));
    }
    for mu in 0..n {
        ctx.check_cancelled()?;
        for nu in 0..n {
            let value = density.get(mu, nu);
            if !value.is_finite() || value != density.get(nu, mu).conjugate() {
                return Err(invalid(
                    "density matrix must be finite and exactly Hermitian",
                ));
            }
        }
    }
    sample(ctx, basis, points, output, bytes, |row| {
        reduce::try_sum_in_order(
            <<B::Value as FieldScalar>::Density as qemicore_tensor::scalar::Scalar>::ZERO,
            (0..n)
                .flat_map(|mu| (0..n).map(move |nu| (mu, nu)))
                .map(|(mu, nu)| {
                    if nu.is_multiple_of(256) {
                        ctx.check_cancelled()?;
                    }
                    finite(density.get(mu, nu) * row[mu] * row[nu].conjugate())
                        .map(FieldScalar::real_part)
                }),
        )
    })
}

fn validate<B: Basis + ?Sized, P: Position>(
    ctx: &Ctx,
    basis: &B,
    points: &[P],
    output_len: usize,
) -> Result<u64> {
    ctx.check_cancelled()?;
    let bytes = workspace_bytes::<B::Value>(basis.dimension())?;
    if points.len() != output_len {
        return Err(invalid("output length must match the sample positions"));
    }
    for chunk in points.chunks(256) {
        ctx.check_cancelled()?;
        if chunk
            .iter()
            .any(|p| p.coordinates().iter().any(|v| !v.as_bohr().is_finite()))
        {
            return Err(invalid("sample positions must be finite"));
        }
    }
    Ok(bytes)
}

fn sample<B: Basis + ?Sized, P: Position, S: SampleScalar>(
    ctx: &Ctx,
    basis: &B,
    points: &[P],
    output: &mut [S],
    bytes: u64,
    contract: impl Fn(&[B::Value]) -> Result<S>,
) -> Result<()> {
    if points.is_empty() {
        return Ok(());
    }
    let _memory = Reservation::new(ctx, bytes)?;
    let mut row = vec![B::Value::ZERO; basis.dimension()];
    for (p, out) in points.iter().zip(output) {
        ctx.check_cancelled()?;
        basis.evaluate_point(ctx, p.coordinates(), &mut row, None)?;
        if row.iter().any(|v| !v.is_finite()) {
            return Err(numeric());
        }
        *out = finite(contract(&row)?)?;
    }
    ctx.check_cancelled()
}

fn finite<S: SampleScalar>(value: S) -> Result<S> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(numeric())
    }
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "properties.field".into(),
        message: message.into(),
    }
}

fn numeric() -> QError {
    QError::Numeric {
        operation: "property field sampling".into(),
        message: "nonfinite field arithmetic".into(),
    }
}
