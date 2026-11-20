//! Representation-independent, batched basis sampling.
//!
//! The contract names functions, typed Cartesian positions and scalar values,
//! never Gaussian shells, atoms or a periodic engine. Real and complex bases
//! share table layout and resource/cancellation checks. Sampling is not an SCF
//! engine, an overlap metric or a physical cutoff-convergence certificate.

use qemicore_common::{QError, Result, ctx::Ctx, hash::ContentHash, units::Length};
use rayon::prelude::*;

use crate::{
    complex::ComplexOf,
    dual::{Dual, Real},
    scalar::Scalar,
};

/// Points processed serially by each parallel sampling task in [`evaluate`].
/// At most `points.div_ceil(POINT_CHUNK)` provider calls can be live together.
/// Provider-internal parallelism/scratch must be accounted for separately.
pub const POINT_CHUNK: usize = 256;

/// Cartesian position in explicit length units, without a molecular dependency.
pub trait Position: Sync {
    /// Ordered Cartesian coordinates. A basis evaluates these in Bohr.
    fn coordinates(&self) -> [Length; 3];
}

impl Position for [Length; 3] {
    fn coordinates(&self) -> [Length; 3] {
        *self
    }
}

/// Basis-value scalar with a finite-output check.
pub trait SampleScalar: Scalar {
    /// Whether every numeric component is finite.
    fn is_finite(self) -> bool;
}

impl SampleScalar for f64 {
    fn is_finite(self) -> bool {
        self.is_finite()
    }
}

impl<R: Real + SampleScalar> SampleScalar for ComplexOf<R> {
    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

impl<R: Real + SampleScalar> SampleScalar for Dual<R> {
    fn is_finite(self) -> bool {
        self.value.is_finite() && self.derivative.is_finite()
    }
}

/// Numerical representation of an ordered finite basis, independent of storage
/// family. Implementors must validate their owned/borrowed basis on construction.
/// This trait is object-safe for a specified scalar type.
pub trait Basis: Sync {
    /// Real or complex value type. No conversion drops an imaginary component.
    type Value: SampleScalar;

    /// Number of ordered functions, strictly positive and fixed for this value.
    fn dimension(&self) -> usize;

    /// Canonical identity of the functions and their ordering, excluding aliases.
    ///
    /// # Errors
    /// Propagates cancellation, memory-admission and serialization failures.
    fn content_hash(&self, ctx: &Ctx) -> Result<ContentHash>;

    /// Write values and optional function-major Cartesian gradients at one point.
    /// `values` has exactly `dimension()` elements; gradients, when present,
    /// has exactly three times that count. Gradients are per Bohr.
    ///
    /// # Errors
    /// Refuses invalid points/shapes and propagates cancellation/numeric errors.
    /// On error, direct callers must discard any partial output buffer contents.
    fn evaluate_point(
        &self,
        ctx: &Ctx,
        point: [Length; 3],
        values: &mut [Self::Value],
        gradients: Option<&mut [Self::Value]>,
    ) -> Result<()>;
}

/// Point-major function values and optional function-major Cartesian gradients.
/// Like the existing molecular grid tables, storage is admission-checked, not
/// lifetime-reserved: consumers owning multiple tables must budget their sum.
#[derive(Debug, Clone)]
pub struct BasisValues<S: SampleScalar = f64> {
    /// `phi_mu(r_p)`, indexed `p * nbf + mu`.
    pub values: Vec<S>,
    /// `grad(phi_mu(r_p))`, indexed `(p * nbf + mu) * 3 + axis`.
    pub gradients: Option<Vec<S>>,
    /// Number of ordered basis functions.
    pub nbf: usize,
    /// Number of Cartesian points.
    pub points: usize,
}

impl<S: SampleScalar> BasisValues<S> {
    /// All function values at a point.
    ///
    /// # Panics
    /// Panics for an out-of-range point or manually corrupted public storage.
    #[must_use]
    pub fn row(&self, point_index: usize) -> &[S] {
        let start = point_index * self.nbf;
        &self.values[start..start + self.nbf]
    }

    /// All function-major gradients at a point, when requested.
    ///
    /// # Panics
    /// Panics for an out-of-range point or manually corrupted public storage.
    #[must_use]
    pub fn gradients_at(&self, point_index: usize) -> Option<&[S]> {
        self.gradients.as_ref().map(|g| {
            let base = point_index * self.nbf * 3;
            &g[base..base + self.nbf * 3]
        })
    }

    /// One Cartesian gradient; zeros if gradients were not requested.
    ///
    /// # Panics
    /// Panics for out-of-range indices into a present gradient table.
    #[must_use]
    pub fn gradient(&self, point_index: usize, mu: usize) -> [S; 3] {
        self.gradients.as_ref().map_or([S::ZERO; 3], |g| {
            let base = (point_index * self.nbf + mu) * 3;
            [g[base], g[base + 1], g[base + 2]]
        })
    }
}

/// Evaluate a real or complex representation through the same table builder.
/// Fixed 256-point tasks write disjoint output slots; scheduling cannot reorder
/// arithmetic. No basis-sized dense metric or electronic operator is built.
///
/// # Errors
/// Refuses empty basis dimensions, size overflow, invalid points, memory
/// exhaustion, cancellation and nonfinite output. No partial table is returned.
pub fn evaluate<B: Basis + ?Sized, P: Position>(
    ctx: &Ctx,
    basis: &B,
    points: &[P],
    with_gradients: bool,
) -> Result<BasisValues<B::Value>> {
    ctx.check_cancelled()?;
    evaluate_with(
        ctx,
        basis.dimension(),
        points,
        with_gradients,
        |_, p, v, g| basis.evaluate_point(ctx, p, v, g),
    )
}

/// A fixed reference basis with a fixed intrinsic parameter direction.
/// Ordinary [`Basis`] methods still describe the reference, not its tangent.
/// In particular, `content_hash` identifies only the reference functions; a
/// consumer caching tangents must separately key intrinsic/point directions.
/// The path parameter is dimensionless; velocities are Bohr per unit parameter.
/// No differentiability across changes of dimension, ordering or cutoff is implied.
pub trait DirectionalBasis: Basis {
    /// Write derivatives of values and (optionally) Cartesian spatial gradients,
    /// including the supplied point velocity. Buffer layout matches `evaluate_point`.
    ///
    /// # Errors
    /// Implementors must reject invalid buffers/coordinates/velocities, check
    /// cancellation and propagate numerical or unsupported-domain failures.
    fn evaluate_direction(
        &self,
        ctx: &Ctx,
        point: [Length; 3],
        velocity: [Length; 3],
        values: &mut [Self::Value],
        gradients: Option<&mut [Self::Value]>,
    ) -> Result<()>;
}

/// Sample analytic first derivatives along a fixed basis/point direction.
/// Returned tables contain tangents, not reference values. Like [`evaluate`],
/// storage is admission-only; retained tables and provider scratch require
/// caller funding. No numerical differentiation or weight derivatives are used.
///
/// # Errors
/// Refuses mismatched/nonfinite velocities and all errors of [`evaluate`].
pub fn evaluate_direction<B: DirectionalBasis + ?Sized, P: Position>(
    ctx: &Ctx,
    basis: &B,
    points: &[P],
    velocities: &[[Length; 3]],
    with_gradients: bool,
) -> Result<BasisValues<B::Value>> {
    ctx.check_cancelled()?;
    if velocities.len() != points.len() {
        return Err(invalid("one velocity is required per sample point"));
    }
    for chunk in velocities.chunks(POINT_CHUNK) {
        ctx.check_cancelled()?;
        if chunk.iter().flatten().any(|x| !x.as_bohr().is_finite()) {
            return Err(invalid("sample velocities must be finite"));
        }
    }
    evaluate_with(
        ctx,
        basis.dimension(),
        points,
        with_gradients,
        |i, p, v, g| basis.evaluate_direction(ctx, p, velocities[i], v, g),
    )
}

fn evaluate_with<S: SampleScalar, P: Position>(
    ctx: &Ctx,
    nbf: usize,
    points: &[P],
    with_gradients: bool,
    sample: impl Fn(usize, [Length; 3], &mut [S], Option<&mut [S]>) -> Result<()> + Sync,
) -> Result<BasisValues<S>> {
    ctx.check_cancelled()?;
    if nbf == 0 {
        return Err(invalid("basis must contain at least one function"));
    }
    let bytes = points
        .len()
        .checked_mul(nbf)
        .and_then(|n| n.checked_mul(if with_gradients { 4 } else { 1 }))
        .and_then(|n| n.checked_mul(size_of::<S>()))
        .filter(|&n| isize::try_from(n).is_ok())
        .ok_or_else(|| invalid("basis-value table size overflow"))?;
    // Also check task widths for an empty point slice and a hostile implementor.
    let width = POINT_CHUNK
        .checked_mul(nbf)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| invalid("basis task size overflow"))?;
    // Invalid coordinates must win before parallel provider work. Otherwise a
    // numerical failure at an earlier finite point can race a later NaN and
    // change the refusal code with the thread count. Positions are immutable
    // inputs; no table allocation or provider invocation occurs in this pass.
    for chunk in points.chunks(POINT_CHUNK) {
        ctx.check_cancelled()?;
        if chunk
            .iter()
            .any(|p| p.coordinates().iter().any(|x| !x.as_bohr().is_finite()))
        {
            return Err(invalid("basis sample positions must be finite"));
        }
    }
    ctx.memory().check(bytes as u64)?;
    let mut values = vec![S::ZERO; points.len() * nbf];
    let mut gradients = with_gradients.then(|| vec![S::ZERO; points.len() * nbf * 3]);
    let fill = |chunk_index: usize,
                value_chunk: &mut [S],
                mut gradient_chunk: Option<&mut [S]>|
     -> Result<()> {
        ctx.check_cancelled()?;
        let start = chunk_index * POINT_CHUNK;
        for (offset, point) in points[start..start + value_chunk.len() / nbf]
            .iter()
            .enumerate()
        {
            let point = point.coordinates();
            if point.iter().any(|p| !p.as_bohr().is_finite()) {
                return Err(invalid("basis sample positions must be finite"));
            }
            sample(
                start + offset,
                point,
                &mut value_chunk[offset * nbf..(offset + 1) * nbf],
                gradient_chunk
                    .as_deref_mut()
                    .map(|g| &mut g[offset * nbf * 3..(offset + 1) * nbf * 3]),
            )?;
        }
        if value_chunk.iter().any(|v| !v.is_finite())
            || gradient_chunk
                .as_ref()
                .is_some_and(|g| g.iter().any(|v| !v.is_finite()))
        {
            return Err(QError::Numeric {
                operation: "basis sampling".into(),
                message: "nonfinite basis values or gradients".into(),
            });
        }
        Ok(())
    };
    match gradients.as_mut() {
        Some(table) => values
            .par_chunks_mut(width / 3)
            .zip(table.par_chunks_mut(width))
            .enumerate()
            .try_for_each(|(i, (v, g))| fill(i, v, Some(g)))?,
        None => values
            .par_chunks_mut(width / 3)
            .enumerate()
            .try_for_each(|(i, v)| fill(i, v, None))?,
    }
    ctx.check_cancelled()?;
    Ok(BasisValues {
        values,
        gradients,
        nbf,
        points: points.len(),
    })
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "basis.representation".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod finite_scalar_tests {
    use super::SampleScalar;
    use crate::dual::{Dual, HyperDual};

    #[test]
    fn nested_duals_check_every_channel_even_at_zero_value() {
        let finite = HyperDual::directions(0., 2., -3.);
        assert!(finite.is_finite());
        assert_eq!(finite.value.value.to_bits(), 0_f64.to_bits());
        for channel in 0..4 {
            for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut got = finite;
                match channel {
                    0 => got.value.value = poison,
                    1 => got.value.derivative = poison,
                    2 => got.derivative.value = poison,
                    3 => got.derivative.derivative = poison,
                    _ => unreachable!(),
                }
                assert!(!got.is_finite());
                assert!(!Dual::constant(got).is_finite());
                assert!(
                    !Dual {
                        value: finite,
                        derivative: got
                    }
                    .is_finite()
                );
            }
        }
    }
}
