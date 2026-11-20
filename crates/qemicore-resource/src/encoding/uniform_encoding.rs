//! Dimension-safe SF/DF adapters for coefficient and uniform-preparation errors.
//!
//! These adapters build the coefficient tables and preparation diagnostics from
//! the same supplied Hamiltonian. SF uses all triangular pairs, including zero
//! entries, in two padded orbital registers. DF uses the compact root labels of
//! `df_precision` and a minimally padded register for each retained spectrum.
//! Zero-weight rows are not removed; empty DF factors alone have no root row.
//!
//! The triangle sum compares the ideal amplified operator to finite aliases,
//! then to the identity-on-failure circuit in `uniform_nested`, holding lambda,
//! rotations and the ideal scalar restoration fixed. This is not a cost model:
//! explicit preparation-angle widths are not the legacy cost search's widths.
//! The `single_costed`/`double_costed` entry points pair these analyses with the
//! distinct native `uniform_cost` variant using the same dimensions and widths.
//! Synthesis, orbital-rotation errors, QPE, physical errors and outward-rounded
//! arithmetic remain separate. No ordinary job budget or cost is changed.

use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

use super::{
    Cost, DoubleFactorization, DoubleFactors, Inputs, SingleFactorization, alias, df_precision,
    sf_precision, uniform, uniform_cost, uniform_nested,
};

/// Version of the native register-layout and composition convention.
pub const METHOD: &str = "native-sf-df-uniform-adapters/1";

/// Actual dyadic-turn angle widths, independent of alias and orbital angles.
/// There is no implicit default or claim of agreement with legacy gate costs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AngleBits {
    /// Root preparation angle width, 1..=64.
    pub root: u32,
    /// Shared conditional preparation angle width, 1..=64.
    pub conditional: u32,
}

impl AngleBits {
    /// Validate both widths, even when all affected registers need no rotation.
    ///
    /// # Errors
    /// Refuses widths outside 1..=64.
    pub fn validate(self) -> Result<Self> {
        if !(1..=64).contains(&self.root) || !(1..=64).contains(&self.conditional) {
            return Err(invalid(
                "root and conditional angle widths must be in 1..=64",
            ));
        }
        Ok(self)
    }
}

/// SF coefficient diagnostics and their matching finite uniform preparations.
#[derive(Debug)]
pub struct Single<'a> {
    /// One-body plus every supplied factor, including zero-weight factors.
    pub coefficients: sf_precision::Analysis<'a>,
    /// Root and triangular-pair preparations in the same row order.
    pub preparation: uniform_nested::Analysis<'a>,
    /// Coefficient plus uniform-only replacement; not a total energy bound.
    pub bound: Energy,
}

/// DF coefficient diagnostics and their matching finite uniform preparations.
#[derive(Debug)]
pub struct Double<'a> {
    /// Includes the compact-row to original-factor `root_labels` mapping.
    pub coefficients: df_precision::Analysis<'a>,
    /// Compact root rows; conditional cardinalities are retained spectral sizes.
    pub preparation: uniform_nested::Analysis<'a>,
    /// Coefficient plus uniform-only replacement at fixed ideal rotations.
    pub bound: Energy,
}

/// Build matching SF preparation diagnostics and an explicit-width cost model.
///
/// `precision` is the caller's QPE allowance, not a total algorithmic target.
/// The result's replacement bound must be added separately. The native cost
/// variant excludes catalytic-state initialization, synthesis and routing.
///
/// # Errors
/// Propagates analysis/cost refusals, including cost widths below three bits,
/// fewer than two spatial orbitals, no factors or invalid QPE precision.
pub fn single_costed<'a>(
    ctx: &'a Ctx,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    coefficient_bits: u32,
    angles: AngleBits,
    precision: Energy,
) -> Result<(Single<'a>, Cost)> {
    ctx.check_cancelled()?;
    let analysis = single(ctx, corrected, vectors, coefficient_bits, angles)?;
    let inputs = cost_inputs(
        corrected.rows(),
        analysis.coefficients.lambda,
        coefficient_bits,
        precision,
    )?;
    let cost = uniform_cost::single(
        SingleFactorization {
            rank: vectors.len(),
        },
        &inputs,
        angles,
    )?;
    ctx.check_cancelled()?;
    Ok((analysis, cost))
}

/// Build matching DF preparation diagnostics and an explicit-width cost model.
///
/// `orbital_bits` is a cost parameter only: this analysis holds orbital
/// rotations ideal and does not include their error. `precision` is the QPE
/// allowance only. Empty factors do not inflate the cost rank or root register.
///
/// # Errors
/// Propagates analysis/cost refusals, invalid widths/QPE precision and overflow.
pub fn double_costed<'a>(
    ctx: &'a Ctx,
    corrected: &Matrix<f64>,
    factors: &DoubleFactors,
    coefficient_bits: u32,
    orbital_bits: u32,
    angles: AngleBits,
    precision: Energy,
) -> Result<(Double<'a>, Cost)> {
    ctx.check_cancelled()?;
    let analysis = double(ctx, corrected, factors, coefficient_bits, angles)?;
    let inputs = cost_inputs(
        corrected.rows(),
        analysis.coefficients.lambda,
        coefficient_bits,
        precision,
    )?;
    let cost = uniform_cost::double(
        DoubleFactorization {
            rank: factors.rank,
            eigenvectors: factors.eigenvectors,
            rotation_bits: orbital_bits,
        },
        &inputs,
        angles,
    )?;
    ctx.check_cancelled()?;
    Ok((analysis, cost))
}

fn cost_inputs(
    orbitals: usize,
    lambda: Energy,
    coefficient_bits: u32,
    precision: Energy,
) -> Result<Inputs> {
    Ok(Inputs {
        spin_orbitals: orbitals
            .checked_mul(2)
            .ok_or_else(|| invalid("spin-orbital count overflow"))?,
        lambda: lambda.as_hartree(),
        coefficient_bits,
        precision: precision.as_hartree(),
    })
}

/// Conservative peak bytes, excluding supplied matrices, for [`single`].
///
/// # Errors
/// Refuses invalid register dimensions or size arithmetic overflow.
pub fn single_workspace_bytes(orbitals: usize, factors: usize) -> Result<u64> {
    pair_layout(orbitals)?;
    let rows = factors
        .checked_add(1)
        .ok_or_else(|| invalid("root count overflow"))?;
    combined_bytes(sf_precision::workspace_bytes(orbitals, factors)?, rows)
}

/// Conservative peak bytes, excluding supplied spectra/matrix, for [`double`].
/// `factors` includes empty factors; using it overestimates compact-row storage.
///
/// # Errors
/// Refuses invalid register dimensions or size arithmetic overflow.
pub fn double_workspace_bytes(orbitals: usize, factors: usize) -> Result<u64> {
    index_bits(orbitals)?;
    let rows = factors
        .checked_add(1)
        .ok_or_else(|| invalid("root count overflow"))?;
    combined_bytes(df_precision::workspace_bytes(orbitals, factors)?, rows)
}

/// Analyze SF coefficients and the actual padded triangular preparation.
///
/// For n spatial orbitals, every branch has n(n+1)/2 valid pairs in
/// 2 ceil(log2 n) index bits. This can have density below one quarter; that
/// unavoidable one-round failure is retained even at 64 angle bits.
///
/// # Errors
/// Refuses invalid coefficient inputs, widths, dimensions, arithmetic overflow,
/// insufficient memory or cancellation, without returning partial diagnostics.
pub fn single<'a>(
    ctx: &'a Ctx,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    coefficient_bits: u32,
    angles: AngleBits,
) -> Result<Single<'a>> {
    ctx.check_cancelled()?;
    angles.validate()?;
    ctx.memory()
        .check(single_workspace_bytes(corrected.rows(), vectors.len())?)?;
    let (pairs, bits) = pair_layout(corrected.rows())?;
    let coefficients = sf_precision::analyze(ctx, corrected, vectors, coefficient_bits)?;
    let conditional = uniform::prepare(ctx, pairs, bits, angles.conditional)?;
    let preparation = compose(
        ctx,
        coefficients.lambda,
        &coefficients.root,
        angles.root,
        |_| Ok(conditional),
    )?;
    let bound = sum_bounds(coefficients.bound, preparation.bound)?;
    Ok(Single {
        coefficients,
        preparation,
        bound,
    })
}

/// Analyze DF coefficients and preparations of the actual retained spectra.
///
/// The one-body register has `corrected.rows()` valid indices, even for zero
/// eigenvalues. Each factor uses its retained spectral length, not its original
/// label or the total retained count. Empty factors have no sampler row.
/// Nonempty zero spectra retain rows of zero probability and a valid layout.
///
/// # Errors
/// Refuses invalid coefficient inputs/summaries, widths, dimensions, arithmetic
/// overflow, insufficient memory or cancellation.
pub fn double<'a>(
    ctx: &'a Ctx,
    corrected: &Matrix<f64>,
    factors: &DoubleFactors,
    coefficient_bits: u32,
    angles: AngleBits,
) -> Result<Double<'a>> {
    ctx.check_cancelled()?;
    angles.validate()?;
    ctx.memory().check(double_workspace_bytes(
        corrected.rows(),
        factors.eigenvalues.len(),
    )?)?;
    let coefficients = df_precision::analyze(ctx, corrected, factors, coefficient_bits)?;
    let preparation = double_preparation(ctx, corrected.rows(), factors, &coefficients, angles)?;
    let bound = sum_bounds(coefficients.bound, preparation.bound)?;
    Ok(Double {
        coefficients,
        preparation,
        bound,
    })
}

pub(super) fn double_preparation<'a>(
    ctx: &'a Ctx,
    orbitals: usize,
    factors: &DoubleFactors,
    coefficients: &df_precision::Analysis<'_>,
    angles: AngleBits,
) -> Result<uniform_nested::Analysis<'a>> {
    compose(
        ctx,
        coefficients.lambda,
        &coefficients.root,
        angles.root,
        |row| {
            let label = coefficients.root_labels[row];
            let count = if label == 0 {
                orbitals
            } else {
                factors.eigenvalues[label - 1].len()
            };
            uniform::prepare(ctx, count as u64, index_bits(count)?, angles.conditional)
        },
    )
}

pub(super) fn compose<'a>(
    ctx: &'a Ctx,
    lambda: Energy,
    table: &alias::Table<'_>,
    root_bits: u32,
    mut conditional: impl FnMut(usize) -> Result<uniform::Prepared>,
) -> Result<uniform_nested::Analysis<'a>> {
    let rows = table.rows().len();
    let root = uniform::prepare(ctx, rows as u64, index_bits(rows)?, root_bits)?;
    let _scratch = Reservation::new(ctx, temporary_bytes(rows)?)?;
    let mut preparations = Vec::with_capacity(rows);
    for row in 0..rows {
        ctx.check_cancelled()?;
        preparations.push(conditional(row)?);
    }
    uniform_nested::analyze(ctx, lambda, &root, table, &preparations)
}

fn index_bits(count: usize) -> Result<u32> {
    if count == 0 {
        return Err(invalid("register cardinality must be positive"));
    }
    let bits = usize::BITS - (count - 1).leading_zeros();
    if bits > uniform::MAX_INDEX_BITS {
        return Err(invalid("uniform index register exceeds 52 bits"));
    }
    Ok(bits)
}

pub(super) fn pair_layout(orbitals: usize) -> Result<(u64, u32)> {
    let bits = 2 * index_bits(orbitals)?;
    if bits > uniform::MAX_INDEX_BITS {
        return Err(invalid("SF pair index register exceeds 52 bits"));
    }
    let n = u64::try_from(orbitals).map_err(|_| invalid("orbital count overflow"))?;
    let pairs = n
        .checked_add(1)
        .and_then(|m| n.checked_mul(m))
        .map(|m| m / 2)
        .ok_or_else(|| invalid("pair count overflow"))?;
    Ok((pairs, bits))
}

fn temporary_bytes(rows: usize) -> Result<u64> {
    u64::try_from(rows)
        .ok()
        .and_then(|n| n.checked_mul(size_of::<uniform::Prepared>() as u64))
        .ok_or_else(|| invalid("preparation scratch overflow"))
}

fn combined_bytes(coefficients: u64, rows: usize) -> Result<u64> {
    index_bits(rows)?;
    coefficients
        .checked_add(uniform_nested::workspace_bytes(rows)?)
        .and_then(|n| n.checked_add(temporary_bytes(rows).ok()?))
        .ok_or_else(|| invalid("combined workspace overflow"))
}

fn sum_bounds(coefficients: Energy, uniform: Energy) -> Result<Energy> {
    let total = coefficients.as_hartree() + uniform.as_hartree();
    if !total.is_finite() {
        return Err(invalid("combined replacement bound overflowed"));
    }
    Ok(Energy::hartree(total))
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.uniform_encoding".into(),
        message: message.into(),
    }
}
