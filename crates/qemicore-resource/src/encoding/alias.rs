//! Native finite-register alias tables for a nonnegative LCU distribution.
//!
//! The comparator convention and exact outcome counts follow Babbush et al.,
//! Phys. Rev. X 8, 041015 (2018), §III.4, Eq. (39):
//! <https://arxiv.org/html/1805.03662v2#S3.SS4>. Each row is equally likely;
//! a uniform integer `sigma < 2^bits` keeps that row iff `sigma < keep`.
//! Otherwise it selects the alternate row. Self-aliases represent probability
//! one without needing a `bits + 1`-wide sentinel.
//!
//! Here an ordinary floating-point alias decomposition is formed first, then
//! each keep threshold is rounded down. This is not the paper's distribution-
//! first discretization and does not claim its per-coefficient error bound.
//! Instead, integer outcome counts reconstruct the *actual* distribution and
//! its L1 difference from the normalized input is measured. For an ideal LCU
//! with fixed signed unit-norm operators and fixed normalization `lambda`,
//! `lambda * L1` bounds the operator replacement by the triangle inequality.
//! Weyl's eigenvalue bound additionally requires both LCUs to be Hermitian.
//! Floating-point normalization and error
//! arithmetic are not outward rounded; this is not a numerical certificate.
//!
//! [`super::sf_precision`] and [`super::df_precision`] compose these tables into
//! nested coefficient models at fixed ideal scalar restoration (and ideal DF
//! orbital rotations). This primitive alone does not model
//! DF/THC preparation, Givens/uniform-state synthesis or QPE. The separate
//! [`super::thc::precision`] API composes the triangular THC coefficient model;
//! a complete circuit
//! finite-precision certificate remains unavailable.

use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{reduce, workspace::Reservation};

/// A single comparator/QROM row. Tables expose these read-only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Row {
    /// Number of comparator outcomes retaining this row, in `0..2^bits`.
    pub keep: u64,
    /// Selected output index when the comparator does not keep this row.
    pub alternate: usize,
}

/// Finite table with exact integer outcome counts and measured probability error.
#[derive(Debug)]
pub struct Table<'a> {
    bits: u32,
    rows: Vec<Row>,
    counts: Vec<u128>,
    probabilities: Vec<f64>,
    denominator: u128,
    l1_error: f64,
    _storage: Reservation<'a>,
}

impl Table<'_> {
    /// Keep-probability register width (1–64).
    pub fn bits(&self) -> u32 {
        self.bits
    }

    /// Comparator rows; each `keep` fits in the declared register width.
    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// Exact outcome numerators, with common denominator [`Self::denominator`].
    pub fn counts(&self) -> &[u128] {
        &self.counts
    }

    /// Exact number of equiprobable `(row, sigma)` outcomes, `L * 2^bits`.
    pub fn denominator(&self) -> u128 {
        self.denominator
    }

    /// Normalized input weights, computed using max scaling and fixed reduction.
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    /// Measured L1 probability error; ordinary f64, not an outward enclosure.
    pub fn l1_error(&self) -> f64 {
        self.l1_error
    }

    /// Ideal fixed-operator LCU replacement bound, `lambda * L1`, in Hartree.
    ///
    /// Caller must supply the same nonnegative normalization used by both LCUs.
    /// Eigenvalue comparisons additionally require both operators to be Hermitian.
    /// This does not include any other circuit or floating-point error.
    ///
    /// # Errors
    /// Refuses negative/nonfinite normalization and nonfinite multiplication.
    pub fn lcu_error(&self, lambda: Energy) -> Result<Energy> {
        let value = lambda.as_hartree();
        if !value.is_finite() || value < 0.0 {
            return Err(invalid("LCU normalization must be finite and nonnegative"));
        }
        let error = value * self.l1_error;
        if !error.is_finite() {
            return Err(invalid("LCU replacement error overflowed"));
        }
        Ok(Energy::hartree(error))
    }
}

/// Conservative peak workspace, including retained output, excluding input.
///
/// # Errors
/// Refuses zero entries and byte-count overflow.
pub fn workspace_bytes(entries: usize) -> Result<u64> {
    if entries == 0 {
        return Err(invalid("at least one positive weight is required"));
    }
    u64::try_from(entries)
        .ok()
        .and_then(|n| n.checked_mul(128))
        .ok_or_else(|| invalid("alias table workspace overflow"))
}

/// Construct deterministic alias rows and measure the distribution they encode.
///
/// Nonnegative weights need not sum to one. Zeros retain their indices. The
/// initial small/large lists are ascending and consumed from the end, independent
/// of thread count. Max scaling avoids overflow when summing large weights.
/// Construction takes O(L) time/storage and never enumerates `2^bits` outcomes.
/// Widths above f64's significand precision preserve the resulting thresholds;
/// they do not recover precision already lost when normalizing the input.
///
/// # Errors
/// Refuses empty/all-zero, negative or nonfinite weights, widths outside 1–64,
/// size overflow, insufficient memory and cancellation. No partial table returns.
pub fn build<'a>(ctx: &'a Ctx, weights: &[f64], bits: u32) -> Result<Table<'a>> {
    ctx.check_cancelled()?;
    if !(1..=64).contains(&bits) {
        return Err(invalid("keep register width must be 1..=64"));
    }
    let bytes = workspace_bytes(weights.len())?;
    ctx.memory().check(bytes)?;
    let storage = Reservation::new(ctx, bytes / 2)?;
    let _scratch = Reservation::new(ctx, bytes / 2)?;
    let probabilities = normalize(ctx, weights)?;
    let n = weights.len();
    let slots = 1_u128 << bits;
    let denominator = (n as u128)
        .checked_mul(slots)
        .ok_or_else(|| invalid("alias outcome count overflow"))?;
    let mut scaled: Vec<_> = probabilities.iter().map(|p| p * n as f64).collect();
    let mut small = Vec::with_capacity(n);
    let mut large = Vec::with_capacity(n);
    let mut rows: Vec<_> = (0..n)
        .map(|i| Row {
            keep: 0,
            alternate: i,
        })
        .collect();
    for (i, &p) in scaled.iter().enumerate() {
        ctx.check_cancelled()?;
        if p < 1.0 {
            small.push(i);
        } else {
            large.push(i);
        }
    }
    while let (Some(lo), Some(hi)) = (small.pop(), large.pop()) {
        ctx.check_cancelled()?;
        rows[lo] = Row {
            keep: threshold(scaled[lo], slots),
            alternate: hi,
        };
        // Subtract before adding to avoid discarding a small positive remainder.
        scaled[hi] = (scaled[hi] - 1.0) + scaled[lo];
        if scaled[hi] < 1.0 {
            small.push(hi);
        } else {
            large.push(hi);
        }
    }
    // Any leftover rows self-alias, including floating-point closure residuals.
    // The measured difference below includes their effect instead of hiding it.
    let mut counts = vec![0_u128; n];
    for (i, row) in rows.iter().enumerate() {
        ctx.check_cancelled()?;
        counts[i] += u128::from(row.keep);
        counts[row.alternate] += slots - u128::from(row.keep);
    }
    let errors: Vec<_> = counts
        .iter()
        .zip(&probabilities)
        .map(|(&count, &p)| (count as f64 / denominator as f64 - p).abs())
        .collect();
    let l1_error = reduce::sum(&errors);
    ctx.check_cancelled()?;
    Ok(Table {
        bits,
        rows,
        counts,
        probabilities,
        denominator,
        l1_error,
        _storage: storage,
    })
}

fn normalize(ctx: &Ctx, weights: &[f64]) -> Result<Vec<f64>> {
    let mut max = 0.0_f64;
    for &w in weights {
        ctx.check_cancelled()?;
        if !w.is_finite() || w < 0.0 {
            return Err(invalid("weights must be finite and nonnegative"));
        }
        max = max.max(w);
    }
    if max == 0.0 {
        return Err(invalid("at least one positive weight is required"));
    }
    let mut probabilities: Vec<_> = weights.iter().map(|w| w / max).collect();
    let total = reduce::sum(&probabilities);
    for p in &mut probabilities {
        ctx.check_cancelled()?;
        *p /= total;
    }
    Ok(probabilities)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn threshold(probability: f64, slots: u128) -> u64 {
    // The small list invariant is 0 <= p < 1; multiplication by a power of two
    // is exact here. u128 covers the 64-bit endpoint before checked narrowing.
    let count = (probability * slots as f64).floor() as u128;
    u64::try_from(count).expect("small-list probability is strictly below one")
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.alias".into(),
        message: message.into(),
    }
}
