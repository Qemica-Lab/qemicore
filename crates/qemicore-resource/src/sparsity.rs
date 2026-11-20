//! Deterministic coefficient sparsity in an ordered spatial-orbital basis.
//!
//! This profiles raw normal-ordered `h[p,q]` and chemists' (pq|rs), not T-prime,
//! Pauli coefficients, unique symmetry classes or compiled sparse oracles.
//! Every ordered entry is counted. Nonzero entries with |value| >= threshold
//! are retained; equality is retained and signed zeros are classified as zero.
//! No supplied coefficient is changed. Spin-free fermionic monomial weights
//! give 2 sum|h| + 2 sum|g|, the convention of `hamiltonian::lambda`.
//! Twice the discarded sums is a triangle-norm expression for removing those
//! monomials, not an outward-rounded bound or a physical/SCF energy certificate.
//! No symmetry, representability or cancellation of redundant terms is inferred.
//!
//! Scalar derivatives follow the selected absolute-value/threshold branches;
//! zero and threshold crossings are nondifferentiable. Counts are not derivatives.
//! See Berry et al., Quantum 3, 208 (2019), Eq. (1), for the spin-summed
//! Hamiltonian convention. This module does not implement that paper's circuit.

use qemicore_common::{QError, Result, ctx::Ctx};
use qemicore_tensor::{basis::SampleScalar, dense::Matrix, dual::Real, workspace::Reservation};

#[cfg(test)]
mod tests;

/// Versioned ordered-entry, threshold and spin-weight convention.
pub const METHOD: &str = "native-ordered-coefficient-sparsity/1";
/// Maximum simultaneous threshold profiles, independent of orbital dimension.
pub const MAX_THRESHOLDS: usize = 64;
/// Default work ceiling counts one- and two-body entries, not FLOPs.
pub const DEFAULT_MAX_ENTRIES: u64 = 100_000_000;
/// Default profile points in Hartree; callers may supply their own finite list.
pub const DEFAULT_THRESHOLDS: [f64; 7] = [0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2];

/// One threshold applied independently to every ordered coefficient.
#[derive(Debug, Clone, PartialEq)]
pub struct Cut<T> {
    /// Absolute coefficient threshold, in Hartree.
    pub threshold_ha: f64,
    /// Nonzero entries whose magnitude meets or exceeds the threshold.
    pub kept: u64,
    /// Nonzero entries strictly below the threshold.
    pub discarded: u64,
    /// Unweighted spatial-coefficient absolute sum of retained entries.
    pub kept_l1: T,
    /// Unweighted spatial-coefficient absolute sum of discarded entries.
    pub discarded_l1: T,
}

/// One- or two-body ordered spatial-coefficient statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct Channel<T> {
    /// All ordered entries, including exact zeros and symmetry duplicates.
    pub entries: u64,
    /// Entries whose leading value is not zero.
    pub nonzero: u64,
    /// Unweighted sum of absolute spatial coefficients, in Hartree.
    pub l1: T,
    /// Largest leading-value absolute coefficient, in Hartree.
    pub maximum_ha: f64,
    /// Profiles in strictly increasing threshold order.
    pub cuts: Vec<Cut<T>>,
}

/// Native result whose storage stays charged until the analysis is dropped.
#[derive(Debug)]
pub struct Analysis<'a, T> {
    /// `h[p,q]`, not the fixed-T-prime operator of SF/DF/THC encodings.
    pub one_body: Channel<T>,
    /// Chemists' (pq|rs), in the same orthonormal spatial basis.
    pub two_body: Channel<T>,
    _storage: Reservation<'a>,
}

/// Conservative scratch and retained-result memory plus exact traversal count.
#[derive(Debug, Clone, Copy)]
pub struct WorkPlan {
    /// One-body entries.
    pub one_entries: u64,
    /// Two-body entries.
    pub two_entries: u64,
    /// Simultaneous scratch and retained bytes, excluding borrowed inputs.
    pub bytes: u64,
    work: u64,
    retained: u64,
}

/// Normalize signed zero, sort thresholds and reject duplicates.
///
/// # Errors
/// Refuses an empty/oversized list, negative or nonfinite thresholds, or duplicates.
pub fn canonical_thresholds(thresholds: &[f64]) -> Result<Vec<f64>> {
    if thresholds.is_empty()
        || thresholds.len() > MAX_THRESHOLDS
        || thresholds.iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(invalid(
            "provide 1 through 64 finite nonnegative thresholds",
        ));
    }
    let mut sorted: Vec<_> = thresholds
        .iter()
        .map(|&v| if v == 0.0 { 0.0 } else { v })
        .collect();
    sorted.sort_by(f64::total_cmp);
    if sorted.windows(2).any(|v| v[0].to_bits() == v[1].to_bits()) {
        return Err(invalid("duplicate thresholds"));
    }
    Ok(sorted)
}

/// Plan a streamed row traversal without allocating a four-index tensor.
/// `max_entries` limits n²+n⁴, not the provider's arithmetic per entry.
///
/// # Errors
/// Refuses empty dimensions, invalid profile count, overflow or work above the ceiling.
pub fn work_plan<T>(n: usize, thresholds: usize, max_entries: u64) -> Result<WorkPlan> {
    if n == 0 || !(1..=MAX_THRESHOLDS).contains(&thresholds) {
        return Err(invalid("invalid dimensions"));
    }
    let n2 = n.checked_mul(n).ok_or_else(overflow)?;
    let n4 = n2.checked_mul(n2).ok_or_else(overflow)?;
    let one_entries = u64::try_from(n2).map_err(|_| overflow())?;
    let two_entries = u64::try_from(n4).map_err(|_| overflow())?;
    let entries = one_entries.checked_add(two_entries).ok_or_else(overflow)?;
    if entries > max_entries {
        return Err(invalid("ordered entry count exceeds max_entries"));
    }
    let work = bytes(n2.checked_mul(size_of::<T>()).ok_or_else(overflow)?)?;
    let retained = bytes(
        thresholds
            .checked_mul(
                size_of::<Cut<T>>()
                    .checked_mul(4)
                    .and_then(|v| v.checked_add(1024))
                    .ok_or_else(overflow)?,
            )
            .and_then(|v| v.checked_add(4096))
            .ok_or_else(overflow)?,
    )?;
    Ok(WorkPlan {
        one_entries,
        two_entries,
        bytes: work.checked_add(retained).ok_or_else(overflow)?,
        work,
        retained,
    })
}

fn bytes(value: usize) -> Result<u64> {
    let value = value.checked_add((1 << 20) - 1).ok_or_else(overflow)?;
    let value = (value >> 20).max(1) << 20;
    isize::try_from(value).map_err(|_| overflow())?;
    u64::try_from(value).map_err(|_| overflow())
}

impl<T: Real + SampleScalar> Channel<T> {
    fn new(entries: u64, thresholds: &[f64]) -> Self {
        Self {
            entries,
            nonzero: 0,
            l1: T::ZERO,
            maximum_ha: 0.0,
            cuts: thresholds
                .iter()
                .map(|&threshold_ha| Cut {
                    threshold_ha,
                    kept: 0,
                    discarded: 0,
                    kept_l1: T::ZERO,
                    discarded_l1: T::ZERO,
                })
                .collect(),
        }
    }
    fn add(&mut self, value: T) -> Result<()> {
        let magnitude = finite(value)?.abs();
        self.l1 = finite(self.l1 + magnitude)?;
        let absolute = magnitude.value();
        self.maximum_ha = self.maximum_ha.max(absolute);
        let nonzero = u64::from(absolute != 0.0);
        self.nonzero += nonzero;
        for cut in &mut self.cuts {
            if absolute >= cut.threshold_ha {
                cut.kept += nonzero;
                cut.kept_l1 = finite(cut.kept_l1 + magnitude)?;
            } else {
                cut.discarded += nonzero;
                cut.discarded_l1 = finite(cut.discarded_l1 + magnitude)?;
            }
        }
        Ok(())
    }
}

/// Profile supplied h and streamed chemists' integral rows.
/// `row(ctx,p,q,out)` must overwrite all n² entries, at r*n+s, including zeros.
/// It is called once per ordered (p,q); provider scratch and input storage are additional.
/// No array or callback value is thresholded in place. Work is O(n⁴ K) plus provider
/// work for K thresholds, and scratch is O(n²+K). Returned storage remains reserved.
///
/// # Errors
/// Refuses malformed/nonfinite data, partial provider writes, work/memory limits,
/// nonfinite accumulation (including scalar tangents), and cancellation.
pub fn analyze_sparsity<'a, T, F>(
    ctx: &'a Ctx,
    h: &Matrix<T>,
    thresholds: &[f64],
    max_entries: u64,
    mut row: F,
) -> Result<Analysis<'a, T>>
where
    T: Real + SampleScalar,
    F: FnMut(&Ctx, usize, usize, &mut [T]) -> Result<()>,
{
    ctx.check_cancelled()?;
    let thresholds = canonical_thresholds(thresholds)?;
    let n = h.rows();
    if h.cols() != n {
        return Err(invalid("one-body matrix must be square"));
    }
    let plan = work_plan::<T>(n, thresholds.len(), max_entries)?;
    ctx.memory().check(plan.bytes)?;
    let retained = Reservation::new(ctx, plan.retained)?;
    let _work = Reservation::new(ctx, plan.work)?;
    let _stage = ctx.stage("resource/sparsity");
    let mut one_body = Channel::new(plan.one_entries, &thresholds);
    let mut two_body = Channel::new(plan.two_entries, &thresholds);
    for p in 0..n {
        ctx.check_cancelled()?;
        for q in 0..n {
            one_body.add(h.get(p, q))?;
        }
    }
    let mut values = vec![T::from_f64(f64::NAN); n * n];
    for p in 0..n {
        for q in 0..n {
            ctx.check_cancelled()?;
            values.fill(T::from_f64(f64::NAN));
            row(ctx, p, q, &mut values)?;
            for (i, &value) in values.iter().enumerate() {
                if i.is_multiple_of(1024) {
                    ctx.check_cancelled()?;
                }
                two_body.add(value)?;
            }
        }
    }
    ctx.check_cancelled()?;
    Ok(Analysis {
        one_body,
        two_body,
        _storage: retained,
    })
}

/// Profile a borrowed dense chemists' tensor at ((p*n+q)*n+r)*n+s.
///
/// # Errors
/// As [`analyze_sparsity`], plus an inconsistent dense array length.
pub fn analyze_dense<'a, T: Real + SampleScalar>(
    ctx: &'a Ctx,
    h: &Matrix<T>,
    eri: &[T],
    thresholds: &[f64],
    max_entries: u64,
) -> Result<Analysis<'a, T>> {
    let n = h.rows();
    let plan = work_plan::<T>(n, thresholds.len(), max_entries)?;
    if u64::try_from(eri.len()).ok() != Some(plan.two_entries) {
        return Err(invalid("dense integral length mismatch"));
    }
    analyze_sparsity(ctx, h, thresholds, max_entries, |_, p, q, out| {
        let start = (p * n + q) * n * n;
        out.copy_from_slice(&eri[start..start + out.len()]);
        Ok(())
    })
}

/// Profile `g[p,q,r,s] = sum_l W[l][p,q] W[l][r,s]` without storing n⁴ entries.
/// Empty factors represent zero interaction. Factor products are accumulated in
/// input-factor order, matching the existing real `lambda_from_vectors` path.
///
/// # Errors
/// As [`analyze_sparsity`], plus malformed/nonfinite factors. Factor reconstruction
/// is O(L n⁴), independent of the number of thresholds; no rounded enclosure is claimed.
pub fn analyze_factors<'a, T: Real + SampleScalar>(
    ctx: &'a Ctx,
    h: &Matrix<T>,
    factors: &[Matrix<T>],
    thresholds: &[f64],
    max_entries: u64,
) -> Result<Analysis<'a, T>> {
    let n = h.rows();
    work_plan::<T>(n, thresholds.len(), max_entries)?;
    for factor in factors {
        ctx.check_cancelled()?;
        if factor.rows() != n || factor.cols() != n {
            return Err(invalid("factor shape mismatch"));
        }
        for (i, &value) in factor.as_slice().iter().enumerate() {
            if i.is_multiple_of(1024) {
                ctx.check_cancelled()?;
            }
            finite(value)?;
        }
    }
    analyze_sparsity(ctx, h, thresholds, max_entries, |ctx, p, q, out| {
        out.fill(T::ZERO);
        for factor in factors {
            ctx.check_cancelled()?;
            let weight = factor.get(p, q);
            if weight == T::ZERO {
                continue;
            }
            // Slot r·n + s takes W_rs, read from column-major storage: the
            // same slots in the same order as a flat walk, without a division
            // per element.
            let data = factor.as_slice();
            for (r, row) in out.chunks_exact_mut(n).enumerate() {
                ctx.check_cancelled()?;
                for (s, value) in row.iter_mut().enumerate() {
                    *value += weight * data[r + s * n];
                }
            }
        }
        Ok(())
    })
}

fn finite<T: SampleScalar>(value: T) -> Result<T> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(QError::Numeric {
            operation: "sparsity".into(),
            message: "nonfinite coefficient, provider row or accumulation".into(),
        })
    }
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "sparsity".into(),
        message: message.into(),
    }
}
fn overflow() -> QError {
    invalid("dimension or storage overflow")
}
