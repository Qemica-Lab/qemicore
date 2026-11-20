//! Actual AO tensor-minus-factor residual, without a positive-residual premise.
use super::{Ctx, I, MAX_FACTORS, Matrix, Result, invalid};
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};

/// Exact-input residual and orbital-weight enclosure convention.
pub const METHOD: &str = "ao-factor-residual-enclosure/1";

/// Scalar-only evidence; supplied tensor/factors/frame remain caller-owned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Evidence {
    ao: usize,
    orbitals: usize,
    factors: usize,
    maximum: f64,
    weighted: f64,
    norm: f64,
}
impl Evidence {
    /// AO dimension of both supplied representations.
    pub fn ao_functions(&self) -> usize {
        self.ao
    }
    /// Number of columns in the actual coefficient frame.
    pub fn orbitals(&self) -> usize {
        self.orbitals
    }
    /// Number of actual supplied factors, not a numerical-rank assertion.
    pub fn factors(&self) -> usize {
        self.factors
    }
    /// Upper bound on every absolute AO residual entry, in Hartree.
    pub fn maximum_residual_upper_ha(&self) -> f64 {
        self.maximum
    }
    /// Upper bound on the coefficient-row-weighted absolute AO residual sum.
    /// This also bounds the transformed spatial ERI entrywise one-norm.
    pub fn weighted_residual_upper_ha(&self) -> f64 {
        self.weighted
    }
    /// Upper bound on the two-body operator norm in the target Fock model.
    pub fn operator_norm_upper_ha(&self) -> f64 {
        self.norm
    }
    /// Symmetric eigenvalue-shift bound with normal-ordered h and scalar fixed.
    ///
    /// Valid also after orthogonal core/active compression; do not count active
    /// recompression here if a separate actual-active comparison includes it.
    /// Physical input generation/metric and molecular provenance are not proved.
    pub fn term(&self) -> ErrorTerm {
        let mut term =
            ErrorTerm::symmetric(TermKind::Factorization, self.norm, ConfidenceBasis::Bound);
        term.source = Some(format!(
            "{METHOD}: exact supplied {}-AO ERIs minus products of {} actual pair factors, transformed in the supplied {}-orbital coefficient frame. Enclosed actual residual and coefficient weights; no PSD or residual-diagonal assumption. Normal-ordered h and common scalar fixed. Prior AO generation, physical orthonormality, molecular provenance and later active/encoding replacements are separate.",
            self.ao, self.factors, self.orbitals
        ));
        term
    }
}

/// Complete O(A) native scratch admission; borrowed inputs/provider work extra.
///
/// # Errors
/// Refuses A outside 1..=32, more than eight targets or targets exceeding A,
/// and more than 1024 factors. Zero target columns and zero factors are valid.
pub fn workspace_bytes(ao: usize, orbitals: usize, factors: usize) -> Result<u64> {
    if !(1..=super::super::MAX_AO).contains(&ao)
        || orbitals > ao
        || orbitals > super::super::super::MAX_ORBITALS
        || factors > MAX_FACTORS
    {
        return Err(invalid("unsupported AO residual dimensions/factor count"));
    }
    Ok(4096 + 32 * ao as u64)
}

/// Outward-compose a symmetric prior bound and subsequent two-sided magnitudes.
///
/// Returns `[prior + minus, prior + plus]` rounded outward. This is arithmetic,
/// not source authentication: callers must establish the same reference/frame
/// and the direction of the two comparisons. It does not modify a budget.
/// # Errors
/// Refuses negative/nonfinite inputs, nonfinite addition or an unsupported
/// floating-point environment.
pub fn compose_correction(prior: f64, minus: f64, plus: f64) -> Result<[f64; 2]> {
    super::super::super::super::enclosure::check_environment()?;
    if [prior, minus, plus]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.)
    {
        return Err(invalid(
            "correction magnitudes must be finite and nonnegative",
        ));
    }
    Ok([
        I::point(prior).plus(I::point(minus))?.hi,
        I::point(prior).plus(I::point(plus))?.hi,
    ])
}

/// Enclose a dense exact supplied AO tensor's difference from actual factors.
///
/// ERIs use chemists' row-major ordering `((p*A+q)*A+r)*A+s`. Every binary64
/// input is interpreted as an exact real; source ERIs and pair factors require
/// exact eightfold/transpose symmetry. No symmetry repair or PSD assumption.
/// The coefficient matrix has AO rows and target columns; physical overlap
/// orthonormality is not inferred. Uses [`run_with`] without copying the tensor.
///
/// # Errors
/// As [`run_with`], plus a tensor-length mismatch.
pub fn run(
    ctx: &Ctx,
    eri: &[f64],
    factors: &[Matrix<f64>],
    coefficients: &Matrix<f64>,
) -> Result<Evidence> {
    workspace_bytes(coefficients.rows(), coefficients.cols(), factors.len())?;
    if eri.len() != coefficients.rows().pow(4) {
        return Err(invalid(
            "AO residual tensor length does not match coefficients",
        ));
    }
    run_with(ctx, factors, coefficients, |index| Ok(eri[index]))
}

/// Stream every actual AO residual entry and enclose its orbital-weighted norm.
///
/// On success, calls `eri(index)` exactly once for each row-major AO quartet,
/// in symmetry-orbit order, not monotonically by index. Finite outputs define
/// the supplied tensor; each orbit is checked for exact equality. The callback
/// is not a physical integral certificate. Its allocations/work and all borrowed
/// inputs are additional to [`workspace_bytes`]; no AO/target n^4 array is held.
///
/// Let R = g - sum_l L_l tensor L_l and a_mu = sum_p |C_mu,p|. Outward
/// arithmetic encloses B = sum_munurs |R_munurs| a_mu a_nu a_r a_s. Triangle
/// inequality bounds the transformed spatial ERI one-norm by B. Four spin
/// combinations, a half prefactor and unit-norm fermion monomials give
/// ||Delta H|| <= 2 B, hence every fixed-sector eigenvalue shift is within
/// [-2B,2B]. Common h/scalar are fixed. All entries are checked even if their
/// orbital weights vanish. This measures factorization/rounding discrepancy,
/// not earlier AO generation or the physical validity of the supplied frame.
///
/// # Errors
/// Refuses invalid dimensions, nonfinite/asymmetric factors or tensor entries,
/// nonfinite coefficients/enclosure arithmetic, memory and cancellation. Callback
/// failures propagate unchanged; no partial evidence is returned. Requires
/// default nearest-even IEEE arithmetic and gradual underflow. O(A^4*(R+1))
/// work is explicitly bounded by 32 AOs and 1024 factors, not a scalability claim.
pub fn run_with(
    ctx: &Ctx,
    factors: &[Matrix<f64>],
    coefficients: &Matrix<f64>,
    mut eri: impl FnMut(usize) -> Result<f64>,
) -> Result<Evidence> {
    ctx.check_cancelled()?;
    let (a, n) = (coefficients.rows(), coefficients.cols());
    let work = ctx.reserve_memory(workspace_bytes(a, n, factors.len())?)?;
    super::super::super::super::enclosure::check_environment()?;
    validate(&work, factors, coefficients)?;
    let mut weights = vec![I::ZERO; a];
    for (mu, weight) in weights.iter_mut().enumerate() {
        work.child("factor_residual_weights")
            .progress(Some(mu as u64), None, None);
        work.check_cancelled()?;
        for p in 0..n {
            *weight = weight.plus(I::point(coefficients.get(mu, p).abs()))?;
        }
    }
    let (mut weighted, mut maximum) = (I::ZERO, 0_f64);
    for p in 0..a {
        work.child("factor_residual_quartets")
            .progress(Some(p as u64), None, None);
        work.check_cancelled()?;
        for q in 0..a {
            for r in 0..a {
                for s in 0..a {
                    let mut orbit = super::super::contractions::indices(a, p, q, r, s);
                    let first = orbit[0];
                    orbit.sort_unstable();
                    if first != orbit[0] {
                        continue;
                    }
                    work.check_cancelled()?;
                    let (value, multiplicity) = source_orbit(&mut eri, &orbit)?;
                    let mut product = I::ZERO;
                    for (l, factor) in factors.iter().enumerate() {
                        if l.is_multiple_of(64) {
                            work.check_cancelled()?;
                        }
                        product = product
                            .plus(I::point(factor.get(p, q)).times(I::point(factor.get(r, s)))?)?;
                    }
                    let difference = I::point(value).minus(product)?;
                    let absolute = difference.lo.abs().max(difference.hi.abs());
                    maximum = maximum.max(absolute);
                    let weight = weights[p]
                        .times(weights[q])?
                        .times(weights[r])?
                        .times(weights[s])?;
                    weighted = weighted.plus(
                        I::point(absolute)
                            .times(weight)?
                            .times(I::point(multiplicity))?,
                    )?;
                }
            }
        }
    }
    let norm = weighted.times(I::point(2.))?.hi;
    work.child("factor_residual_publish")
        .progress(None, None, Some(1.));
    work.check_cancelled()?;
    Ok(Evidence {
        ao: a,
        orbitals: n,
        factors: factors.len(),
        maximum,
        weighted: weighted.hi,
        norm,
    })
}

#[allow(clippy::float_cmp)] // Exact symmetry is the mathematical premise; no tolerance repair.
fn validate(ctx: &Ctx, factors: &[Matrix<f64>], coefficients: &Matrix<f64>) -> Result<()> {
    if !coefficients.all_finite() {
        return Err(invalid("nonfinite AO residual coefficients"));
    }
    let n = coefficients.rows();
    for factor in factors {
        ctx.child("factor_residual_validate")
            .progress(None, None, None);
        ctx.check_cancelled()?;
        if factor.rows() != n || factor.cols() != n || !factor.all_finite() {
            return Err(invalid("invalid AO residual factor shape/values"));
        }
        for p in 0..n {
            for q in 0..p {
                if factor.get(p, q) != factor.get(q, p) {
                    return Err(invalid(
                        "AO residual factors require exact symmetry without repair",
                    ));
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::float_cmp)] // Every supplied symmetry image must agree exactly.
fn source_orbit(
    eri: &mut impl FnMut(usize) -> Result<f64>,
    orbit: &[usize; 8],
) -> Result<(f64, f64)> {
    let first = eri(orbit[0])?;
    if !first.is_finite() {
        return Err(invalid("nonfinite AO residual tensor entry"));
    }
    let mut count = 1.;
    for pair in orbit.windows(2) {
        if pair[0] == pair[1] {
            continue;
        }
        let value = eri(pair[1])?;
        if !value.is_finite() || value != first {
            return Err(invalid(
                "AO residual tensor requires finite exact eightfold symmetry without repair",
            ));
        }
        count += 1.;
    }
    Ok((first, count))
}
