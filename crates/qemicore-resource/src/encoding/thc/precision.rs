//! Finite coefficients for the ideal nonorthogonal THC operator.
//!
//! For a normalized spatial orbital, A = N_up + N_down - I is a Hermitian
//! contraction. An unordered pair represents A_mu^2 on the diagonal and
//! (A_mu A_nu + A_nu A_mu)/2 off diagonal. Keeping pair orders equally weighted
//! preserves Hermiticity even when the orbital projectors do not commute.
//! One alias table prepares corrected one-body eigenvalues and triangular THC
//! core weights, retaining zero labels. At fixed ideal lambda and scalar offset,
//! the sum of absolute signed coefficient changes bounds operator replacement
//! and every ordered eigenvalue change. This is the triangle inequality, not a
//! compiled-circuit or outward-rounded numerical certificate.
//!
//! The normalization/restoration convention is [`super::analyze`], based on
//! Lee et al., Eqs. (14)–(21), <https://arxiv.org/html/2011.03494v2>. Rotations,
//! spin/pair-order preparation and uniform row preparation are ideal. Fitting,
//! upstream errors, QPE, gate synthesis and eigensolver/roundoff errors remain
//! separate. No external code, data or executable is required.

use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{dense::Matrix, linalg::eigh, reduce, workspace::Reservation};

use super::super::{Cost, EncodingLambda, PrecisionSettings, alias};

/// Version of the symmetry-preserving coefficient-only model.
pub const METHOD: &str = "native-thc-triangular-alias/1";
/// Remaining errors; the returned bound is not a complete circuit certificate.
pub const OMISSION: &str = "THC coefficient replacement only at fixed ideal orbital rotations and scalar restoration; uniform/spin/pair-order preparation, SELECT/reflection synthesis, QPE, fitting and upstream errors are separate; eigensolver and floating-point roundoff are not enclosed";

/// Fixed Hermitian contraction selected by a sampler label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Label {
    /// Centered spin-summed occupation of an ascending one-body eigenvector.
    OneBody(usize),
    /// Diagonal square or symmetrized product of normalized leaves, mu <= nu.
    Pair(usize, usize),
}

/// One signed coefficient at unchanged ideal normalization, in Hartree.
#[derive(Debug, Clone, PartialEq)]
pub struct Branch {
    /// Operator selected by this row, before alias redirection.
    pub label: Label,
    /// Original signed coefficient.
    pub ideal: f64,
    /// Actual coefficient reconstructed from finite integer outcome counts.
    pub encoded: f64,
    /// Absolute coefficient difference, including normalization discrepancy.
    pub error: f64,
}

/// Full native witness; all owned output stays charged until this object drops.
#[derive(Debug)]
pub struct Analysis<'a> {
    /// Unchanged ideal THC normalization, separated as in the logical analysis.
    pub lambda: EncodingLambda,
    /// Unchanged ideal electronic scalar offset; nuclear/core constants excluded.
    pub electronic_offset: Energy,
    /// Original corrected-matrix trace, retained without spectral resummation.
    pub one_body_trace: Energy,
    /// Original negative half signed normalized-core sum; no amplification shift.
    pub factor_centering: Energy,
    /// Existing cost with the requested coefficient width and QPE precision.
    pub cost: Cost,
    /// Corrected one-body eigenvectors, in column order matching one-body labels.
    pub one_body_orbitals: Matrix<f64>,
    /// Normalized retained leaves. A zero source column uses the first unit axis;
    /// its ideal coefficients are zero. No source leaf is pruned.
    pub leaf_orbitals: Matrix<f64>,
    /// One-body labels first, then lexicographic pairs mu <= nu, including zeros.
    pub branches: Vec<Branch>,
    /// Actual finite comparator rows; each input row is ideally equiprobable.
    pub rows: Vec<alias::Row>,
    /// Exact output multiplicities, one per branch.
    pub counts: Vec<u128>,
    /// Exact number of equiprobable row/comparator outcomes.
    pub denominator: u128,
    /// Comparator register width, 1 through 64.
    pub coefficient_bits: u32,
    /// Measured probability L1 error; not multiplied to obtain the bound below.
    pub probability_l1: f64,
    /// Sum of absolute coefficient changes, not a total quantum-energy error.
    pub bound: Energy,
    _storage: Reservation<'a>,
}

/// Conservative complete peak/retained envelope beyond caller-owned inputs.
/// Includes fitted J/K scratch, eigensolver, alias construction and output copies.
/// The whole envelope remains charged until output drop, even for small inputs.
///
/// # Errors
/// Refuses n < 2, rank < n, and checked size/address-space overflow.
pub fn workspace_bytes(n: usize, rank: usize) -> Result<u64> {
    if n < 2 || rank < n {
        return Err(invalid("THC coefficient model requires rank >= n >= 2"));
    }
    let entries = entries(n, rank)?;
    let mut cells = 1_usize;
    for (a, b) in [(n, n), (rank, rank), (n, rank), (entries, 1)] {
        cells = a
            .checked_mul(b)
            .and_then(|v| cells.checked_add(v))
            .ok_or_else(numeric)?;
    }
    cells
        .checked_mul(512)
        .and_then(|v| v.checked_add(1 << 20))
        .filter(|&v| isize::try_from(v).is_ok())
        .and_then(|v| u64::try_from(v).ok())
        .ok_or_else(numeric)
}

/// Quantize coefficients of an actual retained native THC fit, without refitting.
/// The normal-ordered one-body input and leaves must share an orthonormal spatial
/// basis, as required by the existing logical analysis. No AO-metric bound is
/// implied. No ordinary-job budget is changed by this opt-in native API.
///
/// # Errors
/// Refuses the same domains as the logical model, nonfinite arithmetic, checked
/// size overflow, memory exhaustion and cancellation. No partial output returns.
pub fn analyze<'a>(
    ctx: &'a Ctx,
    one_body: &Matrix<f64>,
    factors: &crate::thc::Factorization<'_>,
    precision: f64,
    settings: PrecisionSettings,
) -> Result<Analysis<'a>> {
    build(ctx, factors.leaves(), factors.core(), settings, |work| {
        super::analyze(work, one_body, factors, precision, settings)
    })
}

/// The same coefficient model for retained leaves transported without refitting.
/// The target basis must be orthonormal in the original physical overlap metric;
/// coefficient-space transport alone does not establish this caller obligation.
/// Zero columns and source leaf count remain present in the sampler and cost.
///
/// # Errors
/// Refuses unsupported logical domains, nonfinite arithmetic, size/resource
/// exhaustion and cancellation, just as [`analyze`].
pub fn analyze_transformed<'a>(
    ctx: &'a Ctx,
    one_body: &Matrix<f64>,
    factors: &crate::thc::transport::Transformed<'_, '_>,
    precision: f64,
    settings: PrecisionSettings,
) -> Result<Analysis<'a>> {
    build(ctx, factors.leaves(), factors.core(), settings, |work| {
        super::analyze_transformed(work, one_body, factors, precision, settings)
    })
}

fn build<'a>(
    ctx: &'a Ctx,
    x: &Matrix<f64>,
    z: &Matrix<f64>,
    settings: PrecisionSettings,
    ideal: impl for<'w> FnOnce(&'w Ctx) -> Result<super::Analysis<'w>>,
) -> Result<Analysis<'a>> {
    ctx.check_cancelled()?;
    settings.validate()?;
    let (n, rank) = (x.rows(), x.cols());
    let bytes = workspace_bytes(n, rank)?;
    ctx.memory().check(bytes)?;
    let storage = Reservation::new(ctx, bytes)?;
    // Independent nested accounting is backed by the live parent reservation.
    let work = ctx.child("thc/coefficients").with_memory_limit(bytes);
    work.progress(None, None, Some(0.0));
    work.check_cancelled()?;
    let ideal = ideal(&work)?;
    let (values, one_body_orbitals) = eigh(&work, &ideal.corrected_one_body)?;
    let mut weights = Vec::with_capacity(entries(n, rank)?);
    let mut labels = Vec::with_capacity(weights.capacity());
    for (i, &value) in values.iter().enumerate() {
        labels.push(Label::OneBody(i));
        weights.push(value);
    }
    let (leaf_orbitals, norms) = normalized_leaves(&work, x)?;
    for mu in 0..rank {
        work.check_cancelled()?;
        for nu in mu..rank {
            let forward = z.get(mu, nu) * norms[mu] * norms[nu];
            let reverse = z.get(nu, mu) * norms[nu] * norms[mu];
            let weight = if mu == nu {
                0.5 * forward
            } else {
                0.5 * forward + 0.5 * reverse
            };
            if !weight.is_finite() {
                return Err(numeric());
            }
            labels.push(Label::Pair(mu, nu));
            weights.push(weight);
        }
        work.progress(
            Some(mu as u64),
            None,
            Some((mu + 1) as f64 / (rank + 1) as f64),
        );
    }
    work.check_cancelled()?;
    let absolute: Vec<_> = weights.iter().map(|w| w.abs()).collect();
    let table = alias::build(&work, &absolute, settings.coefficient_bits)?;
    let lambda = ideal.lambda.total();
    let mut branches = Vec::with_capacity(weights.len());
    let mut errors = Vec::with_capacity(weights.len());
    for ((label, weight), count) in labels.into_iter().zip(weights).zip(table.counts()) {
        work.check_cancelled()?;
        // Divide first: multiplying lambda by an integer count can overflow.
        let encoded = (lambda * (*count as f64 / table.denominator() as f64)).copysign(weight);
        let error = (encoded - weight).abs();
        if !encoded.is_finite() || !error.is_finite() {
            return Err(numeric());
        }
        errors.push(error);
        branches.push(Branch {
            label,
            ideal: weight,
            encoded,
            error,
        });
    }
    let bound = reduce::sum(&errors);
    if !bound.is_finite() {
        return Err(numeric());
    }
    work.progress(None, Some(bound), Some(1.0));
    work.check_cancelled()?;
    let result = Analysis {
        lambda: ideal.lambda,
        electronic_offset: Energy::hartree(ideal.electronic_offset),
        one_body_trace: Energy::hartree(ideal.one_body_trace),
        factor_centering: Energy::hartree(ideal.factor_centering),
        cost: ideal.cost,
        one_body_orbitals,
        leaf_orbitals,
        branches,
        rows: table.rows().to_vec(),
        counts: table.counts().to_vec(),
        denominator: table.denominator(),
        coefficient_bits: settings.coefficient_bits,
        probability_l1: table.l1_error(),
        bound: Energy::hartree(bound),
        _storage: storage,
    };
    ctx.check_cancelled()?;
    Ok(result)
}

fn normalized_leaves(ctx: &Ctx, x: &Matrix<f64>) -> Result<(Matrix<f64>, Vec<f64>)> {
    let mut norms = Vec::with_capacity(x.cols());
    let mut orbitals = Matrix::zeros(x.rows(), x.cols());
    for mu in 0..x.cols() {
        ctx.check_cancelled()?;
        let norm = reduce::dot(x.column(mu), x.column(mu));
        if !norm.is_finite() || norm < 0.0 {
            return Err(numeric());
        }
        norms.push(norm);
        if norm == 0.0 {
            if x.column(mu).iter().any(|&v| v != 0.0) {
                return Err(invalid("nonzero leaf squared norm underflowed"));
            }
            orbitals.set(0, mu, 1.0);
        } else {
            for p in 0..x.rows() {
                orbitals.set(p, mu, x.get(p, mu) / norm.sqrt());
            }
        }
    }
    Ok((orbitals, norms))
}

fn entries(n: usize, rank: usize) -> Result<usize> {
    rank.checked_add(1)
        .and_then(|v| rank.checked_mul(v))
        .and_then(|v| (v / 2).checked_add(n))
        .ok_or_else(numeric)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.thc.precision".into(),
        message: message.into(),
    }
}

fn numeric() -> QError {
    QError::Numeric {
        operation: "THC coefficient replacement".into(),
        message: "nonfinite arithmetic or checked size overflow".into(),
    }
}
