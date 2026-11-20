//! Coefficient-only finite preparation for the amplified double factorization.
//!
//! For fixed ideal orbital rotations, write
//! `C(U diag(e) U^T) = sum_(p,spin) e_p n_(Up,spin) - sum_p e_p I`.
//! Its norm is at most `sum_p |e_p|`: each spin-pair occupation minus one
//! has eigenvalues -1, 0, 1. The same inequality bounds a spectral coefficient
//! replacement without materializing rotations or four-index integrals.
//!
//! The root weights are `S_T, S_l^2/4`, exactly as in `lambda_double`.
//! Empty retained factors have no root row, matching the rank used by DF costs.
//! A compact row-to-original-label map preserves their zero diagnostics without
//! inflating the sampler register or changing the nonempty factors' preparation.
//! Conditional aliases select signed eigenvalues, not SF orbital pairs. The
//! finite operator is `lambda [q_0 C(B_0) + sum_l q_l (2 C(B_l)^2 - I)]`.
//! Keep the original ideal energy offset fixed: changing q changes the identity
//! term too, and that change must remain in the error. For normalized ideal A,
//! actual B, spectral L1 norms r/t and difference eta, the conditional factor
//! difference is bounded by `2 eta (r+t)` and the ideal factor norm by
//! `max(1, 2 r^2-1)`. Root and conditional contributions add linearly.
//!
//! Rotations are ideal, fixed and orthogonal. Their synthesis and numerical
//! eigensolver errors are NOT bounded here. Arithmetic is ordinary f64, not an
//! outward-rounded enclosure. This model neither compiles a circuit nor certifies
//! total quantum-energy accuracy, and does not include DF truncation errors.

use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{dense::Matrix, linalg::eigh, reduce, workspace::Reservation};

use super::{DoubleFactors, alias};

/// Version of the native nested spectral-coefficient model.
pub const METHOD: &str = "native-df-nested-alias/2";
/// Errors excluded even after accounting for coefficient replacement.
pub const OMISSION: &str = "DF finite precision: coefficient alias-table replacement is bounded separately at fixed ideal rotations; uniform-state preparation, Givens rotations, SELECT/reflection synthesis and other circuit errors remain unbounded; eigensolver and floating-point roundoff are not enclosed";

/// Conditional spectrum and its exact finite comparator table.
#[derive(Debug)]
pub struct PreparedSpectrum<'a> {
    /// Original spectral L1 norm (not necessarily an energy).
    pub norm: f64,
    /// Absent for an empty or identically zero spectrum.
    pub table: Option<alias::Table<'a>>,
    /// Signed finite probabilities, retaining input eigenvalue order.
    pub normalized: Vec<f64>,
    /// L1 norm of the original normalized spectrum.
    pub ideal_norm: f64,
    /// L1 norm of the actual normalized spectrum.
    pub encoded_norm: f64,
    /// L1 difference of normalized spectral coefficients.
    pub l1_error: f64,
    _storage: Reservation<'a>,
}

/// Error decomposition for one root label, one-body first then factor order.
#[derive(Debug, Clone, PartialEq)]
pub struct BranchError {
    /// Original root weight in Hartree.
    pub original_weight: f64,
    /// Finite root weight in Hartree.
    pub encoded_weight: f64,
    /// Conditional normalized spectral L1 difference.
    pub l1_error: f64,
    /// Ideal normalized spectral L1 norm.
    pub ideal_norm: f64,
    /// Finite normalized spectral L1 norm.
    pub encoded_norm: f64,
    /// Root-weight replacement contribution in Hartree.
    pub root_bound: f64,
    /// Conditional-spectrum replacement contribution in Hartree.
    pub conditional_bound: f64,
}

/// Streamed analysis retaining only the root table and O(L) branch diagnostics.
#[derive(Debug)]
pub struct Analysis<'a> {
    /// Root finite comparator sampler.
    pub root: alias::Table<'a>,
    /// Root-table row to original branch label: zero is T-prime; empty retained
    /// factors have diagnostics but no sampler row. Length is DF rank plus one.
    pub root_labels: Vec<usize>,
    /// Unchanged ideal DF cost normalization.
    pub lambda: Energy,
    /// One-body branch followed by every supplied factor, including empty ones.
    pub branches: Vec<BranchError>,
    /// Root-weight contribution.
    pub root_bound: Energy,
    /// Conditional-spectrum contribution.
    pub conditional_bound: Energy,
    /// Linear sum of both contributions, not a complete circuit-error bound.
    pub bound: Energy,
    _storage: Reservation<'a>,
}

/// Conservative peak bytes, excluding caller-owned T-prime and factor spectra.
/// Includes native one-body eigensolver scratch and one streamed conditional.
///
/// # Errors
/// Refuses zero spatial dimension and size arithmetic overflow.
pub fn workspace_bytes(n: usize, factors: usize) -> Result<u64> {
    if n == 0 {
        return Err(invalid("a positive spatial dimension is required"));
    }
    let n = u64::try_from(n).map_err(|_| invalid("dimension overflow"))?;
    let factors = u64::try_from(factors).map_err(|_| invalid("factor count overflow"))?;
    n.checked_mul(n)
        .and_then(|v| v.checked_mul(128))
        .and_then(|v| spectrum_bytes(n).ok()?.checked_add(v))
        .and_then(|v| factors.checked_add(1)?.checked_mul(320)?.checked_add(v))
        .ok_or_else(|| invalid("coefficient workspace overflow"))
}

/// Prepare a signed conditional spectrum without constructing its rotation.
/// Empty spectra retain an empty normalized vector and no table.
///
/// # Errors
/// Refuses invalid widths, nonfinite values/norms, exhausted memory or cancellation.
pub fn prepare_branch<'a>(ctx: &'a Ctx, values: &[f64], bits: u32) -> Result<PreparedSpectrum<'a>> {
    ctx.check_cancelled()?;
    validate_bits(bits)?;
    let bytes = spectrum_bytes(values.len() as u64)?;
    ctx.memory().check(bytes)?;
    let storage = Reservation::new(ctx, bytes / 4)?;
    let _scratch = Reservation::new(ctx, bytes / 4)?;
    let norm = norm(ctx, values)?;
    let mut normalized = vec![0.0; values.len()];
    let mut result = PreparedSpectrum {
        norm,
        table: None,
        normalized: Vec::new(),
        ideal_norm: 0.0,
        encoded_norm: 0.0,
        l1_error: 0.0,
        _storage: storage,
    };
    if norm > 0.0 {
        let weights: Vec<_> = values.iter().map(|v| v.abs()).collect();
        let table = alias::build(ctx, &weights, bits)?;
        let mut ideal = Vec::with_capacity(values.len());
        let mut actual = Vec::with_capacity(values.len());
        let mut errors = Vec::with_capacity(values.len());
        for (i, &value) in values.iter().enumerate() {
            ctx.check_cancelled()?;
            let finite = value.signum() * table.counts()[i] as f64 / table.denominator() as f64;
            normalized[i] = finite;
            ideal.push((value / norm).abs());
            actual.push(finite.abs());
            errors.push((finite - value / norm).abs());
        }
        result.ideal_norm = reduce::sum(&ideal);
        result.encoded_norm = reduce::sum(&actual);
        result.l1_error = reduce::sum(&errors);
        result.table = Some(table);
    }
    result.normalized = normalized;
    ctx.check_cancelled()?;
    Ok(result)
}

/// Analyze actual retained DF spectra at fixed ideal orbital rotations/offset.
/// The one-body spectrum is produced by the same native eigensolver as costs.
/// Factor rotations are unnecessary for this bound; callers must use the same
/// supplied spectra and ideal rotations in the compared operators.
///
/// # Errors
/// Refuses inconsistent factor summaries, invalid matrices/widths, zero or
/// nonfinite normalization, arithmetic overflow, exhausted memory or cancellation.
pub fn analyze<'a>(
    ctx: &'a Ctx,
    corrected: &Matrix<f64>,
    factors: &DoubleFactors,
    bits: u32,
) -> Result<Analysis<'a>> {
    ctx.check_cancelled()?;
    validate_bits(bits)?;
    let n = corrected.rows();
    let bytes = workspace_bytes(n, factors.eigenvalues.len())?;
    ctx.memory().check(bytes)?;
    validate(ctx, corrected, factors)?;
    let storage = Reservation::new(ctx, 160 * (factors.eigenvalues.len() as u64 + 1))?;
    // eigh currently allocates native scratch without its own reservation.
    // Retain this guard through use of its returned one-body eigenvalues.
    let _eigen_storage = Reservation::new(ctx, 128 * n as u64 * n as u64)?;
    let (one_body, _) = eigh(ctx, corrected)?;
    let spectra = std::iter::once(&one_body).chain(&factors.eigenvalues);
    let mut weights = Vec::with_capacity(factors.eigenvalues.len() + 1);
    for (i, values) in spectra.clone().enumerate() {
        let s = norm(ctx, values)?;
        weights.push(if i == 0 { s } else { 0.25 * s * s });
    }
    // Preserve lambda_double's one-body + sequential factor-sum arithmetic.
    let lambda = weights[0]
        + reduce::try_sum_in_order(
            0.0,
            weights[1..].iter().map(|&w| {
                ctx.check_cancelled()?;
                Ok::<_, QError>(w)
            }),
        )?;
    if !lambda.is_finite() || lambda <= 0.0 {
        return Err(invalid("a positive finite DF normalization is required"));
    }
    let (root_labels, root) = root_sampler(ctx, &weights, factors, bits)?;
    let mut branches = Vec::with_capacity(weights.len());
    let mut row = 0;
    for (i, values) in spectra.enumerate() {
        let branch = prepare_branch(ctx, values, bits)?;
        let count = if root_labels.get(row) == Some(&i) {
            row += 1;
            root.counts()[row - 1]
        } else {
            0
        };
        let error = branch_error(i, weights[i], lambda, count, root.denominator(), &branch)?;
        let contribution = error.root_bound + error.conditional_bound;
        if !contribution.is_finite() {
            return Err(invalid("nested coefficient error overflow"));
        }
        branches.push(error);
        ctx.progress(
            None,
            Some(contribution),
            Some((i + 1) as f64 / weights.len() as f64),
        );
        ctx.check_cancelled()?;
    }
    let root_bound = reduce::sum(&branches.iter().map(|b| b.root_bound).collect::<Vec<_>>());
    let conditional_bound = reduce::sum(
        &branches
            .iter()
            .map(|b| b.conditional_bound)
            .collect::<Vec<_>>(),
    );
    let bound = root_bound + conditional_bound;
    if !bound.is_finite() {
        return Err(invalid("nested coefficient error overflow"));
    }
    ctx.check_cancelled()?;
    Ok(Analysis {
        root,
        root_labels,
        lambda: Energy::hartree(lambda),
        branches,
        root_bound: Energy::hartree(root_bound),
        conditional_bound: Energy::hartree(conditional_bound),
        bound: Energy::hartree(bound),
        _storage: storage,
    })
}

fn root_sampler<'a>(
    ctx: &'a Ctx,
    weights: &[f64],
    factors: &DoubleFactors,
    bits: u32,
) -> Result<(Vec<usize>, alias::Table<'a>)> {
    let mut labels = vec![0];
    let mut kept = vec![weights[0]];
    for (i, values) in factors.eigenvalues.iter().enumerate() {
        ctx.check_cancelled()?;
        if !values.is_empty() {
            labels.push(i + 1);
            kept.push(weights[i + 1]);
        }
    }
    Ok((labels, alias::build(ctx, &kept, bits)?))
}

fn branch_error(
    i: usize,
    weight: f64,
    lambda: f64,
    count: u128,
    denominator: u128,
    branch: &PreparedSpectrum<'_>,
) -> Result<BranchError> {
    if branch.norm == 0.0 && count != 0 {
        return Err(invalid(
            "finite root preparation populated an undefined zero branch",
        ));
    }
    let encoded_weight = lambda * (count as f64 / denominator as f64);
    let (operator_norm, difference) = if i == 0 {
        (branch.ideal_norm, branch.l1_error)
    } else {
        (
            (2.0 * branch.ideal_norm * branch.ideal_norm - 1.0).max(1.0),
            2.0 * branch.l1_error * (branch.ideal_norm + branch.encoded_norm),
        )
    };
    Ok(BranchError {
        original_weight: weight,
        encoded_weight,
        l1_error: branch.l1_error,
        ideal_norm: branch.ideal_norm,
        encoded_norm: branch.encoded_norm,
        root_bound: (encoded_weight - weight).abs() * operator_norm,
        conditional_bound: encoded_weight * difference,
    })
}

fn spectrum_bytes(n: u64) -> Result<u64> {
    n.checked_mul(256)
        .ok_or_else(|| invalid("spectrum workspace overflow"))
}

fn norm(ctx: &Ctx, values: &[f64]) -> Result<f64> {
    let result = reduce::try_sum_in_order(
        0.0,
        values.iter().map(|v| {
            ctx.check_cancelled()?;
            if !v.is_finite() {
                return Err(invalid("spectra must contain only finite eigenvalues"));
            }
            Ok(v.abs())
        }),
    )?;
    if !result.is_finite() {
        return Err(invalid("spectral norm overflow"));
    }
    Ok(result)
}

fn validate_bits(bits: u32) -> Result<()> {
    if !(1..=64).contains(&bits) {
        return Err(invalid("coefficient bits must be in 1..=64"));
    }
    Ok(())
}

fn validate(ctx: &Ctx, corrected: &Matrix<f64>, factors: &DoubleFactors) -> Result<()> {
    let n = corrected.rows();
    if corrected.cols() != n
        || !corrected.all_finite()
        || !corrected.is_symmetric(1e-9)
        || !factors.threshold.is_finite()
        || factors.threshold < 0.0
    {
        return Err(invalid(
            "a finite symmetric T-prime and nonnegative finite threshold are required",
        ));
    }
    let mut rank = 0;
    let mut count = 0_usize;
    for values in &factors.eigenvalues {
        ctx.check_cancelled()?;
        if values.len() > n {
            return Err(invalid(
                "retained factor spectrum exceeds the spatial dimension",
            ));
        }
        norm(ctx, values)?;
        rank += usize::from(!values.is_empty());
        count = count
            .checked_add(values.len())
            .ok_or_else(|| invalid("eigenvalue count overflow"))?;
    }
    if rank != factors.rank || count != factors.eigenvectors {
        return Err(invalid(
            "factor rank and eigenvector counts do not match retained spectra",
        ));
    }
    Ok(())
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.df_precision".into(),
        message: message.into(),
    }
}
