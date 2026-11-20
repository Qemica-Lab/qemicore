//! Joint DF threshold, coefficient-width, orbital-width and QPE allocation.
//!
//! This extends the fixed-ideal-rotation search without changing its defaults.
//! Every declared angle width is evaluated using the actual finite alias weights
//! and streamed orbital projectors. QPE receives only the positive allowance
//! left after the separate coefficient and rotation bounds. Individual rounded
//! orbitals need not be orthogonal. Ideal scalar restoration remains specific
//! to each candidate's threshold, and fixed across its finite-width variants.
//!
//! Uniform preparation, gate synthesis, physical-model error and outward-rounded
//! arithmetic remain excluded. Feasibility is not a complete accuracy certificate.

use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

use super::Outcome;
use crate::encoding::df_rotation;

/// Versioned exhaustive search including measured orbital quantization bounds.
pub const METHOD: &str = "native-df-rotation-allocation/1";

/// Explicit finite family. Width endpoints are inclusive; thresholds stay ordered.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Total allowance for the modeled terms, in Hartree.
    pub target: Energy,
    /// Inherited bound, excluding every term recomputed by this search.
    pub fixed_bound: Energy,
    /// Nonempty strictly increasing nonnegative C41 thresholds.
    pub thresholds: Vec<Energy>,
    /// Minimum shared coefficient keep-register width, 1..=64.
    pub min_bits: u32,
    /// Maximum shared coefficient width, min_bits..=64.
    pub max_bits: u32,
    /// Minimum adjacent-plane orbital angle width, 3..=64.
    pub min_rotation_bits: u32,
    /// Maximum orbital angle width, min_rotation_bits..=64.
    pub max_rotation_bits: u32,
}

/// Threshold-major, coefficient-major, then rotation-major candidate record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Representation, coefficient bound and recomputed total allowance/cost.
    /// Unlike the fixed-rotation search, non_qpe_bound includes rotation_bound.
    pub allocation: super::Candidate,
    /// Actual orbital register width used for both error analysis and cost.
    pub rotation_bits: u32,
    /// Rotation-only bound; absent for unsupported empty retained factors.
    pub rotation_bound: Option<Energy>,
}

/// Complete search history with retained storage admitted until drop.
#[derive(Debug)]
pub struct Selection<'a> {
    /// Exact declared family, unchanged by the search.
    pub settings: Settings,
    /// Every member, including exhausted, unsupported and unrepresentable ones.
    pub candidates: Vec<Candidate>,
    /// Minimum (Toffolis, qubits, steps, rank, eigenvectors, threshold index,
    /// coefficient bits, rotation bits), or None when no candidate is feasible.
    pub selected: Option<usize>,
    _storage: Reservation<'a>,
}

/// Conservative peak beyond caller matrices; no all-factor rotations or n^4 array.
///
/// # Errors
/// Refuses invalid shape/scalar controls and checked-size overflow. Threshold
/// values are checked by select, not by this shape-only planning entry point.
pub fn workspace_bytes(n: usize, factors: usize, s: &Settings) -> Result<u64> {
    validate(n, factors, s)?;
    let dim = u64::try_from(n).map_err(|_| invalid("dimension overflow"))?;
    let labels = u64::try_from(factors).map_err(|_| invalid("factor count overflow"))?;
    // Same conservative representation region as the fixed-rotation allocator,
    // with the larger streamed coefficient/rotation workspace alongside it.
    dim.checked_mul(dim)
        .and_then(|v| v.checked_mul(512))
        .and_then(|v| dim.checked_mul(512)?.checked_add(v))
        .and_then(|v| {
            dim.checked_mul(32)?
                .checked_add(512)?
                .checked_mul(labels)?
                .checked_add(v)
        })
        .and_then(|v| v.checked_add(df_rotation::workspace_bytes(n, factors).ok()?))
        .and_then(|v| v.checked_add(history_bytes(s).ok()?))
        .ok_or_else(|| invalid("rotation allocation workspace overflow"))
}

/// Exhaustively search thresholds and both finite-width registers.
///
/// Normal-ordered h, T-prime and scalar nuclear/core constants stay fixed.
/// A selected threshold still requires its own ideal scalar restoration; no
/// candidate inherits the reference threshold's offset. No monotonicity of
/// measured angle errors or cost is assumed, and no first-feasible shortcut is
/// taken. The legacy fixed-rotation allocator is unchanged.
///
/// # Errors
/// Refuses malformed matrices/controls, overflow in bound arithmetic, exhausted
/// memory and cancellation. Cost-count overflow is recorded per candidate.
pub fn select<'a>(
    ctx: &'a Ctx,
    one_body: &Matrix<f64>,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    settings: &Settings,
) -> Result<Selection<'a>> {
    ctx.check_cancelled()?;
    let n = one_body.rows();
    ctx.memory()
        .check(workspace_bytes(n, vectors.len(), settings)?)?;
    let storage = Reservation::new(ctx, history_bytes(settings)?)?;
    let base = super::Settings {
        target: settings.target,
        fixed_bound: settings.fixed_bound,
        thresholds: settings.thresholds.clone(),
        min_bits: settings.min_bits,
        max_bits: settings.max_bits,
        rotation_bits: settings.min_rotation_bits,
    };
    super::validate_thresholds(ctx, &base)?;
    let _summary = Reservation::new(ctx, super::summary_bytes(n, vectors.len())?)?;
    let count = usize::try_from(history_bytes(settings)? / 320)
        .map_err(|_| invalid("candidate count exceeds address space"))?;
    let mut candidates = Vec::with_capacity(count);
    let mut selected = None;
    let nested = ctx.child("df-allocation-rotations");
    for (index, threshold) in settings.thresholds.iter().enumerate() {
        ctx.check_cancelled()?;
        let errors = crate::budget::encoding_errors(
            ctx,
            one_body,
            corrected,
            vectors,
            threshold.as_hartree(),
        )?;
        for bits in settings.min_bits..=settings.max_bits {
            let coefficient = super::evaluate(&nested, corrected, &errors, &base, index, bits)?;
            for rotation_bits in settings.min_rotation_bits..=settings.max_rotation_bits {
                ctx.check_cancelled()?;
                let candidate = evaluate(
                    &nested,
                    corrected,
                    vectors,
                    &errors.double,
                    coefficient,
                    rotation_bits,
                    settings.target,
                )?;
                if let Some(key) = cost_key(&candidate)
                    && selected.is_none_or(|i| cost_key(&candidates[i]).is_none_or(|old| key < old))
                {
                    selected = Some(candidates.len());
                }
                candidates.push(candidate);
                ctx.child("df-rotation-allocation-candidate").progress(
                    None,
                    candidate.allocation.non_qpe_bound.map(Energy::as_hartree),
                    Some(candidates.len() as f64 / count as f64),
                );
                ctx.check_cancelled()?;
            }
        }
    }
    Ok(Selection {
        settings: settings.clone(),
        candidates,
        selected,
        _storage: storage,
    })
}

fn evaluate(
    ctx: &Ctx,
    corrected: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    summary: &crate::encoding::DoubleFactors,
    coefficient: super::Candidate,
    rotation_bits: u32,
    target: Energy,
) -> Result<Candidate> {
    let mut result = Candidate {
        allocation: coefficient,
        rotation_bits,
        rotation_bound: None,
    };
    if coefficient.rank == 0 {
        return Ok(result);
    }
    let a = df_rotation::analyze_vectors(
        ctx,
        corrected,
        vectors,
        summary,
        coefficient.coefficient_bits,
        rotation_bits,
    )?;
    // Reuse the native composition model, and reject any mismatch instead of
    // mixing a different finite-coefficient normalization with the cost row.
    if Some(a.coefficients.bound.as_hartree().to_bits())
        != coefficient
            .coefficient_bound
            .map(|v| v.as_hartree().to_bits())
        || Some(a.coefficients.lambda.as_hartree().to_bits())
            != coefficient.lambda.map(|v| v.as_hartree().to_bits())
    {
        return Err(invalid(
            "rotation and coefficient candidate representations differ",
        ));
    }
    let used = coefficient
        .non_qpe_bound
        .expect("nonempty candidate has coefficient bound")
        .as_hartree()
        + a.rotation_bound.as_hartree();
    if !used.is_finite() {
        return Err(invalid("rotation allocation bound overflow"));
    }
    result.rotation_bound = Some(a.rotation_bound);
    result.allocation.non_qpe_bound = Some(Energy::hartree(used));
    result.allocation.qpe_precision =
        super::remaining(target.as_hartree(), used).map(Energy::hartree);
    result.allocation.outcome = if let Some(precision) = result.allocation.qpe_precision {
        super::cost(
            corrected.rows(),
            &result.allocation,
            rotation_bits,
            precision,
        )?
    } else {
        Outcome::AllowanceExhausted
    };
    Ok(result)
}

type CostKey = (u64, u64, u64, usize, usize, usize, u32, u32);

fn cost_key(c: &Candidate) -> Option<CostKey> {
    super::cost_key(&c.allocation)
        .map(|(a, b, d, e, f, g, h)| (a, b, d, e, f, g, h, c.rotation_bits))
}

fn validate(n: usize, factors: usize, s: &Settings) -> Result<()> {
    if n < 2
        || n.checked_mul(2).is_none()
        || factors == 0
        || s.thresholds.is_empty()
        || !s.target.as_hartree().is_finite()
        || s.target.as_hartree() <= 0.0
        || !s.fixed_bound.as_hartree().is_finite()
        || s.fixed_bound.as_hartree() < 0.0
        || !(1..=64).contains(&s.min_bits)
        || !(s.min_bits..=64).contains(&s.max_bits)
        || !(3..=64).contains(&s.min_rotation_bits)
        || !(s.min_rotation_bits..=64).contains(&s.max_rotation_bits)
    {
        return Err(invalid(
            "require n>=2, nonempty factors/thresholds, positive finite target, nonnegative fixed bound, ordered coefficient widths 1..=64 and rotation widths 3..=64",
        ));
    }
    Ok(())
}

fn history_bytes(s: &Settings) -> Result<u64> {
    u64::try_from(s.thresholds.len())
        .ok()
        .and_then(|v| v.checked_mul(u64::from(s.max_bits - s.min_bits + 1)))
        .and_then(|v| v.checked_mul(u64::from(s.max_rotation_bits - s.min_rotation_bits + 1)))
        .and_then(|v| v.checked_mul(320))
        .ok_or_else(|| invalid("rotation candidate history overflow"))
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.df_allocation.rotations".into(),
        message: message.into(),
    }
}
