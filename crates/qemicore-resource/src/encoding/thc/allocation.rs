//! Exhaustive finite-width allocation at one retained THC fit.
//!
//! Every declared coefficient/orbital/preparation triple is evaluated. The
//! inherited bound is supplied in the actual target frame; source-coordinate
//! fit bounds are NOT silently transferred. QPE receives the positive remaining
//! allowance after each separate finite-register bound. Costs match that QPE
//! allowance and the explicit preparation width. No monotonicity, postselection
//! or first-feasible shortcut is assumed. This original composition of existing
//! native models does not certify synthesis, catalyst initialization, roundoff,
//! physical accuracy or optimality over fits/ranks outside this retained source.

use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::dense::Matrix;

use super::{Inputs, PrecisionSettings, TensorHypercontraction, preparation, rotation};
use crate::encoding::{allocation::Counts, allocation::Outcome, uniform};

pub mod family;
pub mod record;

/// Version of the exhaustive fixed-fit width family and tie-breaking rule.
pub const METHOD: &str = "native-thc-retained-width-allocation/1";

/// Inclusive windows, with an explicit total and inherited target-frame bound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Total allowance for the named modeled terms, in Hartree.
    pub target: Energy,
    /// Fitting/upstream allowance in this frame, excluding computed terms.
    pub fixed_bound: Energy,
    /// Minimum coefficient comparator width, 1..=64.
    pub min_bits: u32,
    /// Maximum coefficient comparator width, min_bits..=64.
    pub max_bits: u32,
    /// Minimum orbital angle width, 3..=64.
    pub min_rotation_bits: u32,
    /// Maximum orbital angle width, min_rotation_bits..=64.
    pub max_rotation_bits: u32,
    /// Minimum padded-register preparation angle width, 3..=64.
    pub min_preparation_bits: u32,
    /// Maximum preparation width, min_preparation_bits..=64.
    pub max_preparation_bits: u32,
}

/// One coefficient-major, orbital-major, then preparation-major record.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Actual finite comparator width.
    pub coefficient_bits: u32,
    /// Actual finite orbital width.
    pub rotation_bits: u32,
    /// Actual finite padded preparation width.
    pub preparation_bits: u32,
    /// Signed-coefficient replacement bound.
    pub coefficient_bound: Energy,
    /// Finite-weight orbital replacement bound, without coefficients again.
    pub rotation_bound: Energy,
    /// Flag-preserving preparation-only bound, including irreducible failure.
    pub preparation_bound: Energy,
    /// Actual failure probability, not conditional postselection.
    pub failure_probability: f64,
    /// Fixed + ((coefficient + rotation) + preparation), in that order.
    pub non_qpe_bound: Energy,
    /// Positive remaining allowance, absent when exhausted.
    pub qpe_precision: Option<Energy>,
    /// Feasible counts, exhausted allowance or unrepresentable native cost.
    pub outcome: Outcome,
}

/// Complete declared search history; only the retained history remains charged.
#[derive(Debug)]
pub struct Selection {
    /// Exact declared controls.
    pub settings: Settings,
    /// Fixed spatial dimension and retained leaf count.
    pub layout: preparation::Layout,
    /// Original ideal normalization, unchanged across widths.
    pub lambda: Energy,
    /// Fixed electronic restoration; nuclear/frozen-core constants are separate.
    pub electronic_offset: Energy,
    /// Corrected one-body trace, unchanged across widths.
    pub one_body_trace: Energy,
    /// Original factor centering, without any failure-identity shift.
    pub factor_centering: Energy,
    /// Every width triple, including unsuccessful candidates.
    pub candidates: Vec<Candidate>,
    /// Minimum (Toffolis, qubits, steps, coefficient, orbital, preparation bits).
    /// None means no declared candidate has a feasible, representable cost.
    pub selected: Option<usize>,
    _storage: Ctx,
}

/// Peak bytes beyond caller-owned sources, including complete retained history.
/// # Errors
/// Refuses invalid dimensions/windows/allowances and checked size overflow.
pub fn workspace_bytes(n: usize, rank: usize, settings: Settings) -> Result<u64> {
    preparation::Layout::new(n, rank)?;
    rotation::workspace_bytes(n, rank)?
        .checked_add(history_bytes(settings)?)
        .filter(|&v| isize::try_from(v).is_ok())
        .ok_or_else(|| invalid("workspace exceeds address space"))
}

/// Search widths for a retained fit, without refitting or selecting a new rank.
/// The caller establishes physical orthonormality and the fixed bound's scope.
/// # Errors
/// Refuses malformed science/controls, memory exhaustion and cancellation.
/// Cost overflow at the actual QPE allowance is an unsuccessful candidate.
pub fn select(
    ctx: &Ctx,
    one_body: &Matrix<f64>,
    factors: &crate::thc::Factorization<'_>,
    settings: Settings,
) -> Result<Selection> {
    search(ctx, factors.leaves(), settings, |work, widths| {
        rotation::analyze(work, one_body, factors, f64::MAX, widths)
    })
}

/// Search an explicitly transported source, retaining zero leaves and rank.
/// No source fit error is automatically valid in the target coordinate norm.
/// # Errors
/// As [`select`]; target-frame physical orthonormality is a caller obligation.
pub fn select_transformed(
    ctx: &Ctx,
    one_body: &Matrix<f64>,
    factors: &crate::thc::transport::Transformed<'_, '_>,
    settings: Settings,
) -> Result<Selection> {
    search(ctx, factors.leaves(), settings, |work, widths| {
        rotation::analyze_transformed(work, one_body, factors, f64::MAX, widths)
    })
}

fn search(
    ctx: &Ctx,
    leaves: &Matrix<f64>,
    settings: Settings,
    analyze: impl for<'w> Fn(&'w Ctx, PrecisionSettings) -> Result<rotation::Analysis<'w>>,
) -> Result<Selection> {
    ctx.check_cancelled()?;
    let layout = preparation::Layout::new(leaves.rows(), leaves.cols())?;
    ctx.memory()
        .check(workspace_bytes(layout.orbitals(), layout.rank(), settings)?)?;
    let bytes = history_bytes(settings)?;
    // Unlike thresholded tensor scratch reservations, even small retained
    // histories must remain charged for the complete output lifetime.
    let storage = ctx.reserve_memory(bytes)?;
    let count = usize::try_from(bytes / 256).map_err(|_| invalid("history overflow"))?;
    let mut candidates = Vec::with_capacity(count);
    let mut selected = None;
    let mut reference = None;
    let work = ctx.child("thc-allocation");
    for coefficient_bits in settings.min_bits..=settings.max_bits {
        for rotation_bits in settings.min_rotation_bits..=settings.max_rotation_bits {
            let a = analyze(
                &work,
                PrecisionSettings {
                    coefficient_bits,
                    rotation_bits,
                },
            )?;
            let c = &a.coefficients;
            let current = [
                c.lambda.total(),
                c.electronic_offset.as_hartree(),
                c.one_body_trace.as_hartree(),
                c.factor_centering.as_hartree(),
            ];
            if reference
                .is_some_and(|old: [f64; 4]| old.map(f64::to_bits) != current.map(f64::to_bits))
            {
                return Err(invalid(
                    "width-dependent ideal normalization or scalar restoration",
                ));
            }
            reference = Some(current);
            for preparation_bits in settings.min_preparation_bits..=settings.max_preparation_bits {
                work.check_cancelled()?;
                let candidate = evaluate(&work, layout, settings, &a, preparation_bits)?;
                if let Some(key) = cost_key(&candidate)
                    && selected.is_none_or(|i| cost_key(&candidates[i]).is_none_or(|old| key < old))
                {
                    selected = Some(candidates.len());
                }
                candidates.push(candidate);
                work.child("candidate").progress(
                    None,
                    Some(candidate.non_qpe_bound.as_hartree()),
                    Some(candidates.len() as f64 / count as f64),
                );
                work.check_cancelled()?;
            }
        }
    }
    let [lambda, offset, trace, centering] = reference.expect("validated nonempty windows");
    work.check_cancelled()?;
    Ok(Selection {
        settings,
        layout,
        lambda: Energy::hartree(lambda),
        electronic_offset: Energy::hartree(offset),
        one_body_trace: Energy::hartree(trace),
        factor_centering: Energy::hartree(centering),
        candidates,
        selected,
        _storage: storage,
    })
}

fn evaluate(
    ctx: &Ctx,
    layout: preparation::Layout,
    settings: Settings,
    reference: &rotation::Analysis<'_>,
    preparation_bits: u32,
) -> Result<Candidate> {
    let c = &reference.coefficients;
    let p = uniform::prepare(
        ctx,
        layout.entries() as u64,
        layout.index_bits(),
        preparation_bits,
    )?;
    let preparation_bound = p.flag_preserving_lcu_error(Energy::hartree(c.lambda.total()))?;
    let used = settings.fixed_bound.as_hartree()
        + (reference.bound.as_hartree() + preparation_bound.as_hartree());
    if !used.is_finite() {
        return Err(invalid("non-QPE bound overflow"));
    }
    let target = settings.target.as_hartree();
    let mut remaining = target - used;
    if remaining > 0.0 && used + remaining > target {
        remaining = f64::from_bits(remaining.to_bits() - 1);
    }
    let qpe_precision =
        (remaining > 0.0 && used + remaining <= target).then_some(Energy::hartree(remaining));
    let outcome = if let Some(precision) = qpe_precision {
        counts(preparation::cost(
            TensorHypercontraction {
                rank: layout.rank(),
                rotation_bits: reference.rotation_bits,
            },
            &Inputs {
                spin_orbitals: 2 * layout.orbitals(),
                lambda: c.lambda.total(),
                precision: precision.as_hartree(),
                coefficient_bits: c.coefficient_bits,
            },
            preparation_bits,
        ))?
    } else {
        Outcome::AllowanceExhausted
    };
    Ok(Candidate {
        coefficient_bits: c.coefficient_bits,
        rotation_bits: reference.rotation_bits,
        preparation_bits,
        coefficient_bound: c.bound,
        rotation_bound: reference.rotation_bound,
        preparation_bound,
        failure_probability: p.failure_probability(),
        non_qpe_bound: Energy::hartree(used),
        qpe_precision,
        outcome,
    })
}

fn counts(result: Result<crate::encoding::Cost>) -> Result<Outcome> {
    match result {
        Ok(c) => Ok(Outcome::Feasible(Counts {
            toffolis_per_step: c.toffolis_per_step,
            steps: c.steps,
            toffolis: c.toffolis,
            logical_qubits: c.logical_qubits,
            preparation_rotation_bits: c.rotation_bits,
        })),
        Err(QError::Numeric { .. }) => Ok(Outcome::CostUnavailable),
        Err(e) => Err(e),
    }
}

type CostKey = (u64, u64, u64, u32, u32, u32);
fn cost_key(c: &Candidate) -> Option<CostKey> {
    match c.outcome {
        Outcome::Feasible(cost) => Some((
            cost.toffolis,
            cost.logical_qubits,
            cost.steps,
            c.coefficient_bits,
            c.rotation_bits,
            c.preparation_bits,
        )),
        _ => None,
    }
}

fn history_bytes(s: Settings) -> Result<u64> {
    if !s.target.as_hartree().is_finite()
        || s.target.as_hartree() <= 0.0
        || !s.fixed_bound.as_hartree().is_finite()
        || s.fixed_bound.as_hartree() < 0.0
        || !(1..=64).contains(&s.min_bits)
        || !(s.min_bits..=64).contains(&s.max_bits)
        || !(3..=64).contains(&s.min_rotation_bits)
        || !(s.min_rotation_bits..=64).contains(&s.max_rotation_bits)
        || !(3..=64).contains(&s.min_preparation_bits)
        || !(s.min_preparation_bits..=64).contains(&s.max_preparation_bits)
    {
        return Err(invalid(
            "require positive finite target, nonnegative finite fixed bound, ordered coefficient widths 1..=64 and orbital/preparation widths 3..=64",
        ));
    }
    // Validated widths bound this product by 64 * 62 * 62 * 256.
    Ok(u64::from(s.max_bits - s.min_bits + 1)
        * u64::from(s.max_rotation_bits - s.min_rotation_bits + 1)
        * u64::from(s.max_preparation_bits - s.min_preparation_bits + 1)
        * 256)
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.thc.allocation".into(),
        message: message.into(),
    }
}
