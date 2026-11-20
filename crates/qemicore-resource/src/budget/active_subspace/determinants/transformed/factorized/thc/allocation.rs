//! Exhaustive widths certified against original supplied factors, not point bounds.
//! One retained fit/view, fixed restoration, complete history and no refitting.
//! QPE is a remaining cost allowance, not a synthesized-circuit certificate.
use super::{Active, Ctx, Evidence, I, Result, finite, preparation};
use crate::encoding::{
    Inputs, TensorHypercontraction,
    allocation::{Counts, Outcome},
    thc::preparation::{self as point, Layout},
    uniform,
};
use qemicore_common::{QError, units::Energy};

pub mod family;

/// Original-source enclosure and exhaustive width-selection convention.
pub const METHOD: &str = "enclosed-thc-width-allocation/1";

/// Inclusive widths and a nonoverlapping prior allowance in the target frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Total allowance for the named finite-input model and QPE precision.
    pub target: Energy,
    /// Earlier errors only: excludes fitting, coefficients, angles, preparation
    /// and restoration discrepancies already included by the operator comparison.
    /// The caller establishes this bound's validity in the target frame.
    pub prior_bound: Energy,
    /// Ordered comparator widths, 1..64.
    pub coefficient_bits: [u32; 2],
    /// Ordered orbital widths, 3..64.
    pub rotation_bits: [u32; 2],
    /// Ordered padded-register preparation widths, 3..64.
    pub preparation_bits: [u32; 2],
}

/// One exact-control candidate; no overlapping legacy terms are added.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    /// Original-source finite-operator and actual preparation evidence.
    pub evidence: preparation::Evidence,
    /// Outward sum of prior and complete operator discrepancy.
    pub non_qpe_bound: Energy,
    /// Downward-rounded positive target remainder, if representable.
    pub qpe_precision: Option<Energy>,
    /// Actual native counts at that remainder, exhaustion or cost overflow.
    pub outcome: Outcome,
}

/// Complete coefficient-major, orbital-major, preparation-major history.
/// Storage remains charged until this value is dropped.
#[derive(Debug)]
pub struct Selection {
    settings: Settings,
    candidates: Vec<Candidate>,
    selected: Option<usize>,
    _storage: Ctx,
}
impl Selection {
    /// Exact declared search controls.
    pub fn settings(&self) -> Settings {
        self.settings
    }
    /// Every candidate, including unsuccessful ones; never a truncated prefix.
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }
    /// Minimum (Toffolis, qubits, steps, coefficient, orbital, preparation bits).
    /// None means no declared candidate has a representable feasible cost.
    pub fn selected(&self) -> Option<usize> {
        self.selected
    }
}

/// Peak bytes beyond caller-owned sources, fit/view and scalar inputs.
/// # Errors
/// Refuses invalid native dimensions, windows/allowances or size overflow.
pub fn workspace_bytes(n: usize, rank: usize, factors: usize, s: Settings) -> Result<u64> {
    let scratch = super::workspace_bytes(n, rank, factors)?.max(preparation::workspace_bytes()?);
    history_bytes(s)?
        .checked_add(scratch)
        .filter(|&b| isize::try_from(b).is_ok())
        .ok_or_else(|| invalid("workspace exceeds address space"))
}

/// Select widths for one actual retained fit at unchanged supplied restoration.
/// Original reference factors, not their rounded fit, define the comparison.
/// QPE-independent native control generation uses a fixed maximum cost precision;
/// candidate counts are then recomputed at the actual remaining allowance.
/// # Errors
/// Refuses invalid science/controls, arithmetic, memory or cancellation. A native
/// cost overflow is retained as an unsuccessful candidate, never a false success.
pub fn run(
    ctx: &Ctx,
    reference: Active<'_>,
    fit: &crate::thc::Factorization<'_>,
    restored_total: f64,
    common_scalar: f64,
    settings: Settings,
) -> Result<Selection> {
    search(
        ctx,
        reference,
        fit.leaves().cols(),
        settings,
        |work, widths| super::run(work, reference, fit, restored_total, common_scalar, widths),
    )
}

/// The same complete search on an actual transported view, retaining zero leaves.
/// No source-coordinate fit bound is silently transferred to this target frame.
/// # Errors
/// Same as [`run`]; physical orthonormality is a caller obligation.
pub fn run_transformed(
    ctx: &Ctx,
    reference: Active<'_>,
    fit: &crate::thc::transport::Transformed<'_, '_>,
    restored_total: f64,
    common_scalar: f64,
    settings: Settings,
) -> Result<Selection> {
    search(
        ctx,
        reference,
        fit.leaves().cols(),
        settings,
        |work, widths| {
            super::run_transformed(work, reference, fit, restored_total, common_scalar, widths)
        },
    )
}

fn search(
    ctx: &Ctx,
    reference: Active<'_>,
    rank: usize,
    s: Settings,
    analyze: impl Fn(&Ctx, super::Settings) -> Result<Evidence>,
) -> Result<Selection> {
    finite::stage(ctx, "thc_enclosed_allocation_validate")?;
    let n = reference.one_body.rows();
    ctx.memory()
        .check(workspace_bytes(n, rank, reference.factors.len(), s)?)?;
    let storage = ctx.reserve_memory(history_bytes(s)?)?;
    let layout = Layout::new(n, rank)?;
    let mut candidates = Vec::with_capacity(count(s)?);
    let mut selected = None;
    let mut lambda = None;
    for cb in s.coefficient_bits[0]..=s.coefficient_bits[1] {
        for rb in s.rotation_bits[0]..=s.rotation_bits[1] {
            finite::stage(ctx, "thc_enclosed_allocation_operator")?;
            let base = analyze(
                ctx,
                super::Settings {
                    coefficient_bits: cb,
                    rotation_bits: rb,
                    qpe_precision_ha: f64::MAX,
                },
            )?;
            if lambda.is_some_and(|v| v != base.lambda_ha().to_bits()) {
                return Err(invalid("width-dependent normalization"));
            }
            lambda = Some(base.lambda_ha().to_bits());
            for pb in s.preparation_bits[0]..=s.preparation_bits[1] {
                finite::stage(ctx, "thc_enclosed_allocation_preparation")?;
                let p = uniform::prepare(ctx, layout.entries() as u64, layout.index_bits(), pb)?;
                let evidence = preparation::run(
                    ctx,
                    &base,
                    super::super::uniform::Control::from_prepared(&p),
                )?;
                let candidate = evaluate(s, evidence)?;
                if let Some(key) = cost_key(&candidate)
                    && selected.is_none_or(|i| cost_key(&candidates[i]).is_none_or(|old| key < old))
                {
                    selected = Some(candidates.len());
                }
                candidates.push(candidate);
                finite::stage(ctx, "thc_enclosed_allocation_candidate")?;
            }
        }
    }
    finite::stage(ctx, "thc_enclosed_allocation_publish")?;
    Ok(Selection {
        settings: s,
        candidates,
        selected,
        _storage: storage,
    })
}

fn evaluate(s: Settings, evidence: preparation::Evidence) -> Result<Candidate> {
    let used = I::point(s.prior_bound.as_hartree())
        .plus(I::point(evidence.operator_norm_upper_ha()))?
        .hi;
    // Nearest-even subtraction followed by next_down is <= the exact positive
    // difference. Thus used + qpe <= target in real arithmetic, including cases
    // where an ordinary rounded subtraction would spend more than the target.
    let target = s.target.as_hartree();
    let remaining = if used < target {
        (target - used).next_down()
    } else {
        0.
    };
    let qpe_precision = (remaining > 0.).then_some(Energy::hartree(remaining));
    let base = evidence.reference();
    let widths = base.settings();
    let outcome = if let Some(qpe) = qpe_precision {
        counts(point::cost(
            TensorHypercontraction {
                rank: base.leaves(),
                rotation_bits: widths.rotation_bits,
            },
            &Inputs {
                spin_orbitals: 2 * base.orbitals(),
                lambda: base.lambda_ha(),
                precision: qpe.as_hartree(),
                coefficient_bits: widths.coefficient_bits,
            },
            evidence.preparation().control().angle_bits,
        ))?
    } else {
        Outcome::AllowanceExhausted
    };
    Ok(Candidate {
        evidence,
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

fn cost_key(c: &Candidate) -> Option<(u64, u64, u64, u32, u32, u32)> {
    let widths = c.evidence.reference().settings();
    match c.outcome {
        Outcome::Feasible(v) => Some((
            v.toffolis,
            v.logical_qubits,
            v.steps,
            widths.coefficient_bits,
            widths.rotation_bits,
            c.evidence.preparation().control().angle_bits,
        )),
        _ => None,
    }
}

fn count(s: Settings) -> Result<usize> {
    if !s.target.as_hartree().is_finite()
        || s.target.as_hartree() <= 0.
        || !s.prior_bound.as_hartree().is_finite()
        || s.prior_bound.as_hartree() < 0.
        || !valid_window(s.coefficient_bits, 1)
        || !valid_window(s.rotation_bits, 3)
        || !valid_window(s.preparation_bits, 3)
    {
        return Err(invalid(
            "require positive finite target, nonnegative finite nonoverlapping prior bound and ordered coefficient 1..64/orbital/preparation 3..64 windows",
        ));
    }
    Ok([s.coefficient_bits, s.rotation_bits, s.preparation_bits]
        .iter()
        .map(|[a, b]| (b - a + 1) as usize)
        .product())
}
fn valid_window([a, b]: [u32; 2], min: u32) -> bool {
    min <= a && a <= b && b <= 64
}
fn history_bytes(s: Settings) -> Result<u64> {
    Ok(count(s)? as u64 * std::mem::size_of::<Candidate>() as u64 + 4096)
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.thc.enclosed_allocation".into(),
        message: message.into(),
    }
}
