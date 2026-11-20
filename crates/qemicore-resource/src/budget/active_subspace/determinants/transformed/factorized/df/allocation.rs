//! Complete source-enclosed DF families; public-job authentication is separate.
use super::super::{endpoints, finite, residual};
use super::{Active, Ctx, Evidence, Matrix, Result, Settings as OperatorSettings};
use crate::encoding::{self, BlockEncoding, DoubleFactorization, DoubleFactorized, Inputs};
use qemicore_common::{QError, units::Energy};

mod controls;
mod preparation;
pub use crate::encoding::df_allocation::{Counts, Outcome};
use encoding::uniform_encoding::AngleBits;
pub use preparation::Preparation;

/// Original-source exhaustive threshold/width search convention.
pub const METHOD: &str = "enclosed-df-family-allocation/1";

/// Optional inclusive integer-angle preparation windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreparationWindow {
    /// Root angle widths in 3..64.
    pub root_bits: [u32; 2],
    /// Shared conditional angle widths in 3..64; registers remain branch-specific.
    pub conditional_bits: [u32; 2],
}

/// Declared family, not a claim of global factorization or physical optimality.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// Positive named allowance in Hartree, including remaining QPE precision.
    pub target: Energy,
    /// Nonnegative prior excluding every discrepancy compared by this search.
    /// The caller establishes its validity in the same target frame.
    pub prior_bound: Energy,
    /// Strictly increasing nonempty nonnegative C41 thresholds, never reordered.
    pub thresholds: Vec<Energy>,
    /// Inclusive comparator widths, 1..64.
    pub coefficient_bits: [u32; 2],
    /// Inclusive actual integer-turn orbital widths, 3..64, not cost-only.
    pub rotation_bits: [u32; 2],
    /// None holds uniform preparation ideal, not implicitly finite or certified.
    pub preparation: Option<PreparationWindow>,
}

/// One actual candidate. Absent evidence means unsupported, never zero error.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    /// Position in the declared threshold family.
    pub threshold_index: usize,
    /// Actual threshold, coefficient and orbital widths.
    pub settings: OperatorSettings,
    /// Retained nonempty factors.
    pub rank: usize,
    /// Retained eigenvalues across factors.
    pub eigenvectors: usize,
    /// Actual restoration from the native retained spectra and separate scalars.
    pub restored_total_ha: f64,
    /// Declared preparation widths, also retained for unsupported candidates.
    pub preparation_bits: Option<AngleBits>,
    /// Original-source DF evidence, including truncation and restoration once.
    pub evidence: Option<Evidence>,
    /// Additional uniform-only evidence at unchanged aliases/lambda/restoration.
    pub preparation: Option<Preparation>,
    /// Outward prior + DF + optional uniform-only error, in that order.
    pub non_qpe_bound: Option<Energy>,
    /// Downward-rounded positive target remainder, if representable.
    pub qpe_precision: Option<Energy>,
    /// Feasible counts, exhaustion, unavailable cost or no retained factors.
    pub outcome: Outcome,
}

/// Complete threshold/coefficient/orbital/root/conditional-major history.
/// The history and copied settings remain admitted until this owner is dropped.
#[derive(Debug)]
pub struct Selection {
    settings: Settings,
    candidates: Vec<Candidate>,
    selected: Option<usize>,
    _storage: Ctx,
}
impl Selection {
    /// Exact declared family and supplied prior.
    pub fn settings(&self) -> &Settings {
        &self.settings
    }
    /// All outcomes; an unsuccessful search still returns its complete history.
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }
    /// Minimum (Toffolis, qubits, steps, rank, eigenvalues, threshold index,
    /// coefficient, orbital, root, conditional bits), or no feasible candidate.
    pub fn selected(&self) -> Option<usize> {
        self.selected
    }
}

/// Peak beyond borrowed inputs: complete retained history plus sequential scratch.
/// # Errors
/// Refuses dimensions outside 2..8 or 1..1024 original factors, invalid controls
/// and checked history/address-space overflow before any large allocation.
pub fn workspace_bytes(n: usize, factors: usize, s: &Settings) -> Result<u64> {
    if !(2..=8).contains(&n) || !(1..=1024).contains(&factors) {
        return Err(invalid(
            "require 2..8 orbitals and 1..1024 original factors",
        ));
    }
    controls::history_bytes(factors, s)?
        .checked_add(scratch_bytes(n, factors, s)?)
        .filter(|&b| isize::try_from(b).is_ok())
        .ok_or_else(|| invalid("workspace exceeds address space"))
}

fn scratch_bytes(n: usize, factors: usize, s: &Settings) -> Result<u64> {
    // One retained spectral family coexists with the source-comparison replay.
    let base = 2 * super::workspace_bytes(n, factors)? + 4096;
    if s.preparation.is_some() {
        Ok(base + preparation::workspace_bytes(n, factors)?)
    } else {
        Ok(base)
    }
}

/// Exhaust the declared DF family against original h/factors and separate scalars.
/// T-prime remains fixed; each threshold has its actual native scalar restoration.
/// No point truncation/precision bound is added to the original-source enclosure.
/// Empty retained spectra are explicit unsupported cost outcomes, not successes.
/// This native API does not authenticate a molecular job, a caller's prior bound,
/// compiled synthesis, catalytic states, QPE validity or physical input accuracy.
/// # Errors
/// Refuses malformed/exactly asymmetric or nonfinite inputs, invalid controls,
/// source/control generation or bound overflow, memory exhaustion and cancellation
/// without partial publication. Numeric cost overflow is a candidate outcome.
pub fn run(
    ctx: &Ctx,
    reference: Active<'_>,
    corrected: &Matrix<f64>,
    common_scalar: f64,
    settings: &Settings,
) -> Result<Selection> {
    finite::stage(ctx, "df_enclosed_allocation_validate")?;
    let n = reference.one_body.rows();
    let factors = reference.factors.len();
    ctx.memory().check(workspace_bytes(n, factors, settings)?)?;
    let storage = ctx.reserve_memory(controls::history_bytes(factors, settings)?)?;
    let work = ctx.reserve_memory(scratch_bytes(n, factors, settings)?)?;
    endpoints::validate(&work, reference.one_body, reference.factors, n)?;
    endpoints::validate(&work, corrected, &[], n)?;
    if !reference.scalar_ha.is_finite() || !common_scalar.is_finite() {
        return Err(invalid("reference and common scalars must be finite"));
    }
    super::super::super::super::super::enclosure::check_environment()?;
    let mut candidates = Vec::with_capacity(controls::count(settings)?);
    let mut selected = None;
    for (index, threshold) in settings.thresholds.iter().enumerate() {
        finite::stage(&work, "df_enclosed_allocation_threshold")?;
        let spectral =
            DoubleFactorized::from_vectors(&work, reference.factors, threshold.as_hartree())?;
        let offset = encoding::energy_offsets(
            &work,
            corrected,
            reference.factors,
            spectral.summary(),
            Energy::hartree(common_scalar),
            Energy::hartree(reference.scalar_ha),
        )?[1]
            .total;
        search_threshold(
            &work,
            reference,
            corrected,
            common_scalar,
            settings,
            (index, &spectral, offset),
            &mut candidates,
            &mut selected,
        )?;
    }
    finite::stage(&work, "df_enclosed_allocation_publish")?;
    Ok(Selection {
        settings: settings.clone(),
        candidates,
        selected,
        _storage: storage,
    })
}

#[allow(clippy::too_many_arguments)]
fn search_threshold(
    ctx: &Ctx,
    reference: Active<'_>,
    corrected: &Matrix<f64>,
    common: f64,
    s: &Settings,
    current: (usize, &DoubleFactorized<'_>, f64),
    candidates: &mut Vec<Candidate>,
    selected: &mut Option<usize>,
) -> Result<()> {
    let (index, spectral, restored) = current;
    let summary = spectral.summary();
    for cb in s.coefficient_bits[0]..=s.coefficient_bits[1] {
        for rb in s.rotation_bits[0]..=s.rotation_bits[1] {
            let settings = OperatorSettings {
                coefficient_bits: cb,
                rotation_bits: rb,
                threshold: s.thresholds[index].as_hartree(),
            };
            finite::stage(ctx, "df_enclosed_allocation_operator")?;
            let base = if summary.rank == 0 {
                None
            } else {
                Some(super::run(
                    ctx, reference, corrected, restored, common, settings,
                )?)
            };
            for angles in controls::widths(s.preparation) {
                let preparation = match (base.as_ref(), angles) {
                    (Some(base), Some(angles)) => {
                        Some(preparation::analyze(ctx, corrected, summary, base, angles)?)
                    }
                    _ => None,
                };
                let mut c = Candidate {
                    threshold_index: index,
                    settings,
                    rank: summary.rank,
                    eigenvectors: summary.eigenvectors,
                    restored_total_ha: restored,
                    preparation_bits: angles,
                    evidence: base,
                    preparation,
                    non_qpe_bound: None,
                    qpe_precision: None,
                    outcome: Outcome::NoRetainedFactors,
                };
                evaluate(s, &mut c)?;
                if let Some(key) = cost_key(&c)
                    && selected.is_none_or(|i| cost_key(&candidates[i]).is_none_or(|old| key < old))
                {
                    *selected = Some(candidates.len());
                }
                candidates.push(c);
                finite::stage(ctx, "df_enclosed_allocation_candidate")?;
            }
        }
    }
    Ok(())
}

fn evaluate(s: &Settings, c: &mut Candidate) -> Result<()> {
    let Some(base) = c.evidence else {
        return Ok(());
    };
    if base.retained_factors() != c.rank || base.eigenvectors() != c.eigenvectors {
        return Err(invalid("retained spectral/source replay mismatch"));
    }
    let mut used = residual::compose_correction(
        base.operator_norm_upper_ha(),
        s.prior_bound.as_hartree(),
        s.prior_bound.as_hartree(),
    )?[0];
    if let Some(p) = &c.preparation {
        used = residual::compose_correction(p.operator_norm_upper_ha, used, used)?[0];
    }
    c.non_qpe_bound = Some(Energy::hartree(used));
    let remaining = if used < s.target.as_hartree() {
        (s.target.as_hartree() - used).next_down()
    } else {
        0.
    };
    if remaining <= 0. {
        c.outcome = Outcome::AllowanceExhausted;
        return Ok(());
    }
    c.qpe_precision = Some(Energy::hartree(remaining));
    let inputs = Inputs {
        spin_orbitals: 2 * base.orbitals(),
        lambda: base.lambda_ha(),
        coefficient_bits: c.settings.coefficient_bits,
        precision: remaining,
    };
    let encoding = DoubleFactorization {
        rank: c.rank,
        eigenvectors: c.eigenvectors,
        rotation_bits: c.settings.rotation_bits,
    };
    let cost = if let Some(angles) = c.preparation_bits {
        encoding::uniform_cost::double(encoding, &inputs, angles)
    } else {
        encoding.cost(&inputs)
    };
    c.outcome = match cost {
        Ok(v) => Outcome::Feasible(Counts {
            toffolis_per_step: v.toffolis_per_step,
            steps: v.steps,
            toffolis: v.toffolis,
            logical_qubits: v.logical_qubits,
            preparation_rotation_bits: v.rotation_bits,
        }),
        Err(QError::Numeric { .. }) => Outcome::CostUnavailable,
        Err(QError::InvalidInput { field, .. })
            if c.preparation_bits.is_some() && field == "encoding.uniform_cost" =>
        {
            Outcome::CostUnavailable
        }
        Err(e) => return Err(e),
    };
    Ok(())
}

type CostKey = (u64, u64, u64, usize, usize, usize, u32, u32, u32, u32);
fn cost_key(c: &Candidate) -> Option<CostKey> {
    match c.outcome {
        Outcome::Feasible(v) => Some((
            v.toffolis,
            v.logical_qubits,
            v.steps,
            c.rank,
            c.eigenvectors,
            c.threshold_index,
            c.settings.coefficient_bits,
            c.settings.rotation_bits,
            c.preparation_bits.map_or(0, |p| p.root),
            c.preparation_bits.map_or(0, |p| p.conditional),
        )),
        _ => None,
    }
}
fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.df.enclosed_allocation".into(),
        message: message.into(),
    }
}
