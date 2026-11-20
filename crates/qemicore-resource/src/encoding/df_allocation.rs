//! Joint DF truncation-threshold, coefficient-width and QPE allocation.
//!
//! Search every member of an explicit threshold/width family. Normal-ordered h,
//! T-prime and nuclear/core constants stay fixed. Each threshold uses the actual
//! reconstructed-factor replacement bound and fixed-T-prime one-body shift from
//! `budget::encoding_errors`, not the truncation threshold as an energy bound.
//! The same retained spectra feed coefficient preparation and logical costing.
//! QPE receives only the positive remainder after these terms and the caller's
//! inherited bound. Candidate ideal scalar offsets must be restored separately.
//!
//! Rotations remain ideal; their supplied width affects logical costs only.
//! Uniform preparation, synthesis, physical-model errors and outward-rounded
//! arithmetic are not certified. This is optimal only over the declared family
//! and existing cost model, not over all factorizations or complete circuits.

use qemicore_common::{QError, Result, ctx::Ctx, units::Energy};
use qemicore_tensor::{dense::Matrix, workspace::Reservation};

pub use super::allocation::Counts;
use super::{BlockEncoding, DoubleFactorization, Inputs, df_precision};

pub mod rotations;
pub mod uniform;

/// Version of the fixed-rotation threshold/width search.
pub const METHOD: &str = "native-df-joint-allocation/1";

/// Explicit search family; thresholds are strictly increasing and nonnegative.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Total allowance for the modeled terms, not total chemical uncertainty.
    pub target: Energy,
    /// Inherited bound, excluding every term recomputed by this search.
    pub fixed_bound: Energy,
    /// C41 eigenvalue-weight thresholds (factor eigenvalues have sqrt(Ha) units).
    pub thresholds: Vec<Energy>,
    /// Inclusive minimum shared root/conditional coefficient width, 1..=64.
    pub min_bits: u32,
    /// Inclusive maximum coefficient width, min_bits..=64.
    pub max_bits: u32,
    /// Fixed Givens width, 3..=64; no rotation-error bound is implied.
    pub rotation_bits: u32,
}

/// A failed candidate does not prevent examination of other family members.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// The cost model requires retained factors, even for a nonzero one-body term.
    NoRetainedFactors,
    /// Modeled non-QPE errors leave no positive phase allowance.
    AllowanceExhausted,
    /// The existing logical-cost model cannot represent this candidate's counts.
    CostUnavailable,
    /// All named terms fit and logical counts are representable.
    Feasible(Counts),
}

/// One candidate, in threshold-major then coefficient-width-major order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Index into the declared threshold family.
    pub threshold_index: usize,
    /// Actual threshold used for the retained spectral representation.
    pub threshold: Energy,
    /// Nonempty retained factor count.
    pub rank: usize,
    /// Total retained eigenvalue count.
    pub eigenvectors: usize,
    /// Shared coefficient keep-register width.
    pub coefficient_bits: u32,
    /// Normalization of the candidate; absent for an unsupported empty factor set.
    pub lambda: Option<Energy>,
    /// Actual reconstructed-factor replacement bound at fixed normal-ordered h.
    pub second_factorization_bound: Energy,
    /// Additional normal-ordering shift from keeping T-prime fixed.
    pub one_body_bound: Energy,
    /// Finite coefficient replacement bound; absent for empty factor sets.
    pub coefficient_bound: Option<Energy>,
    /// Fixed + second-factorization + one-body + coefficient terms, in that order.
    pub non_qpe_bound: Option<Energy>,
    /// Positive remaining QPE allowance, if available.
    pub qpe_precision: Option<Energy>,
    /// Feasibility and logical counts.
    pub outcome: Outcome,
}

/// Full search history, with large retained storage charged until drop.
#[derive(Debug)]
pub struct Selection<'a> {
    /// Exact controls used, including the fixed rotation width.
    pub settings: Settings,
    /// Every declared candidate, including unsupported or infeasible ones.
    pub candidates: Vec<Candidate>,
    /// Minimum (Toffolis, qubits, steps, rank, eigenvectors, threshold index, bits).
    /// None means no feasible representable candidate in this family.
    pub selected: Option<usize>,
    _storage: Reservation<'a>,
}

/// Conservative shape-only peak bytes, excluding caller-owned input matrices.
/// Numeric threshold validation occurs in `select`; planning inspects only shape.
///
/// # Errors
/// Refuses invalid scalar controls, empty shapes and checked-size overflow.
pub fn workspace_bytes(n: usize, factors: usize, settings: &Settings) -> Result<u64> {
    validate_controls(n, factors, settings)?;
    let dim = u64::try_from(n).map_err(|_| invalid("dimension overflow"))?;
    let labels = u64::try_from(factors).map_err(|_| invalid("factor count overflow"))?;
    // Covers streaming encoding_errors, one retained summary, reconstruction
    // and eigensolver temporaries; no all-rotation or four-index array is built.
    let representation = dim
        .checked_mul(dim)
        .and_then(|v| v.checked_mul(512))
        .and_then(|v| dim.checked_mul(512)?.checked_add(v))
        .and_then(|v| {
            dim.checked_mul(32)?
                .checked_add(512)?
                .checked_mul(labels)?
                .checked_add(v)
        })
        .ok_or_else(|| invalid("representation workspace overflow"))?;
    representation
        .checked_add(df_precision::workspace_bytes(n, factors)?)
        .and_then(|v| v.checked_add(history_bytes(settings).ok()?))
        .ok_or_else(|| invalid("allocation workspace overflow"))
}

/// Search a declared DF family without modifying the reference Hamiltonian.
///
/// h, T-prime and factors share an orthonormal spatial basis. Each selected
/// candidate needs its own ideal `energy_offsets` restoration; keeping the
/// reference candidate's offset would compare a different Hamiltonian.
///
/// # Errors
/// Refuses malformed/nonfinite matrices, unordered/invalid thresholds, invalid
/// controls, unrepresentable error arithmetic, exhausted memory or cancellation.
/// Count overflow is recorded per candidate; unrelated failures propagate.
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
    validate_thresholds(ctx, settings)?;
    let storage = Reservation::new(ctx, history_bytes(settings)?)?;
    // encoding_errors returns caller-owned spectra; this reservation remains
    // while coefficient analysis borrows them, after its internal scratch drops.
    let _summary = Reservation::new(ctx, summary_bytes(n, vectors.len())?)?;
    let count = usize::try_from(history_bytes(settings)? / 256)
        .map_err(|_| invalid("candidate count exceeds address space"))?;
    let mut candidates = Vec::with_capacity(count);
    let mut selected = None;
    for (threshold_index, &threshold) in settings.thresholds.iter().enumerate() {
        ctx.check_cancelled()?;
        let errors = crate::budget::encoding_errors(
            ctx,
            one_body,
            corrected,
            vectors,
            threshold.as_hartree(),
        )?;
        let nested = ctx.child("df-allocation-coefficients");
        for bits in settings.min_bits..=settings.max_bits {
            ctx.check_cancelled()?;
            let candidate = evaluate(&nested, corrected, &errors, settings, threshold_index, bits)?;
            if let Some(key) = cost_key(&candidate)
                && selected.is_none_or(|i| cost_key(&candidates[i]).is_none_or(|old| key < old))
            {
                selected = Some(candidates.len());
            }
            candidates.push(candidate);
            ctx.progress(
                None,
                candidate.non_qpe_bound.map(Energy::as_hartree),
                Some(candidates.len() as f64 / count as f64),
            );
            ctx.check_cancelled()?;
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
    errors: &crate::budget::EncodingErrors,
    settings: &Settings,
    threshold_index: usize,
    bits: u32,
) -> Result<Candidate> {
    let mut candidate = Candidate {
        threshold_index,
        threshold: settings.thresholds[threshold_index],
        rank: errors.double.rank,
        eigenvectors: errors.double.eigenvectors,
        coefficient_bits: bits,
        lambda: None,
        second_factorization_bound: Energy::hartree(errors.second_factorization.magnitude()),
        one_body_bound: Energy::hartree(errors.double_one_body.magnitude()),
        coefficient_bound: None,
        non_qpe_bound: None,
        qpe_precision: None,
        outcome: Outcome::NoRetainedFactors,
    };
    if candidate.rank == 0 {
        return Ok(candidate);
    }
    let analysis = df_precision::analyze(ctx, corrected, &errors.double, bits)?;
    let non_qpe = ((settings.fixed_bound.as_hartree()
        + candidate.second_factorization_bound.as_hartree())
        + candidate.one_body_bound.as_hartree())
        + analysis.bound.as_hartree();
    if !non_qpe.is_finite() {
        return Err(invalid("allocation bound overflow"));
    }
    candidate.lambda = Some(analysis.lambda);
    candidate.coefficient_bound = Some(analysis.bound);
    candidate.non_qpe_bound = Some(Energy::hartree(non_qpe));
    candidate.qpe_precision = remaining(settings.target.as_hartree(), non_qpe).map(Energy::hartree);
    candidate.outcome = if let Some(precision) = candidate.qpe_precision {
        cost(
            corrected.rows(),
            &candidate,
            settings.rotation_bits,
            precision,
        )?
    } else {
        Outcome::AllowanceExhausted
    };
    Ok(candidate)
}

fn remaining(target: f64, used: f64) -> Option<f64> {
    let mut value = target - used;
    // Keep the reported floating-point sum inside its allowance. This does not
    // turn the constituent ordinary-f64 bounds into outward-rounded enclosures.
    if value > 0.0 && used + value > target {
        value = f64::from_bits(value.to_bits() - 1);
    }
    (value > 0.0 && used + value <= target).then_some(value)
}

fn cost(n: usize, c: &Candidate, rotation_bits: u32, precision: Energy) -> Result<Outcome> {
    match (DoubleFactorization {
        rank: c.rank,
        eigenvectors: c.eigenvectors,
        rotation_bits,
    })
    .cost(&Inputs {
        spin_orbitals: 2 * n,
        lambda: c
            .lambda
            .expect("nonempty candidate has normalization")
            .as_hartree(),
        precision: precision.as_hartree(),
        coefficient_bits: c.coefficient_bits,
    }) {
        Ok(c) => Ok(Outcome::Feasible(Counts {
            toffolis_per_step: c.toffolis_per_step,
            steps: c.steps,
            toffolis: c.toffolis,
            logical_qubits: c.logical_qubits,
            preparation_rotation_bits: c.rotation_bits,
        })),
        Err(QError::Numeric { operation, .. }) if operation == "encoding cost" => {
            Ok(Outcome::CostUnavailable)
        }
        Err(error) => Err(error),
    }
}

fn cost_key(c: &Candidate) -> Option<(u64, u64, u64, usize, usize, usize, u32)> {
    match c.outcome {
        Outcome::Feasible(cost) => Some((
            cost.toffolis,
            cost.logical_qubits,
            cost.steps,
            c.rank,
            c.eigenvectors,
            c.threshold_index,
            c.coefficient_bits,
        )),
        _ => None,
    }
}

fn validate_controls(n: usize, factors: usize, s: &Settings) -> Result<()> {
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
        || !(3..=64).contains(&s.rotation_bits)
    {
        return Err(invalid(
            "require n>=2, nonempty factors/thresholds, positive finite target, nonnegative finite fixed bound, ordered 1..=64 coefficient widths and 3..=64 rotation bits",
        ));
    }
    Ok(())
}

fn validate_thresholds(ctx: &Ctx, s: &Settings) -> Result<()> {
    let mut previous = None;
    for &value in &s.thresholds {
        ctx.check_cancelled()?;
        let value = value.as_hartree();
        if !value.is_finite() || value < 0.0 || previous.is_some_and(|p| p >= value) {
            return Err(invalid(
                "thresholds must be finite, nonnegative and strictly increasing",
            ));
        }
        previous = Some(value);
    }
    Ok(())
}

fn history_bytes(s: &Settings) -> Result<u64> {
    u64::try_from(s.thresholds.len())
        .ok()
        .and_then(|v| v.checked_mul(u64::from(s.max_bits - s.min_bits + 1)))
        .and_then(|v| v.checked_mul(256))
        .ok_or_else(|| invalid("candidate history overflow"))
}

fn summary_bytes(n: usize, factors: usize) -> Result<u64> {
    u64::try_from(n)
        .ok()
        .and_then(|v| v.checked_mul(8)?.checked_add(128))
        .and_then(|v| v.checked_mul(u64::try_from(factors).ok()?))
        .ok_or_else(|| invalid("summary storage overflow"))
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "encoding.df_allocation".into(),
        message: message.into(),
    }
}
