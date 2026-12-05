//! The accuracy contract's learned Δ-rung.
//!
//! # What the contract consults
//!
//! A learned rung ([`qemicore_uq::learned`]) is a cheap ladder level `L`
//! plus a regression `Δ(x)` of the difference to a dearer level `H` on a
//! descriptor `x` of the geometry. To the contract it is one more candidate
//! level: it costs what `L` costs, and its expected error against the truth
//! is `H`'s expected error plus the rung's calibrated half-width at this
//! geometry, summed, the conservative reading the contract already uses to
//! compose a rung's band with its reference's error. So the rung is chosen
//! exactly when
//!
//! 1. the geometry is inside the envelope the held-out records define, and
//!    contains no element the training records did not (the model is
//!    consulted at the input geometry, before anything runs);
//! 2. the descriptor-space exchangeability test does not reject it: the
//!    query is not farther from every held-out record than the held-out
//!    records are from each other at the test's level, which would make the
//!    interval a statement about other configurations
//!    ([`qemicore_uq::learned::exchange`]);
//! 3. its calibrated half-width is at most the **allowance**, the target
//!    less `H`'s own expected error ([`super::effective_error_for`] for the
//!    job's spin class), which is the predicate
//!    [`LearnedRung::decide`] evaluates with that allowance as its target;
//!
//! The first three are [`Decision::ruling`], which this module acts on:
//! the decision's `verdict` alone omits the second.
//! 4. `L` can run this job within the budget; and
//! 5. it is cheaper than the level the ordinary ladder would choose, or the
//!    ordinary ladder has nothing that meets the target within the budget.
//!
//! # The never-worse rule
//!
//! In every other case the rung is **dropped** and the job is the plain
//! target job: the ladder chooses as if no rung had been named, the energy
//! is that level's bit for bit, and the run id is the plain job's, because
//! the job's identity does not carry a model that changed nothing. A dropped
//! prediction therefore cannot lower the accuracy the contract reports and
//! cannot replace a level the ladder would have computed. The record of the
//! consultation ([`LearnedRungInfo`]) says which case it was and why, with
//! the envelope statistic and its threshold, or the half-width and the
//! allowance it exceeded, and always both exchangeability p-values with the
//! levels they are held to.
//!
//! What the rung cannot be is better than `H`: its claim is `H`'s plus its
//! own interval, never less. Nor is its interval the model's variance: it is
//! the split-conformal quantile of held-out residuals, with marginal coverage
//! that holds only if the job is exchangeable with those records, which
//! nothing here establishes.

use qemicore_common::schema::result::{LearnedExchangeability, LearnedRungInfo};
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use qemicore_uq::Calibration;
use qemicore_uq::learned::LearnedRung;
use qemicore_uq::learned::exchange::Exchangeability;
use qemicore_uq::learned::rung::{Correction, Decision, DropReason, Query, Ruling, Verdict};

use super::{LADDER, Rung, Selection, SpinClass, effective_error_for};

/// A learned rung with the two ladder levels it joins.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// The model.
    pub rung: LearnedRung,
    /// The ladder level it corrects: what runs when it is chosen.
    pub low: Rung,
    /// The ladder level it corrects towards.
    pub high: Rung,
}

/// The ladder rung a level string names, spelled as calibration keys are
/// (`RHF/cc-pVDZ`, `MP2/cc-pVDZ`, `B3LYP/6-31G*`).
#[must_use]
pub fn ladder_level(level: &str) -> Option<Rung> {
    // Not the composite: its key is its coupled-cluster part's
    // (`CCSD(T)/cc-pVDZ`), and a rung trained on that plain level would be
    // given the composite's error.
    LADDER
        .iter()
        .filter(|rung| !super::is_composite(rung))
        .find(|rung| key(rung) == level.trim())
        .copied()
}

/// A rung's calibration key, the spelling a learned rung's domain uses.
#[must_use]
pub fn key(rung: &Rung) -> String {
    Calibration::key(rung.model_method(), rung.basis)
}

impl Candidate {
    /// Bind a loaded rung to the ladder: its domain's two levels must each
    /// be a rung of [`LADDER`], and differ.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] under `task.learned.rung` naming the level
    /// that is not a ladder rung, with the rungs that are.
    pub fn new(rung: LearnedRung) -> Result<Self> {
        let domain = &rung.model().domain;
        let find = |level: &str, side: &str| {
            ladder_level(level).ok_or_else(|| QError::InvalidInput {
                field: "task.learned.rung".into(),
                message: format!(
                    "the rung's {side} level {level:?} is not a level of the accuracy \
                     contract's ladder, so the contract has no expected error to compose its \
                     interval with; the ladder's levels are {}",
                    LADDER.iter().map(key).collect::<Vec<_>>().join(", ")
                ),
            })
        };
        let low = find(&domain.low_level, "low")?;
        let high = find(&domain.high_level, "high")?;
        if low == high {
            return Err(QError::InvalidInput {
                field: "task.learned.rung".into(),
                message: format!(
                    "the rung corrects {} towards itself; a learned rung joins two different \
                     levels",
                    key(&low)
                ),
            });
        }
        Ok(Self { rung, low, high })
    }

    /// The first eight characters of the model's content hash, for prose.
    #[must_use]
    pub fn short_hash(&self) -> &str {
        &self.rung.hash()[..8]
    }
}

/// Why the contract did or did not choose the rung.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// Chosen: the low level runs and the correction is added.
    Chosen,
    /// Outside the envelope the held-out records define.
    OutOfDistribution,
    /// The molecule contains an element no training record contained.
    UnseenElement,
    /// The molecule has more atoms than the descriptor has entries.
    OutsideDescriptor,
    /// Inside the envelope, but the descriptor-space exchangeability test
    /// declares the query not exchangeable with the held-out records.
    NotExchangeable,
    /// Inside the envelope, with a half-width over the allowance.
    IntervalExceedsTarget,
    /// The high level's own expected error already reaches the target, so
    /// no interval could leave it met.
    HighLevelMissesTarget,
    /// The low level cannot run this job (its cost model has no time for it).
    LowLevelUnavailable,
    /// The ordinary ladder's own choice costs no more.
    NotCheaper,
    /// The low level is predicted to take longer than the budget.
    OverBudget,
    /// Chosen, run, and its own error terms then pushed it past the target.
    MissedAfterRun,
}

impl Outcome {
    /// The stable word a result records.
    #[must_use]
    pub const fn word(self) -> &'static str {
        match self {
            Self::Chosen => "chosen",
            Self::OutOfDistribution => "out_of_distribution",
            Self::UnseenElement => "unseen_element",
            Self::OutsideDescriptor => "outside_descriptor",
            Self::NotExchangeable => "not_exchangeable",
            Self::IntervalExceedsTarget => "interval_exceeds_target",
            Self::HighLevelMissesTarget => "high_level_misses_target",
            Self::LowLevelUnavailable => "low_level_unavailable",
            Self::NotCheaper => "not_cheaper",
            Self::OverBudget => "over_budget",
            Self::MissedAfterRun => "missed_after_run",
        }
    }

    /// Whether the model itself declined to answer (an envelope,
    /// descriptor or exchangeability drop), as against a rung that answered
    /// and was not needed.
    #[must_use]
    pub const fn is_out_of_distribution(self) -> bool {
        matches!(
            self,
            Self::OutOfDistribution
                | Self::UnseenElement
                | Self::OutsideDescriptor
                | Self::NotExchangeable
        )
    }

    /// The outcome of a ruling that does not use the rung, with its reason
    /// in a sentence; `None` for [`Ruling::Use`]. `high` names the level the
    /// rung corrects towards, and `high_error` is its expected error.
    #[must_use]
    pub fn of_ruling(ruling: &Ruling, high: &str, high_error: f64) -> Option<(Self, String)> {
        Some(match *ruling {
            Ruling::Use(_) => return None,
            Ruling::Dropped(DropReason::OutOfDistribution {
                statistic,
                threshold,
            }) => (
                Self::OutOfDistribution,
                format!(
                    "out of distribution: the unexplained-variance fraction at this geometry \
                     is {statistic:.3e}, over the threshold {threshold:.3e} the held-out \
                     records set, so the rung gives no interval and the ladder runs"
                ),
            ),
            Ruling::Dropped(DropReason::UnseenElement { atomic_number }) => (
                Self::UnseenElement,
                format!(
                    "out of distribution: the molecule contains element Z = {atomic_number}, \
                     which no training record contained, so the rung gives no interval and \
                     the ladder runs"
                ),
            ),
            Ruling::NotExchangeable {
                p_value,
                level,
                nearest_distance,
            } => (
                Self::NotExchangeable,
                format!(
                    "inside the envelope, but not exchangeable with the held-out records: \
                     the nearest held-out descriptor is {nearest_distance:.3e} away, and the \
                     full-conformal nearest-neighbour p-value {p_value:.3} is at or below the \
                     level {level:.3}, so the interval would describe other configurations \
                     and the ladder runs"
                ),
            ),
            Ruling::Dropped(DropReason::IntervalExceedsTarget { half_width, target }) => (
                Self::IntervalExceedsTarget,
                format!(
                    "inside the envelope, but its calibrated half-width {half_width:.3e} Ha \
                     exceeds the {target:.3e} Ha the target leaves once {high}'s own expected \
                     {:.2} kcal/mol is taken from it",
                    kcal(high_error)
                ),
            ),
        })
    }
}

/// What the ordinary ladder chose for the job, or why it chose nothing.
#[derive(Debug, Clone, Copy)]
pub enum Ordinary<'a> {
    /// The level the ladder chose.
    Chosen(&'a Selection),
    /// The ladder found no level meeting the target within the budget.
    Unreachable,
}

/// The job-side inputs of one consultation.
#[derive(Debug, Clone, Copy)]
pub struct Request<'a> {
    /// The descriptor of the input geometry; `None` when the molecule has
    /// more atoms than the descriptor has entries.
    pub features: Option<&'a [f64]>,
    /// The atomic numbers present, ascending.
    pub elements: &'a [u8],
    /// The job's spin class, which keys the high level's expected error.
    pub class: Option<SpinClass>,
    /// The target, in Hartree.
    pub target: f64,
    /// The compute ceiling, in seconds.
    pub budget: Option<f64>,
}

/// The result of consulting a rung.
#[derive(Debug, Clone)]
pub struct Consultation {
    /// Chosen, or why not.
    pub outcome: Outcome,
    /// The model's recorded decision, when it was queried.
    pub decision: Option<Decision>,
    /// The correction and its interval, when the geometry was inside the
    /// envelope (whether or not the rung was then chosen).
    pub correction: Option<Correction>,
    /// The high level's expected error for this job, in Hartree.
    pub high_error: f64,
    /// The target less that, in Hartree: what is left for the interval.
    pub allowance: f64,
    /// The cost model's prediction for the low level, in seconds.
    pub low_seconds: f64,
    /// The outcome in a sentence with its numbers.
    pub reason: String,
}

fn kcal(hartree: f64) -> f64 {
    Energy::hartree(hartree).as_kcal_per_mol()
}

/// Consult a learned rung for one job: evaluate the eligibility predicate
/// at the input geometry, and choose the rung or say why not.
///
/// `predict` is the contract's cost model for this job
/// (`crate::settings::rung_predictor`).
///
/// # Errors
/// [`QError::InvalidInput`] for a descriptor of the wrong length or a
/// non-finite entry, which mean the caller computed another descriptor than
/// the rung's; nothing about the job's chemistry is an error here.
#[allow(
    clippy::too_many_lines,
    reason = "one branch per outcome, in the order the predicate is evaluated"
)]
pub fn consult(
    candidate: &Candidate,
    request: &Request<'_>,
    ordinary: Ordinary<'_>,
    predict: &dyn Fn(&Rung) -> f64,
) -> Result<Consultation> {
    let (low, high) = (key(&candidate.low), key(&candidate.high));
    let high_error = effective_error_for(&candidate.high, request.class);
    let allowance = request.target - high_error;
    let low_seconds = predict(&candidate.low);
    let mut consultation = Consultation {
        outcome: Outcome::Chosen,
        decision: None,
        correction: None,
        high_error,
        allowance,
        low_seconds,
        reason: String::new(),
    };
    let Some(features) = request.features else {
        consultation.outcome = Outcome::OutsideDescriptor;
        consultation.reason = format!(
            "the molecule has more atoms than the rung's descriptor ({}) has entries, so it \
             is outside anything the rung was trained on",
            candidate.rung.model().descriptor
        );
        return Ok(consultation);
    };
    let usable = allowance.is_finite() && allowance > 0.0;
    let decision = candidate.rung.decide(&Query {
        features,
        elements: Some(request.elements),
        target: usable.then_some(allowance),
    })?;
    let ruling = decision.ruling();
    consultation.decision = Some(decision);
    let correction = match Outcome::of_ruling(&ruling, &high, high_error) {
        None => *ruling.correction().ok_or_else(|| QError::Internal {
            location: "contract::learned::consult".into(),
            message: "a ruling that uses the rung carries its correction".into(),
        })?,
        Some((outcome, reason)) => {
            consultation.outcome = outcome;
            consultation.reason = reason;
            if outcome == Outcome::IntervalExceedsTarget {
                consultation.correction = candidate.rung.predict(features)?.correction().copied();
            }
            return Ok(consultation);
        }
    };
    consultation.correction = Some(correction);
    if !usable {
        consultation.outcome = Outcome::HighLevelMissesTarget;
        consultation.reason = format!(
            "inside the envelope, but {high} is itself expected to miss the target \
             ({:.2} kcal/mol against {:.2}), and the rung can be no better than the level it \
             was fitted to",
            kcal(high_error),
            kcal(request.target)
        );
        return Ok(consultation);
    }
    if !(low_seconds.is_finite() && low_seconds >= 0.0) {
        consultation.outcome = Outcome::LowLevelUnavailable;
        consultation.reason = format!(
            "eligible, but {low} cannot run this job (the contract's cost model has no time \
             for it: a restricted level for an open-shell job, or a basis that cannot be \
             built)"
        );
        return Ok(consultation);
    }
    if let Some(budget) = request.budget
        && low_seconds > budget
    {
        consultation.outcome = Outcome::OverBudget;
        consultation.reason = format!(
            "eligible, but {low} is predicted to take {low_seconds:.1} s, over the \
             {budget:.0} s budget"
        );
        return Ok(consultation);
    }
    let claim = high_error + correction.half_width;
    match ordinary {
        Ordinary::Chosen(selection) => {
            let cheaper = low_seconds
                .total_cmp(&selection.predicted_seconds)
                .then(candidate.low.cost.cmp(&selection.rung.cost))
                .is_lt();
            if !cheaper {
                consultation.outcome = Outcome::NotCheaper;
                consultation.reason = format!(
                    "eligible, but the ladder's own choice {} is predicted to cost no more \
                     ({:.3e} s against {low_seconds:.3e} s for {low}), so it runs",
                    key(&selection.rung),
                    selection.predicted_seconds
                );
                return Ok(consultation);
            }
            consultation.reason = format!(
                "inside the envelope (unexplained-variance fraction {:.3e}, threshold {:.3e}); \
                 {low} plus the learned correction claims {high}'s expected {:.2} kcal/mol \
                 plus a calibrated half-width of {:.3e} Ha at {:.0}% nominal coverage, \
                 {:.2} kcal/mol in all against the target {:.2}, and is predicted to cost \
                 {low_seconds:.3e} s against {:.3e} s for the ladder's own choice {}",
                correction.statistic,
                candidate.rung.model().calibration.threshold,
                kcal(high_error),
                correction.half_width,
                100.0 * correction.coverage,
                kcal(claim),
                kcal(request.target),
                selection.predicted_seconds,
                key(&selection.rung),
            );
        }
        Ordinary::Unreachable => {
            consultation.reason = format!(
                "inside the envelope (unexplained-variance fraction {:.3e}, threshold {:.3e}); \
                 {low} plus the learned correction claims {:.2} kcal/mol against the target \
                 {:.2}, and no level of the ordinary ladder meets the target within the budget",
                correction.statistic,
                candidate.rung.model().calibration.threshold,
                kcal(claim),
                kcal(request.target),
            );
        }
    }
    Ok(consultation)
}

impl Consultation {
    /// The record a result or plan carries.
    #[must_use]
    pub fn info(&self, candidate: &Candidate) -> LearnedRungInfo {
        let model = candidate.rung.model();
        let (statistic, threshold) = match self.decision.as_ref().map(|d| d.verdict) {
            Some(Verdict::Dropped(DropReason::OutOfDistribution {
                statistic,
                threshold,
            })) => (Some(statistic), Some(threshold)),
            _ => (
                self.correction.map(|c| c.statistic),
                self.decision.as_ref().map(|_| model.calibration.threshold),
            ),
        };
        LearnedRungInfo {
            model_hash: candidate.rung.hash().to_owned(),
            implementation: model.implementation.clone(),
            descriptor: model.descriptor.to_string(),
            input_hash: self
                .decision
                .as_ref()
                .map_or_else(String::new, |d| d.input_hash.clone()),
            low_level: key(&candidate.low),
            high_level: key(&candidate.high),
            chosen: self.outcome == Outcome::Chosen,
            outcome: self.outcome.word().to_owned(),
            reason: self.reason.clone(),
            statistic,
            threshold,
            allowance: self.allowance.is_finite().then_some(self.allowance),
            correction: self.correction.map(|c| c.correction),
            half_width: self.correction.map(|c| c.half_width),
            coverage: self.correction.map(|c| c.coverage),
            predicted_seconds: self.low_seconds.is_finite().then_some(self.low_seconds),
            exchangeability: self
                .decision
                .as_ref()
                .map(|decision| exchangeability(&decision.exchangeability)),
        }
    }

    /// The contract's claim for the chosen rung before a run's own terms
    /// are known: the high level's expected error plus the half-width.
    #[must_use]
    pub fn claim(&self) -> Option<f64> {
        self.correction.map(|c| self.high_error + c.half_width)
    }
}

/// The exchangeability tests as a result records them.
#[must_use]
pub fn exchangeability(report: &Exchangeability) -> LearnedExchangeability {
    LearnedExchangeability {
        envelope_p_value: report.envelope_p_value,
        envelope_level: report.envelope_level,
        descriptor_p_value: report.descriptor_p_value,
        descriptor_level: report.descriptor_level,
        nearest_distance: report.nearest_distance,
        exchangeable: report.exchangeable,
    }
}

#[cfg(test)]
mod tests;
