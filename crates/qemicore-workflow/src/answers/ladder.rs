//! The accuracy contract climbed to an answer-unit target.
//!
//! [`qemicore_opt::answers::target`] turns `task.target` — a factor in `k` or
//! `K`, pKa units, millivolts — into a tolerance on the governing free
//! energy, exactly, by inverting the relation. This module sets that
//! tolerance against the contract's ladder ([`crate::contract::LADDER`]),
//! rung by rung, cheapest first, and keeps every rung.
//!
//! # The model of a rung
//!
//! A rung's figure ([`crate::contract::effective_error`]) is the contract's
//! expected error on a *relative* energy — a reaction energy, where common
//! errors cancel. The governing free energy of an answer is such a
//! difference, so a rung enters it as **one** method source of that size,
//! replacing the species' own method terms (every source of kind `method`
//! whose id does not start with [`REFERENCE_PREFIX`]: a cited reference
//! value is not the level's to improve). Every other source — numerical
//! terms, solvation terms, the proton's and the electrode's literature
//! ranges — is kept as it is, and the whole is composed by the budget's own
//! rule. A rung meets the target when that half-width is at most the
//! tolerance. Below every rung lies the **floor**: the other sources alone.
//!
//! # The verdict
//!
//! - `met`: the cheapest rung that meets the tolerance, by name;
//! - `not_met`: no rung does, with the term that stops the climb — the
//!   largest other source when the floor is already above the tolerance,
//!   the method error itself (and the best rung's figure) when it is not;
//! - `incomplete`: the budget names contributions nobody estimated, so no
//!   rung can be said to meet anything; the widths of the known terms are
//!   still reported.
//!
//! # What it does not do, and says so
//!
//! It does not re-run the species at the rung it names. Supplied species are
//! the caller's numbers; computed species run at the level they name. The
//! ladder's figures are measured on reaction energies and are not
//! calibrated for barriers or for free energies in solution; applying them
//! to `ΔG‡` or `ΔG°(aq)` is a planning figure, demoted to heuristic like
//! every contract term on a job.

use qemicore_common::schema::error_term::{Budget, ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::schema::result::{AnswerContract, AnswerContractRung};
use qemicore_uq::propagate::Propagated;

use crate::contract::{LADDER, effective_error};

/// The id prefix of an error source that is a cited reference value rather
/// than a level of theory's error.
pub const REFERENCE_PREFIX: &str = "reference:";

/// The larger side of a budget's total.
fn half_width(terms: Vec<ErrorTerm>, budget: &Propagated) -> f64 {
    let (minus, plus) = Budget {
        omitted: Vec::new(),
        terms,
        combination: budget.combination,
    }
    .total();
    minus.max(plus)
}

/// Every rung against `tolerance` on the governing free energy `energy`.
#[must_use]
pub fn climb(energy: &Propagated, tolerance: f64) -> AnswerContract {
    let is_method =
        |id: &str, kind: TermKind| kind == TermKind::Method && !id.starts_with(REFERENCE_PREFIX);
    let mut method_sources = Vec::new();
    let mut others: Vec<(String, ErrorTerm)> = Vec::new();
    for contribution in &energy.contributions {
        let source = &contribution.source;
        if is_method(&source.id, source.kind) {
            method_sources.push(source.id.clone());
        } else {
            others.push((source.id.clone(), source.as_error_term()));
        }
    }
    let other_terms = || others.iter().map(|(_, term)| term.clone());
    let floor = half_width(other_terms().collect(), energy);
    let incomplete = !energy.omitted.is_empty();
    // A rung with no figure when no job is in hand is listed and never
    // met. The coupled-cluster composite is one: its model is of
    // closed-shell molecules, and an answer's species carry no class here.
    let rungs: Vec<AnswerContractRung> = LADDER
        .iter()
        .map(|rung| {
            let method_error = effective_error(rung);
            let predicted = if method_error.is_finite() {
                half_width(
                    other_terms()
                        .chain(std::iter::once(ErrorTerm::symmetric(
                            TermKind::Method,
                            method_error,
                            ConfidenceBasis::Heuristic,
                        )))
                        .collect(),
                    energy,
                )
            } else {
                f64::NAN
            };
            AnswerContractRung {
                level: format!("{}/{}", rung.model_method(), rung.basis),
                // No figure is NaN, which is what JSON's null reads back as.
                method_error: if method_error.is_finite() {
                    method_error
                } else {
                    f64::NAN
                },
                predicted,
                met: !incomplete && predicted <= tolerance,
            }
        })
        .collect();
    let largest_other = others
        .iter()
        .max_by(|a, b| a.1.magnitude().total_cmp(&b.1.magnitude()))
        .map(|(id, _)| id.clone());
    let (verdict, level, dominant, statement) =
        decide(&rungs, floor, tolerance, &energy.omitted, largest_other);
    AnswerContract {
        tolerance,
        method_sources,
        floor,
        rungs,
        verdict: verdict.to_owned(),
        level,
        dominant,
        statement,
    }
}

/// The verdict on a climbed ladder, with the statement that gives it.
fn decide(
    rungs: &[AnswerContractRung],
    floor: f64,
    tolerance: f64,
    omitted: &[String],
    largest_other: Option<String>,
) -> (&'static str, Option<String>, Option<String>, String) {
    let incomplete = !omitted.is_empty();
    let chosen = rungs.iter().find(|rung| rung.met);
    let best = rungs
        .iter()
        .filter(|rung| rung.predicted.is_finite())
        .min_by(|a, b| a.predicted.total_cmp(&b.predicted));
    let not_recomputed = "nothing was recomputed: the species are evaluated at the level \
        they came from, and recomputing them at the named rung is the caller's next job. The \
        rung figures are the contract's expected errors on a relative energy, applied to this \
        free-energy difference as one heuristic method source";
    if incomplete {
        (
            "incomplete",
            None,
            None,
            format!(
                "incomplete: the budget names contributions nobody estimated ({}), so no rung \
                 can be said to meet a tolerance of {tolerance:.3e} Eh; the rung widths below \
                 are of the known terms only; {not_recomputed}",
                omitted.join("; ")
            ),
        )
    } else if let Some(rung) = chosen {
        (
            "met",
            Some(rung.level.clone()),
            None,
            format!(
                "met at {}: the cheapest rung whose method error, {:.3e} Eh, leaves a \
                 half-width of {:.3e} Eh within the tolerance of {tolerance:.3e} Eh; \
                 {not_recomputed}",
                rung.level, rung.method_error, rung.predicted
            ),
        )
    } else if floor > tolerance {
        let dominant = largest_other.unwrap_or_default();
        (
            "not_met",
            None,
            Some(dominant.clone()),
            format!(
                "not met: the sources no rung changes leave {floor:.3e} Eh, above the \
                 tolerance of {tolerance:.3e} Eh, before any method error; the largest is \
                 {dominant:?}, which must shrink first; {not_recomputed}"
            ),
        )
    } else {
        let best_text = best.map_or_else(
            || "no rung has a usable figure".to_owned(),
            |rung| {
                format!(
                    "the best rung, {}, gives {:.3e} Eh",
                    rung.level, rung.predicted
                )
            },
        );
        (
            "not_met",
            None,
            Some("method".to_owned()),
            format!(
                "not met: the dominant term is the method error — {best_text} against the \
                 tolerance of {tolerance:.3e} Eh, and no rung of this build's ladder claims \
                 less; {not_recomputed}"
            ),
        )
    }
}
