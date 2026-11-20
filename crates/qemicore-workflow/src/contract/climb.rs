//! Climbing the accuracy contract to a target on a relation between
//! species: the part a network and an answer job share.
//!
//! # The split rule
//!
//! A target on `K`, `k`, a pKa or a potential resolves to a tolerance `T` on
//! one governing free-energy difference `ΔG = Σ νᵢ Gᵢ`
//! ([`qemicore_opt::answers::target`]). The contract chooses levels for
//! single jobs, so `T` has to become one tolerance per species. The rule is
//! the **linear split over the coefficients' magnitudes**: every species of
//! the governing energy gets the same share
//!
//! ```text
//! t = T / Σ |νᵢ|
//! ```
//!
//! and its energy is re-run as a single point with `task.target = t`.
//!
//! Why this one: each species' error `eᵢ` enters `ΔG` multiplied by `νᵢ`,
//! and `|Σ νᵢ eᵢ| ≤ Σ |νᵢ| |eᵢ|` by the triangle inequality, so when every
//! single point keeps its own error — the contract's calibrated claim plus
//! the run's own terms, which the job-level contract escalates on until they
//! fit — within `t`, the sum is within `T` whatever the signs, with no
//! cancellation assumed between species. It is conservative: errors of one
//! level on similar molecules do cancel in part, and a quadrature reading
//! would allow `T / √(Σ νᵢ²)`. A rule that leaned on cancellation would
//! need a correlation between species' errors that nothing here measures.
//! It is also uniform: a split weighted by each species' expected error
//! would let a cheap species keep a cheap level, and needs the very figures
//! the climb is asking the contract for.
//!
//! # What "met under the contract" means
//!
//! A budget at a pinned level carries no method error — the contract's
//! figures are reported on a plan and deliberately not pushed into a
//! budget — so a budget alone can meet a target that the level could not.
//! A target is met **under the contract** ([`check`]) when every species of
//! its governing energy came from a job the contract chose a level for, and
//! the budget's half-width plus `Σ |νᵢ| × claimᵢ` — each claim the
//! contract's calibrated error for the level that job ran at — is within
//! `T`. A species at a pinned level is unclaimed, and a target over it is
//! not met under the contract, which is what starts a climb.
//!
//! # The single point
//!
//! [`single_point`] writes the job a species is re-run as: the structure of
//! the job its energy came from, verbatim; that job's method block with the
//! level (`method`, `basis`, `functional`, `xc`) left to the contract and
//! every other member kept, so a continuum or a frozen core is the job's to
//! accept or refuse; its engine block — only the SCF controls of it when the
//! energy came from a frequencies job, whose other members belong to that
//! property; and `task = { prop = "energy", target = t }`. Written by hand,
//! it is the same job with the same run id.

use std::collections::BTreeMap;

use qemicore_common::Result;
use qemicore_common::schema::job::{EngineSpec, JobSpec, MethodSpec, TaskSpec};
use qemicore_common::schema::result::{CalcResult, ContractCheck};

/// The split rule, as every climb states it.
pub const SPLIT_RULE: &str = "Each species of the governing free energy ΔG = Σ ν_i G_i gets the \
    share t = T / Σ|ν_i| of the target's tolerance T, and its energy is re-run as a single point \
    with task.target = t, so the contract chooses the cheapest level whose calibrated error, \
    with the run's own terms, it claims within t. By the triangle inequality |Σ ν_i e_i| ≤ \
    Σ |ν_i| |e_i| ≤ T whatever the signs: no cancellation between species is assumed, which is \
    conservative (a quadrature reading would allow T / √Σν_i²) and needs no correlation between \
    species' errors that nothing here measures. A target is met under the contract when every \
    species' energy came from a level the contract chose and the budget's half-width plus \
    Σ |ν_i| × claim_i is within T; a species at a pinned level carries no claim";

/// Each species' share of `tolerance`: `T / Σ |ν|`.
#[must_use]
pub fn share(tolerance: f64, coefficients: &BTreeMap<String, i32>) -> f64 {
    let total: i64 = coefficients
        .values()
        .map(|coefficient| i64::from(coefficient.unsigned_abs()))
        .sum();
    #[allow(
        clippy::cast_precision_loss,
        reason = "a sum of stoichiometric coefficients"
    )]
    let total = total as f64;
    tolerance / total
}

/// The `task.target` text for a tolerance in Hartree: the shortest decimal
/// that reads back to the same number, so the contract selects on exactly
/// the share.
#[must_use]
pub fn target_text(tolerance: f64) -> String {
    format!("{tolerance} Ha")
}

/// What the contract claims for the level a result ran at: its calibrated
/// error (the level's band against the reference rung plus the reference's
/// own, or the reference's own when it is the level), and whether the run
/// met its target once its own terms were known. `None` for a result the
/// contract chose no level for.
#[must_use]
pub fn claim(result: &CalcResult) -> Option<(f64, bool)> {
    let contract = result.plan.contract.as_ref()?;
    let width = |term: &qemicore_common::schema::error_term::ErrorTerm| term.minus.max(term.plus);
    let reference = contract.reference.as_ref().map_or(0.0, width);
    Some((width(&contract.level) + reference, contract.met))
}

/// The contract's verdict on one target: see the module documentation.
#[must_use]
pub fn check(
    tolerance: f64,
    achieved: Option<f64>,
    coefficients: &BTreeMap<String, i32>,
    claims: &BTreeMap<String, Option<f64>>,
) -> ContractCheck {
    let mut claimed = 0.0;
    let mut unclaimed = Vec::new();
    for (name, coefficient) in coefficients {
        match claims.get(name).copied().flatten() {
            Some(claim) => claimed += f64::from(coefficient.unsigned_abs()) * claim,
            None => unclaimed.push(name.clone()),
        }
    }
    let claimed = unclaimed.is_empty().then_some(claimed);
    let met =
        matches!((achieved, claimed), (Some(budget), Some(claim)) if budget + claim <= tolerance);
    ContractCheck {
        tolerance,
        achieved,
        claimed,
        unclaimed,
        met,
    }
}

/// The SCF controls of an engine block, and nothing that belongs to one
/// property.
#[must_use]
pub fn scf_controls(engine: &EngineSpec) -> EngineSpec {
    EngineSpec {
        convergence: engine.convergence,
        max_iterations: engine.max_iterations,
        linear_dependency_threshold: engine.linear_dependency_threshold,
        diis_space: engine.diis_space,
        guess: engine.guess.clone(),
        level_shift: engine.level_shift,
        second_order: engine.second_order.clone(),
        stability: engine.stability.clone(),
        ..EngineSpec::default()
    }
}

/// A method block with its level left to the contract and every other
/// member kept.
#[must_use]
pub fn level_cleared(method: &MethodSpec) -> MethodSpec {
    let default = MethodSpec::default();
    MethodSpec {
        method: default.method,
        basis: default.basis,
        functional: default.functional,
        xc: None,
        ..method.clone()
    }
}

/// The single point a species is re-run as, from the job its energy came
/// from: see the module documentation.
///
/// # Errors
/// [`qemicore_common::QError::Internal`] if the empty document fails to
/// parse.
pub fn single_point(source: &JobSpec, from_frequencies: bool, target: &str) -> Result<JobSpec> {
    let mut job = JobSpec::from_json(r#"{"mol":{"geom":""}}"#)?;
    job.mol = source.mol.clone();
    job.method = level_cleared(&source.method);
    job.engine = if from_frequencies {
        scf_controls(&source.engine)
    } else {
        source.engine.clone()
    };
    job.embedding.clone_from(&source.embedding);
    job.task = TaskSpec {
        prop: "energy".into(),
        target: Some(target.to_owned()),
        ..TaskSpec::default()
    };
    Ok(job)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_share_is_the_tolerance_over_the_summed_magnitudes() {
        let coefficients: BTreeMap<String, i32> =
            [("A".into(), -1), ("B".into(), -1), ("C".into(), 2)].into();
        assert_eq!(share(0.4, &coefficients).to_bits(), 0.1_f64.to_bits());
    }

    #[test]
    fn a_target_text_reads_back_to_the_same_number() {
        for tolerance in [0.1, 1.0 / 3.0, 2.5e-7, 0.012_345_678_901_234_5] {
            let parsed = crate::contract::parse_target(&target_text(tolerance)).expect("parses");
            assert_eq!(parsed.to_bits(), tolerance.to_bits(), "{tolerance}");
        }
    }

    #[test]
    fn an_unclaimed_species_leaves_the_target_unmet() {
        let coefficients: BTreeMap<String, i32> = [("A".into(), -1), ("B".into(), 1)].into();
        let mut claims = BTreeMap::from([("A".to_owned(), Some(0.01)), ("B".to_owned(), None)]);
        let unmet = check(1.0, Some(0.0), &coefficients, &claims);
        assert!(!unmet.met && unmet.claimed.is_none() && unmet.unclaimed == ["B"]);
        claims.insert("B".into(), Some(0.02));
        let met = check(0.04, Some(0.005), &coefficients, &claims);
        assert!(met.met && met.claimed == Some(0.03));
        let over = check(0.034, Some(0.005), &coefficients, &claims);
        assert!(!over.met);
        assert!(!check(1.0, None, &coefficients, &claims).met);
    }

    #[test]
    fn a_cleared_level_keeps_every_other_member() {
        let method = MethodSpec {
            method: "MP2".into(),
            basis: "cc-pVDZ".into(),
            functional: "PBE".into(),
            solvent: "cpcm".into(),
            dielectric: Some(78.4),
            ..MethodSpec::default()
        };
        let cleared = level_cleared(&method);
        assert_eq!(cleared.method, MethodSpec::default().method);
        assert_eq!(cleared.basis, MethodSpec::default().basis);
        assert!(cleared.functional.is_empty());
        assert_eq!(cleared.solvent, "cpcm");
        assert_eq!(cleared.dielectric, Some(78.4));
    }
}
