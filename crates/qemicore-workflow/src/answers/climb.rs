//! An answer job climbing the accuracy contract to its target:
//! `answer.climb = true`.
//!
//! # What is climbed
//!
//! The species given as structures (`answer.computed`) of a gas-phase
//! relation — an `equilibrium` — once the first evaluation is in. The target
//! is held against the contract ([`crate::contract::climb::check`]); when it
//! is not met under the contract, every species gets the share `T / Σ|ν|` of
//! the tolerance ([`crate::contract::climb::SPLIT_RULE`]) and is re-run as
//! the single point [`crate::contract::climb::single_point`] writes at its
//! frequencies job's structure, so the job-level contract chooses — and
//! escalates — the cheapest rung it claims within the share, correlated
//! rungs included. Each record then takes its electronic energy, terms and
//! omissions from that single point, its thermal corrections staying the
//! frequencies job's, exactly as a graph's `energy_from` does
//! ([`super::computed::with_energy`]), and the relation is evaluated again.
//! The climbed answer equals the same relation over records filled by hand
//! from the same jobs, bit for bit.
//!
//! # What is refused
//!
//! At the door: a climb without `task.target`; over supplied records, which
//! are the caller's numbers and cannot be re-run, alone or beside computed
//! species (the tolerance is shared over every species of the governing
//! energy); and on a `pka` or `redox` job, whose computed species are
//! solvated. There the climb would re-run each species' continuum single
//! point with `task.target`, and the continuum refuses the contract — its
//! calibration is for gas-phase energies, and correlated methods are refused
//! in a continuum besides — so the climb is refused in the continuum's own
//! words. No fallback is taken: climbing the gas-phase energy alone beside a
//! continuum energy at the entry's level would put two levels in one free
//! energy.
//!
//! After the first evaluation: a species whose single point the engine
//! refuses (no rung claims its share), or whose single point fails, is named
//! with the engine's words, nothing is re-evaluated, and the first answer
//! stands with the climb's report on it. The single points run through
//! [`crate::execute`] like the computed species' other jobs, uncached.

use std::collections::BTreeMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::{AnswerSpec, JobSpec};
use qemicore_common::schema::result::{AnswerClimb, CalcResult, ClimbedSpecies, Status};
use qemicore_common::{QError, Result};

use super::computed::{self, Computed};
use super::{Evaluated, Kind, controls, evaluate, invalid};
use crate::contract::climb::{self as rule, SPLIT_RULE};

/// The door: see the module documentation.
///
/// # Errors
/// [`QError::InvalidInput`] for a climb without a target;
/// [`QError::Unsupported`] for one over supplied records or solvated species.
pub(crate) fn admit(spec: &JobSpec, block: &AnswerSpec, kind: Kind) -> Result<()> {
    if !block.climb {
        return Ok(());
    }
    let name = kind.label();
    if spec.task.target.is_none() {
        return Err(invalid(
            "answer.climb",
            "a climb is towards task.target in the answer's units, and the job gives none".into(),
        ));
    }
    if block.computed.is_empty() || !block.species.is_empty() {
        return Err(QError::Unsupported {
            what: format!("answer.climb on a {name} job over supplied records"),
            hint: Some(
                "a climb re-runs the energies of species given as structures \
                 (answer.computed), and shares the tolerance over every species of the \
                 governing energy; a supplied record is the caller's numbers and cannot be \
                 re-run to its share. Give every species as a structure, or run a [network] \
                 with climb = true"
                    .into(),
            ),
        });
    }
    if let Some(model) = &block.solvation_model {
        let entry = &block.computed[0];
        let mut job = computed::solvation_job(entry, model, entry.mol.clone())?;
        job.method = rule::level_cleared(&job.method);
        job.task.target = Some(rule::target_text(1.0));
        let reason = match crate::environment::validate_request(&job) {
            Err(error) => error.to_string(),
            Ok(()) => "the continuum single point would be accepted, and a climb of solvated \
                       species is not built"
                .to_owned(),
        };
        return Err(QError::Unsupported {
            what: format!(
                "answer.climb on a {name} job whose computed species are solvated ({})",
                model.solvent
            ),
            hint: Some(format!(
                "the climb would re-run each species' continuum single point with task.target, \
                 and the continuum refuses it: {reason}. Correlated levels are refused in a \
                 continuum besides. No fallback is taken: climbing the gas-phase energy alone \
                 beside a continuum energy at the entry's level would put two levels in one \
                 free energy"
            )),
        });
    }
    Ok(())
}

/// The engine's words for a refusal.
fn words(error: &QError) -> String {
    format!("{}: {error}", error.code())
}

/// One species re-run, from its single point's result.
fn climbed(label: &str, share: f64, previous: &str, result: &CalcResult) -> ClimbedSpecies {
    let contract = result.plan.contract.as_ref();
    ClimbedSpecies {
        name: label.to_owned(),
        tolerance: share,
        target: rule::target_text(share),
        reactions: Vec::new(),
        step: None,
        replaces: None,
        previous_run: Some(previous.to_owned()),
        run_id: Some(result.run.id.clone()),
        level: Some(result.plan.level.clone()).filter(|level| !level.is_empty()),
        claim: rule::claim(result).map(|(claim, _)| claim),
        contract_met: contract.map(|contract| contract.met),
        escalated_from: contract.map_or_else(Vec::new, |contract| contract.escalated_from.clone()),
        cached: result.run.cached,
        refused: None,
    }
}

fn refused(label: &str, share: f64, previous: &str, why: String) -> ClimbedSpecies {
    ClimbedSpecies {
        name: label.to_owned(),
        tolerance: share,
        target: rule::target_text(share),
        reactions: Vec::new(),
        step: None,
        replaces: None,
        previous_run: Some(previous.to_owned()),
        run_id: None,
        level: None,
        claim: None,
        contract_met: None,
        escalated_from: Vec::new(),
        cached: false,
        refused: Some(why),
    }
}

/// Climb a computed answer: see the module documentation. Returns the answer
/// evaluated again when the species were re-run, the first one otherwise,
/// with the climb's report on it.
///
/// # Errors
/// Cancellation; the relation's own refusal of the climbed records.
#[allow(
    clippy::too_many_lines,
    reason = "the verdict, the refusals, the single points and the second evaluation, in order"
)]
pub(crate) fn climb(
    ctx: &Ctx,
    kind: Kind,
    materialised: &JobSpec,
    computed: &[(String, Computed)],
    mut first: Evaluated,
) -> Result<Evaluated> {
    let Some(found) = first.info.target.clone() else {
        return Ok(first);
    };
    if kind != Kind::Equilibrium {
        return Err(QError::Internal {
            location: "answers::climb".into(),
            message: format!("a {} job reached the climb past its door", kind.label()),
        });
    }
    let coefficients: BTreeMap<String, i32> = materialised
        .answer
        .as_ref()
        .map(|block| {
            block
                .species
                .iter()
                .map(|species| (species.label.clone(), species.coefficient.unwrap_or(0)))
                .filter(|(_, coefficient)| *coefficient != 0)
                .collect()
        })
        .unwrap_or_default();
    let claims_of = |results: &BTreeMap<&str, &CalcResult>| -> BTreeMap<String, Option<f64>> {
        results
            .iter()
            .map(|(label, result)| ((*label).to_owned(), rule::claim(result).map(|(c, _)| c)))
            .collect()
    };
    let frequencies: BTreeMap<&str, &CalcResult> = computed
        .iter()
        .map(|(label, species)| (label.as_str(), &species.frequencies))
        .collect();
    let before = rule::check(
        found.tolerance,
        found.achieved,
        &coefficients,
        &claims_of(&frequencies),
    );
    let share = rule::share(found.tolerance, &coefficients);
    let mut report = AnswerClimb {
        rule: SPLIT_RULE.to_owned(),
        coefficients: coefficients.clone(),
        species_tolerance: share,
        before,
        first_answer: first.info.answer.clone(),
        climbed: false,
        after: None,
        species: Vec::new(),
        reason: None,
    };
    if report.before.met {
        report.reason = Some("met under the contract on the first pass; nothing to climb".into());
        first.info.climb = Some(report);
        return Ok(first);
    }
    let target = rule::target_text(share);
    let mut jobs = Vec::with_capacity(computed.len());
    for (label, species) in computed {
        let job = rule::single_point(&species.frequencies_job, true, &target)?;
        if let Err(error) = crate::settings::canonical_spec(&job) {
            report.species.push(refused(
                label,
                share,
                &species.frequencies.run.id,
                words(&error),
            ));
        }
        jobs.push((label, species, job));
    }
    if !report.species.is_empty() {
        report.reason = Some(format!(
            "the single point of {} was refused at its share of {share:.3e} Eh; nothing was \
             re-run, and the first answer stands",
            report
                .species
                .iter()
                .map(|species| format!("{:?}", species.name))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        first.info.climb = Some(report);
        return Ok(first);
    }
    let mut results = Vec::with_capacity(jobs.len());
    for (label, species, job) in &jobs {
        ctx.check_cancelled()?;
        let result = crate::execute(ctx, job)?;
        if result.status == Status::Fail || result.error.is_some() {
            report.species.push(refused(
                label,
                share,
                &species.frequencies.run.id,
                result.error.as_ref().map_or_else(
                    || format!("the single point (run {}) failed", result.run.id),
                    words,
                ),
            ));
        }
        results.push(result);
    }
    if !report.species.is_empty() {
        report.reason = Some(
            "a single point failed; nothing was re-evaluated, and the first answer stands"
                .to_owned(),
        );
        first.info.climb = Some(report);
        return Ok(first);
    }
    let mut again = materialised.clone();
    if let Some(block) = again.answer.as_mut() {
        for record in &mut block.species {
            if let Some(((_, species, _), result)) = jobs
                .iter()
                .zip(&results)
                .find(|((label, _, _), _)| **label == record.label)
            {
                *record =
                    computed::with_energy(&species.record, &species.frequencies.run.id, result);
            }
        }
    }
    let resolved = controls(&again, kind)?;
    let mut evaluated = evaluate(ctx, &again, &resolved)?;
    let energies: BTreeMap<&str, &CalcResult> = jobs
        .iter()
        .zip(&results)
        .map(|((label, _, _), result)| (label.as_str(), result))
        .collect();
    report.climbed = true;
    report.after = evaluated.info.target.as_ref().map(|after| {
        rule::check(
            after.tolerance,
            after.achieved,
            &coefficients,
            &claims_of(&energies),
        )
    });
    report.species = jobs
        .iter()
        .zip(&results)
        .map(|((label, species, _), result)| {
            climbed(label, share, &species.frequencies.run.id, result)
        })
        .collect();
    evaluated.info.climb = Some(report);
    Ok(evaluated)
}
