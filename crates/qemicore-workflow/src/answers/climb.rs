//! An answer job climbing the accuracy contract to its target:
//! `answer.climb = true`.
//!
//! # What is climbed
//!
//! The species given as structures (`answer.computed`) of a gas-phase
//! relation — an `equilibrium` — once the first evaluation is in. The target
//! is held against the contract under the one-level rule
//! ([`crate::contract::climb::ONE_LEVEL_RULE`],
//! [`crate::contract::climb::check_relation`]): a claim of the contract is a
//! measured interval of reaction energies at one level, so every species of
//! the relation is run at one level and that level's claim is taken once.
//!
//! When the target is not met under the contract, one level is chosen for
//! the relation ([`crate::contract::climb::relation_level`]) — the cheapest,
//! by the summed cost prediction, that every species is eligible for and
//! whose claim is within the tolerance — and every species is re-run as the
//! single point [`crate::contract::climb::single_point_at`] writes at its
//! frequencies job's structure: `task.target` the relation's tolerance and
//! `task.level` that level, so the job-level contract reports on it and
//! tries no other. Each record then takes its electronic energy, terms and
//! omissions from that single point, its thermal corrections staying the
//! frequencies job's, exactly as a graph's `energy_from` does
//! ([`super::computed::with_energy`]), and the relation is evaluated again.
//! The climbed answer equals the same relation over records filled by hand
//! from the same jobs, bit for bit.
//!
//! When the runs' own terms push the relation past its tolerance — the
//! claim plus `Σ |ν| ×` each run's own terms, as the job-level contract
//! counts them — every species climbs together to the next level that would
//! hold, and the report names the levels abandoned. When there is none, the
//! answer at the last level stands, marked not met.
//!
//! Until 2026-11-29 the tolerance was split between the species
//! (`T / Σ|ν|`) and each was given to the job-level contract alone, which
//! chose and escalated its own level. That asked of each species what was
//! only measured of their difference — a four-species relation could not go
//! below four times the narrowest claim — and let one relation's species
//! land on different levels, where nothing cancels. A graph's network climb
//! follows the same one-level rule ([`crate::network`]), with targets that
//! share species run at one level together.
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
//! After the first evaluation: when no level claims the tolerance for every
//! species, every species is named with that refusal, nothing is re-run, and
//! the first answer stands with the climb's report on it. A species whose
//! single point the engine refuses, or whose single point fails, is named
//! with the engine's words; the answer is then the first pass's, or, when a
//! level had already been run in full, that level's. The single points run
//! through [`crate::execute`] like the computed species' other jobs,
//! uncached.

use std::collections::BTreeMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::{AnswerSpec, JobSpec};
use qemicore_common::schema::result::{AnswerClimb, CalcResult, ClimbedSpecies, Status};
use qemicore_common::{QError, Result};

use super::computed::{self, Computed};
use super::{Evaluated, Kind, controls, evaluate, invalid};
use crate::contract::climb::{self as rule, ONE_LEVEL_RULE, RelationLevel};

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
fn climbed(label: &str, tolerance: f64, previous: &str, result: &CalcResult) -> ClimbedSpecies {
    let contract = result.plan.contract.as_ref();
    ClimbedSpecies {
        name: label.to_owned(),
        tolerance,
        target: rule::target_text(tolerance),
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

fn refused(label: &str, tolerance: f64, previous: &str, why: String) -> ClimbedSpecies {
    ClimbedSpecies {
        name: label.to_owned(),
        tolerance,
        target: rule::target_text(tolerance),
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

/// The coefficient of each species in the governing free energy.
fn coefficients(materialised: &JobSpec) -> BTreeMap<String, i32> {
    materialised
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
        .unwrap_or_default()
}

/// Each species' level and the contract's claim for it there.
fn claims<'a>(
    results: impl Iterator<Item = (&'a str, &'a CalcResult)>,
) -> BTreeMap<String, Option<(String, f64)>> {
    results
        .map(|(label, result)| (label.to_owned(), rule::level_claim(result)))
        .collect()
}

/// What running every species at one level came to.
enum Ran {
    /// Every single point, in the species' order.
    Done(Vec<CalcResult>),
    /// The species refused or failed, and why nothing came of the level.
    Stopped(Vec<ClimbedSpecies>, String),
}

/// Run every species as its single point at `level`, resolving all of them
/// before any runs so that a refusal costs nothing.
fn run_at(
    ctx: &Ctx,
    computed: &[(String, Computed)],
    tolerance: f64,
    level: &RelationLevel,
) -> Result<Ran> {
    let name = crate::contract::key(&level.rung);
    let mut jobs = Vec::with_capacity(computed.len());
    let mut stopped = Vec::new();
    for (label, species) in computed {
        let job = rule::single_point_at(&species.frequencies_job, true, tolerance, &level.rung)?;
        if let Err(error) = crate::settings::canonical_spec(&job) {
            stopped.push(refused(
                label,
                tolerance,
                &species.frequencies.run.id,
                words(&error),
            ));
        }
        jobs.push(job);
    }
    if !stopped.is_empty() {
        let names = stopped
            .iter()
            .map(|species| format!("{:?}", species.name))
            .collect::<Vec<_>>()
            .join(", ");
        return Ok(Ran::Stopped(
            stopped,
            format!("the single point of {names} was refused at {name}; nothing was run there"),
        ));
    }
    let mut results = Vec::with_capacity(jobs.len());
    for ((label, species), job) in computed.iter().zip(&jobs) {
        ctx.check_cancelled()?;
        let result = crate::execute(ctx, job)?;
        if result.status == Status::Fail || result.error.is_some() {
            stopped.push(refused(
                label,
                tolerance,
                &species.frequencies.run.id,
                result.error.as_ref().map_or_else(
                    || format!("the single point (run {}) failed", result.run.id),
                    words,
                ),
            ));
        }
        results.push(result);
    }
    if stopped.is_empty() {
        Ok(Ran::Done(results))
    } else {
        Ok(Ran::Stopped(
            stopped,
            format!("a single point failed at {name}; nothing was re-evaluated there"),
        ))
    }
}

/// The relation over the species' records with their energies taken from
/// `results`, evaluated.
fn evaluate_over(
    ctx: &Ctx,
    kind: Kind,
    materialised: &JobSpec,
    computed: &[(String, Computed)],
    results: &[CalcResult],
) -> Result<Evaluated> {
    let mut again = materialised.clone();
    if let Some(block) = again.answer.as_mut() {
        for record in &mut block.species {
            if let Some(((_, species), result)) = computed
                .iter()
                .zip(results)
                .find(|((label, _), _)| *label == record.label)
            {
                *record =
                    computed::with_energy(&species.record, &species.frequencies.run.id, result);
            }
        }
    }
    let resolved = controls(&again, kind)?;
    evaluate(ctx, &again, &resolved)
}

/// One level run in full: the answer over it, its single points and the
/// contract's verdict.
struct Pass {
    level: RelationLevel,
    evaluated: Evaluated,
    results: Vec<CalcResult>,
    check: qemicore_common::schema::result::ContractCheck,
    /// `Σ |ν| ×` the runs' own terms.
    own: f64,
}

/// Run and evaluate one level, or say why not.
fn pass(
    ctx: &Ctx,
    kind: Kind,
    materialised: &JobSpec,
    computed: &[(String, Computed)],
    coefficients: &BTreeMap<String, i32>,
    tolerance: f64,
    level: RelationLevel,
) -> Result<std::result::Result<Pass, (Vec<ClimbedSpecies>, String)>> {
    let results = match run_at(ctx, computed, tolerance, &level)? {
        Ran::Done(results) => results,
        Ran::Stopped(species, why) => return Ok(Err((species, why))),
    };
    let evaluated = evaluate_over(ctx, kind, materialised, computed, &results)?;
    let own: f64 = computed
        .iter()
        .zip(&results)
        .map(|((label, _), result)| {
            let weight = coefficients
                .get(label)
                .map_or(0.0, |coefficient| f64::from(coefficient.unsigned_abs()));
            weight * crate::execute::own_terms(&result.unc, &level.rung)
        })
        .sum();
    let check = rule::check_relation(
        evaluated
            .info
            .target
            .as_ref()
            .map_or(tolerance, |after| after.tolerance),
        Some(own),
        coefficients,
        &claims(
            computed
                .iter()
                .zip(&results)
                .map(|((label, _), result)| (label.as_str(), result)),
        ),
    );
    Ok(Ok(Pass {
        level,
        evaluated,
        results,
        check,
        own,
    }))
}

/// The answer of the last level run in full, with the climb's report on it.
fn deliver(
    mut report: AnswerClimb,
    computed: &[(String, Computed)],
    tolerance: f64,
    last: Pass,
) -> Evaluated {
    report.climbed = true;
    report.level = Some(crate::contract::key(&last.level.rung));
    report.after = Some(last.check);
    if report.species.is_empty() {
        report.species = computed
            .iter()
            .zip(&last.results)
            .map(|((label, species), result)| {
                climbed(label, tolerance, &species.frequencies.run.id, result)
            })
            .collect();
    }
    let mut evaluated = last.evaluated;
    evaluated.info.climb = Some(report);
    evaluated
}

/// The answer when nothing came of a level: the last level run in full, or
/// the first answer, with the species that stopped it named.
fn stopped(
    mut report: AnswerClimb,
    computed: &[(String, Computed)],
    tolerance: f64,
    last: Option<Pass>,
    mut first: Evaluated,
    (species, why): (Vec<ClimbedSpecies>, String),
) -> Evaluated {
    report.species = species;
    if let Some(last) = last {
        report.reason = Some(format!(
            "{why}; the answer is the one at {}",
            crate::contract::key(&last.level.rung)
        ));
        // The level run in full was not abandoned after all.
        report.abandoned.pop();
        return deliver(report, computed, tolerance, last);
    }
    report.reason = Some(format!("{why}, and the first answer stands"));
    first.info.climb = Some(report);
    first
}

/// The first answer with every species named as refused: no level of the
/// ladder claims the tolerance for all of them.
fn unreachable(
    mut report: AnswerClimb,
    computed: &[(String, Computed)],
    tolerance: f64,
    jobs: &[&JobSpec],
    mut first: Evaluated,
) -> Evaluated {
    let why = unreachable_words(tolerance, jobs);
    report.species = computed
        .iter()
        .map(|(label, species)| refused(label, tolerance, &species.frequencies.run.id, why.clone()))
        .collect();
    report.reason = Some(
        "no level of the ladder claims the tolerance for every species; nothing was re-run, \
         and the first answer stands"
            .to_owned(),
    );
    first.info.climb = Some(report);
    first
}

/// The climb's report before anything is re-run: the rule, the coefficients
/// and the contract's verdict on the first pass.
fn opening(
    materialised: &JobSpec,
    computed: &[(String, Computed)],
    first: &Evaluated,
    tolerance: f64,
    achieved: Option<f64>,
) -> AnswerClimb {
    let coefficients = coefficients(materialised);
    let before = rule::check_relation(
        tolerance,
        achieved,
        &coefficients,
        &claims(
            computed
                .iter()
                .map(|(label, species)| (label.as_str(), &species.frequencies)),
        ),
    );
    AnswerClimb {
        rule: ONE_LEVEL_RULE.to_owned(),
        coefficients,
        species_tolerance: tolerance,
        level: None,
        abandoned: Vec::new(),
        before,
        first_answer: first.info.answer.clone(),
        climbed: false,
        after: None,
        species: Vec::new(),
        reason: None,
    }
}

/// Climb a computed answer: see the module documentation. Returns the answer
/// evaluated again when the species were re-run, the first one otherwise,
/// with the climb's report on it.
///
/// # Errors
/// Cancellation; the relation's own refusal of the climbed records.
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
    let tolerance = found.tolerance;
    let mut report = opening(materialised, computed, &first, tolerance, found.achieved);
    if report.before.met {
        report.reason = Some("met under the contract on the first pass; nothing to climb".into());
        first.info.climb = Some(report);
        return Ok(first);
    }
    // The species' single points with no level named: what each is eligible
    // for and what each level claims for it.
    let bases = computed
        .iter()
        .map(|(_, species)| {
            rule::single_point(
                &species.frequencies_job,
                true,
                &rule::target_text(tolerance),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let jobs: Vec<&JobSpec> = bases.iter().collect();
    let Some(mut level) = rule::relation_level(tolerance, 0.0, &jobs, None) else {
        return Ok(unreachable(report, computed, tolerance, &jobs, first));
    };
    let coefficients = report.coefficients.clone();
    let mut last: Option<Pass> = None;
    loop {
        let ran = pass(
            ctx,
            kind,
            materialised,
            computed,
            &coefficients,
            tolerance,
            level,
        )?;
        let this = match ran {
            Ok(this) => this,
            Err(why) => return Ok(stopped(report, computed, tolerance, last, first, why)),
        };
        // Met, or nothing narrower would hold with these runs' own terms.
        let next = if this.check.met {
            None
        } else {
            rule::relation_level(tolerance, this.own, &jobs, Some(this.level.claim))
        };
        let Some(next) = next else {
            return Ok(deliver(report, computed, tolerance, this));
        };
        report
            .abandoned
            .push(crate::contract::key(&this.level.rung));
        last = Some(this);
        level = next;
    }
}

/// Why no level takes the relation, in the engine's code and words.
fn unreachable_words(tolerance: f64, jobs: &[&JobSpec]) -> String {
    let kcal = |hartree: f64| qemicore_common::units::Energy::hartree(hartree).as_kcal_per_mol();
    let tightest = match rule::tightest_level(jobs) {
        Some(level) => format!(
            "the narrowest claim of a level every species is eligible for is {:.1} kcal/mol, \
             at {}",
            kcal(level.claim),
            level.rung.described()
        ),
        None => "no level of the ladder takes every species".to_owned(),
    };
    format!(
        "TARGET_UNREACHABLE: a tolerance of {:.3} kcal/mol on the relation's governing energy \
         is not claimed by any level of the accuracy contract's ladder for every species of \
         it: {tightest}. Loosen the target, or pin the species' level and read the budget \
         without the contract",
        kcal(tolerance)
    )
}
