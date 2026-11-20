//! Climbing the accuracy contract at graph level: `[network] climb = true`.
//!
//! # What a climb does
//!
//! After the first pass, every target on a reaction's `K` or `k` is held
//! against the contract ([`crate::contract::climb::check`]). A target met
//! under the contract, one whose answer was not computed, and a rate target
//! with Eckart tunnelling (whose transmission is not linear in the species'
//! energies, so the linear split would not bound it) are not climbed, and
//! say why. Every other target hands each species of its governing free
//! energy — the net stoichiometry for `K`; the saddle and the reactants for
//! `k` — the share `T / Σ|ν|` of its tolerance
//! ([`crate::contract::climb::SPLIT_RULE`]); a species in several targets
//! takes the tightest share.
//!
//! Each such species is re-run as the single point
//! [`crate::contract::climb::single_point`] writes, as a graph step named
//! `<species>.climb` ([`super::CLIMB_SUFFIX`]), so the job-level contract
//! selects — and, once the run's own terms are known, escalates — the
//! cheapest rung it claims within the share. A species whose energy already
//! came from a level the contract chose for a share at least as tight, and
//! met, is kept.
//!
//! # Refusals, before anything runs
//!
//! Every single point is resolved first ([`crate::settings::canonical_spec`],
//! which is what running it would do before any SCF). A species whose
//! single point the engine refuses — no rung claims the share, a continuum
//! that refuses the contract — is reported by name with the engine's words,
//! and every target it was climbed for at a share no looser is not climbed:
//! its first-pass verdict stands, marked so. The remaining targets are
//! shared out again, which can only loosen a species' share, until no
//! species of a climbed target is refused. Each round drops at least one
//! target, so this ends; and it is a function of the document and the
//! first pass alone, so it is deterministic.
//!
//! # The second pass is a graph that could be written by hand
//!
//! The climb writes the graph it runs: every step of the first, the
//! network's species bound to their steps, and each re-run species bound to
//! its `<species>.climb` step for its energy. It runs that graph through the
//! same store with every step of the first pass already taken, so only the
//! single points and the answer steps over them run, and evaluates its
//! network. So the network a climb reports equals the network of that graph
//! written by hand without `climb`, bit for bit, and each single point has
//! the run id the same job written by hand has.

use std::collections::BTreeMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::graph::{
    GRAPH_SCHEMA, GraphSpec, NetworkClimb, NetworkClimbReaction, NetworkReactionResult,
    NetworkResult, NetworkSpec, NetworkSpecies, StepRecord, StepSpec, StepStatus,
};
use qemicore_common::schema::job::TaskSpec;
use qemicore_common::schema::result::{AnswerTarget, ClimbedSpecies, ContractCheck};
use qemicore_common::{QError, Result};

use super::{Bound, BoundReaction, BoundSpecies, CLIMB_SUFFIX, counts};
use crate::contract::climb::{self as rule, SPLIT_RULE};
use crate::graph::{Checked, ORIGIN_NETWORK, Session};
use crate::store::ResultStore;

/// One target of the network, as the first pass left it.
struct Target<'b> {
    reaction: &'b BoundReaction,
    quantity: &'static str,
    requested: String,
    coefficients: BTreeMap<String, i32>,
    found: Option<AnswerTarget>,
    blocked_by: Vec<String>,
}

impl Target<'_> {
    fn involves(&self, species: &str) -> bool {
        self.coefficients.contains_key(species)
    }

    fn share(&self) -> Option<f64> {
        self.found
            .as_ref()
            .map(|found| rule::share(found.tolerance, &self.coefficients))
    }
}

/// The answer of a reaction quantity in an evaluated network.
fn answer_target(reported: Option<&NetworkReactionResult>, quantity: &str) -> Option<AnswerTarget> {
    let reported = reported?;
    if quantity == "K" {
        reported.thermodynamics.as_ref()?.target.clone()
    } else {
        reported.rate.as_ref()?.target.clone()
    }
}

/// Every target of the network, in reaction order, `K` before `k`.
fn targets<'b>(bound: &'b Bound, evaluated: &NetworkResult) -> Vec<Target<'b>> {
    let mut out = Vec::new();
    for reaction in &bound.reactions {
        let reported = evaluated.reaction(&reaction.spec.name);
        let blocked_by = reported.map_or_else(Vec::new, |found| found.blocked_by.clone());
        if let Some(requested) = &reaction.spec.target {
            out.push(Target {
                reaction,
                quantity: "K",
                requested: requested.clone(),
                coefficients: reaction.stoichiometry.clone(),
                found: answer_target(reported, "K"),
                blocked_by: blocked_by.clone(),
            });
        }
        if let (Some(requested), Some(saddle)) = (&reaction.spec.rate_target, &reaction.spec.saddle)
        {
            let mut coefficients: BTreeMap<String, i32> = counts(&reaction.spec.reactants)
                .into_iter()
                .map(|(name, count)| (name, -count))
                .collect();
            *coefficients.entry(saddle.clone()).or_insert(0) += 1;
            coefficients.retain(|_, coefficient| *coefficient != 0);
            out.push(Target {
                reaction,
                quantity: "k",
                requested: requested.clone(),
                coefficients,
                found: answer_target(reported, "k"),
                blocked_by,
            });
        }
    }
    out
}

/// The step a species' energy comes from, and whether it is a frequencies
/// step.
fn source(species: &BoundSpecies) -> (&str, bool) {
    species
        .energy
        .as_deref()
        .map_or((species.frequencies.as_str(), true), |energy| {
            (energy, false)
        })
}

/// What the contract claims for each species' energy in a session.
fn claims(bound: &Bound, session: &Session<'_>) -> BTreeMap<String, Option<f64>> {
    bound
        .species
        .iter()
        .map(|species| {
            let claim = session
                .done
                .result(source(species).0)
                .ok()
                .and_then(rule::claim)
                .map(|(claim, _)| claim);
            (species.name.clone(), claim)
        })
        .collect()
}

fn verdict_of(
    target: &Target<'_>,
    claims: &BTreeMap<String, Option<f64>>,
) -> Option<ContractCheck> {
    target.found.as_ref().map(|found| {
        rule::check(
            found.tolerance,
            found.achieved,
            &target.coefficients,
            claims,
        )
    })
}

/// Whether a species' present energy already came from a level the
/// contract chose for a share at least as tight as `share`, and met it.
fn already_climbed(session: &Session<'_>, species: &BoundSpecies, share: f64) -> bool {
    session
        .done
        .result(source(species).0)
        .ok()
        .and_then(|result| result.plan.contract.as_ref())
        .is_some_and(|contract| contract.met && contract.target <= share)
}

/// One species to re-run: its share and the targets it is re-run for.
struct Planned {
    share: f64,
    reactions: Vec<String>,
}

/// The engine's words for a refusal.
fn words(error: &QError) -> String {
    format!("{}: {error}", error.code())
}

/// The plan of a climb: which targets are climbed, which are not and why,
/// which species are re-run at what share, and which were refused.
struct Plan {
    climbed: Vec<bool>,
    reasons: Vec<Option<String>>,
    run: BTreeMap<String, Planned>,
    refused: BTreeMap<String, (Planned, String)>,
}

/// Decide what to climb: see the module documentation.
#[allow(
    clippy::too_many_lines,
    reason = "one pass over the targets, then the rounds of sharing and refusing, in order"
)]
fn decide(
    bound: &Bound,
    session: &Session<'_>,
    targets: &[Target<'_>],
    first: &BTreeMap<String, Option<f64>>,
) -> Result<Plan> {
    let mut reasons: Vec<Option<String>> = targets
        .iter()
        .map(|target| match verdict_of(target, first) {
            None => Some(format!(
                "its answer was not computed on the first pass (blocked by {}), so it has no \
                 tolerance to share",
                target.blocked_by.join(", ")
            )),
            Some(verdict) if verdict.met => {
                Some("met under the contract on the first pass; nothing to climb".to_owned())
            }
            Some(_)
                if target.quantity == "k"
                    && target
                        .reaction
                        .spec
                        .tunnelling
                        .as_deref()
                        .is_some_and(|t| t.eq_ignore_ascii_case("eckart")) =>
            {
                Some(
                    "the rate carries Eckart tunnelling, whose transmission is not linear in \
                     the species' energies, so the linear split of the tolerance would not \
                     bound it; not climbed"
                        .to_owned(),
                )
            }
            Some(_) => None,
        })
        .collect();
    let by_name: BTreeMap<&str, &BoundSpecies> =
        bound.species.iter().map(|s| (s.name.as_str(), s)).collect();
    let mut refused: BTreeMap<String, (Planned, String)> = BTreeMap::new();
    loop {
        // The tightest share of every species over the targets still climbed.
        let mut shares: BTreeMap<String, Planned> = BTreeMap::new();
        for (target, reason) in targets.iter().zip(&reasons) {
            let (None, Some(share)) = (reason, target.share()) else {
                continue;
            };
            for name in target.coefficients.keys() {
                let planned = shares.entry(name.clone()).or_insert(Planned {
                    share,
                    reactions: Vec::new(),
                });
                planned.share = planned.share.min(share);
                planned.reactions.push(target.reaction.spec.name.clone());
            }
        }
        let mut newly = Vec::new();
        for (name, planned) in &shares {
            let species = by_name.get(name.as_str()).ok_or_else(|| QError::Internal {
                location: "network::climb".into(),
                message: format!("species {name:?} of a target is not bound"),
            })?;
            if already_climbed(session, species, planned.share) {
                continue;
            }
            let (from, from_frequencies) = source(species);
            let job = rule::single_point(
                session.done.job(from)?,
                from_frequencies,
                &rule::target_text(planned.share),
            )?;
            if let Err(error) = crate::settings::canonical_spec(&job) {
                newly.push((
                    name.clone(),
                    planned.share,
                    planned.reactions.clone(),
                    words(&error),
                ));
            }
        }
        if newly.is_empty() {
            let mut run = BTreeMap::new();
            for (name, planned) in shares {
                refused.remove(&name);
                if !already_climbed(session, by_name[name.as_str()], planned.share) {
                    run.insert(name, planned);
                }
            }
            let climbed = reasons.iter().map(Option::is_none).collect();
            return Ok(Plan {
                climbed,
                reasons,
                run,
                refused,
            });
        }
        for (name, share, reactions, error) in newly {
            for (target, reason) in targets.iter().zip(reasons.iter_mut()) {
                if reason.is_none()
                    && target.involves(&name)
                    && target.share().is_some_and(|own| own <= share)
                {
                    *reason = Some(format!(
                        "species {name:?} was refused a single point at its share of \
                         {share:.3e} Eh — {error}; not climbed, and its first-pass verdict \
                         stands"
                    ));
                }
            }
            refused.insert(name, (Planned { share, reactions }, error));
        }
    }
}

/// The step a climb runs a species' single point as.
fn climb_step(
    graph: &Checked,
    session: &Session<'_>,
    species: &BoundSpecies,
    share: f64,
) -> Result<StepSpec> {
    let (from, from_frequencies) = source(species);
    let node = graph.node(from)?;
    let job = rule::single_point(
        session.done.job(from)?,
        from_frequencies,
        &rule::target_text(share),
    )?;
    Ok(StepSpec {
        name: format!("{}{CLIMB_SUFFIX}", species.name),
        mol: node.step.mol.clone(),
        geometry_from: node.step.geometry_from.clone(),
        task: TaskSpec {
            prop: job.task.prop,
            target: job.task.target,
            ..TaskSpec::default()
        },
        method: Some(job.method),
        engine: Some(job.engine),
        embedding: job.embedding,
        ..StepSpec::default()
    })
}

/// The graph of the second pass: see the module documentation.
fn second_graph(
    graph: &Checked,
    bound: &Bound,
    session: &Session<'_>,
    run: &BTreeMap<String, Planned>,
) -> Result<GraphSpec> {
    let mut steps: Vec<StepSpec> = graph
        .nodes()
        .filter(|(_, node)| !is_network_answer(node))
        .map(|(_, node)| node.step.clone())
        .collect();
    let mut species = Vec::with_capacity(bound.species.len());
    for found in &bound.species {
        let energy = match run.get(&found.name) {
            Some(planned) => {
                let step = climb_step(graph, session, found, planned.share)?;
                let name = step.name.clone();
                steps.push(step);
                Some(name)
            }
            None => found.energy.clone(),
        };
        species.push(NetworkSpecies {
            name: found.name.clone(),
            saddle: found.saddle,
            mol: None,
            frequencies: Some(found.frequencies.clone()),
            energy,
        });
    }
    let requested = bound.spec();
    Ok(GraphSpec {
        schema: GRAPH_SCHEMA.to_owned(),
        defaults: Some(graph.defaults().clone()),
        steps,
        network: Some(NetworkSpec {
            level: None,
            single_point: None,
            species,
            reactions: requested.reactions.clone(),
            cycles: requested.cycles.clone(),
            mechanisms: requested.mechanisms.clone(),
            error_sharing: requested.error_sharing.clone(),
            combination: requested.combination.clone(),
            climb: false,
        }),
        stationary: None,
        vibronic: None,
    })
}

fn is_network_answer(node: &crate::graph::Node) -> bool {
    node.origin == ORIGIN_NETWORK
        && crate::answers::PROPERTIES.contains(&node.step.task.prop.as_str())
}

/// One species' report from the second pass.
fn climbed_species(
    name: &str,
    planned: &Planned,
    previous_run: Option<String>,
    replaces: Option<String>,
    second: &Session<'_>,
) -> ClimbedSpecies {
    let step = format!("{name}{CLIMB_SUFFIX}");
    let record = second.record(&step);
    let result = second.done.result(&step).ok();
    let contract = result.and_then(|found| found.plan.contract.as_ref());
    let refused = record.and_then(|record| match record.status {
        StepStatus::Fail => Some(
            record
                .error
                .as_ref()
                .map_or_else(|| "the single point failed".to_owned(), words),
        ),
        StepStatus::Blocked => Some(format!(
            "the single point was blocked by {}",
            record.blocked_by.join(", ")
        )),
        StepStatus::Ok | StepStatus::Warn => None,
    });
    ClimbedSpecies {
        name: name.to_owned(),
        tolerance: planned.share,
        target: rule::target_text(planned.share),
        reactions: planned.reactions.clone(),
        step: Some(step),
        replaces,
        previous_run,
        run_id: record.and_then(|record| record.run_id.clone()),
        level: record.and_then(|record| record.level.clone()),
        claim: result.and_then(rule::claim).map(|(claim, _)| claim),
        contract_met: contract.map(|contract| contract.met),
        escalated_from: contract.map_or_else(Vec::new, |contract| contract.escalated_from.clone()),
        cached: record.is_some_and(|record| record.cached),
        refused,
    }
}

fn refused_species(
    name: &str,
    planned: &Planned,
    previous_run: Option<String>,
    error: &str,
) -> ClimbedSpecies {
    ClimbedSpecies {
        name: name.to_owned(),
        tolerance: planned.share,
        target: rule::target_text(planned.share),
        reactions: planned.reactions.clone(),
        step: None,
        replaces: None,
        previous_run,
        run_id: None,
        level: None,
        claim: None,
        contract_met: None,
        escalated_from: Vec::new(),
        cached: false,
        refused: Some(error.to_owned()),
    }
}

/// Climb the network's targets: see the module documentation. Returns the
/// network the caller reports — evaluated again after the climb when
/// anything was re-run, the first pass otherwise — with the climb's report.
///
/// # Errors
/// As [`super::evaluate`] for the second pass; a step that fails is a record
/// in the report, not an error. A cancelled climb returns the first pass,
/// and the caller, seeing the cancellation, reports the graph as cancelled.
#[allow(
    clippy::too_many_lines,
    reason = "the first pass's report, the second pass and its report, in the order they happen"
)]
pub(crate) fn climb(
    ctx: &Ctx,
    graph: &Checked,
    session: &Session<'_>,
    first: NetworkResult,
    store: Option<&mut dyn ResultStore>,
) -> Result<NetworkResult> {
    let bound = graph.network.as_ref().ok_or_else(|| QError::Internal {
        location: "network::climb".into(),
        message: "a climb over a graph that carries no network".into(),
    })?;
    let targets = targets(bound, &first);
    let first_claims = claims(bound, session);
    let plan = decide(bound, session, &targets, &first_claims)?;
    let previous = |name: &str| {
        bound
            .species
            .iter()
            .find(|species| species.name == name)
            .and_then(|species| session.done.result(source(species).0).ok())
            .map(|result| result.run.id.clone())
    };
    let replaced = |name: &str| {
        bound
            .species
            .iter()
            .find(|species| species.name == name)
            .and_then(|species| species.energy.clone())
    };
    let mut species: Vec<ClimbedSpecies> = plan
        .refused
        .iter()
        .map(|(name, (planned, error))| refused_species(name, planned, previous(name), error))
        .collect();
    let report =
        |reasons: &[Option<String>],
         climbed: &[bool],
         after: &dyn Fn(&Target<'_>) -> (Option<ContractCheck>, Option<String>)| {
            targets
                .iter()
                .zip(reasons)
                .zip(climbed)
                .map(|((target, reason), climbed)| {
                    let (checked, failure) = if *climbed {
                        after(target)
                    } else {
                        (None, None)
                    };
                    NetworkClimbReaction {
                        reaction: target.reaction.spec.name.clone(),
                        quantity: target.quantity.to_owned(),
                        requested: target.requested.clone(),
                        coefficients: target.coefficients.clone(),
                        species_tolerance: target.share(),
                        before: verdict_of(target, &first_claims),
                        climbed: *climbed,
                        after: checked,
                        reason: reason.clone().or(failure),
                    }
                })
                .collect::<Vec<_>>()
        };
    // The report when nothing is re-run: every climbed target's reason is
    // `why`, and its first-pass verdict stands.
    let unclimbed = |first: NetworkResult, species: Vec<ClimbedSpecies>, why: &str| {
        let mut reasons = plan.reasons.clone();
        for (reason, climbed) in reasons.iter_mut().zip(&plan.climbed) {
            if *climbed {
                *reason = Some(why.to_owned());
            }
        }
        let none = vec![false; targets.len()];
        let reactions = report(&reasons, &none, &|_| (None, None));
        let mut result = first;
        result.climb = Some(NetworkClimb {
            rule: SPLIT_RULE.to_owned(),
            before: result.verdict.clone(),
            reactions,
            species,
            steps: Vec::new(),
        });
        result
    };
    if plan.run.is_empty() {
        // Every target met, refused or not computed, or every species of the
        // climbed ones already at a level the contract chose for its share.
        return Ok(unclimbed(
            first,
            species,
            "every species of it already came from a level the contract chose for a share at \
             least as tight; nothing was re-run",
        ));
    }
    let document = second_graph(graph, bound, session, &plan.run)?;
    let checked_second = match crate::graph::check(&document) {
        Ok(checked) => checked,
        Err(error @ QError::Cancelled { .. }) => return Err(error),
        Err(error) => {
            // The single points resolved one by one; their graph did not.
            let why = format!(
                "the graph of the second pass was refused — {}",
                words(&error)
            );
            for (name, planned) in &plan.run {
                species.push(refused_species(name, planned, previous(name), &why));
            }
            species.sort_by(|a, b| a.name.cmp(&b.name));
            return Ok(unclimbed(first, species, &why));
        }
    };
    let retake = |name: &str| graph.node(name).is_ok_and(is_network_answer);
    let mut second = Session::seeded(&checked_second, session, &retake);
    second.advance(ctx, store, &|_| true)?;
    if ctx.check_cancelled().is_err() {
        return Ok(first);
    }
    let second_bound = checked_second
        .network
        .as_ref()
        .ok_or_else(|| QError::Internal {
            location: "network::climb".into(),
            message: "the second pass carries no network".into(),
        })?;
    let mut result = super::evaluate_as(ctx, second_bound, &second, true)?;
    let second_claims = claims(second_bound, &second);
    for (name, planned) in &plan.run {
        species.push(climbed_species(
            name,
            planned,
            previous(name),
            replaced(name),
            &second,
        ));
    }
    species.sort_by(|a, b| a.name.cmp(&b.name));
    let after = |target: &Target<'_>| {
        let reported = result.reaction(&target.reaction.spec.name);
        match answer_target(reported, target.quantity) {
            Some(found) => (
                Some(rule::check(
                    found.tolerance,
                    found.achieved,
                    &target.coefficients,
                    &second_claims,
                )),
                None,
            ),
            None => (
                None,
                Some(format!(
                    "after the climb its answer was not computed: blocked by {}",
                    reported.map_or_else(String::new, |found| found.blocked_by.join(", "))
                )),
            ),
        }
    };
    let reactions = report(&plan.reasons, &plan.climbed, &after);
    let steps: Vec<StepRecord> = checked_second
        .order()
        .iter()
        .filter(|name| {
            plan.run
                .keys()
                .any(|species| **name == format!("{species}{CLIMB_SUFFIX}"))
                || retake(name)
        })
        .filter_map(|name| second.record(name).cloned())
        .collect();
    result.climb = Some(NetworkClimb {
        rule: SPLIT_RULE.to_owned(),
        before: first.verdict,
        reactions,
        species,
        steps,
    });
    Ok(result)
}

/// What the capabilities document says of a network's climb.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "[network] climb = true; absent or false, nothing is re-run and the graph's identity is unchanged",
        "trigger": "a target on K or k not met under the contract: every species of its governing free energy came from a level the contract chose, and the budget's half-width plus Σ|ν|·claim is within the tolerance",
        "split": SPLIT_RULE,
        "rerun": "each species as a single point `<species>.climb` with task.target = its share, through the store; the job-level contract selects and escalates the rung",
        "refused": "a species whose single point the engine refuses (no rung claims its share; a continuum that refuses the contract) is named with the refusal, and its targets keep their first-pass verdict, marked not climbed",
        "not_climbed": "a rate target with Eckart tunnelling (not linear in the energies), and a target whose answer was not computed",
        "second_pass": "the graph a climb writes — every first-pass step, species bound, re-run ones to their `.climb` step — run with the first pass already taken; its network equals that graph written by hand without climb",
    })
}
