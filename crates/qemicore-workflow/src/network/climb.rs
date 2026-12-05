//! Climbing the accuracy contract at graph level: `[network] climb = true`.
//!
//! # What a climb does
//!
//! After the first pass, every target on a reaction's `K` or `k` is held
//! against the contract under the one-level rule
//! ([`crate::contract::climb::ONE_LEVEL_RULE`],
//! [`crate::contract::climb::check_relation`]): a claim of the contract is a
//! measured interval of reaction energies at one level, so a target is met
//! when every species of its governing free energy — the net stoichiometry
//! for `K`; the saddle and the reactants for `k` — ran at one level of the
//! ladder and that level's claim, taken once, plus `Σ |ν| ×` the runs' own
//! terms is within the tolerance.
//!
//! A target whose answer was not computed, and a rate target with Eckart
//! tunnelling (whose transmission is not linear in the species' energies, so
//! a claim on the barrier does not bound it), are not climbed, and say why.
//!
//! # Targets that share a species climb together
//!
//! A species has one energy in a network, so two targets that share one
//! cannot be given levels of their own
//! ([`crate::contract::climb::SHARED_SPECIES_RULE`]). Every other target is
//! put in a **group** with each target it can reach through shared species.
//! A group whose targets are all met already is left alone. Any other group
//! is run at one level: the cheapest, by the cost prediction summed over the
//! group's species, that every species is eligible for and whose claim holds
//! every target's own tolerance — a target's claim being the widest over its
//! own species' classes. The targets of the group that were met already are
//! re-run with it, so that none is left with two levels in it.
//!
//! Each species of the group is re-run as the single point
//! [`crate::contract::climb::single_point_at`] writes, as a graph step named
//! `<species>.climb` ([`super::CLIMB_SUFFIX`]): `task.level` the group's
//! level and `task.target` the tightest tolerance among the targets the
//! species is in, so the job-level contract reports on that level and tries
//! no other. A species whose energy already came from that level under the
//! contract is kept.
//!
//! # One pass, and what is said when it is not enough
//!
//! A climb runs each species once. The level is chosen on its claim, before
//! the runs' own terms — convergence residues, fits — are known; when those
//! then leave a target past its tolerance, by a margin many orders below the
//! claim, the target is reported not met at that level with the margin, and
//! nothing further is re-run. A target tighter by that margin asks for the
//! next level. An answer job's climb does climb again there
//! ([`crate::answers`]); a network does not, because the jobs it may run are
//! counted before it starts (`climb_jobs` of the plan, which a served
//! tool's guardrail holds it to) and a second round is not in that count.
//!
//! Until 2026-11-29 the tolerance was split between the species
//! (`T / Σ|ν|`) and each was handed to the job-level contract alone, which
//! chose and escalated its own level. That asked of each species what was
//! only measured of their difference, and let one reaction's species land on
//! different levels, where nothing cancels.
//!
//! # Refusals, before anything runs
//!
//! A target no level of its group holds — none claims its tolerance for
//! every species the group would run — is left out by name with that
//! refusal, and the group is formed again without it, which can only loosen
//! what is asked. Every single point is then resolved
//! ([`crate::settings::canonical_spec`], which is what running it would do
//! before any SCF). A species whose single point the engine refuses — a
//! continuum that refuses the contract — is reported by name with the
//! engine's words, and every target it is in is not climbed: its first-pass
//! verdict stands, marked so. Each round drops at least one target, so this
//! ends; and it is a function of the document and the first pass alone, so
//! it is deterministic.
//!
//! # The last pass is a graph that could be written by hand
//!
//! The climb writes the graph it runs: every step of the first, the
//! network's species bound to their steps, and each re-run species bound to
//! its `<species>.climb` step for its energy. It runs that graph through the
//! same store with every step of the first pass already taken, so only the
//! single points and the answer steps over them run, and evaluates its
//! network. So the network a climb reports equals the network of that graph
//! written by hand without `climb`, bit for bit, and each single point has
//! the run id the same job written by hand has.

use std::collections::{BTreeMap, BTreeSet};

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::graph::{
    GRAPH_SCHEMA, GraphSpec, NetworkClimb, NetworkClimbReaction, NetworkReactionResult,
    NetworkResult, NetworkSpec, NetworkSpecies, StepRecord, StepSpec, StepStatus,
};
use qemicore_common::schema::job::{JobSpec, TaskSpec};
use qemicore_common::schema::result::{AnswerTarget, ClimbedSpecies, ContractCheck};
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};

use super::{Bound, BoundReaction, BoundSpecies, CLIMB_SUFFIX, counts};
use crate::contract::climb::{self as rule, GroupLevel, ONE_LEVEL_RULE, SHARED_SPECIES_RULE};
use crate::contract::{Rung, key};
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

    fn tolerance(&self) -> Option<f64> {
        self.found.as_ref().map(|found| found.tolerance)
    }

    /// A rate whose transmission is not linear in the species' energies.
    fn eckart(&self) -> bool {
        self.quantity == "k"
            && self
                .reaction
                .spec
                .tunnelling
                .as_deref()
                .is_some_and(|t| t.eq_ignore_ascii_case("eckart"))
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

/// The level each species' energy came from in a session and the contract's
/// claim for it there; `None` for an energy the contract chose no level for.
fn claims(bound: &Bound, session: &Session<'_>) -> BTreeMap<String, Option<(String, f64)>> {
    bound
        .species
        .iter()
        .map(|species| {
            let claim = session
                .done
                .result(source(species).0)
                .ok()
                .and_then(rule::level_claim);
            (species.name.clone(), claim)
        })
        .collect()
}

/// `Σ |ν| ×` the runs' own terms over a target's species, as the job-level
/// contract counts them, when every one of their energies came from a level
/// of the ladder under the contract. `None` otherwise: a pinned energy has
/// no level whose interval says which terms are already measured.
fn own_of(target: &Target<'_>, bound: &Bound, session: &Session<'_>) -> Option<f64> {
    let mut own = 0.0;
    for (name, coefficient) in &target.coefficients {
        let species = bound.species.iter().find(|found| found.name == *name)?;
        let result = session.done.result(source(species).0).ok()?;
        result.plan.contract.as_ref()?;
        let rung = crate::contract::named_rung(&result.plan.level).ok()?;
        own +=
            f64::from(coefficient.unsigned_abs()) * crate::execute::own_terms(&result.unc, &rung);
    }
    Some(own)
}

/// The contract's verdict on a target in a session. The half-width is the
/// runs' own terms when every species is at a contracted level, and the
/// answer's budget otherwise — where a species is unclaimed and the target
/// is not met whatever it is.
fn verdict_in(
    target: &Target<'_>,
    found: &AnswerTarget,
    bound: &Bound,
    session: &Session<'_>,
    claims: &BTreeMap<String, Option<(String, f64)>>,
) -> ContractCheck {
    rule::check_relation(
        found.tolerance,
        own_of(target, bound, session).or(found.achieved),
        &target.coefficients,
        claims,
    )
}

/// Whether a species' present energy already came from `rung` under the
/// contract.
fn already_at(session: &Session<'_>, species: &BoundSpecies, rung: &Rung) -> bool {
    session
        .done
        .result(source(species).0)
        .ok()
        .is_some_and(|result| result.plan.contract.is_some() && result.plan.level == key(rung))
}

/// One species to re-run: the level, the tolerance its single point is held
/// against and the targets it is re-run for.
#[derive(Clone, PartialEq)]
struct Planned {
    rung: Rung,
    tolerance: f64,
    reactions: Vec<String>,
}

/// A species the engine refused a single point: its tolerance, the targets
/// it was for, and the engine's words.
type Refused = (f64, Vec<String>, String);

/// The engine's words for a refusal.
fn words(error: &QError) -> String {
    format!("{}: {error}", error.code())
}

fn kcal(hartree: f64) -> f64 {
    Energy::hartree(hartree).as_kcal_per_mol()
}

/// The plan of a climb: which targets are climbed at which level, which are
/// not and why, which species are re-run, and which were refused.
struct Plan {
    reasons: Vec<Option<String>>,
    levels: Vec<Option<Rung>>,
    run: BTreeMap<String, Planned>,
    refused: BTreeMap<String, Refused>,
}

/// The targets still to be decided, in groups that share species: each
/// group the indices of its targets, in order.
fn groups(targets: &[Target<'_>], open: &[bool]) -> Vec<Vec<usize>> {
    let mut grouped = vec![false; targets.len()];
    let mut out: Vec<Vec<usize>> = Vec::new();
    for start in 0..targets.len() {
        if !open[start] || grouped[start] {
            continue;
        }
        let mut members = vec![start];
        grouped[start] = true;
        let mut next = 0;
        while next < members.len() {
            let current = members[next];
            next += 1;
            for (other, target) in targets.iter().enumerate() {
                if open[other]
                    && !grouped[other]
                    && targets[current]
                        .coefficients
                        .keys()
                        .any(|name| target.involves(name))
                {
                    grouped[other] = true;
                    members.push(other);
                }
            }
        }
        members.sort_unstable();
        out.push(members);
    }
    out
}

/// What a group's species are, and the levels all of them can run at.
struct Group<'a> {
    targets: &'a [usize],
    species: Vec<String>,
    levels: Vec<GroupLevel>,
}

impl Group<'_> {
    /// The positions, among the group's species, of a target's.
    fn members(&self, target: &Target<'_>) -> Vec<usize> {
        self.species
            .iter()
            .enumerate()
            .filter(|(_, name)| target.involves(name))
            .map(|(at, _)| at)
            .collect()
    }

    /// Whether `level`'s claim holds a target's tolerance.
    fn holds(&self, level: &GroupLevel, target: &Target<'_>) -> bool {
        target
            .tolerance()
            .is_some_and(|tolerance| level.claim_over(&self.members(target)) <= tolerance)
    }

    /// The cheapest level that holds every target of the group.
    fn level(&self, targets: &[Target<'_>]) -> Option<&GroupLevel> {
        self.levels
            .iter()
            .filter(|level| {
                self.targets
                    .iter()
                    .all(|at| self.holds(level, &targets[*at]))
            })
            .min_by(|a, b| {
                a.seconds
                    .total_cmp(&b.seconds)
                    .then(a.rung.cost.cmp(&b.rung.cost))
            })
    }

    /// Why no level of the group holds a target, in the engine's code and
    /// words.
    fn unreachable(&self, target: &Target<'_>) -> String {
        let members = self.members(target);
        let narrowest = self
            .levels
            .iter()
            .min_by(|a, b| {
                a.claim_over(&members)
                    .total_cmp(&b.claim_over(&members))
                    .then(a.rung.cost.cmp(&b.rung.cost))
            })
            .map_or_else(
                || {
                    "no level of the ladder takes every species of the targets it shares \
                     species with"
                        .to_owned()
                },
                |level| {
                    format!(
                        "the narrowest claim of a level every species of the targets it shares \
                         species with is eligible for is {:.1} kcal/mol, at {}",
                        kcal(level.claim_over(&members)),
                        level.rung.described()
                    )
                },
            );
        format!(
            "TARGET_UNREACHABLE: a tolerance of {:.3} kcal/mol on its governing energy is not \
             claimed by any level of the accuracy contract's ladder for every species of it: \
             {narrowest}. Loosen the target; not climbed, and its first-pass verdict stands",
            kcal(target.tolerance().unwrap_or(f64::NAN))
        )
    }
}

/// Why a target is not for the climb at all, or `None` for one that is.
fn not_bounded(target: &Target<'_>) -> Option<String> {
    if target.found.is_none() {
        return Some(format!(
            "its answer was not computed on the first pass (blocked by {}), so it has no \
             tolerance to hold a level against",
            target.blocked_by.join(", ")
        ));
    }
    target.eckart().then(|| {
        "the rate carries Eckart tunnelling, whose transmission is not linear in the species' \
         energies, so a level's claim on the barrier would not bound it; not climbed"
            .to_owned()
    })
}

/// The single point of each species with no level named: what it is
/// eligible for and what each level claims for it.
fn bases(bound: &Bound, session: &Session<'_>) -> Result<BTreeMap<String, JobSpec>> {
    bound
        .species
        .iter()
        .map(|species| {
            let (from, from_frequencies) = source(species);
            let job = rule::single_point(
                session.done.job(from)?,
                from_frequencies,
                &rule::target_text(1.0),
            )?;
            Ok((species.name.clone(), job))
        })
        .collect()
}

/// What deciding one group came to.
enum Decided {
    /// Every target met already: nothing to climb.
    Met,
    /// Run at this level; the species to re-run for it.
    Level(Rung, BTreeMap<String, Planned>),
    /// These targets are left out, each with its reason; with the species
    /// refused, when a refusal is why.
    Dropped(Vec<(usize, String)>, BTreeMap<String, Refused>),
}

/// Everything a group's decision reads.
struct Deciding<'a, 'b> {
    bound: &'a Bound,
    session: &'a Session<'b>,
    targets: &'a [Target<'a>],
    before: &'a [Option<ContractCheck>],
    bases: &'a BTreeMap<String, JobSpec>,
}

impl Deciding<'_, '_> {
    /// The species of a group at a level: each one's tolerance and targets,
    /// and the engine's refusal of any single point it would not run.
    fn species_at(
        &self,
        group: &Group<'_>,
        rung: &Rung,
    ) -> Result<(BTreeMap<String, Planned>, BTreeMap<String, Refused>)> {
        let mut run = BTreeMap::new();
        let mut refused = BTreeMap::new();
        for name in &group.species {
            let species = self
                .bound
                .species
                .iter()
                .find(|found| found.name == *name)
                .ok_or_else(|| QError::Internal {
                    location: "network::climb".into(),
                    message: format!("species {name:?} of a target is not bound"),
                })?;
            if already_at(self.session, species, rung) {
                continue;
            }
            let mine: Vec<usize> = group
                .targets
                .iter()
                .copied()
                .filter(|at| self.targets[*at].involves(name))
                .collect();
            let tolerance = mine
                .iter()
                .filter_map(|at| self.targets[*at].tolerance())
                .fold(f64::INFINITY, f64::min);
            let reactions: Vec<String> = mine
                .iter()
                .map(|at| self.targets[*at].reaction.spec.name.clone())
                .collect();
            let (from, from_frequencies) = source(species);
            let job = rule::single_point_at(
                self.session.done.job(from)?,
                from_frequencies,
                tolerance,
                rung,
            )?;
            match crate::settings::canonical_spec(&job) {
                Ok(_) => {
                    run.insert(
                        name.clone(),
                        Planned {
                            rung: *rung,
                            tolerance,
                            reactions,
                        },
                    );
                }
                Err(error) => {
                    refused.insert(name.clone(), (tolerance, reactions, words(&error)));
                }
            }
        }
        Ok((run, refused))
    }

    /// The targets of a group no level holds, each with its refusal.
    fn unreachable(&self, group: &Group<'_>) -> Vec<(usize, String)> {
        let mut dropped: Vec<(usize, String)> = group
            .targets
            .iter()
            .filter(|at| {
                !group
                    .levels
                    .iter()
                    .any(|level| group.holds(level, &self.targets[**at]))
            })
            .map(|at| (*at, group.unreachable(&self.targets[*at])))
            .collect();
        if dropped.is_empty() {
            // Each target has a level of its own and they have none in
            // common: the tightest is left out and the rest tried again.
            let tolerance = |at: usize| self.targets[at].tolerance().unwrap_or(f64::NAN);
            let tightest = group
                .targets
                .iter()
                .copied()
                .min_by(|a, b| tolerance(*a).total_cmp(&tolerance(*b)));
            if let Some(at) = tightest {
                dropped.push((
                    at,
                    "no one level of the ladder holds it together with the targets it shares \
                     species with; not climbed, and its first-pass verdict stands"
                        .to_owned(),
                ));
            }
        }
        dropped
    }

    /// Decide one group: see the module documentation.
    fn group(&self, members: &[usize]) -> Result<Decided> {
        if members
            .iter()
            .all(|at| self.before[*at].as_ref().is_some_and(|check| check.met))
        {
            return Ok(Decided::Met);
        }
        let species: Vec<String> = members
            .iter()
            .flat_map(|at| self.targets[*at].coefficients.keys().cloned())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let jobs: Vec<&JobSpec> = species
            .iter()
            .filter_map(|name| self.bases.get(name))
            .collect();
        let group = Group {
            targets: members,
            levels: rule::group_levels(&jobs),
            species,
        };
        let Some(level) = group.level(self.targets) else {
            return Ok(Decided::Dropped(self.unreachable(&group), BTreeMap::new()));
        };
        let (run, refused) = self.species_at(&group, &level.rung)?;
        if refused.is_empty() {
            return Ok(Decided::Level(level.rung, run));
        }
        let dropped = members
            .iter()
            .filter_map(|at| {
                refused
                    .iter()
                    .find(|(name, _)| self.targets[*at].involves(name))
                    .map(|(name, (_, _, error))| {
                        (
                            *at,
                            format!(
                                "species {name:?} was refused a single point at {} — {error}; \
                                 not climbed, and its first-pass verdict stands",
                                key(&level.rung)
                            ),
                        )
                    })
            })
            .collect();
        Ok(Decided::Dropped(dropped, refused))
    }
}

/// Decide what to climb: see the module documentation.
fn decide(
    bound: &Bound,
    session: &Session<'_>,
    targets: &[Target<'_>],
    before: &[Option<ContractCheck>],
) -> Result<Plan> {
    let mut reasons: Vec<Option<String>> = targets.iter().map(not_bounded).collect();
    let bases = bases(bound, session)?;
    let deciding = Deciding {
        bound,
        session,
        targets,
        before,
        bases: &bases,
    };
    let mut refused: BTreeMap<String, Refused> = BTreeMap::new();
    loop {
        let open: Vec<bool> = reasons.iter().map(Option::is_none).collect();
        let mut levels: Vec<Option<Rung>> = vec![None; targets.len()];
        let mut run: BTreeMap<String, Planned> = BTreeMap::new();
        let mut met: Vec<usize> = Vec::new();
        let mut changed = false;
        for members in groups(targets, &open) {
            match deciding.group(&members)? {
                Decided::Met => met.extend(members),
                Decided::Level(rung, species) => {
                    for at in &members {
                        levels[*at] = Some(rung);
                    }
                    run.extend(species);
                }
                Decided::Dropped(dropped, species) => {
                    changed = true;
                    for (at, reason) in dropped {
                        reasons[at] = Some(reason);
                    }
                    refused.extend(species);
                }
            }
        }
        if changed {
            continue;
        }
        for at in met {
            reasons[at] =
                Some("met under the contract on the first pass; nothing to climb".to_owned());
        }
        // A species refused for a target since left out, and re-run after
        // all for another, is not a refusal of the plan.
        refused.retain(|name, _| !run.contains_key(name));
        return Ok(Plan {
            reasons,
            levels,
            run,
            refused,
        });
    }
}

/// The step a climb runs a species' single point as.
fn climb_step(
    graph: &Checked,
    session: &Session<'_>,
    species: &BoundSpecies,
    planned: &Planned,
) -> Result<StepSpec> {
    let (from, from_frequencies) = source(species);
    let node = graph.node(from)?;
    let job = rule::single_point_at(
        session.done.job(from)?,
        from_frequencies,
        planned.tolerance,
        &planned.rung,
    )?;
    Ok(StepSpec {
        name: format!("{}{CLIMB_SUFFIX}", species.name),
        mol: node.step.mol.clone(),
        geometry_from: node.step.geometry_from.clone(),
        task: TaskSpec {
            prop: job.task.prop,
            target: job.task.target,
            level: job.task.level,
            ..TaskSpec::default()
        },
        method: Some(job.method),
        engine: Some(job.engine),
        embedding: job.embedding,
        ..StepSpec::default()
    })
}

/// The graph of a pass: see the module documentation.
fn pass_graph(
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
                let step = climb_step(graph, session, found, planned)?;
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

/// One species' report from a pass.
fn climbed_species(
    name: &str,
    planned: &Planned,
    previous_run: Option<String>,
    replaces: Option<String>,
    pass: &Session<'_>,
) -> ClimbedSpecies {
    let step = format!("{name}{CLIMB_SUFFIX}");
    let record = pass.record(&step);
    let result = pass.done.result(&step).ok();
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
        tolerance: planned.tolerance,
        target: rule::target_text(planned.tolerance),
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
    tolerance: f64,
    reactions: &[String],
    previous_run: Option<String>,
    error: &str,
) -> ClimbedSpecies {
    ClimbedSpecies {
        name: name.to_owned(),
        tolerance,
        target: rule::target_text(tolerance),
        reactions: reactions.to_vec(),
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

/// One pass run in full: the network over it and what the report needs of
/// its session, which does not outlive the pass.
struct Ran {
    result: NetworkResult,
    /// Per target: the verdict after the pass, or why there is none.
    after: Vec<(Option<ContractCheck>, Option<String>)>,
    species: Vec<ClimbedSpecies>,
    steps: Vec<StepRecord>,
}

/// What running a plan's graph came to.
enum Pass {
    Ran(Box<Ran>),
    /// The single points resolved one by one; their graph did not.
    Refused(String),
    Cancelled,
}

/// Everything a pass reads of the first one.
struct First<'a, 'b> {
    graph: &'a Checked,
    bound: &'a Bound,
    session: &'a Session<'b>,
    targets: &'a [Target<'a>],
}

impl First<'_, '_> {
    fn species(&self, name: &str) -> Option<&BoundSpecies> {
        self.bound
            .species
            .iter()
            .find(|species| species.name == name)
    }

    /// The run id a species' energy came from before the climb.
    fn previous(&self, name: &str) -> Option<String> {
        self.species(name)
            .and_then(|species| self.session.done.result(source(species).0).ok())
            .map(|result| result.run.id.clone())
    }

    /// Run a plan's graph with the first pass already taken.
    fn run(&self, ctx: &Ctx, plan: &Plan, store: Option<&mut dyn ResultStore>) -> Result<Pass> {
        let document = pass_graph(self.graph, self.bound, self.session, &plan.run)?;
        let checked = match crate::graph::check(&document) {
            Ok(checked) => checked,
            Err(error @ QError::Cancelled { .. }) => return Err(error),
            Err(error) => {
                return Ok(Pass::Refused(format!(
                    "the graph of the climb was refused — {}",
                    words(&error)
                )));
            }
        };
        let retake = |name: &str| self.graph.node(name).is_ok_and(is_network_answer);
        let mut pass = Session::seeded(&checked, self.session, &retake);
        pass.advance(ctx, store, &|_| true)?;
        if ctx.check_cancelled().is_err() {
            return Ok(Pass::Cancelled);
        }
        let bound = checked.network.as_ref().ok_or_else(|| QError::Internal {
            location: "network::climb".into(),
            message: "the graph of the climb carries no network".into(),
        })?;
        let result = super::evaluate_as(ctx, bound, &pass, true)?;
        let claims = claims(bound, &pass);
        let after = self
            .targets
            .iter()
            .map(|target| {
                let reported = result.reaction(&target.reaction.spec.name);
                match answer_target(reported, target.quantity) {
                    Some(found) => (
                        Some(verdict_in(target, &found, bound, &pass, &claims)),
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
            })
            .collect();
        let species = plan
            .run
            .iter()
            .map(|(name, planned)| {
                let replaces = self
                    .species(name)
                    .and_then(|species| species.energy.clone());
                climbed_species(name, planned, self.previous(name), replaces, &pass)
            })
            .collect();
        let steps = checked
            .order()
            .iter()
            .filter(|name| {
                plan.run
                    .keys()
                    .any(|species| **name == format!("{species}{CLIMB_SUFFIX}"))
                    || retake(name)
            })
            .filter_map(|name| pass.record(name).cloned())
            .collect();
        Ok(Pass::Ran(Box::new(Ran {
            result,
            after,
            species,
            steps,
        })))
    }
}

/// The report of every target, in order. `stopped` is why nothing was run
/// in full, for the targets a plan would have climbed.
fn reactions(
    targets: &[Target<'_>],
    before: &[Option<ContractCheck>],
    plan: &Plan,
    ran: Option<&Ran>,
    stopped: Option<&str>,
) -> Vec<NetworkClimbReaction> {
    targets
        .iter()
        .enumerate()
        .map(|(at, target)| {
            let level = plan.levels[at].filter(|_| ran.is_some());
            let (after, failure) = match (level, ran) {
                (Some(_), Some(ran)) => ran.after[at].clone(),
                _ => (None, None),
            };
            // Chosen on its claim; the runs' own terms were not known then.
            let unmet = after
                .as_ref()
                .filter(|check| !check.met)
                .and_then(|check| Some((check.claimed?, check.achieved?, check.tolerance)))
                .map(|(claimed, own, tolerance)| {
                    format!(
                        "the level was chosen on its claim, and the runs' own terms \
                         ({own:.3e} Eh) then leave it {:.3e} Eh past its tolerance; a network's \
                         climb runs each species once, so nothing further was re-run and the \
                         answer at this level stands, not met. A target tighter by that margin \
                         asks for the next level",
                        claimed + own - tolerance
                    )
                });
            let not_run = (plan.levels[at].is_some() && level.is_none())
                .then(|| stopped.map(str::to_owned))
                .flatten();
            NetworkClimbReaction {
                reaction: target.reaction.spec.name.clone(),
                quantity: target.quantity.to_owned(),
                requested: target.requested.clone(),
                coefficients: target.coefficients.clone(),
                species_tolerance: target.tolerance(),
                level: level.as_ref().map(key),
                before: before[at].clone(),
                climbed: level.is_some(),
                after,
                reason: plan.reasons[at].clone().or(failure).or(unmet).or(not_run),
            }
        })
        .collect()
}

/// Climb the network's targets: see the module documentation. Returns the
/// network the caller reports — evaluated again after the climb when
/// anything was re-run, the first pass otherwise — with the climb's report.
///
/// # Errors
/// As [`super::evaluate`] for a pass; a step that fails is a record in the
/// report, not an error. A cancelled climb returns the first pass, and the
/// caller, seeing the cancellation, reports the graph as cancelled.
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
    let before: Vec<Option<ContractCheck>> = targets
        .iter()
        .map(|target| {
            target
                .found
                .as_ref()
                .map(|found| verdict_in(target, found, bound, session, &first_claims))
        })
        .collect();
    let passes = First {
        graph,
        bound,
        session,
        targets: &targets,
    };
    let plan = decide(bound, session, &targets, &before)?;
    // One pass: each species once, as the plan's `climb_jobs` counts.
    let mut stopped: Option<String> = None;
    let ran = if plan.run.is_empty() {
        None
    } else {
        match passes.run(ctx, &plan, store)? {
            Pass::Cancelled => return Ok(first),
            Pass::Refused(why) => {
                stopped = Some(why);
                None
            }
            Pass::Ran(ran) => Some(ran),
        }
    };
    let rule = format!("{ONE_LEVEL_RULE}. {SHARED_SPECIES_RULE}");
    let refused = |plan: &Plan| -> Vec<ClimbedSpecies> {
        plan.refused
            .iter()
            .map(|(name, (tolerance, reactions, error))| {
                refused_species(name, *tolerance, reactions, passes.previous(name), error)
            })
            .collect()
    };
    let Some(ran) = ran else {
        // Nothing was run in full: every target met, refused or not
        // computed, every species already at its group's level, or the
        // climb's graph refused.
        let mut species = refused(&plan);
        if let Some(why) = &stopped {
            for (name, planned) in &plan.run {
                species.push(refused_species(
                    name,
                    planned.tolerance,
                    &planned.reactions,
                    passes.previous(name),
                    why,
                ));
            }
        }
        species.sort_by(|a, b| a.name.cmp(&b.name));
        let why = stopped.unwrap_or_else(|| {
            "every species of it already came from the level its group runs at, under the \
             contract; nothing was re-run"
                .to_owned()
        });
        let reactions = reactions(&targets, &before, &plan, None, Some(&why));
        let mut result = first;
        result.climb = Some(NetworkClimb {
            rule,
            before: result.verdict.clone(),
            reactions,
            species,
            steps: Vec::new(),
        });
        return Ok(result);
    };
    let reactions = reactions(&targets, &before, &plan, Some(&ran), None);
    let mut species = refused(&plan);
    let Ran {
        mut result,
        species: climbed,
        steps,
        ..
    } = *ran;
    species.extend(climbed);
    species.sort_by(|a, b| a.name.cmp(&b.name));
    result.climb = Some(NetworkClimb {
        rule,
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
        "trigger": "a target on K or k not met under the contract: every species of its governing free energy ran at one level of the ladder under the contract, and that level's claim, taken once, plus Σ|ν| × the runs' own terms is within the tolerance",
        "rule": ONE_LEVEL_RULE,
        "shared_species": SHARED_SPECIES_RULE,
        "rerun": "each species of a group as a single point `<species>.climb` with task.level = the group's level and task.target = the tightest tolerance among the targets it is in, through the store; the job-level contract reports on that level and tries no other",
        "own_terms": "a climb runs each species once: the level is chosen on its claim, and when the runs' own terms then leave a target past its tolerance it is reported not met at that level with the margin, and nothing further is re-run (an answer job's climb does climb again there)",
        "refused": "a target no level of its group holds is left out by name (TARGET_UNREACHABLE) and keeps its first-pass verdict; a species whose single point the engine refuses (a continuum that refuses the contract) is named with the refusal, and its targets keep theirs, marked not climbed",
        "not_climbed": "a rate target with Eckart tunnelling (not linear in the energies), and a target whose answer was not computed",
        "last_pass": "the graph a climb writes — every first-pass step, species bound, re-run ones to their `.climb` step — run with the first pass already taken; its network equals that graph written by hand without climb",
        "before_2026_11_29": "the tolerance was split T/Σ|ν| between the species and each chose its own level",
    })
}
