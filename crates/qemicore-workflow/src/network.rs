//! Reaction networks: a `[network]` of species and reactions over the steps
//! of a graph.
//!
//! # What a network is here
//!
//! Each species is bound to graph steps — a `frequencies` step for its
//! thermochemistry and optionally an `energy` step at the same structure for
//! a better electronic energy — or generated from a starting structure as an
//! optimisation, a frequencies step and, when the network names one, a
//! single point. Each reaction becomes answer steps over those species: an
//! `equilibrium` step and, where it names a saddle, a `rate` step. The
//! relations are [`qemicore_opt::answers`]' own, run as ordinary jobs, so
//! every reaction quantity has a run id.
//!
//! What the network adds is what no single answer can hold: **one identity
//! per error source across the whole set.**
//!
//! # Which error terms are one source, and why
//!
//! 1. **The same species in several reactions.** A species is one
//!    calculation with one run id, so its error is one number wherever it
//!    appears. Its terms carry the same identities in every reaction, which
//!    is what makes a cycle close exactly: around a cycle that is closed
//!    species by species, every source enters with a net coefficient of zero.
//!    This is not an assumption.
//! 2. **Different species, the kinds the request lists, at an identical
//!    level.** For a kind in `error_sharing`, two species' terms are one
//!    source when — and only when — their energies come from steps whose
//!    resolved `method` and `engine` blocks are identical
//!    ([`crate::graph::level_id`]). Listing a kind is the request's statement
//!    that such a level's error is common to the species; the level check is
//!    the part the network can verify, and it does. Nothing is listed by
//!    default: the engine's method terms describe relative energies already,
//!    and cancelling them between different molecules without being asked
//!    would under-report.
//! 3. **Everything else** is its species' own source.
//!
//! Distinct sources are combined by `combination`, linear by default: the
//! sum of magnitudes, which never under-reports.
//!
//! # Cycles
//!
//! A declared cycle is evaluated from its net stoichiometry, so what the
//! legs share cancels before any arithmetic: a cycle closed species by
//! species sums to exactly zero with exactly zero width. Beside it is the
//! interval the same sum would have were every leg an independent quantity,
//! which is what a spreadsheet of reaction energies would report.
//!
//! # The rate-limiting step
//!
//! For a declared linear mechanism, the saddle lying highest above the most
//! stable state that precedes it — the energetic span of one pass through
//! the sequence (Kozuch and Shaik, Acc. Chem. Res. 44, 101 (2011)) — with
//! the interval of that span, and whether the budget separates it from the
//! runner-up: the difference of two spans is itself a combination of species
//! free energies, so what the two share cancels in it.
//!
//! # The contract
//!
//! A `target` on a reaction's `K` or `rate_target` on its `k` is passed to
//! the answer step, which resolves it through
//! [`qemicore_opt::answers::target`] into a tolerance on the governing free
//! energy and, where the budget misses it, the source to improve and how far.
//! The network reports that as its verdict, naming the species that carry
//! the source.
//!
//! With `climb = true` the network also climbs to it (`climb`): every
//! target not met under the contract has the species of its governing
//! energy — and of every target it shares species with — re-run as single
//! points at one level of the contract's ladder, whose claim is taken once
//! ([`crate::contract::climb::ONE_LEVEL_RULE`],
//! [`crate::contract::climb::SHARED_SPECIES_RULE`]), and the network is
//! evaluated again on the new energies. Without it nothing is re-run, and
//! the tolerance is the caller's to act on.

use std::collections::{BTreeMap, BTreeSet};

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{Combination, ConfidenceBasis, TermKind};
use qemicore_common::schema::graph::{
    EnergySpan, NetworkCycleResult, NetworkMechanismResult, NetworkReaction, NetworkReactionResult,
    NetworkResult, NetworkSharing, NetworkSpec, NetworkSpeciesResult, NetworkTerm, NetworkVerdict,
    ProfilePoint, RateLimiting, ReactionRate, ReactionThermodynamics, SharedSource, StepSpec,
    StepSpecies, UnmetTarget,
};
use qemicore_common::schema::job::{AnswerSpec, AnswerSpeciesSpec, TaskSpec};
use qemicore_common::schema::result::{AnswerTarget, AnswerValue};
use qemicore_common::{QError, Result};
use qemicore_uq::propagate::{Propagated, Quantity, Source, linear};

use crate::graph::{Checked, LEVEL_PLACEHOLDER, Session, invalid, valid_name};

pub(crate) mod climb;

/// Most species or reactions one network holds.
pub const MAX_MEMBERS: usize = 512;

/// The suffix of the step a climb re-runs a species' energy as:
/// `<species>.climb`.
pub const CLIMB_SUFFIX: &str = ".climb";

/// The definition of the rate-limiting step, as every result states it.
pub const RATE_LIMITING_RULE: &str = "The rate-limiting saddle is the one lying highest in \
    free energy above the most stable state that precedes it in the sequence (the energetic \
    span of one pass through a linear mechanism; Kozuch and Shaik, Acc. Chem. Res. 44, 101 \
    (2011)), each species at the standard state of its own record";

/// One species as bound to steps.
#[derive(Debug, Clone)]
pub(crate) struct BoundSpecies {
    pub(crate) name: String,
    pub(crate) saddle: bool,
    pub(crate) frequencies: String,
    pub(crate) energy: Option<String>,
}

/// One reaction as bound to answer steps.
#[derive(Debug, Clone)]
pub(crate) struct BoundReaction {
    pub(crate) spec: NetworkReaction,
    pub(crate) stoichiometry: BTreeMap<String, i32>,
    pub(crate) equilibrium: String,
    pub(crate) rate: Option<String>,
}

/// A network whose species and reactions are bound to steps.
#[derive(Debug, Clone)]
pub(crate) struct Bound {
    spec: NetworkSpec,
    pub(crate) species: Vec<BoundSpecies>,
    pub(crate) reactions: Vec<BoundReaction>,
    sharing: Vec<TermKind>,
    combination: Combination,
}

fn field(member: &str) -> String {
    format!("network.{member}")
}

fn tag_of(kind: TermKind) -> String {
    serde_json::to_value(kind)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("{kind:?}"))
}

fn parse_sharing(tags: &[String]) -> Result<Vec<TermKind>> {
    let mut kinds = Vec::new();
    for tag in tags {
        let kind: TermKind = serde_json::from_value(serde_json::Value::String(
            tag.to_ascii_lowercase(),
        ))
        .map_err(|_| {
            invalid(
                field("error_sharing"),
                format!(
                    "{tag:?} is not an error-term kind; the kinds are spelled as in a result's \
                     unc.terms[].kind (method, basis, numeric, …)"
                ),
            )
        })?;
        if !kinds.contains(&kind) {
            kinds.push(kind);
        }
    }
    Ok(kinds)
}

fn parse_combination(given: Option<&str>) -> Result<Combination> {
    let Some(given) = given else {
        return Ok(Combination::default());
    };
    serde_json::from_value(serde_json::Value::String(given.to_ascii_lowercase())).map_err(|_| {
        invalid(
            field("combination"),
            format!("expected linear, quadrature or worst_case; got {given:?}"),
        )
    })
}

fn unique<'a>(what: &str, names: impl Iterator<Item = &'a str>) -> Result<()> {
    let mut seen = BTreeSet::new();
    for name in names {
        if !valid_name(name) {
            return Err(invalid(
                field(what),
                format!(
                    "{name:?} is not a name: letters, digits, `_`, `-`, `.` or `+`, and not \
                     empty"
                ),
            ));
        }
        if !seen.insert(name) {
            return Err(invalid(
                field(what),
                format!("the name {name:?} is used twice"),
            ));
        }
    }
    Ok(())
}

/// The multiset of a side of a reaction.
fn counts(names: &[String]) -> BTreeMap<String, i32> {
    let mut out = BTreeMap::new();
    for name in names {
        *out.entry(name.clone()).or_insert(0) += 1;
    }
    out
}

/// A cycle leg: the reaction and the direction it is traversed in.
fn leg(text: &str) -> (&str, i32) {
    text.strip_prefix('-')
        .map_or((text, 1), |reaction| (reaction, -1))
}

fn equation(reaction: &NetworkReaction) -> String {
    format!(
        "{} -> {}",
        reaction.reactants.join(" + "),
        reaction.products.join(" + ")
    )
}

/// The steps a generated species needs, and what it is bound to.
fn species_steps(
    network: &NetworkSpec,
    species: &qemicore_common::schema::graph::NetworkSpecies,
    steps: &mut Vec<StepSpec>,
) -> Result<BoundSpecies> {
    let name = &species.name;
    let member = format!("species.{name}");
    match (&species.mol, &species.frequencies) {
        (Some(mol), None) => {
            if species.energy.is_some() {
                return Err(invalid(
                    field(&member),
                    "`energy` binds a species to an existing step; a species generated from \
                     `mol` takes its single point from network.single_point",
                ));
            }
            if mol.geom.as_ref().is_none_or(|g| g.trim().is_empty()) {
                return Err(invalid(
                    field(&member),
                    "a generated species needs a starting structure in mol.geom",
                ));
            }
            let level = network.level.clone().unwrap_or_default();
            let optimization = format!("{name}.opt");
            let frequencies = format!("{name}.freq");
            let task = |prop: &str| TaskSpec {
                prop: prop.to_owned(),
                ..TaskSpec::default()
            };
            steps.push(StepSpec {
                name: optimization.clone(),
                mol: Some(mol.clone()),
                task: task(if species.saddle { "saddle" } else { "optimize" }),
                method: level.method.clone(),
                engine: level.engine.clone(),
                ..StepSpec::default()
            });
            steps.push(StepSpec {
                name: frequencies.clone(),
                geometry_from: Some(optimization.clone()),
                task: task("frequencies"),
                method: level.method,
                engine: level.engine,
                ..StepSpec::default()
            });
            let energy = network.single_point.as_ref().map(|single| {
                let energy = format!("{name}.sp");
                steps.push(StepSpec {
                    name: energy.clone(),
                    geometry_from: Some(optimization),
                    task: task("energy"),
                    method: single.method.clone(),
                    engine: single.engine.clone(),
                    ..StepSpec::default()
                });
                energy
            });
            Ok(BoundSpecies {
                name: name.clone(),
                saddle: species.saddle,
                frequencies,
                energy,
            })
        }
        (None, Some(frequencies)) => Ok(BoundSpecies {
            name: name.clone(),
            saddle: species.saddle,
            frequencies: frequencies.clone(),
            energy: species.energy.clone(),
        }),
        _ => Err(invalid(
            field(&member),
            "a species is generated from a starting structure (`mol`) or bound to a \
             frequencies step (`frequencies`): exactly one of the two",
        )),
    }
}

fn check_reaction(
    reaction: &NetworkReaction,
    species: &BTreeMap<&str, &BoundSpecies>,
) -> Result<BTreeMap<String, i32>> {
    let member = field(&format!("reactions.{}", reaction.name));
    if reaction.reactants.is_empty() || reaction.products.is_empty() {
        return Err(invalid(
            member,
            "a reaction has at least one reactant and one product",
        ));
    }
    for name in reaction.reactants.iter().chain(&reaction.products) {
        match species.get(name.as_str()) {
            None => {
                return Err(invalid(
                    member,
                    format!("the network has no species {name:?}"),
                ));
            }
            Some(found) if found.saddle => {
                return Err(invalid(
                    member,
                    format!(
                        "{name:?} is a saddle: it is a reaction's `saddle`, not a reactant or \
                         a product"
                    ),
                ));
            }
            Some(_) => {}
        }
    }
    let mut net = counts(&reaction.products);
    for (name, count) in counts(&reaction.reactants) {
        *net.entry(name).or_insert(0) -= count;
    }
    if let Some((name, _)) = net.iter().find(|(_, coefficient)| **coefficient == 0) {
        return Err(invalid(
            member,
            format!("{name:?} appears on both sides with no net change; leave it out of both"),
        ));
    }
    match reaction.saddle.as_deref() {
        Some(saddle) => {
            if !species.get(saddle).is_some_and(|found| found.saddle) {
                return Err(invalid(
                    member,
                    format!(
                        "the saddle {saddle:?} is not a species of the network declared with \
                         saddle = true"
                    ),
                ));
            }
            let reactants = counts(&reaction.reactants);
            if reactants.len() > 2 || reactants.values().any(|count| *count != 1) {
                return Err(QError::Unsupported {
                    what: format!(
                        "a rate for reaction {:?} with reactants {}",
                        reaction.name,
                        reaction.reactants.join(" + ")
                    ),
                    hint: Some(
                        "the rate relation takes one or two distinct reactant species, each \
                         once"
                            .into(),
                    ),
                });
            }
        }
        None => {
            for (member_name, set) in [
                ("tunnelling", reaction.tunnelling.is_some()),
                ("path_degeneracy", reaction.path_degeneracy.is_some()),
                ("rate_target", reaction.rate_target.is_some()),
            ] {
                if set {
                    return Err(invalid(
                        member,
                        format!(
                            "`{member_name}` belongs to a rate, and the reaction names no \
                             saddle to have one"
                        ),
                    ));
                }
            }
        }
    }
    Ok(net)
}

/// The answer steps of one reaction.
fn reaction_steps(
    reaction: &NetworkReaction,
    net: &BTreeMap<String, i32>,
    species: &BTreeMap<&str, &BoundSpecies>,
    term_ids: &BTreeMap<String, String>,
    combination: Option<&String>,
    steps: &mut Vec<StepSpec>,
) -> (String, Option<String>) {
    let bind = |name: &str, role: Option<&str>, coefficient: Option<i32>| {
        let found = species[name];
        StepSpecies {
            label: name.to_owned(),
            from: found.frequencies.clone(),
            energy_from: found.energy.clone(),
            role: role.map(str::to_owned),
            coefficient,
            term_ids: term_ids.clone(),
        }
    };
    let equilibrium = format!("{}.equilibrium", reaction.name);
    steps.push(StepSpec {
        name: equilibrium.clone(),
        species: net
            .iter()
            .map(|(name, coefficient)| bind(name, None, Some(*coefficient)))
            .collect(),
        task: TaskSpec {
            prop: "equilibrium".into(),
            target: reaction.target.clone(),
            ..TaskSpec::default()
        },
        answer: Some(AnswerSpec {
            combination: combination.cloned(),
            ..AnswerSpec::default()
        }),
        ..StepSpec::default()
    });
    let rate = reaction.saddle.as_deref().map(|saddle| {
        let name = format!("{}.rate", reaction.name);
        let mut bound: Vec<StepSpecies> = reaction
            .reactants
            .iter()
            .map(|reactant| bind(reactant, Some("reactant"), None))
            .collect();
        bound.push(bind(saddle, Some("saddle"), None));
        // The products give the reverse barrier; the relation takes each
        // once, so they are left out where one repeats.
        let products = counts(&reaction.products);
        if products.values().all(|count| *count == 1) {
            bound.extend(
                products
                    .keys()
                    .map(|product| bind(product, Some("product"), None)),
            );
        }
        steps.push(StepSpec {
            name: name.clone(),
            species: bound,
            task: TaskSpec {
                prop: "rate".into(),
                target: reaction.rate_target.clone(),
                ..TaskSpec::default()
            },
            answer: Some(AnswerSpec {
                molecularity: u32::try_from(reaction.reactants.len()).ok(),
                tunnelling: reaction.tunnelling.clone(),
                path_degeneracy: reaction.path_degeneracy,
                combination: combination.cloned(),
                ..AnswerSpec::default()
            }),
            ..StepSpec::default()
        });
        name
    });
    (equilibrium, rate)
}

/// Refuse a cycle or a mechanism over a reaction the network lacks, a
/// mechanism step without a saddle, and steps that do not follow one another.
fn check_cycles_and_mechanisms(network: &NetworkSpec, reactions: &[BoundReaction]) -> Result<()> {
    let known: BTreeMap<&str, &BoundReaction> = reactions
        .iter()
        .map(|r| (r.spec.name.as_str(), r))
        .collect();
    for cycle in &network.cycles {
        if cycle.reactions.is_empty() {
            return Err(invalid(
                field(&format!("cycles.{}", cycle.name)),
                "a cycle has at least one leg",
            ));
        }
        for text in &cycle.reactions {
            if !known.contains_key(leg(text).0) {
                return Err(invalid(
                    field(&format!("cycles.{}", cycle.name)),
                    format!("the network has no reaction {:?}", leg(text).0),
                ));
            }
        }
    }
    for mechanism in &network.mechanisms {
        let member = field(&format!("mechanisms.{}", mechanism.name));
        if mechanism.steps.is_empty() {
            return Err(invalid(member, "a mechanism has at least one step"));
        }
        let mut previous: Option<&BoundReaction> = None;
        for name in &mechanism.steps {
            let Some(found) = known.get(name.as_str()) else {
                return Err(invalid(
                    member,
                    format!("the network has no reaction {name:?}"),
                ));
            };
            if found.spec.saddle.is_none() {
                return Err(invalid(
                    member,
                    format!(
                        "reaction {name:?} names no saddle, and a mechanism's steps are \
                         elementary: each has one"
                    ),
                ));
            }
            if let Some(before) = previous
                && counts(&before.spec.products) != counts(&found.spec.reactants)
            {
                return Err(invalid(
                    member,
                    format!(
                        "the mechanism is not linear: the products of {:?} ({}) are not the \
                         reactants of {name:?} ({})",
                        before.spec.name,
                        before.spec.products.join(" + "),
                        found.spec.reactants.join(" + ")
                    ),
                ));
            }
            previous = Some(found);
        }
    }
    Ok(())
}

/// Bind a network to steps: the steps it generates, and what each species
/// and reaction reads.
///
/// # Errors
/// [`QError::InvalidInput`], naming the member, for a malformed or repeated
/// name, a species that is neither generated nor bound, a reaction over a
/// species the network lacks, a cycle or mechanism over a reaction it lacks,
/// and a mechanism whose steps do not follow one another;
/// [`QError::Unsupported`] for a rate the relation has no place for and past
/// [`MAX_MEMBERS`].
pub(crate) fn expand(network: &NetworkSpec) -> Result<(Vec<StepSpec>, Bound)> {
    if network.species.len() > MAX_MEMBERS || network.reactions.len() > MAX_MEMBERS {
        return Err(QError::Unsupported {
            what: format!(
                "a network of {} species and {} reactions",
                network.species.len(),
                network.reactions.len()
            ),
            hint: Some(format!("one network holds at most {MAX_MEMBERS} of each")),
        });
    }
    if network.species.is_empty() {
        return Err(invalid(field("species"), "the network has no species"));
    }
    unique("species", network.species.iter().map(|s| s.name.as_str()))?;
    unique(
        "reactions",
        network.reactions.iter().map(|r| r.name.as_str()),
    )?;
    unique("cycles", network.cycles.iter().map(|c| c.name.as_str()))?;
    unique(
        "mechanisms",
        network.mechanisms.iter().map(|m| m.name.as_str()),
    )?;
    let sharing = parse_sharing(&network.error_sharing)?;
    let combination = parse_combination(network.combination.as_deref())?;
    let term_ids: BTreeMap<String, String> = sharing
        .iter()
        .map(|kind| {
            let tag = tag_of(*kind);
            (tag.clone(), format!("{tag}@{LEVEL_PLACEHOLDER}"))
        })
        .collect();

    let mut steps = Vec::new();
    let mut species = Vec::with_capacity(network.species.len());
    for declared in &network.species {
        species.push(species_steps(network, declared, &mut steps)?);
    }
    let by_name: BTreeMap<&str, &BoundSpecies> =
        species.iter().map(|s| (s.name.as_str(), s)).collect();
    let mut reactions = Vec::with_capacity(network.reactions.len());
    for reaction in &network.reactions {
        let net = check_reaction(reaction, &by_name)?;
        let (equilibrium, rate) = reaction_steps(
            reaction,
            &net,
            &by_name,
            &term_ids,
            network.combination.as_ref(),
            &mut steps,
        );
        reactions.push(BoundReaction {
            spec: reaction.clone(),
            stoichiometry: net,
            equilibrium,
            rate,
        });
    }
    check_cycles_and_mechanisms(network, &reactions)?;
    Ok((
        steps,
        Bound {
            spec: network.clone(),
            species,
            reactions,
            sharing,
            combination,
        },
    ))
}

/// What a side of a reaction is made of: atoms by atomic number, and charge.
type Composition = (BTreeMap<u32, i64>, i64);

impl Bound {
    /// The network as it was requested.
    pub(crate) fn spec(&self) -> &NetworkSpec {
        &self.spec
    }

    /// Whether the network climbs the contract after its first pass.
    pub(crate) fn climbs(&self) -> bool {
        self.spec.climb
    }

    /// For a network that climbs, the most further jobs the climb can run:
    /// a single point per species and every answer step again.
    pub(crate) fn climb_jobs(&self) -> Option<usize> {
        self.climbs().then(|| {
            self.species.len()
                + self
                    .reactions
                    .iter()
                    .map(|reaction| 1 + usize::from(reaction.rate.is_some()))
                    .sum::<usize>()
        })
    }

    /// Refuse a graph that climbs and already has a step of a name a climb
    /// would give a species' single point.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] naming the step.
    pub(crate) fn check_climb_names(&self, graph: &Checked) -> Result<()> {
        if !self.climbs() {
            return Ok(());
        }
        for species in &self.species {
            let name = format!("{}{CLIMB_SUFFIX}", species.name);
            if !valid_name(&name) {
                return Err(invalid(
                    field(&format!("species.{}", species.name)),
                    format!(
                        "the network climbs, and the step a climb would re-run this species as, \
                         {name:?}, is longer than a step name may be: shorten the species name"
                    ),
                ));
            }
            if graph.prop_of(&name).is_some() {
                return Err(invalid(
                    field("climb"),
                    format!(
                        "the network climbs, and a climb re-runs species {:?} as step {name:?}, \
                         which the graph already has: rename that step",
                        species.name
                    ),
                ));
            }
        }
        Ok(())
    }

    /// The kinds the request shares between species at one level.
    pub(crate) fn sharing(&self) -> &[TermKind] {
        &self.sharing
    }

    /// The rule that combines distinct sources.
    pub(crate) fn combination(&self) -> Combination {
        self.combination
    }

    fn composition(graph: &Checked, species: &BoundSpecies) -> Result<Composition> {
        let job = graph
            .stand_in(&species.frequencies)?
            .ok_or_else(|| QError::Internal {
                location: "network::composition".into(),
                message: format!("species {:?} is bound to an answer step", species.name),
            })?;
        let molecule = crate::settings::molecule_of(&job).map_err(|error| {
            invalid(
                field(&format!("species.{}", species.name)),
                format!("its structure does not parse: {error}"),
            )
        })?;
        let mut atoms = BTreeMap::new();
        for atom in &molecule.atoms {
            *atoms.entry(atom.z).or_insert(0) += 1;
        }
        Ok((atoms, i64::from(molecule.charge)))
    }

    /// Refuse a species bound to a step that does not exist or does not
    /// compute what the binding reads, and a reaction whose two sides — or
    /// whose reactants and saddle — are not the same atoms and the same
    /// charge.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] naming the species, or the reaction and what
    /// differs.
    pub(crate) fn check_balance(&self, graph: &Checked) -> Result<()> {
        // A species no reaction reads is still bound, and still checked.
        for species in &self.species {
            for (step, wanted) in std::iter::once((&species.frequencies, "frequencies"))
                .chain(species.energy.as_ref().map(|step| (step, "energy")))
            {
                let member = field(&format!("species.{}", species.name));
                let provided = graph.prop_of(step).ok_or_else(|| {
                    invalid(
                        member.clone(),
                        format!(
                            "species {:?} is bound to step {step:?}, and the graph has no step \
                             of that name",
                            species.name
                        ),
                    )
                })?;
                if provided != wanted {
                    return Err(invalid(
                        member,
                        format!(
                            "species {:?} reads step {step:?} as a {wanted} step, and it \
                             computes {provided:?}",
                            species.name
                        ),
                    ));
                }
            }
        }
        let mut made_of: BTreeMap<&str, Composition> = BTreeMap::new();
        for species in &self.species {
            made_of.insert(&species.name, Self::composition(graph, species)?);
        }
        let total = |side: &BTreeMap<String, i32>| -> Composition {
            let mut atoms: BTreeMap<u32, i64> = BTreeMap::new();
            let mut charge = 0;
            for (name, coefficient) in side {
                let (species_atoms, species_charge) = &made_of[name.as_str()];
                for (z, count) in species_atoms {
                    *atoms.entry(*z).or_insert(0) += i64::from(*coefficient) * count;
                }
                charge += i64::from(*coefficient) * species_charge;
            }
            atoms.retain(|_, count| *count != 0);
            (atoms, charge)
        };
        let describe = |(atoms, charge): &Composition| {
            let mut text = atoms
                .iter()
                .map(|(z, count)| {
                    format!(
                        "{}{count}",
                        qemicore_mol::element::symbol(*z).unwrap_or("?")
                    )
                })
                .collect::<Vec<_>>()
                .join(" ");
            if text.is_empty() {
                text.push_str("no atoms");
            }
            format!("{text}, charge {charge}")
        };
        for reaction in &self.reactions {
            let member = field(&format!("reactions.{}", reaction.spec.name));
            let (left, right) = (
                total(&counts(&reaction.spec.reactants)),
                total(&counts(&reaction.spec.products)),
            );
            if left != right {
                return Err(invalid(
                    member,
                    format!(
                        "the reaction {} is not balanced: {} on the left, {} on the right",
                        equation(&reaction.spec),
                        describe(&left),
                        describe(&right)
                    ),
                ));
            }
            if let Some(saddle) = &reaction.spec.saddle {
                let at_saddle = total(&counts(std::slice::from_ref(saddle)));
                if at_saddle != left {
                    return Err(invalid(
                        member,
                        format!(
                            "the saddle {saddle:?} is {}, and the reactants are {}",
                            describe(&at_saddle),
                            describe(&left)
                        ),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// One species with the numbers the network combines.
struct Evaluated {
    record: AnswerSpeciesSpec,
    level: String,
    level_id: String,
}

impl Evaluated {
    fn quantity(&self, value: f64) -> Quantity {
        Quantity {
            label: self.record.label.clone(),
            value,
            sources: self
                .record
                .terms
                .iter()
                .map(|entry| Source::from_term(entry.id.clone().unwrap_or_default(), &entry.term))
                .collect(),
            omitted: self.record.omitted.clone(),
        }
    }

    fn energy(&self) -> Quantity {
        self.quantity(self.record.electronic_energy)
    }

    fn enthalpy(&self) -> Quantity {
        self.quantity(self.record.electronic_energy + self.record.enthalpy_correction)
    }

    fn gibbs(&self) -> Quantity {
        self.quantity(self.record.electronic_energy + self.record.gibbs_correction)
    }
}

fn answer_value(propagated: &Propagated, label: &str) -> AnswerValue {
    AnswerValue {
        label: label.to_owned(),
        value: propagated.value,
        minus: propagated.minus,
        plus: propagated.plus,
        units: "Eh".to_owned(),
    }
}

fn exact_zero(label: &str) -> AnswerValue {
    AnswerValue {
        label: label.to_owned(),
        value: 0.0,
        minus: 0.0,
        plus: 0.0,
        units: "Eh".to_owned(),
    }
}

/// `Σ coefficient × quantity` over the species with a non-zero coefficient,
/// every source entered once under its identity.
fn combine(
    ctx: &Ctx,
    label: &str,
    coefficients: &BTreeMap<String, i32>,
    quantities: &BTreeMap<String, Quantity>,
    combination: Combination,
) -> Result<Option<Propagated>> {
    let terms: Vec<(f64, &Quantity)> = coefficients
        .iter()
        .filter(|(_, coefficient)| **coefficient != 0)
        .map(|(name, coefficient)| {
            quantities
                .get(name)
                .map(|quantity| (f64::from(*coefficient), quantity))
                .ok_or_else(|| QError::Internal {
                    location: "network::combine".into(),
                    message: format!("species {name:?} has no evaluated record"),
                })
        })
        .collect::<Result<_>>()?;
    if terms.is_empty() {
        return Ok(None);
    }
    linear::run(ctx, label, &terms, 0.0, combination).map(Some)
}

fn combined_value(
    ctx: &Ctx,
    label: &str,
    coefficients: &BTreeMap<String, i32>,
    quantities: &BTreeMap<String, Quantity>,
    combination: Combination,
) -> Result<AnswerValue> {
    Ok(
        combine(ctx, label, coefficients, quantities, combination)?.map_or_else(
            || exact_zero(label),
            |propagated| answer_value(&propagated, label),
        ),
    )
}

/// The free energies, enthalpies and electronic energies of the species
/// that were evaluated.
struct Tables {
    gibbs: BTreeMap<String, Quantity>,
    enthalpy: BTreeMap<String, Quantity>,
    energy: BTreeMap<String, Quantity>,
}

/// Evaluate the species from the steps that finished, with the steps that
/// stand in the way of each one that could not be.
fn evaluate_species(
    bound: &Bound,
    session: &Session<'_>,
) -> Result<(BTreeMap<String, Evaluated>, BTreeMap<String, Vec<String>>)> {
    let term_ids: BTreeMap<String, String> = bound
        .sharing
        .iter()
        .map(|kind| {
            let tag = tag_of(*kind);
            (tag.clone(), format!("{tag}@{LEVEL_PLACEHOLDER}"))
        })
        .collect();
    let mut evaluated = BTreeMap::new();
    let mut missing = BTreeMap::new();
    for species in &bound.species {
        let mut blockers: Vec<String> = std::iter::once(&species.frequencies)
            .chain(&species.energy)
            .flat_map(|step| session.blockers(step))
            .collect();
        blockers.sort();
        blockers.dedup();
        if !blockers.is_empty() {
            missing.insert(species.name.clone(), blockers);
            continue;
        }
        let request = StepSpecies {
            label: species.name.clone(),
            from: species.frequencies.clone(),
            energy_from: species.energy.clone(),
            role: species.saddle.then(|| "saddle".to_owned()),
            coefficient: None,
            term_ids: term_ids.clone(),
        };
        match crate::graph::species_record(&request, &session.done) {
            Ok(record) => {
                let source = species.energy.as_ref().unwrap_or(&species.frequencies);
                evaluated.insert(
                    species.name.clone(),
                    Evaluated {
                        record,
                        level: session.done.result(source)?.plan.level.clone(),
                        level_id: crate::graph::level_id(session.done.canonical(source)?)?,
                    },
                );
            }
            Err(QError::InvalidInput { .. }) => {
                // The record is refused — a minimum with an imaginary mode,
                // say — and the answer steps over it failed for that reason.
                missing.insert(species.name.clone(), vec![species.frequencies.clone()]);
            }
            Err(other) => return Err(other),
        }
    }
    Ok((evaluated, missing))
}

fn species_results(
    bound: &Bound,
    session: &Session<'_>,
    evaluated: &BTreeMap<String, Evaluated>,
) -> Result<Vec<NetworkSpeciesResult>> {
    let mut out = Vec::new();
    for species in &bound.species {
        let Some(found) = evaluated.get(&species.name) else {
            continue;
        };
        let record = &found.record;
        let source = session.done.canonical(&species.frequencies)?;
        let frequencies = session.done.result(&species.frequencies)?;
        let energy_run = match &species.energy {
            Some(step) => Some(session.done.result(step)?.run.id.clone()),
            None => None,
        };
        out.push(NetworkSpeciesResult {
            name: species.name.clone(),
            saddle: species.saddle,
            frequencies_step: species.frequencies.clone(),
            frequencies_run: frequencies.run.id.clone(),
            energy_step: species.energy.clone(),
            energy_run,
            level: found.level.clone(),
            level_id: found.level_id.clone(),
            formula: frequencies.formula.clone(),
            charge: source.mol.charge,
            temperature: record.temperature,
            electronic_energy: record.electronic_energy,
            enthalpy: record.electronic_energy + record.enthalpy_correction,
            gibbs: record.electronic_energy + record.gibbs_correction,
            imaginary_wavenumber: record.imaginary_wavenumber,
            terms: record
                .terms
                .iter()
                .map(|entry| {
                    let id = entry.id.clone().unwrap_or_default();
                    NetworkTerm {
                        shared: !id.starts_with(&format!("{}/", species.name)),
                        id,
                        term: entry.term.clone(),
                    }
                })
                .collect(),
            omitted: record.omitted.clone(),
        });
    }
    Ok(out)
}

fn sharing_report(bound: &Bound, species: &[NetworkSpeciesResult]) -> NetworkSharing {
    let mut carriers: BTreeMap<(String, String), (TermKind, Vec<String>, String, String)> =
        BTreeMap::new();
    for found in species {
        for entry in found.terms.iter().filter(|entry| entry.shared) {
            let slot = carriers
                .entry((entry.id.clone(), tag_of(entry.term.kind)))
                .or_insert_with(|| {
                    (
                        entry.term.kind,
                        Vec::new(),
                        found.level.clone(),
                        found.level_id.clone(),
                    )
                });
            if !slot.1.contains(&found.name) {
                slot.1.push(found.name.clone());
            }
        }
    }
    let listed = if bound.sharing.is_empty() {
        "none".to_owned()
    } else {
        bound
            .sharing
            .iter()
            .map(|kind| tag_of(*kind))
            .collect::<Vec<_>>()
            .join(", ")
    };
    NetworkSharing {
        rule: format!(
            "Every error term keeps one identity across the network. A species that appears \
             in several reactions carries the same sources in each — it is one calculation \
             with one run id — so its error cancels wherever it stands on both sides. Between \
             different species a term is one source only for the kinds the request lists in \
             error_sharing ({listed}), and only where the two species' energies come from \
             steps whose resolved method and engine blocks are identical; listing a kind is \
             the request's statement that such a level's error is common to them. Every other \
             term is its species' own. Distinct sources are combined by the {} rule.",
            tag_of_combination(bound.combination)
        ),
        kinds: bound.sharing.clone(),
        sources: carriers
            .into_iter()
            .filter(|(_, (_, names, _, _))| names.len() > 1)
            .map(|((id, tag), (kind, names, level, level_id))| SharedSource {
                id,
                kind,
                justification: format!(
                    "their energies were computed at one level of theory, {level} (identical \
                     resolved method and engine blocks, level id {level_id}), and the request \
                     lists {tag:?} in error_sharing"
                ),
                species: names,
            })
            .collect(),
    }
}

fn tag_of_combination(combination: Combination) -> String {
    serde_json::to_value(combination)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("{combination:?}"))
}

/// The answer block of a step that succeeded.
fn answer_of<'s>(
    session: &'s Session<'_>,
    step: &str,
) -> Option<&'s qemicore_common::schema::result::AnswerInfo> {
    session
        .done
        .result(step)
        .ok()
        .and_then(|result| result.answer.as_ref())
}

fn reaction_results(
    ctx: &Ctx,
    bound: &Bound,
    session: &Session<'_>,
    tables: &Tables,
) -> Result<Vec<NetworkReactionResult>> {
    let mut out = Vec::with_capacity(bound.reactions.len());
    for reaction in &bound.reactions {
        let mut blocked_by = session.blockers(&reaction.equilibrium);
        let thermodynamics = match answer_of(session, &reaction.equilibrium) {
            Some(answer) => {
                let run_id = session.done.result(&reaction.equilibrium)?.run.id.clone();
                let (energy, enthalpy) = (
                    combined_value(
                        ctx,
                        "ΔE",
                        &reaction.stoichiometry,
                        &tables.energy,
                        bound.combination,
                    )?,
                    combined_value(
                        ctx,
                        "ΔH°",
                        &reaction.stoichiometry,
                        &tables.enthalpy,
                        bound.combination,
                    )?,
                );
                Some(ReactionThermodynamics {
                    step: reaction.equilibrium.clone(),
                    run_id,
                    temperature: answer.temperature,
                    energy,
                    enthalpy,
                    free_energy: answer.free_energy.clone(),
                    constant: answer.answer.clone(),
                    basis: answer.basis,
                    contributions: answer.contributions.clone(),
                    omitted: answer.omitted.clone(),
                    target: answer.target.clone(),
                })
            }
            None => None,
        };
        let rate = match reaction.rate.as_deref() {
            Some(step) => {
                blocked_by.extend(session.blockers(step));
                match (answer_of(session, step), reaction.spec.saddle.as_ref()) {
                    (Some(answer), Some(saddle)) => {
                        answer.rate.as_ref().map(|parts| ReactionRate {
                            saddle: saddle.clone(),
                            step: step.to_owned(),
                            run_id: session
                                .done
                                .result(step)
                                .map(|result| result.run.id.clone())
                                .unwrap_or_default(),
                            constant: answer.answer.clone(),
                            free_energy_of_activation: answer.free_energy.clone(),
                            forward_barrier: parts.forward_barrier,
                            tunnelling: parts.tunnelling.clone(),
                            transmission: parts.transmission,
                            basis: answer.basis,
                            target: answer.target.clone(),
                        })
                    }
                    _ => None,
                }
            }
            None => None,
        };
        blocked_by.sort();
        blocked_by.dedup();
        out.push(NetworkReactionResult {
            name: reaction.spec.name.clone(),
            equation: equation(&reaction.spec),
            stoichiometry: reaction.stoichiometry.clone(),
            thermodynamics,
            rate,
            blocked_by,
        });
    }
    Ok(out)
}

/// A leg of a cycle as one independent quantity: its `ΔG°` with its whole
/// interval as a single source of its own.
fn independent_leg(
    name: &str,
    free_energy: &AnswerValue,
    basis: Option<ConfidenceBasis>,
) -> Quantity {
    let complete = free_energy.minus.is_finite() && free_energy.plus.is_finite();
    Quantity {
        label: name.to_owned(),
        value: free_energy.value,
        sources: if complete {
            vec![Source {
                id: format!("{name}/ΔG°"),
                kind: TermKind::Method,
                basis: basis.unwrap_or(ConfidenceBasis::Heuristic),
                coverage: None,
                at_upper: free_energy.plus,
                at_lower: -free_energy.minus,
            }]
        } else {
            Vec::new()
        },
        omitted: if complete {
            Vec::new()
        } else {
            vec![format!("the budget of reaction {name:?} is incomplete")]
        },
    }
}

fn cycle_results(
    ctx: &Ctx,
    bound: &Bound,
    reactions: &[NetworkReactionResult],
    tables: &Tables,
) -> Result<Vec<NetworkCycleResult>> {
    let by_name: BTreeMap<&str, &NetworkReactionResult> =
        reactions.iter().map(|r| (r.name.as_str(), r)).collect();
    let mut out = Vec::with_capacity(bound.spec.cycles.len());
    for cycle in &bound.spec.cycles {
        let mut net: BTreeMap<String, i32> = BTreeMap::new();
        let mut blocked_by = Vec::new();
        let mut legs: BTreeMap<String, (i32, Quantity)> = BTreeMap::new();
        for text in &cycle.reactions {
            let (name, sign) = leg(text);
            let Some(reaction) = by_name.get(name) else {
                continue;
            };
            for (species, coefficient) in &reaction.stoichiometry {
                *net.entry(species.clone()).or_insert(0) += sign * coefficient;
            }
            match &reaction.thermodynamics {
                Some(found) => {
                    legs.entry(name.to_owned())
                        .or_insert_with(|| {
                            (0, independent_leg(name, &found.free_energy, found.basis))
                        })
                        .0 += sign;
                }
                None => blocked_by.extend(reaction.blocked_by.iter().cloned()),
            }
        }
        net.retain(|_, coefficient| *coefficient != 0);
        blocked_by.sort();
        blocked_by.dedup();
        if !blocked_by.is_empty() {
            out.push(NetworkCycleResult {
                name: cycle.name.clone(),
                reactions: cycle.reactions.clone(),
                net,
                energy: exact_zero("ΣΔE"),
                enthalpy: exact_zero("ΣΔH°"),
                free_energy: exact_zero("ΣΔG°"),
                independent: exact_zero("ΣΔG°"),
                closes: false,
                blocked_by,
            });
            continue;
        }
        let free_energy = combined_value(ctx, "ΣΔG°", &net, &tables.gibbs, bound.combination)?;
        let leg_terms: Vec<(f64, &Quantity)> = legs
            .values()
            .filter(|(count, _)| *count != 0)
            .map(|(count, quantity)| (f64::from(*count), quantity))
            .collect();
        let independent = if leg_terms.is_empty() {
            exact_zero("ΣΔG°")
        } else {
            answer_value(
                &linear::run(ctx, "ΣΔG°", &leg_terms, 0.0, bound.combination)?,
                "ΣΔG°",
            )
        };
        let closes = free_energy.minus.is_finite()
            && free_energy.plus.is_finite()
            && free_energy.value - free_energy.minus <= 0.0
            && free_energy.value + free_energy.plus >= 0.0;
        out.push(NetworkCycleResult {
            name: cycle.name.clone(),
            reactions: cycle.reactions.clone(),
            energy: combined_value(ctx, "ΣΔE", &net, &tables.energy, bound.combination)?,
            enthalpy: combined_value(ctx, "ΣΔH°", &net, &tables.enthalpy, bound.combination)?,
            free_energy,
            independent,
            closes,
            net,
            blocked_by,
        });
    }
    Ok(out)
}

fn state_label(state: &BTreeMap<String, i32>) -> String {
    state
        .iter()
        .flat_map(|(name, count)| {
            std::iter::repeat_n(name.as_str(), usize::try_from(*count).unwrap_or(0))
        })
        .collect::<Vec<_>>()
        .join(" + ")
}

/// `upper − lower`, species by species.
fn difference(
    upper: &BTreeMap<String, i32>,
    lower: &BTreeMap<String, i32>,
) -> BTreeMap<String, i32> {
    let mut out = upper.clone();
    for (name, count) in lower {
        *out.entry(name.clone()).or_insert(0) -= count;
    }
    out
}

/// One candidate span: a saddle over a state that precedes it.
struct Span {
    step: usize,
    resting: usize,
    coefficients: BTreeMap<String, i32>,
    value: Propagated,
}

/// A mechanism laid out: its elementary steps, the states between them and
/// each step's saddle, as multisets of species.
struct Laid<'b> {
    steps: Vec<&'b BoundReaction>,
    /// Before the first step, then after each.
    states: Vec<BTreeMap<String, i32>>,
    saddles: Vec<BTreeMap<String, i32>>,
}

impl<'b> Laid<'b> {
    fn of(bound: &'b Bound, mechanism: &qemicore_common::schema::graph::NetworkMechanism) -> Self {
        let steps: Vec<&BoundReaction> = mechanism
            .steps
            .iter()
            .filter_map(|name| bound.reactions.iter().find(|r| &r.spec.name == name))
            .collect();
        let mut states: Vec<BTreeMap<String, i32>> = steps
            .first()
            .map(|first| counts(&first.spec.reactants))
            .into_iter()
            .collect();
        states.extend(steps.iter().map(|r| counts(&r.spec.products)));
        let saddles = steps
            .iter()
            .map(|r| {
                counts(std::slice::from_ref(
                    r.spec.saddle.as_ref().unwrap_or(&r.spec.name),
                ))
            })
            .collect();
        Self {
            steps,
            states,
            saddles,
        }
    }

    /// The species and steps whose absence leaves the mechanism unevaluated.
    fn blockers(&self, reactions: &[NetworkReactionResult], tables: &Tables) -> Vec<String> {
        let mut blocked: Vec<String> = self
            .states
            .iter()
            .chain(&self.saddles)
            .flat_map(BTreeMap::keys)
            .filter(|name| !tables.gibbs.contains_key(*name))
            .cloned()
            .collect();
        for step in &self.steps {
            if let Some(reported) = reactions.iter().find(|r| r.name == step.spec.name)
                && reported.rate.is_none()
            {
                blocked.extend(reported.blocked_by.iter().cloned());
            }
        }
        blocked.sort();
        blocked.dedup();
        blocked
    }

    /// Every state and saddle in order, relative to the first state.
    fn profile(&self, ctx: &Ctx, bound: &Bound, tables: &Tables) -> Result<Vec<ProfilePoint>> {
        let relative = |upper: &BTreeMap<String, i32>| {
            combined_value(
                ctx,
                "G",
                &difference(upper, &self.states[0]),
                &tables.gibbs,
                bound.combination,
            )
        };
        let mut profile = Vec::with_capacity(self.states.len() + self.saddles.len());
        for (index, state) in self.states.iter().enumerate() {
            profile.push(ProfilePoint {
                label: state_label(state),
                kind: "state".into(),
                reaction: None,
                free_energy: relative(state)?,
            });
            if let Some(saddle) = self.saddles.get(index) {
                profile.push(ProfilePoint {
                    label: state_label(saddle),
                    kind: "saddle".into(),
                    reaction: Some(self.steps[index].spec.name.clone()),
                    free_energy: relative(saddle)?,
                });
            }
        }
        Ok(profile)
    }

    /// Every saddle over every state that precedes it.
    fn spans(&self, ctx: &Ctx, bound: &Bound, tables: &Tables) -> Result<Vec<Span>> {
        let mut spans = Vec::new();
        for (step, saddle) in self.saddles.iter().enumerate() {
            for (resting, state) in self.states.iter().enumerate().take(step + 1) {
                let coefficients = difference(saddle, state);
                if let Some(value) =
                    combine(ctx, "span", &coefficients, &tables.gibbs, bound.combination)?
                {
                    spans.push(Span {
                        step,
                        resting,
                        coefficients,
                        value,
                    });
                }
            }
        }
        Ok(spans)
    }

    fn described(&self, span: &Span) -> EnergySpan {
        EnergySpan {
            reaction: self.steps[span.step].spec.name.clone(),
            saddle: state_label(&self.saddles[span.step]),
            resting_state: state_label(&self.states[span.resting]),
            span: answer_value(&span.value, "span"),
        }
    }

    /// The largest span, the largest over another saddle, and whether the
    /// budget separates the two.
    fn rate_limiting(
        &self,
        ctx: &Ctx,
        bound: &Bound,
        tables: &Tables,
    ) -> Result<Option<RateLimiting>> {
        let spans = self.spans(ctx, bound, tables)?;
        let larger = |best: &'_ Span, next: &'_ Span| next.value.value > best.value.value;
        let Some(limiting) = spans
            .iter()
            .reduce(|best, next| if larger(best, next) { next } else { best })
        else {
            return Ok(None);
        };
        let runner_up = spans
            .iter()
            .filter(|span| span.step != limiting.step)
            .reduce(|best, next| if larger(best, next) { next } else { best });
        let margin = match runner_up {
            Some(second) => combine(
                ctx,
                "margin",
                &difference(&limiting.coefficients, &second.coefficients),
                &tables.gibbs,
                bound.combination,
            )?,
            None => None,
        };
        Ok(Some(RateLimiting {
            limiting: self.described(limiting),
            runner_up: runner_up.map(|second| self.described(second)),
            decided: match (&runner_up, &margin) {
                (None, _) => true,
                (Some(_), Some(found)) => {
                    found.minus.is_finite() && found.value - found.minus > 0.0
                }
                (Some(_), None) => false,
            },
            margin: margin.as_ref().map(|found| answer_value(found, "margin")),
            rule: RATE_LIMITING_RULE.to_owned(),
        }))
    }

    /// The step with the smallest forward rate constant, where every step
    /// has one and all are in one unit.
    fn slowest(&self, reactions: &[NetworkReactionResult]) -> Option<String> {
        let constants: Vec<(&str, &AnswerValue)> = self
            .steps
            .iter()
            .filter_map(|step| {
                reactions
                    .iter()
                    .find(|r| r.name == step.spec.name)
                    .and_then(|r| r.rate.as_ref())
                    .map(|rate| (step.spec.name.as_str(), &rate.constant))
            })
            .collect();
        let first = constants.first()?;
        if constants.len() != self.steps.len()
            || constants
                .iter()
                .any(|(_, constant)| constant.units != first.1.units)
        {
            return None;
        }
        constants
            .iter()
            .reduce(|best, next| {
                if next.1.value < best.1.value {
                    next
                } else {
                    best
                }
            })
            .map(|(name, _)| (*name).to_owned())
    }
}

fn mechanism_result(
    ctx: &Ctx,
    bound: &Bound,
    mechanism: &qemicore_common::schema::graph::NetworkMechanism,
    reactions: &[NetworkReactionResult],
    tables: &Tables,
) -> Result<NetworkMechanismResult> {
    let laid = Laid::of(bound, mechanism);
    let mut result = NetworkMechanismResult {
        name: mechanism.name.clone(),
        steps: mechanism.steps.clone(),
        profile: Vec::new(),
        slowest_step: None,
        rate_limiting: None,
        blocked_by: laid.blockers(reactions, tables),
    };
    if !result.blocked_by.is_empty() || laid.steps.is_empty() {
        return Ok(result);
    }
    result.profile = laid.profile(ctx, bound, tables)?;
    result.rate_limiting = laid.rate_limiting(ctx, bound, tables)?;
    result.slowest_step = laid.slowest(reactions);
    Ok(result)
}

fn unmet(
    reaction: &str,
    quantity: &str,
    target: &AnswerTarget,
    species: &[NetworkSpeciesResult],
    climbed: bool,
) -> UnmetTarget {
    let rerun = if climbed {
        "Nothing further was re-run: network.climb says what the climb did"
    } else {
        "Nothing was re-run"
    };
    let first = target.requirements.first();
    let carriers: Vec<String> = first.map_or_else(Vec::new, |requirement| {
        species
            .iter()
            .filter(|found| found.terms.iter().any(|entry| entry.id == requirement.id))
            .map(|found| found.name.clone())
            .collect()
    });
    let action = match first {
        Some(requirement) => match requirement.required {
            Some(required) => format!(
                "tighten the source {:?}, carried by {}, from {:.3e} to {:.3e} Eh with every \
                 other source unchanged: run the energy of {} at a level whose own error term \
                 is at most that (task.target = \"{:.4} mHa\" on its step asks the accuracy \
                 contract for one). {rerun}",
                requirement.id,
                carriers.join(", "),
                requirement.current,
                required,
                if carriers.len() == 1 {
                    "that species"
                } else {
                    "those species"
                },
                required * 1000.0
            ),
            None => format!(
                "no single source closes it: the largest is {:?} at {:.3e} Eh, and removing it \
                 entirely would still leave {:.3e} Eh against a tolerance of {:.3e} Eh{}. \
                 {rerun}",
                requirement.id,
                requirement.current,
                requirement.floor,
                target.tolerance,
                target
                    .uniform_scale
                    .map_or_else(String::new, |scale| format!(
                        "; every source together would have to shrink by the factor {scale:.3}"
                    ))
            ),
        },
        None => "the budget is incomplete, so it has no interval to hold against the target: \
                 estimate the contributions the species list as omitted"
            .to_owned(),
    };
    UnmetTarget {
        reaction: reaction.to_owned(),
        quantity: quantity.to_owned(),
        requested: target.requested.clone(),
        tolerance: target.tolerance,
        achieved: target.achieved,
        source: first.map(|requirement| requirement.id.clone()),
        species: carriers,
        current: first.map(|requirement| requirement.current),
        required: first.and_then(|requirement| requirement.required),
        action,
    }
}

fn verdict(
    bound: &Bound,
    reactions: &[NetworkReactionResult],
    species: &[NetworkSpeciesResult],
    climbed: bool,
) -> NetworkVerdict {
    let mut targets = 0;
    let mut missed = Vec::new();
    for (declared, reported) in bound.reactions.iter().zip(reactions) {
        for (requested, quantity, found) in [
            (
                declared.spec.target.as_ref(),
                "K",
                reported
                    .thermodynamics
                    .as_ref()
                    .and_then(|t| t.target.as_ref()),
            ),
            (
                declared.spec.rate_target.as_ref(),
                "k",
                reported.rate.as_ref().and_then(|r| r.target.as_ref()),
            ),
        ] {
            let Some(requested) = requested else { continue };
            targets += 1;
            match found {
                Some(target) if target.met => {}
                Some(target) => {
                    missed.push(unmet(&reported.name, quantity, target, species, climbed));
                }
                None => missed.push(UnmetTarget {
                    reaction: reported.name.clone(),
                    quantity: quantity.to_owned(),
                    requested: requested.clone(),
                    tolerance: f64::NAN,
                    achieved: None,
                    source: None,
                    species: Vec::new(),
                    current: None,
                    required: None,
                    action: format!(
                        "the answer was not computed: blocked by {}",
                        reported.blocked_by.join(", ")
                    ),
                }),
            }
        }
    }
    NetworkVerdict {
        targets,
        met: missed.is_empty(),
        next_action: missed.first().map(|first| first.action.clone()),
        unmet: missed,
    }
}

/// The network's answers, from the steps of a graph that has been run.
///
/// # Errors
/// Cancellation, and an interval the propagation refuses — one identity
/// naming two kinds of approximation, which a hand-written `term_ids` can
/// produce.
pub(crate) fn evaluate(ctx: &Ctx, bound: &Bound, session: &Session<'_>) -> Result<NetworkResult> {
    evaluate_as(ctx, bound, session, false)
}

/// [`evaluate`], saying in the verdict's actions whether a climb has
/// already re-run species.
///
/// # Errors
/// As [`evaluate`].
pub(crate) fn evaluate_as(
    ctx: &Ctx,
    bound: &Bound,
    session: &Session<'_>,
    climbed: bool,
) -> Result<NetworkResult> {
    ctx.check_cancelled()?;
    let (evaluated, _missing) = evaluate_species(bound, session)?;
    let tables = Tables {
        gibbs: evaluated
            .iter()
            .map(|(name, found)| (name.clone(), found.gibbs()))
            .collect(),
        enthalpy: evaluated
            .iter()
            .map(|(name, found)| (name.clone(), found.enthalpy()))
            .collect(),
        energy: evaluated
            .iter()
            .map(|(name, found)| (name.clone(), found.energy()))
            .collect(),
    };
    let species = species_results(bound, session, &evaluated)?;
    let reactions = reaction_results(ctx, bound, session, &tables)?;
    let cycles = cycle_results(ctx, bound, &reactions, &tables)?;
    let mut mechanisms = Vec::with_capacity(bound.spec.mechanisms.len());
    for mechanism in &bound.spec.mechanisms {
        mechanisms.push(mechanism_result(
            ctx, bound, mechanism, &reactions, &tables,
        )?);
    }
    Ok(NetworkResult {
        combination: bound.combination,
        sharing: sharing_report(bound, &species),
        verdict: verdict(bound, &reactions, &species, climbed),
        species,
        reactions,
        cycles,
        mechanisms,
        climb: None,
    })
}

/// What the capabilities document says of reaction networks.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "max_species": MAX_MEMBERS,
        "max_reactions": MAX_MEMBERS,
        "species": "bound to a frequencies step (and optionally an energy step at the same \
                    structure), or generated from a starting structure as optimize/saddle, \
                    frequencies and the network's single point",
        "reactions": "ΔE, ΔH°, ΔG° and K for each, and k(T) with tunnelling where a saddle is \
                      named, each with its interval; balanced in atoms and charge or refused",
        "error_sharing": "empty by default; a listed kind is one source between species only \
                          at an identical resolved level of theory",
        "cycles": "evaluated from net stoichiometry; exactly zero with zero width when closed \
                   species by species; reported beside the independent-leg interval",
        "mechanisms": RATE_LIMITING_RULE,
        "contract": "a target on K or k resolves to the source to improve and the tolerance \
                     it must reach; without climb nothing is re-run at a higher level",
        "climb": climb::capabilities(),
    })
}
