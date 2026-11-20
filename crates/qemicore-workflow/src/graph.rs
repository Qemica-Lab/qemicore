//! Workflow graphs: `[[step]]` documents executed through the store.
//!
//! A campaign is a flat list. This is the other shape real work has: steps
//! that read each other's results — optimise, then frequencies at the
//! optimised structure, then a single point, then an equilibrium constant.
//! The document is [`GraphSpec`]; this module checks it, gives it an
//! identity, and runs it.
//!
//! # A step is an ordinary job
//!
//! Once the steps a step reads have results, the step is **materialised**
//! into a [`JobSpec`] and handed to [`crate::store::execute_cached`]. Nothing
//! else runs it. So a step has an ordinary run id, the same one the same job
//! has when it is written by hand; a step whose run id the store already
//! holds is not recomputed; and every record carries the job it ran, which
//! is all a replay needs.
//!
//! # What a step may read, and the rules
//!
//! - `geometry_from = "<step>"`. The source is an `optimize` or `saddle`
//!   step, and the structure is the one it converged to; or an `irc` step
//!   with `"<step>:forward"` / `"<step>:reverse"`, and the structure is that
//!   end of the path. It is written as XYZ text by [`geometry_text`] and
//!   becomes the job's `mol.geom`. Charge and multiplicity are the step's own
//!   where it states them and the source's otherwise.
//! - `species[].from = "<step>"`, on an answer step (`rate`, `equilibrium`,
//!   `pka`, `redox`). The source is a `frequencies` step, and the species
//!   record is [`crate::answers::species_from_result`] of its result.
//!   `energy_from` names an `energy` step at the same structure — the two
//!   jobs' `mol` blocks must be equal — whose total energy, error terms and
//!   omissions replace the frequency step's.
//! - `active_space_from = "<step>"`. The source carries `task.active_space`,
//!   and this step's job carries the same request.
//!
//! The engine takes no starting orbitals from another calculation, so there
//! is no `orbitals_from`.
//!
//! A reference to a step that does not exist, a dependency of the wrong kind
//! (a geometry asked of an `energy` step) and a cycle are refused by name by
//! [`check`], before anything runs.
//!
//! # Order
//!
//! Steps are taken one at a time, in the topological order that picks the
//! alphabetically first step among those that are ready (the barrier
//! workflow takes its classical steps before its answers and estimates, in
//! that order within each group). One at a time is a
//! choice: each job is already parallel inside, and running two at once
//! would have them contend for one memory ceiling for no change in any
//! number. The order is a function of the document alone.
//!
//! # Identity
//!
//! The graph id is a content hash of the checked structure: every step by
//! name — so the order of `[[step]]` tables does not enter — with its job
//! resolved by [`crate::settings::canonical_spec`] as far as it can be before
//! anything has run, and its dependencies. A step whose structure comes from
//! another is resolved at that step's starting structure and the coordinates
//! are then left out, since they are the dependency's to supply. A sparse
//! step and the same step with a setting spelled out at its default therefore
//! share an id, and any resolved field changes it.
//!
//! # Failure
//!
//! A failed step fails nothing else by itself: the steps that read it, and
//! the steps that read those, are recorded as [`StepStatus::Blocked`] with
//! the failed steps they wait on, and every other step still runs.
//! Cancellation stops the graph and still leaves its document: the steps
//! not yet taken are recorded as blocked by `[cancelled]`.
//!
//! # Recorded graphs
//!
//! [`execute_stored`] keeps the document beside the result in the store's
//! file, and [`execute_recorded`] runs it again from the file alone: the
//! document is read back, checked again, and refused if its identity is no
//! longer the one it was recorded under — a default that moved would make
//! its steps other jobs than the ones that ran. Run through the same store,
//! every step that succeeded is a cache hit, so the result is the one the
//! original document gives run through that store again.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use qemicore_common::ctx::Ctx;
use qemicore_common::hash::{ContentHash, content_hash};
use qemicore_common::schema::graph::{
    GRAPH_PLAN_SCHEMA, GRAPH_RESULT_SCHEMA, GRAPH_SCHEMA, GraphEdge, GraphPlan, GraphResult,
    GraphSpec, LevelSpec, PlannedStep, StepRecord, StepSpec, StepSpecies, StepStatus,
};
use qemicore_common::schema::job::{AnswerSpeciesSpec, JobSpec, MoleculeSpec};
use qemicore_common::schema::plan::CostEstimate;
use qemicore_common::schema::result::{CalcResult, Status};
use qemicore_common::units::Length;
use qemicore_common::{QError, Result};

use crate::store::ResultStore;

pub mod store;

#[cfg(test)]
mod tests;

/// Most steps one graph holds, generated ones included.
pub const MAX_STEPS: usize = 4096;

/// Longest step name.
pub const MAX_NAME: usize = 96;

/// The origin of a step the document declares.
pub const ORIGIN_DECLARED: &str = "declared";
/// The origin of a step a network generated.
pub const ORIGIN_NETWORK: &str = "network";
/// The origin of a step the barrier workflow generated.
pub const ORIGIN_STATIONARY: &str = "stationary";
/// The origin of a step the vibronic workflow generated.
pub const ORIGIN_VIBRONIC: &str = "vibronic";

/// What blocks every step a cancelled graph did not reach, in the brackets
/// that mark a reason that is not a step.
pub const CANCELLED: &str = "cancelled";

/// The placeholder in a species' `term_ids` value that is replaced by the
/// level identity of the step its energy comes from.
pub const LEVEL_PLACEHOLDER: &str = "{level}";

pub(crate) fn invalid(field: impl Into<String>, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

/// Whether a name is one a step, a species or a reaction may carry.
pub(crate) fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | '+'))
}

/// A structure as the XYZ text a dependent step's job carries: the atom
/// count, an empty comment line, then one line per atom of the symbol and
/// the three coordinates in Angstrom, each written as the shortest decimal
/// that reads back to the same number.
///
/// The text is part of the dependent job's identity, so the rule is fixed:
/// a job written by hand with the same text has the same run id.
#[must_use]
pub fn geometry_text(symbols: &[String], geometry: &[[f64; 3]]) -> String {
    use std::fmt::Write as _;
    let mut text = format!("{}\n\n", symbols.len());
    for (symbol, position) in symbols.iter().zip(geometry) {
        let [x, y, z] = position.map(|bohr| Length::bohr(bohr).as_angstrom());
        let _ = writeln!(text, "{symbol} {x} {y} {z}");
    }
    text
}

/// A short hash of the level of theory a resolved job ran at: its `method`
/// and `engine` blocks. Two species share an error source only when theirs
/// are equal.
///
/// # Errors
/// Returns [`QError::Internal`] if serialization fails.
pub fn level_id(canonical: &JobSpec) -> Result<String> {
    Ok(content_hash(
        &serde_json::json!({ "method": canonical.method, "engine": canonical.engine }),
        GRAPH_SCHEMA,
    )?
    .short())
}

fn is_answer(prop: &str) -> bool {
    crate::answers::PROPERTIES.contains(&prop)
}

/// One step of a checked graph.
#[derive(Debug, Clone)]
pub(crate) struct Node {
    pub(crate) step: StepSpec,
    pub(crate) origin: &'static str,
    /// The source of its structure and which part of it.
    geometry: Option<(String, Option<String>)>,
    /// Every step it reads, sorted and distinct.
    depends_on: Vec<String>,
}

/// A graph that has been expanded and checked: every reference resolves,
/// every dependency is of a kind its source provides, and there is an order.
#[derive(Debug, Clone)]
pub struct Checked {
    nodes: BTreeMap<String, Node>,
    order: Vec<String>,
    edges: Vec<GraphEdge>,
    defaults: LevelSpec,
    hash: ContentHash,
    pub(crate) network: Option<crate::network::Bound>,
    pub(crate) stationary: Option<crate::stationary::Bound>,
    pub(crate) vibronic: Option<crate::vibronic::Bound>,
}

impl Checked {
    /// The graph's identity, abbreviated.
    #[must_use]
    pub fn id(&self) -> String {
        self.hash.short()
    }

    /// The graph's identity in full.
    #[must_use]
    pub fn hash(&self) -> String {
        self.hash.to_hex()
    }

    /// The order the steps are taken in.
    #[must_use]
    pub fn order(&self) -> &[String] {
        &self.order
    }

    /// Every dependency, sorted.
    #[must_use]
    pub fn edges(&self) -> &[GraphEdge] {
        &self.edges
    }

    /// The property a step computes, when the graph has the step.
    pub(crate) fn prop_of(&self, name: &str) -> Option<&str> {
        self.nodes
            .get(name)
            .map(|node| node.step.task.prop.as_str())
    }

    /// Every step, by name.
    pub(crate) fn nodes(&self) -> impl Iterator<Item = (&String, &Node)> {
        self.nodes.iter()
    }

    /// The graph's defaults.
    pub(crate) fn defaults(&self) -> &LevelSpec {
        &self.defaults
    }

    pub(crate) fn node(&self, name: &str) -> Result<&Node> {
        self.nodes.get(name).ok_or_else(|| QError::Internal {
            location: "graph".into(),
            message: format!("step {name:?} is not in the checked graph"),
        })
    }

    /// The step's job without its structure: task, level and pass-through
    /// blocks, with the graph's defaults applied to a step that computes.
    fn base_job(&self, node: &Node) -> Result<JobSpec> {
        let step = &node.step;
        let mut job = JobSpec::from_json(r#"{"mol":{"geom":""}}"#)?;
        job.task = step.task.clone();
        job.product.clone_from(&step.product);
        job.embedding.clone_from(&step.embedding);
        if is_answer(&step.task.prop) {
            // An answer job reads no level of theory; the defaults are not
            // its to take.
            if let Some(method) = &step.method {
                job.method = method.clone();
            }
            if let Some(engine) = &step.engine {
                job.engine = engine.clone();
            }
            return Ok(job);
        }
        if let Some(method) = step.method.as_ref().or(self.defaults.method.as_ref()) {
            job.method = method.clone();
        }
        if let Some(engine) = step.engine.as_ref().or(self.defaults.engine.as_ref()) {
            job.engine = engine.clone();
        }
        if let Some(source) = &step.active_space_from {
            job.task
                .active_space
                .clone_from(&self.node(source)?.step.task.active_space);
        }
        Ok(job)
    }

    /// The molecule a step starts from when nothing has run: its own, or
    /// that of the step its structure comes from, followed to the root.
    fn root_molecule(&self, name: &str) -> Result<MoleculeSpec> {
        let node = self.node(name)?;
        let own = node.step.mol.clone().unwrap_or_default();
        let mut molecule = match &node.geometry {
            Some((source, _)) => self.root_molecule(source)?,
            None => MoleculeSpec {
                geom: own.geom.clone().unwrap_or_default(),
                charge: 0,
                mult: 1,
                format: own.format.clone(),
            },
        };
        if let Some(charge) = own.charge {
            molecule.charge = charge;
        }
        if let Some(mult) = own.mult {
            molecule.mult = mult;
        }
        Ok(molecule)
    }

    /// The job a computing step would be before anything has run: at the
    /// starting structure of the step its own comes from. `None` for an
    /// answer step, whose job does not exist until its species have results.
    pub(crate) fn stand_in(&self, name: &str) -> Result<Option<JobSpec>> {
        let node = self.node(name)?;
        if is_answer(&node.step.task.prop) {
            return Ok(None);
        }
        let mut job = self.base_job(node)?;
        job.mol = self.root_molecule(name)?;
        Ok(Some(job))
    }

    /// The job of a step whose dependencies have results.
    fn materialise(&self, name: &str, done: &Done) -> Result<JobSpec> {
        let node = self.node(name)?;
        let step = &node.step;
        let mut job = self.base_job(node)?;
        if is_answer(&step.task.prop) {
            let mut block = step.answer.clone().unwrap_or_default();
            block.species = step
                .species
                .iter()
                .map(|species| species_record(species, done))
                .collect::<Result<_>>()?;
            job.answer = Some(block);
            return Ok(job);
        }
        let own = step.mol.clone().unwrap_or_default();
        job.mol = match &node.geometry {
            None => self.root_molecule(name)?,
            Some((source, selector)) => {
                let result = done.result(source)?;
                let (symbols, geometry) = structure_of(source, selector.as_deref(), result)?;
                let from = &done.job(source)?.mol;
                MoleculeSpec {
                    geom: geometry_text(symbols, geometry),
                    charge: own.charge.unwrap_or(from.charge),
                    mult: own.mult.unwrap_or(from.mult),
                    format: Some("xyz".into()),
                }
            }
        };
        Ok(job)
    }
}

/// The structure a geometry dependency reads from a finished source.
fn structure_of<'a>(
    source: &str,
    selector: Option<&str>,
    result: &'a CalcResult,
) -> Result<(&'a [String], &'a [[f64; 3]])> {
    let missing = |what: &str| QError::Internal {
        location: "graph::structure_of".into(),
        message: format!("step {source:?} finished without {what}"),
    };
    match selector {
        None => {
            let block = result
                .opt
                .as_ref()
                .ok_or_else(|| missing("an optimisation block"))?;
            Ok((&block.symbols, &block.geometry))
        }
        Some(end) => {
            let path = result
                .irc
                .as_ref()
                .ok_or_else(|| missing("a reaction path"))?;
            let end = if end == "forward" {
                &path.forward
            } else {
                &path.reverse
            };
            Ok((&end.symbols, &end.geometry))
        }
    }
}

fn kind_tag(kind: qemicore_common::schema::error_term::TermKind) -> String {
    serde_json::to_value(kind)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_else(|| format!("{kind:?}"))
}

/// One species of an answer step, filled from the steps it is bound to,
/// with an explicit identity on every error term.
///
/// A term whose kind is listed in the species' `term_ids` carries that id,
/// with [`LEVEL_PLACEHOLDER`] replaced by the [`level_id`] of the step the
/// energy comes from; any other term is the species' own, `<label>/<kind>`.
/// A second term of one identity on one species is numbered `#2`, and so on.
pub(crate) fn species_record(species: &StepSpecies, done: &Done) -> Result<AnswerSpeciesSpec> {
    let thermochemistry = done.result(&species.from)?;
    let mut record = crate::answers::species_from_result(
        thermochemistry,
        &species.label,
        species.role.as_deref(),
        species.coefficient,
    )
    .map_err(|error| match error {
        QError::InvalidInput { message, .. } => invalid(
            format!("step.{}", species.from),
            format!("species {:?}: {message}", species.label),
        ),
        other => other,
    })?;
    let level_source = species.energy_from.as_deref().unwrap_or(&species.from);
    if let Some(energy_step) = &species.energy_from {
        let energy = done.result(energy_step)?;
        if done.job(energy_step)?.mol != done.job(&species.from)?.mol {
            return Err(invalid(
                format!("step.{energy_step}"),
                format!(
                    "species {:?} takes its energy from step {energy_step:?} and its \
                     thermochemistry from step {:?}, and the two jobs are not at one \
                     structure: their mol blocks differ. Give both the same geometry_from",
                    species.label, species.from
                ),
            ));
        }
        if !energy.energy.total.is_finite() {
            return Err(invalid(
                format!("step.{energy_step}"),
                "the step has no finite total energy",
            ));
        }
        record.electronic_energy = energy.energy.total;
        record.run_id = Some(format!("{}+{}", thermochemistry.run.id, energy.run.id));
        record.terms = energy
            .unc
            .terms
            .iter()
            .map(|term| qemicore_common::schema::job::AnswerTermSpec {
                id: None,
                term: term.clone(),
                effect: None,
            })
            .collect();
        record.omitted.clone_from(&energy.unc.omitted);
    }
    let level = level_id(done.canonical(level_source)?)?;
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    for entry in &mut record.terms {
        let tag = kind_tag(entry.term.kind);
        let base = species.term_ids.get(&tag).map_or_else(
            || format!("{}/{tag}", species.label),
            |id| id.replace(LEVEL_PLACEHOLDER, &level),
        );
        let occurrence = seen.entry(base.clone()).or_insert(0);
        *occurrence += 1;
        entry.id = Some(if *occurrence == 1 {
            base
        } else {
            format!("{base}#{occurrence}")
        });
    }
    Ok(record)
}

/// The results of the steps that have finished.
#[derive(Debug, Clone, Default)]
pub(crate) struct Done {
    jobs: BTreeMap<String, JobSpec>,
    canonicals: BTreeMap<String, JobSpec>,
    results: BTreeMap<String, CalcResult>,
}

impl Done {
    fn missing(name: &str) -> QError {
        QError::Internal {
            location: "graph::Done".into(),
            message: format!("step {name:?} was read before it had a result"),
        }
    }

    /// The result of a step that succeeded.
    pub(crate) fn result(&self, name: &str) -> Result<&CalcResult> {
        self.results.get(name).ok_or_else(|| Self::missing(name))
    }

    /// The job a step ran, as it was materialised.
    pub(crate) fn job(&self, name: &str) -> Result<&JobSpec> {
        self.jobs.get(name).ok_or_else(|| Self::missing(name))
    }

    /// The same job with every setting resolved: what its run id hashes.
    pub(crate) fn canonical(&self, name: &str) -> Result<&JobSpec> {
        self.canonicals.get(name).ok_or_else(|| Self::missing(name))
    }

    /// Whether a step succeeded.
    pub(crate) fn has(&self, name: &str) -> bool {
        self.results.contains_key(name)
    }
}

fn reference(field: &str, owner: &str, target: &str, nodes: &BTreeMap<String, Node>) -> Result<()> {
    if nodes.contains_key(target) {
        Ok(())
    } else {
        Err(invalid(
            format!("step.{owner}.{field}"),
            format!("step {owner:?} reads step {target:?}, and the graph has no step of that name"),
        ))
    }
}

/// Split `"<step>"` or `"<step>:<end>"`.
fn split_selector(owner: &str, text: &str) -> Result<(String, Option<String>)> {
    match text.split_once(':') {
        None => Ok((text.to_owned(), None)),
        Some((step, end @ ("forward" | "reverse"))) => Ok((step.to_owned(), Some(end.to_owned()))),
        Some((_, other)) => Err(invalid(
            format!("step.{owner}.geometry_from"),
            format!(
                "{other:?} is not a part of a step's result a structure can be read from; \
                 the ends of a reaction path are \"forward\" and \"reverse\""
            ),
        )),
    }
}

fn member(name: &str, member: &str) -> String {
    format!("step.{name}.{member}")
}

fn has_structure(step: &StepSpec) -> bool {
    step.mol
        .as_ref()
        .is_some_and(|mol| mol.geom.as_ref().is_some_and(|g| !g.trim().is_empty()))
}

/// Refuse a step whose own members do not fit what it computes.
fn check_shape(name: &str, step: &StepSpec) -> Result<()> {
    let prop = step.task.prop.as_str();
    if !is_answer(prop) {
        if !step.species.is_empty() || step.answer.is_some() {
            return Err(invalid(
                member(name, "species"),
                format!(
                    "step {name:?} computes {prop:?}, which reads no species: `species` and \
                     `answer` belong to a rate, equilibrium, pka or redox step"
                ),
            ));
        }
        return Ok(());
    }
    if step.species.is_empty() {
        return Err(invalid(
            member(name, "species"),
            format!(
                "step {name:?} is a {prop:?} answer and names no species: bind each to a \
                 frequencies step with [[step.species]] and `from`"
            ),
        ));
    }
    if step.mol.is_some() || step.geometry_from.is_some() || step.active_space_from.is_some() {
        return Err(invalid(
            member(name, "mol"),
            format!(
                "step {name:?} is a {prop:?} answer, which is evaluated from other steps' \
                 thermochemistry and has no structure or active space of its own"
            ),
        ));
    }
    if step
        .answer
        .as_ref()
        .is_some_and(|block| !block.species.is_empty())
    {
        return Err(invalid(
            member(name, "answer.species"),
            "an answer step's species are filled from the steps named in its own `species`; \
             leave `answer.species` out",
        ));
    }
    Ok(())
}

/// The dependency a step's structure comes through, checked; `None` for a
/// step that states its own, which a computing step must.
fn geometry_edge(
    name: &str,
    node: &Node,
    nodes: &BTreeMap<String, Node>,
) -> Result<Option<GraphEdge>> {
    let Some((source, selector)) = &node.geometry else {
        if !is_answer(&node.step.task.prop) && !has_structure(&node.step) {
            return Err(invalid(
                member(name, "mol"),
                format!(
                    "step {name:?} has no structure: give it mol.geom, or geometry_from another \
                     step"
                ),
            ));
        }
        return Ok(None);
    };
    reference("geometry_from", name, source, nodes)?;
    if has_structure(&node.step) {
        return Err(invalid(
            member(name, "geometry_from"),
            format!(
                "step {name:?} states a structure and also takes one from step {source:?}; it \
                 has one or the other"
            ),
        ));
    }
    let provided = nodes[source].step.task.prop.as_str();
    let fits = match (provided, selector.as_deref()) {
        ("optimize" | "saddle", None) | ("irc", Some(_)) => Ok(()),
        ("irc", None) => Err(format!(
            "step {source:?} is a reaction path, which has two ends: name one, \
             \"{source}:forward\" or \"{source}:reverse\""
        )),
        ("optimize" | "saddle", Some(end)) => Err(format!(
            "step {source:?} is {provided:?} and has one structure, not a {end:?} end"
        )),
        (other, _) => Err(format!(
            "step {name:?} asks for a structure from step {source:?}, which computes {other:?} \
             and converges none; a structure comes from an optimize, saddle or irc step"
        )),
    };
    fits.map_err(|message| invalid(member(name, "geometry_from"), message))?;
    Ok(Some(GraphEdge {
        from: source.clone(),
        to: name.to_owned(),
        kind: "geometry".into(),
        selector: selector.clone(),
    }))
}

/// The dependency a step's active space comes through, checked.
fn active_space_edge(
    name: &str,
    step: &StepSpec,
    nodes: &BTreeMap<String, Node>,
) -> Result<Option<GraphEdge>> {
    let Some(source) = &step.active_space_from else {
        return Ok(None);
    };
    reference("active_space_from", name, source, nodes)?;
    if step.task.active_space.is_some() {
        return Err(invalid(
            member(name, "active_space_from"),
            format!(
                "step {name:?} states task.active_space and also takes one from step \
                 {source:?}; it has one or the other"
            ),
        ));
    }
    if nodes[source].step.task.active_space.is_none() {
        return Err(invalid(
            member(name, "active_space_from"),
            format!(
                "step {name:?} asks for the active space of step {source:?}, which states none \
                 in its task.active_space"
            ),
        ));
    }
    Ok(Some(GraphEdge {
        from: source.clone(),
        to: name.to_owned(),
        kind: "active_space".into(),
        selector: None,
    }))
}

/// The dependencies an answer step's species come through, checked.
fn species_edges(
    name: &str,
    step: &StepSpec,
    nodes: &BTreeMap<String, Node>,
) -> Result<Vec<GraphEdge>> {
    let mut edges = Vec::new();
    let mut labels = BTreeSet::new();
    for species in &step.species {
        if !labels.insert(species.label.as_str()) {
            return Err(invalid(
                member(name, "species"),
                format!("species {:?} is listed twice", species.label),
            ));
        }
        for (field, target, wanted, kind) in [
            (
                "species.from",
                Some(&species.from),
                "frequencies",
                "species",
            ),
            (
                "species.energy_from",
                species.energy_from.as_ref(),
                "energy",
                "energy",
            ),
        ] {
            let Some(target) = target else { continue };
            reference(field, name, target, nodes)?;
            let provided = nodes[target].step.task.prop.as_str();
            if provided != wanted {
                return Err(invalid(
                    member(name, field),
                    format!(
                        "species {:?} of step {name:?} reads step {target:?} as a {wanted} \
                         step, and it computes {provided:?}",
                        species.label
                    ),
                ));
            }
            edges.push(GraphEdge {
                from: target.clone(),
                to: name.to_owned(),
                kind: kind.into(),
                selector: None,
            });
        }
    }
    Ok(edges)
}

/// Check one step's own shape and its references, and return its edges.
fn step_edges(name: &str, node: &Node, nodes: &BTreeMap<String, Node>) -> Result<Vec<GraphEdge>> {
    check_shape(name, &node.step)?;
    let mut edges: Vec<GraphEdge> = geometry_edge(name, node, nodes)?.into_iter().collect();
    edges.extend(active_space_edge(name, &node.step, nodes)?);
    edges.extend(species_edges(name, &node.step, nodes)?);
    Ok(edges)
}

/// The deterministic topological order: among the steps that are ready, the
/// alphabetically first.
fn order_of(nodes: &BTreeMap<String, Node>) -> Result<Vec<String>> {
    let mut waiting: BTreeMap<&str, BTreeSet<&str>> = nodes
        .iter()
        .map(|(name, node)| {
            (
                name.as_str(),
                node.depends_on.iter().map(String::as_str).collect(),
            )
        })
        .collect();
    let mut order = Vec::with_capacity(nodes.len());
    while !waiting.is_empty() {
        let Some(next) = waiting
            .iter()
            .find(|(_, needs)| needs.is_empty())
            .map(|(name, _)| *name)
        else {
            let stuck: Vec<&str> = waiting.keys().copied().collect();
            return Err(invalid(
                "step",
                format!(
                    "the steps {} read each other in a cycle, so none of them can run first",
                    stuck.join(", ")
                ),
            ));
        };
        waiting.remove(next);
        for needs in waiting.values_mut() {
            needs.remove(next);
        }
        order.push(next.to_owned());
    }
    Ok(order)
}

/// One step as the graph's identity sees it.
#[derive(serde::Serialize)]
struct IdentityStep<'a> {
    name: &'a str,
    geometry_from: &'a Option<String>,
    active_space_from: &'a Option<String>,
    species: &'a [StepSpecies],
    job: serde_json::Value,
}

fn to_value<T: serde::Serialize>(value: &T) -> Result<serde_json::Value> {
    serde_json::to_value(value).map_err(|e| QError::Internal {
        location: "graph::identity".into(),
        message: e.to_string(),
    })
}

/// Expand a graph's network, barrier and vibronic workflows into steps,
/// check every step and every dependency, and give the graph its order and
/// identity.
///
/// # Errors
/// [`QError::InvalidInput`], naming the step, for a name that is malformed
/// or used twice, a reference to a step that does not exist, a dependency
/// its source does not provide, a cycle, and a step whose job the engine
/// refuses before running it; [`QError::Unsupported`] past [`MAX_STEPS`].
pub fn check(spec: &GraphSpec) -> Result<Checked> {
    if spec.schema != GRAPH_SCHEMA {
        return Err(invalid(
            "schema",
            format!(
                "this build reads {GRAPH_SCHEMA:?}; the document says {:?}",
                spec.schema
            ),
        ));
    }
    let expanded = expand(spec)?;
    let mut nodes = nodes_of(expanded.steps)?;
    let mut edges = Vec::new();
    for (name, node) in &nodes {
        edges.extend(step_edges(name, node, &nodes)?);
    }
    edges.sort();
    edges.dedup();
    for edge in &edges {
        if let Some(node) = nodes.get_mut(&edge.to) {
            node.depends_on.push(edge.from.clone());
        }
    }
    for node in nodes.values_mut() {
        node.depends_on.sort();
        node.depends_on.dedup();
    }
    let mut order = order_of(&nodes)?;
    if expanded.stationary.is_some() {
        // The barrier workflow takes its classical path first and judges the
        // saddle's connection before anything else runs. No classical step
        // reads an answer or an estimate, so this is still an order the
        // dependencies allow.
        let (classical, gated): (Vec<String>, Vec<String>) = order
            .into_iter()
            .partition(|name| crate::stationary::is_classical(name));
        order = classical.into_iter().chain(gated).collect();
    }
    let mut checked = Checked {
        nodes,
        order,
        edges,
        defaults: spec.defaults.clone().unwrap_or_default(),
        hash: content_hash(&"", GRAPH_SCHEMA)?,
        network: expanded.network,
        stationary: expanded.stationary,
        vibronic: expanded.vibronic,
    };
    if let Some(network) = &checked.network {
        network.check_balance(&checked)?;
        network.check_climb_names(&checked)?;
    }
    checked.hash = identity(&checked, spec, expanded.network_spec.as_ref())?;
    Ok(checked)
}

/// A graph's steps with the ones its network or barrier workflow generate.
struct Expanded {
    steps: Vec<(StepSpec, &'static str)>,
    stationary: Option<crate::stationary::Bound>,
    vibronic: Option<crate::vibronic::Bound>,
    network: Option<crate::network::Bound>,
    /// The network as the identity sees it: the request's, or the one the
    /// barrier workflow wrote.
    network_spec: Option<qemicore_common::schema::graph::NetworkSpec>,
}

fn expand(spec: &GraphSpec) -> Result<Expanded> {
    if spec.network.is_some() && spec.stationary.is_some() {
        return Err(invalid(
            "stationary",
            "a graph carries a network or the barrier workflow, not both: the barrier workflow \
             is itself a network of three species and one reaction",
        ));
    }
    if spec.vibronic.is_some() && (spec.network.is_some() || spec.stationary.is_some()) {
        return Err(invalid(
            "vibronic",
            "a graph carries the vibronic workflow alone, without a network or the barrier \
             workflow: its report is about two states of one molecule",
        ));
    }
    let mut steps: Vec<(StepSpec, &'static str)> = spec
        .steps
        .iter()
        .cloned()
        .map(|step| (step, ORIGIN_DECLARED))
        .collect();
    let vibronic = match &spec.vibronic {
        Some(request) => {
            let (generated, bound) = crate::vibronic::expand(request)?;
            steps.extend(generated.into_iter().map(|step| (step, ORIGIN_VIBRONIC)));
            Some(bound)
        }
        None => None,
    };
    let (stationary, network_spec, origin) = match &spec.stationary {
        Some(request) => {
            let (generated, network, bound) = crate::stationary::expand(request)?;
            steps.extend(generated.into_iter().map(|step| (step, ORIGIN_STATIONARY)));
            (Some(bound), Some(network), ORIGIN_STATIONARY)
        }
        None => (None, spec.network.clone(), ORIGIN_NETWORK),
    };
    let network = match &network_spec {
        Some(request) => {
            let (generated, bound) = crate::network::expand(request)?;
            steps.extend(generated.into_iter().map(|step| (step, origin)));
            Some(bound)
        }
        None => None,
    };
    if steps.is_empty() {
        return Err(invalid("step", "the graph has no step"));
    }
    if steps.len() > MAX_STEPS {
        return Err(QError::Unsupported {
            what: format!("a graph of {} steps", steps.len()),
            hint: Some(format!("one graph holds at most {MAX_STEPS} steps")),
        });
    }
    Ok(Expanded {
        steps,
        stationary,
        vibronic,
        network,
        network_spec,
    })
}

/// The steps by name, each name well formed and used once.
fn nodes_of(steps: Vec<(StepSpec, &'static str)>) -> Result<BTreeMap<String, Node>> {
    let mut nodes: BTreeMap<String, Node> = BTreeMap::new();
    for (step, origin) in steps {
        let name = step.name.clone();
        if !valid_name(&name) {
            return Err(invalid(
                "step.name",
                format!(
                    "{name:?} is not a step name: one to {MAX_NAME} letters, digits, `_`, `-`, \
                     `.` or `+`"
                ),
            ));
        }
        let geometry = step
            .geometry_from
            .as_deref()
            .map(|text| split_selector(&name, text))
            .transpose()?;
        let node = Node {
            step,
            origin,
            geometry,
            depends_on: Vec::new(),
        };
        if nodes.insert(name.clone(), node).is_some() {
            return Err(invalid(
                "step.name",
                format!("the step name {name:?} is used twice"),
            ));
        }
    }
    Ok(nodes)
}

/// The content hash of a checked graph: see the module documentation.
fn identity(
    checked: &Checked,
    spec: &GraphSpec,
    network: Option<&qemicore_common::schema::graph::NetworkSpec>,
) -> Result<ContentHash> {
    let mut steps = Vec::with_capacity(checked.nodes.len());
    for (name, node) in &checked.nodes {
        let job = match checked.stand_in(name)? {
            Some(job) => {
                let mut canonical = crate::settings::canonical_spec(&job).map_err(|error| {
                    invalid(
                        format!("step.{name}"),
                        format!(
                            "the job of step {name:?} is refused before it runs — {}: {error}",
                            error.code()
                        ),
                    )
                })?;
                if node.geometry.is_some() {
                    // The coordinates are the dependency's to supply.
                    canonical.mol.geom.clear();
                    canonical.mol.format = None;
                }
                to_value(&canonical)?
            }
            None => serde_json::json!({
                "task": to_value(&node.step.task)?,
                "answer": to_value(&node.step.answer)?,
            }),
        };
        steps.push(IdentityStep {
            name,
            geometry_from: &node.step.geometry_from,
            active_space_from: &node.step.active_space_from,
            species: &node.step.species,
            job,
        });
    }
    let mut document = serde_json::json!({
        "steps": to_value(&steps)?,
        "network": to_value(&network)?,
        "stationary": to_value(&spec.stationary)?,
    });
    // Entered only when present, so a graph without the vibronic workflow
    // keeps the identity it had before the workflow existed.
    if let Some(vibronic) = &spec.vibronic {
        document["vibronic"] = to_value(vibronic)?;
    }
    content_hash(&document, GRAPH_SCHEMA)
}

/// A graph being run: what has finished, and what became of every step
/// taken so far.
pub(crate) struct Session<'a> {
    pub(crate) graph: &'a Checked,
    pub(crate) done: Done,
    records: BTreeMap<String, StepRecord>,
    started: Instant,
}

impl<'a> Session<'a> {
    pub(crate) fn new(graph: &'a Checked) -> Self {
        Self {
            graph,
            done: Done::default(),
            records: BTreeMap::new(),
            started: Instant::now(),
        }
    }

    /// A session over `graph` that starts where `from` stands: every step
    /// `from` has taken, except those `retake` picks, is taken already, with
    /// its record and result. The steps carried over must be the same jobs
    /// in both graphs, which is the caller's to ensure.
    pub(crate) fn seeded(
        graph: &'a Checked,
        from: &Session<'_>,
        retake: &dyn Fn(&str) -> bool,
    ) -> Self {
        let mut session = Self::new(graph);
        session.started = from.started;
        for (name, record) in &from.records {
            if retake(name) || !graph.nodes.contains_key(name) {
                continue;
            }
            session.records.insert(name.clone(), record.clone());
            if let (Some(job), Some(canonical), Some(result)) = (
                from.done.jobs.get(name),
                from.done.canonicals.get(name),
                from.done.results.get(name),
            ) {
                session.done.jobs.insert(name.clone(), job.clone());
                session
                    .done
                    .canonicals
                    .insert(name.clone(), canonical.clone());
                session.done.results.insert(name.clone(), result.clone());
            }
        }
        session
    }

    /// The record of a step taken.
    pub(crate) fn record(&self, name: &str) -> Option<&StepRecord> {
        self.records.get(name)
    }

    /// Why a step's result is not there to read: the failed steps behind it.
    pub(crate) fn blockers(&self, name: &str) -> Vec<String> {
        match self.records.get(name) {
            Some(record) if record.status == StepStatus::Blocked => record.blocked_by.clone(),
            Some(record) if record.status == StepStatus::Fail => vec![name.to_owned()],
            Some(_) => Vec::new(),
            None => vec![name.to_owned()],
        }
    }

    fn blank(&self, name: &str) -> Result<StepRecord> {
        let node = self.graph.node(name)?;
        Ok(StepRecord {
            name: name.to_owned(),
            prop: node.step.task.prop.clone(),
            origin: node.origin.to_owned(),
            depends_on: node.depends_on.clone(),
            status: StepStatus::Fail,
            run_id: None,
            spec_hash: None,
            cached: false,
            blocked_by: Vec::new(),
            error: None,
            warnings: Vec::new(),
            level: None,
            energy: None,
            wall_seconds: 0.0,
            job: None,
        })
    }

    /// Record every step not yet taken that `select` picks as blocked by
    /// something that is not a step, named in brackets.
    pub(crate) fn block(&mut self, reason: &str, select: &dyn Fn(&str) -> bool) -> Result<()> {
        for name in self.graph.order.clone() {
            if self.records.contains_key(&name) || !select(&name) {
                continue;
            }
            let mut record = self.blank(&name)?;
            record.status = StepStatus::Blocked;
            record.blocked_by = vec![format!("[{reason}]")];
            self.records.insert(name, record);
        }
        Ok(())
    }

    /// Take, in order, every step not yet taken that `select` picks. On
    /// cancellation the step that was running is recorded as it ended and
    /// every step not yet taken as blocked by [`CANCELLED`].
    ///
    /// # Errors
    /// [`QError::Internal`] only: everything a step's job refuses or fails
    /// with is that step's record.
    pub(crate) fn advance(
        &mut self,
        ctx: &Ctx,
        mut store: Option<&mut dyn ResultStore>,
        select: &dyn Fn(&str) -> bool,
    ) -> Result<()> {
        for name in self.graph.order.clone() {
            if self.records.contains_key(&name) || !select(&name) {
                continue;
            }
            if ctx.check_cancelled().is_err() {
                return self.block(CANCELLED, &|_| true);
            }
            let mut record = self.blank(&name)?;
            let mut blocked: Vec<String> = record
                .depends_on
                .iter()
                .flat_map(|dependency| self.blockers(dependency))
                .collect();
            blocked.sort();
            blocked.dedup();
            if !blocked.is_empty() {
                record.status = StepStatus::Blocked;
                record.blocked_by = blocked;
                self.records.insert(name, record);
                continue;
            }
            let started = Instant::now();
            let reborrowed: Option<&mut dyn ResultStore> = match store {
                Some(ref mut held) => Some(&mut **held),
                None => None,
            };
            if let Err(error) = self.run_step(ctx, &name, reborrowed, &mut record) {
                record.status = StepStatus::Fail;
                record.error = Some(error);
            }
            record.wall_seconds = started.elapsed().as_secs_f64();
            self.records.insert(name, record);
        }
        Ok(())
    }

    fn run_step(
        &mut self,
        ctx: &Ctx,
        name: &str,
        store: Option<&mut dyn ResultStore>,
        record: &mut StepRecord,
    ) -> Result<()> {
        let job = self.graph.materialise(name, &self.done)?;
        record.job = Some(job.clone());
        let canonical = crate::settings::canonical_spec(&job)?;
        record.spec_hash = Some(canonical.content_hash()?.to_string());
        let scoped = ctx.child(name);
        let result = crate::store::execute_cached(&scoped, &job, store)?;
        record.run_id = Some(result.run.id.clone());
        record.cached = result.run.cached;
        record.warnings = result.warnings.iter().map(|w| w.code.clone()).collect();
        record.level = Some(result.plan.level.clone()).filter(|level| !level.is_empty());
        record.energy = Some(result.energy.total).filter(|energy| energy.is_finite());
        match result.status {
            Status::Fail => {
                record.status = StepStatus::Fail;
                record.error.clone_from(&result.error);
            }
            status => {
                record.status = if status == Status::Warn {
                    StepStatus::Warn
                } else {
                    StepStatus::Ok
                };
                self.done.jobs.insert(name.to_owned(), job);
                self.done.canonicals.insert(name.to_owned(), canonical);
                self.done.results.insert(name.to_owned(), result);
            }
        }
        Ok(())
    }

    /// The document of everything taken, with what was derived from it.
    pub(crate) fn finish(
        self,
        network: Option<qemicore_common::schema::graph::NetworkResult>,
        barrier: Option<qemicore_common::schema::graph::BarrierResult>,
        vibronic: Option<qemicore_common::schema::graph::VibronicResult>,
    ) -> GraphResult {
        let steps: Vec<StepRecord> = self
            .graph
            .order
            .iter()
            .filter_map(|name| self.records.get(name).cloned())
            .collect();
        // A climb's own steps count like the graph's: run in this invocation,
        // through the same store.
        let climbed: &[StepRecord] = network
            .as_ref()
            .and_then(|found| found.climb.as_ref())
            .map_or(&[], |climb| climb.steps.as_slice());
        let failed = steps
            .iter()
            .chain(climbed)
            .any(|step| matches!(step.status, StepStatus::Fail | StepStatus::Blocked))
            || barrier.as_ref().is_some_and(|b| b.withheld.is_some())
            || vibronic.as_ref().is_some_and(|v| v.withheld.is_some());
        let warned = steps
            .iter()
            .chain(climbed)
            .any(|step| step.status == StepStatus::Warn)
            || vibronic.as_ref().is_some_and(|v| !v.warnings.is_empty());
        let cache_hits = steps
            .iter()
            .chain(climbed)
            .filter(|step| step.cached)
            .count();
        let executed = steps
            .iter()
            .chain(climbed)
            .filter(|step| !step.cached && step.run_id.is_some())
            .count();
        GraphResult {
            schema: GRAPH_RESULT_SCHEMA.to_owned(),
            graph_id: self.graph.id(),
            graph_hash: self.graph.hash(),
            engine_version: env!("CARGO_PKG_VERSION").to_owned(),
            status: if failed {
                Status::Fail
            } else if warned {
                Status::Warn
            } else {
                Status::Ok
            },
            order: self.graph.order.clone(),
            cache_hits,
            executed,
            steps,
            edges: self.graph.edges.clone(),
            network,
            barrier,
            vibronic,
            wall_seconds: self.started.elapsed().as_secs_f64(),
        }
    }
}

/// A shorter borrow of an optional store, so one can be lent to several
/// calls in turn.
fn reborrow<'a>(store: &'a mut Option<&mut dyn ResultStore>) -> Option<&'a mut dyn ResultStore> {
    match store {
        Some(held) => Some(&mut **held),
        None => None,
    }
}

/// Run a graph: every step in order through `store`, then the network's
/// answers, the barrier workflow's report and the vibronic workflow's report
/// where the graph carries them.
///
/// With `store` as `None` every step is computed; the graph is otherwise the
/// same.
///
/// A cancelled graph still returns its document: the step that was running
/// is recorded as its job ended, every step not yet taken as blocked by
/// `[cancelled]`, and nothing is derived from the partial set.
///
/// # Errors
/// As [`check`], before anything runs. A step that fails — a store that
/// cannot be written included — is a record in the result, not an error.
pub fn execute(
    ctx: &Ctx,
    spec: &GraphSpec,
    mut store: Option<&mut dyn ResultStore>,
) -> Result<GraphResult> {
    let checked = check(spec)?;
    let mut session = Session::new(&checked);
    if let Some(bound) = &checked.stationary {
        // The classical path first; the answers and the quantum estimates
        // only for a saddle that connects the two minima.
        session.advance(ctx, reborrow(&mut store), &|name| {
            crate::stationary::is_classical(name)
        })?;
        if ctx.check_cancelled().is_err() {
            return stopped(session);
        }
        let connection = crate::stationary::connection(bound, &session)?;
        match &connection {
            Some(found) if found.connects => {}
            Some(_) => {
                session.block("the saddle does not connect the two minima", &|_| true)?;
            }
            None => {
                session.block("the reaction path was not followed to both ends", &|_| true)?;
            }
        }
        session.advance(ctx, reborrow(&mut store), &|_| true)?;
        if ctx.check_cancelled().is_err() {
            return stopped(session);
        }
        let barrier = crate::stationary::report(ctx, bound, &session, connection)?;
        let network = match &checked.network {
            Some(bound) => Some(crate::network::evaluate(ctx, bound, &session)?),
            None => None,
        };
        return Ok(session.finish(network, Some(barrier), None));
    }
    session.advance(ctx, reborrow(&mut store), &|_| true)?;
    if ctx.check_cancelled().is_err() {
        return stopped(session);
    }
    let network = match &checked.network {
        Some(bound) => {
            let first = crate::network::evaluate(ctx, bound, &session)?;
            if bound.climbs() {
                let climbed = crate::network::climb::climb(
                    ctx,
                    &checked,
                    &session,
                    first,
                    reborrow(&mut store),
                )?;
                if ctx.check_cancelled().is_err() {
                    return stopped(session);
                }
                Some(climbed)
            } else {
                Some(first)
            }
        }
        None => None,
    };
    let vibronic = match &checked.vibronic {
        Some(bound) => Some(crate::vibronic::report(ctx, bound, &session)?),
        None => None,
    };
    Ok(session.finish(network, None, vibronic))
}

/// The document of a cancelled graph: what ran, and the rest blocked.
fn stopped(mut session: Session<'_>) -> Result<GraphResult> {
    session.block(CANCELLED, &|_| true)?;
    Ok(session.finish(None, None, None))
}

/// [`execute`] through a SQLite store, with the graph result and the
/// document it was run from recorded in the same file under the graph's
/// identity, so [`execute_recorded`] can run it again from the file alone.
///
/// # Errors
/// As [`execute`], plus a failure to record the documents.
pub fn execute_stored(
    ctx: &Ctx,
    spec: &GraphSpec,
    store: &mut crate::store::SqliteStore,
) -> Result<GraphResult> {
    let result = execute(ctx, spec, Some(store))?;
    self::store::record(store, &result)?;
    self::store::record_spec(store, &result, spec)?;
    Ok(result)
}

/// The document of a graph recorded in a container, read back and checked:
/// by its id or full hash, as [`execute_stored`] recorded it.
///
/// The document is checked again under this build, and its identity must be
/// the one it was recorded under. Otherwise a setting it leaves to a default
/// resolves differently now, the steps would not be the jobs that ran, and
/// the graph is refused rather than run as something else under its name.
///
/// # Errors
/// [`QError::InvalidInput`] under `graph` when the container holds no
/// document for the id (never recorded, or recorded by a build that kept
/// only results) or the document's identity has moved; as [`check`];
/// [`QError::Io`] on a database error.
pub fn recorded(store: &crate::store::SqliteStore, id: &str) -> Result<GraphSpec> {
    let Some(stored) = self::store::find_spec_in(store.connection(), id)? else {
        return Err(invalid(
            "graph",
            format!(
                "the store holds no graph document with id {id:?}: it was never run through \
                 this store, or a build that kept only graph results recorded it (run the \
                 document as a file to record it again); `query --graphs` lists the recorded \
                 graphs"
            ),
        ));
    };
    let checked = check(&stored.spec)?;
    if checked.hash() != stored.graph_hash {
        return Err(invalid(
            "graph",
            format!(
                "the graph recorded as {} resolves under this build to {}: a setting it leaves \
                 to a default resolves differently now, so its steps would not be the jobs that \
                 ran. Run the document as a file to record it under its new identity",
                &stored.graph_hash[..stored.graph_hash.len().min(16)],
                checked.id()
            ),
        ));
    }
    Ok(stored.spec)
}

/// Run again a graph recorded in a SQLite store, from the store alone: its
/// document is read back by [`recorded`] and run by [`execute_stored`]
/// through the same store, so every step that succeeded before is a cache
/// hit and the result is the one running the original document through the
/// store again gives.
///
/// # Errors
/// As [`recorded`] and [`execute_stored`].
pub fn execute_recorded(
    ctx: &Ctx,
    id: &str,
    store: &mut crate::store::SqliteStore,
) -> Result<GraphResult> {
    let spec = recorded(store, id)?;
    execute_stored(ctx, &spec, store)
}

/// What a graph would run and what that is expected to cost, without
/// running anything.
///
/// A step whose structure comes from another is priced at that step's
/// starting structure: the same atoms at the same level. An answer step has
/// no price, and neither has a step the planner refuses; both are listed.
///
/// # Errors
/// As [`check`], plus cancellation.
pub fn plan(ctx: &Ctx, spec: &GraphSpec) -> Result<GraphPlan> {
    let checked = check(spec)?;
    let mut steps = Vec::with_capacity(checked.order.len());
    let (mut predicted, mut peak) = (0.0_f64, 0_u64);
    let mut unpriced = Vec::new();
    for name in &checked.order {
        ctx.check_cancelled()?;
        let node = checked.node(name)?;
        let mut planned = PlannedStep {
            name: name.clone(),
            prop: node.step.task.prop.clone(),
            origin: node.origin.to_owned(),
            depends_on: node.depends_on.clone(),
            stand_in: node.geometry.is_some(),
            run_id: None,
            level: None,
            functions: None,
            memory_bytes: None,
            cost: None,
            unpriced: None,
        };
        match checked.stand_in(name)? {
            None => {
                planned.unpriced = Some(
                    "an answer step: evaluated from other steps' results, with no electronic \
                     structure of its own"
                        .into(),
                );
            }
            Some(job) => match crate::plan::plan_with_ctx(ctx, &job) {
                Ok(document) => {
                    planned.run_id = (!planned.stand_in).then_some(document.run_id);
                    planned.level = Some(document.plan.level);
                    planned.functions = Some(document.basis.functions);
                    planned.memory_bytes = Some(document.memory.required_bytes);
                    peak = peak.max(document.memory.required_bytes);
                    if let CostEstimate::Predicted { seconds, .. } = &document.cost {
                        predicted += seconds;
                    }
                    planned.cost = Some(document.cost);
                }
                Err(error @ QError::Cancelled { .. }) => return Err(error),
                Err(error) => {
                    planned.unpriced = Some(format!("{}: {error}", error.code()));
                }
            },
        }
        if !matches!(planned.cost, Some(CostEstimate::Predicted { .. })) {
            unpriced.push(name.clone());
        }
        steps.push(planned);
    }
    Ok(GraphPlan {
        schema: GRAPH_PLAN_SCHEMA.to_owned(),
        graph_id: checked.id(),
        order: checked.order.clone(),
        steps,
        edges: checked.edges.clone(),
        predicted_seconds: predicted,
        peak_memory_bytes: peak,
        unpriced,
        climb_jobs: checked
            .network
            .as_ref()
            .and_then(crate::network::Bound::climb_jobs),
        statement: format!(
            "The sum of the steps' own predicted wall times, each at the confidence its own plan \
             states; steps run one at a time, so memory is the largest step's. A step marked \
             stand-in was priced at the starting structure of the step its own comes from. \
             Results already in a store are not anticipated: a step the store holds costs a \
             lookup.{}",
            if checked
                .network
                .as_ref()
                .is_some_and(crate::network::Bound::climbs)
            {
                " The network climbs: after the first pass it may run up to climb_jobs further \
                 jobs, at levels the contract chooses then, which nothing here prices"
            } else {
                ""
            }
        ),
    })
}

/// What the capabilities document says of workflow graphs.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "schema": GRAPH_SCHEMA,
        "result_schema": GRAPH_RESULT_SCHEMA,
        "plan_schema": GRAPH_PLAN_SCHEMA,
        "max_steps": MAX_STEPS,
        "dependencies": {
            "geometry_from": "an optimize or saddle step, or \"<step>:forward\" / \
                              \"<step>:reverse\" of an irc step",
            "species.from": "a frequencies step, on a rate, equilibrium, pka or redox step",
            "species.energy_from": "an energy step at the same structure",
            "active_space_from": "a step that states task.active_space",
            "orbitals_from": "not offered: the engine takes no starting orbitals",
        },
        "execution": "one step at a time through the result store, in the topological order \
                      that takes the alphabetically first ready step",
        "failure": "a failed step blocks the steps that read it; every other step runs",
        "recorded": "a graph run through a store keeps its document beside its result; `qemicore graph --db <file.qdb> --id <id>` and the served `graph` tool's `id` run it again from the store alone, refused when its identity under this build is not the one it was recorded under",
        "served": "the `graph` tool of `qemicore serve`: the same document `qemicore graph` prints, under the session's guardrails, every step a job",
        "network": crate::network::capabilities(),
        "stationary": crate::stationary::capabilities(),
        "vibronic": crate::vibronic::capabilities(),
    })
}
