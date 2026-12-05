//! Workflow graphs, reaction networks and the barrier workflow.
//!
//! A campaign is a flat list of independent jobs. Real work is a graph —
//! optimise, then frequencies at the optimised structure, then a single point
//! at a higher level, then an equilibrium constant — and a mechanism is a
//! network of species and reactions. This module holds both as documents: the
//! request ([`GraphSpec`]) and what running it produced ([`GraphResult`]).
//!
//! # A step is an ordinary job
//!
//! Every [`StepSpec`] becomes one
//! [`JobSpec`] once the steps it depends on have
//! results, and that job is run through the result store like any other. So a
//! step has an ordinary run id, is individually replayable, and a repeated
//! sub-calculation is a cache hit. The graph adds no numerics of its own: it
//! adds the dependencies, in four typed kinds (see [`StepSpec`]).
//!
//! # These are their own documents
//!
//! Neither document is a block of
//! [`CalcResult`](crate::schema::result::CalcResult). A graph result lists run
//! ids and what was derived from several runs together — reaction energies
//! with shared error sources, the budget of a barrier — and those belong to
//! no single calculation.
//!
//! # Nested blocks refuse unknown keys
//!
//! As in `job.rs`: a key inside a block the caller meant to fill is a request
//! they believe was honoured, so every request type here is
//! `deny_unknown_fields`. Result types are not, by the stability policy of
//! [`crate::schema`].

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::QError;
use crate::schema::error_term::{Combination, ConfidenceBasis, ErrorTerm, TermKind};
use crate::schema::job::{
    ActiveSpaceSpec, AnswerSpec, EmbeddingSpec, EncodingSpec, EngineSpec, ForceCostSpec, JobSpec,
    MethodSpec, MoleculeSpec, TaskSpec,
};
use crate::schema::plan::CostEstimate;
use crate::schema::result::{
    AnswerContribution, AnswerTarget, AnswerValue, ClimbedSpecies, ContractCheck, ForceCostInfo,
    Status,
};

/// Schema identifier of a graph request.
pub const GRAPH_SCHEMA: &str = "graph/0.1";
/// Schema identifier of a graph result.
pub const GRAPH_RESULT_SCHEMA: &str = "graph-result/0.1";
/// Schema identifier of a graph plan.
pub const GRAPH_PLAN_SCHEMA: &str = "graph-plan/0.1";

fn graph_schema() -> String {
    GRAPH_SCHEMA.to_string()
}

/// A workflow graph: named steps with typed dependencies, and optionally a
/// reaction network or the barrier workflow, both of which expand into steps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GraphSpec {
    /// Schema version of this document.
    #[serde(default = "graph_schema")]
    pub schema: String,
    /// The level of theory of a step that names none. Taken block by block:
    /// a step without a `method` block takes this one whole, and likewise
    /// `engine`. Nothing is merged field by field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub defaults: Option<LevelSpec>,
    /// The steps, `[[step]]` in TOML. Their order in the document carries no
    /// meaning: execution order follows the dependencies.
    #[serde(default, rename = "step", skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<StepSpec>,
    /// A reaction network over the steps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub network: Option<NetworkSpec>,
    /// The barrier workflow: quantum at the stationary points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stationary: Option<StationarySpec>,
    /// The vibronic workflow: two ground states of one molecule, their
    /// minima and normal modes, and the Duschinsky relation between them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vibronic: Option<VibronicSpec>,
}

impl GraphSpec {
    /// Parse from JSON.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] on malformed JSON.
    pub fn from_json(text: &str) -> crate::Result<Self> {
        serde_json::from_str(text).map_err(|e| QError::InvalidInput {
            field: "graph".into(),
            message: format!("malformed graph JSON: {e}"),
        })
    }

    /// Parse from TOML.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] on malformed TOML.
    pub fn from_toml(text: &str) -> crate::Result<Self> {
        toml::from_str(text).map_err(|e| QError::InvalidInput {
            field: "graph".into(),
            message: format!("malformed graph TOML: {e}"),
        })
    }

    /// Parse a graph whose container is identified by `path`, then content:
    /// the extension decides when it is `.toml` or `.json`, and otherwise a
    /// document that begins with `{` is JSON.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] when the text does not parse.
    pub fn from_container(path: &std::path::Path, text: &str) -> crate::Result<Self> {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("toml") => Self::from_toml(text),
            Some("json") => Self::from_json(text),
            _ if text.trim_start().starts_with('{') => Self::from_json(text),
            _ => Self::from_toml(text),
        }
    }

    /// Render as JSON.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if serialization fails.
    pub fn to_json(&self) -> crate::Result<String> {
        serde_json::to_string_pretty(self).map_err(|e| QError::Internal {
            location: "GraphSpec::to_json".into(),
            message: e.to_string(),
        })
    }
}

/// A level of theory: the two blocks of a job that say how to compute.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LevelSpec {
    /// Method, functional, basis, solvent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<MethodSpec>,
    /// Engine options.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<EngineSpec>,
}

/// The molecule of a step, any part of which may come from another step.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StepMolecule {
    /// The structure. Absent on a step that names `geometry_from`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geom: Option<String>,
    /// Total charge. Absent, a step with `geometry_from` takes the source
    /// step's, and any other step is neutral.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charge: Option<i32>,
    /// Spin multiplicity, with the same rule as `charge`; a singlet where
    /// there is no source.
    #[serde(
        default,
        alias = "multiplicity",
        skip_serializing_if = "Option::is_none"
    )]
    pub mult: Option<u32>,
    /// Structure format of `geom`, as in a job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

/// One step of a graph: a job, with the parts that come from other steps
/// named instead of given.
///
/// # The dependencies
///
/// - `geometry_from = "<step>"`: the structure an `optimize` or `saddle` step
///   converged to, or `"<step>:forward"` / `"<step>:reverse"` for an end of an
///   `irc` step's path.
/// - `species[].from = "<step>"`: the thermochemistry of a `frequencies` step
///   as one species of an answer job, with `energy_from` optionally replacing
///   its electronic energy by that of an `energy` step at the same structure.
/// - `active_space_from = "<step>"`: the `task.active_space` request of
///   another step, so several estimates are made over one definition.
///
/// A step whose dependencies have results is an ordinary job with an
/// ordinary run id.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StepSpec {
    /// Name, unique within the graph: letters, digits, `_`, `-`, `.`, `+`.
    pub name: String,
    /// The molecule, or the part of it this step states itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mol: Option<StepMolecule>,
    /// The step whose resulting structure this step is computed at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometry_from: Option<String>,
    /// The step whose active-space request this step uses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_space_from: Option<String>,
    /// The species of an answer step, each filled from a frequencies step.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub species: Vec<StepSpecies>,
    /// What to compute.
    #[serde(default)]
    pub task: TaskSpec,
    /// Level of theory; the graph's `defaults.method` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<MethodSpec>,
    /// Engine options; the graph's `defaults.engine` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<EngineSpec>,
    /// The relation controls of an answer step. Its `species` list is left
    /// empty: the step's own `species` fill it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer: Option<AnswerSpec>,
    /// The other endpoint of a `neb` step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub product: Option<MoleculeSpec>,
    /// External point charges.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<EmbeddingSpec>,
}

/// One species of an answer step, bound to the steps that computed it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StepSpecies {
    /// Name of the species in the answer.
    pub label: String,
    /// The `frequencies` step its thermochemistry is read from.
    pub from: String,
    /// An `energy` step at the same structure whose electronic energy and
    /// error terms replace the frequency step's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_from: Option<String>,
    /// Its role in the relation, as an answer job spells it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// Its stoichiometric coefficient, for an equilibrium.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coefficient: Option<i32>,
    /// Explicit identities for its error terms, by kind (`method`, `basis`,
    /// …): a term of a listed kind carries the given id, and so is one
    /// source with every term of that id on any species. `{level}` in an id
    /// is replaced by a short hash of the resolved method and engine blocks
    /// of the step the species' energy comes from, so that an id is shared
    /// only between species at an identical level of theory. A term of any
    /// other kind is the species' own, `<label>/<kind>`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub term_ids: BTreeMap<String, String>,
}

/// A set of species and reactions as one object.
///
/// Every species is bound to graph steps, and every reaction becomes answer
/// steps over them, so each reaction quantity has a run id of its own. What
/// the network adds is what no single answer holds: one identity per error
/// source across the whole set, so a cycle's answers cancel what they share.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NetworkSpec {
    /// The level generated species steps are run at; the graph's `defaults`
    /// when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<LevelSpec>,
    /// A higher level for one single point per generated species, whose
    /// energy replaces the frequency step's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub single_point: Option<LevelSpec>,
    /// The species.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub species: Vec<NetworkSpecies>,
    /// The reactions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reactions: Vec<NetworkReaction>,
    /// Thermodynamic cycles to check for closure.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cycles: Vec<NetworkCycle>,
    /// Linear mechanisms to find the rate-limiting step of.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mechanisms: Vec<NetworkMechanism>,
    /// Error-term kinds (`method`, `basis`, …) treated as one source between
    /// species computed at an identical level of theory. Species at different
    /// levels never share a source, whatever is listed. Empty by default:
    /// no cancellation between different species is assumed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub error_sharing: Vec<String>,
    /// The rule combining distinct error sources: `linear` (the default),
    /// `quadrature` or `worst_case`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combination: Option<String>,
    /// Climb the accuracy contract at graph level: after the first pass,
    /// every reaction whose target is not met under the contract has the
    /// species of its governing free energy re-run as single points with
    /// `task.target` set to their share of its tolerance, and the network is
    /// evaluated again on the new energies. Absent or false, nothing is
    /// re-run and the graph's identity is what it was.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub climb: bool,
}

/// One species of a network.
///
/// Either bound to existing steps (`frequencies`, optionally `energy`), or
/// generated from a structure (`mol`): an optimisation — a saddle search for
/// `saddle = true` — then frequencies at the converged structure, then the
/// network's single point when it names one.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NetworkSpecies {
    /// Name, unique within the network.
    pub name: String,
    /// Whether the species is a first-order saddle.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub saddle: bool,
    /// A starting structure: the species' steps are generated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mol: Option<StepMolecule>,
    /// The `frequencies` step holding its thermochemistry, when bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequencies: Option<String>,
    /// An `energy` step at the same structure, when bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy: Option<String>,
}

/// One reaction of a network.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NetworkReaction {
    /// Name, unique within the network.
    pub name: String,
    /// Reactant species; a species listed twice has coefficient two.
    pub reactants: Vec<String>,
    /// Product species, likewise.
    pub products: Vec<String>,
    /// The saddle species, when the reaction has a rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saddle: Option<String>,
    /// The tunnelling correction of the rate: `none`, `wigner` or `eckart`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tunnelling: Option<String>,
    /// A reaction-path degeneracy for the rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path_degeneracy: Option<f64>,
    /// A target on the equilibrium constant, in the units an `equilibrium`
    /// answer job parses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<String>,
    /// A target on the rate constant, in the units a `rate` answer job
    /// parses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_target: Option<String>,
}

/// A thermodynamic cycle: reactions whose free energies should sum to zero.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NetworkCycle {
    /// Name, unique within the network.
    pub name: String,
    /// The legs, by reaction name; a leading `-` traverses one in reverse.
    pub reactions: Vec<String>,
}

/// A linear mechanism: elementary steps in order, each with a saddle, the
/// products of one being the reactants of the next.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NetworkMechanism {
    /// Name, unique within the network.
    pub name: String,
    /// The elementary steps, by reaction name, in order.
    pub steps: Vec<String>,
}

/// The barrier workflow:
/// optimise the reactant and the product, converge the saddle from a guess,
/// follow the reaction path from it and check that it reaches both minima,
/// run frequencies at the three structures, and — when `quantum` is given —
/// estimate a quantum single point at each over one active space, with one
/// budget for the barrier.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StationarySpec {
    /// The workflow: `"barrier"`, the only one.
    pub workflow: String,
    /// The reactant's starting structure.
    pub reactant: StepMolecule,
    /// The product's starting structure, atoms in the reactant's order.
    pub product: StepMolecule,
    /// A guess at the saddle, atoms in the reactant's order.
    pub saddle: StepMolecule,
    /// The level of the geometry steps; the graph's `defaults` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<LevelSpec>,
    /// Higher-level classical single points at the three structures.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub single_points: Vec<NamedLevel>,
    /// Largest difference, in Bohr, between any interatomic distance of a
    /// relaxed path end and of the minimum it is matched with. `0.05` when
    /// absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connection_tolerance: Option<f64>,
    /// The tunnelling correction of the classical rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tunnelling: Option<String>,
    /// As [`NetworkSpec::error_sharing`], for the classical barrier.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub error_sharing: Vec<String>,
    /// As [`NetworkSpec::combination`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub combination: Option<String>,
    /// The reaction-level quantum estimate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantum: Option<StationaryQuantumSpec>,
}

/// A named level of theory.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NamedLevel {
    /// Name, unique among the single points: it names their steps.
    pub name: String,
    /// Method, functional, basis.
    pub method: MethodSpec,
    /// Engine options.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<EngineSpec>,
}

/// The quantum half of the barrier workflow: one resource estimate at each
/// stationary point, over one active space and with one set of settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StationaryQuantumSpec {
    /// The reference the Hamiltonian is built from; the geometry level when
    /// absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<LevelSpec>,
    /// The active space, the same request at all three structures.
    pub active_space: ActiveSpaceSpec,
    /// A different active-space request at one structure, by role
    /// (`reactant`, `saddle`, `product`) — for a selection whose inputs name
    /// atoms. Its size and selection rule must still equal the common one:
    /// a request whose sizes differ is refused before anything runs.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub active_space_at: BTreeMap<String, ActiveSpaceSpec>,
    /// Target phase-estimation precision, in Hartree, at all three.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<f64>,
    /// Block-encoding controls, at all three.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encoding: Option<EncodingSpec>,
    /// The quantum-force cost model, at all three.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force_cost: Option<ForceCostSpec>,
    /// Smallest singular value of the overlap between the active subspaces
    /// of two consecutive structures for them to be called the same space.
    /// `1/√2` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlap_threshold: Option<f64>,
}

/// The vibronic workflow: optimise one molecule in two electronic states,
/// take the harmonic frequencies at both minima, and relate the two sets of
/// normal modes by the Duschinsky rotation and displacement, with the
/// Huang–Rhys factors, the reorganisation energies, the 0–0 energy and the
/// Franck–Condon progression from the initial state's vibrationless level.
///
/// Both states are ground states of their charge and multiplicity — the
/// only states this engine optimises and takes Hessians of: a cation and its
/// neutral (a photoelectron band), or a singlet and a triplet.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VibronicSpec {
    /// The workflow: `"duschinsky"`, the only one; absent means that.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workflow: Option<String>,
    /// The molecule's starting structure. Its `charge` and `mult` are left
    /// out: each state states its own.
    pub mol: StepMolecule,
    /// The state the transition starts from, in its vibrationless level.
    pub initial: VibronicState,
    /// The state the transition ends in.
    #[serde(rename = "final")]
    pub final_state: VibronicState,
    /// The level of both states' steps; the graph's `defaults` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<LevelSpec>,
    /// Largest total number of vibrational quanta in a final level of the
    /// progression. The library's default (3) when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_quanta: Option<usize>,
    /// Largest `max |JJᵀ − 1|` accepted before the relation is refused. The
    /// library's default (0.05) when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_orthogonality_defect: Option<f64>,
    /// Full width at half maximum, in cm⁻¹, of a Gaussian laid over each
    /// line for a broadened envelope. Presentation only; absent means none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub broadening_fwhm: Option<f64>,
    /// Also draw the profile from a simulated Gaussian boson sampler beside
    /// the exact one, with the photonic device's resource figures (research
    /// track). Absent or false, not run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantum: Option<bool>,
    /// The sampler's controls; read with `quantum = true` only and refused
    /// without it. Absent members take their defaults.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<super::quantum_solvers::VibronicSamplingSpec>,
}

/// One electronic state of the vibronic workflow.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VibronicState {
    /// Total charge.
    pub charge: i32,
    /// Spin multiplicity.
    #[serde(alias = "multiplicity")]
    pub mult: u32,
    /// A starting structure of this state's own, atoms in the order of the
    /// workflow's `mol`; that structure when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geom: Option<String>,
}

/// What became of one step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    /// Ran, or was served from the store, and succeeded.
    Ok,
    /// Succeeded with warnings.
    Warn,
    /// Ran and failed, or was refused.
    Fail,
    /// Not run: a step it depends on failed or was itself blocked.
    Blocked,
}

/// One dependency between two steps.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GraphEdge {
    /// The step that is read from.
    pub from: String,
    /// The step that reads.
    pub to: String,
    /// What is read: `geometry`, `species`, `energy` or `active_space`.
    pub kind: String,
    /// Which part, where the source has several: `forward` or `reverse`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector: Option<String>,
}

/// One step of an executed graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct StepRecord {
    /// Its name.
    pub name: String,
    /// The property it computes.
    pub prop: String,
    /// Where the step came from: `declared`, `network` or `stationary`.
    pub origin: String,
    /// The steps it reads from.
    pub depends_on: Vec<String>,
    /// What became of it.
    pub status: StepStatus,
    /// The run id of its job. Absent for a step that was blocked or refused
    /// before its job had an identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// The full content hash of its resolved job: the store's key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_hash: Option<String>,
    /// Whether the result was served from the store.
    pub cached: bool,
    /// For a blocked step, the failed steps it waits on, by name; a reason in
    /// brackets where it is not a step.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocked_by: Vec<String>,
    /// For a failed step, why.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<QError>,
    /// The codes of the warnings its result carries.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// The level its job ran at, as its result states it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// Its total energy, in Hartree, where the job has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy: Option<f64>,
    /// Wall time of this invocation, in seconds: lookup time for a cache hit.
    pub wall_seconds: f64,
    /// The job the step ran, as it was materialised from its dependencies'
    /// results: run by hand, it has this step's run id. Absent for a step
    /// that was blocked or whose job could not be materialised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job: Option<JobSpec>,
}

/// What running a graph produced.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GraphResult {
    /// Schema version of this document.
    pub schema: String,
    /// The graph's identity: a short hash of its resolved structure.
    pub graph_id: String,
    /// The same hash in full.
    pub graph_hash: String,
    /// Engine version that ran it.
    pub engine_version: String,
    /// `ok` when every step succeeded, `warn` when one carried a warning,
    /// `fail` when a step failed or was blocked.
    pub status: Status,
    /// The order the steps were taken in.
    pub order: Vec<String>,
    /// Every step, in that order.
    pub steps: Vec<StepRecord>,
    /// Every dependency, sorted.
    pub edges: Vec<GraphEdge>,
    /// Steps served from the store.
    pub cache_hits: usize,
    /// Steps computed in this invocation.
    pub executed: usize,
    /// The network's answers, when the graph carried one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub network: Option<NetworkResult>,
    /// The barrier workflow's report, when the graph carried one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub barrier: Option<BarrierResult>,
    /// The vibronic workflow's report, when the graph carried one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vibronic: Option<VibronicResult>,
    /// Wall time of this invocation, in seconds.
    pub wall_seconds: f64,
}

impl GraphResult {
    /// Render as JSON.
    ///
    /// # Errors
    /// Returns [`QError::Internal`] if serialization fails.
    pub fn to_json(&self) -> crate::Result<String> {
        serde_json::to_string_pretty(self).map_err(|e| QError::Internal {
            location: "GraphResult::to_json".into(),
            message: e.to_string(),
        })
    }

    /// Parse from JSON.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] on malformed JSON.
    pub fn from_json(text: &str) -> crate::Result<Self> {
        serde_json::from_str(text).map_err(|e| QError::InvalidInput {
            field: "graph-result".into(),
            message: format!("malformed graph result JSON: {e}"),
        })
    }

    /// The record of one step.
    #[must_use]
    pub fn step(&self, name: &str) -> Option<&StepRecord> {
        self.steps.iter().find(|step| step.name == name)
    }
}

/// One step of a graph plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PlannedStep {
    /// Its name.
    pub name: String,
    /// The property it computes.
    pub prop: String,
    /// Where the step came from: `declared`, `network` or `stationary`.
    pub origin: String,
    /// The steps it reads from.
    pub depends_on: Vec<String>,
    /// Whether it was priced at a stand-in structure — the starting structure
    /// of the step its geometry comes from — because its own does not exist
    /// until that step has run. The atoms are the same; the coordinates, and
    /// so the run id it will have, are not.
    pub stand_in: bool,
    /// The run id the step would have. Absent for a stand-in and for a step
    /// that cannot be priced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// The level it would run at.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// Basis functions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub functions: Option<usize>,
    /// Memory it needs, in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_bytes: Option<u64>,
    /// Its cost estimate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<CostEstimate>,
    /// Why it has no price: an answer step, whose inputs are other steps'
    /// results, or a refusal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unpriced: Option<String>,
}

/// What a graph would run, and what that is expected to cost, without
/// running it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct GraphPlan {
    /// Schema version of this document.
    pub schema: String,
    /// The graph's identity.
    pub graph_id: String,
    /// The order the steps would be taken in.
    pub order: Vec<String>,
    /// Every step, in that order.
    pub steps: Vec<PlannedStep>,
    /// Every dependency, sorted.
    pub edges: Vec<GraphEdge>,
    /// The sum of the predicted wall times, in seconds, over the steps that
    /// have one.
    pub predicted_seconds: f64,
    /// The largest memory need of any step, in bytes: steps run one at a
    /// time.
    pub peak_memory_bytes: u64,
    /// Steps the sum leaves out, by name.
    pub unpriced: Vec<String>,
    /// For a network that climbs, the most further jobs the climb can run:
    /// one single point per species and one answer step per reaction
    /// quantity. Which of them run is known only after the first pass, so
    /// none is priced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub climb_jobs: Option<usize>,
    /// What the sum is and is not.
    pub statement: String,
}

/// One error term of a network species, with the identity that decides what
/// it cancels against.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NetworkTerm {
    /// Identity of the source.
    pub id: String,
    /// Whether the id is one other species may carry.
    pub shared: bool,
    /// The term, in Hartree.
    pub term: ErrorTerm,
}

/// One species as the network used it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NetworkSpeciesResult {
    /// Its name.
    pub name: String,
    /// Whether it is a saddle.
    pub saddle: bool,
    /// The step its thermochemistry was read from.
    pub frequencies_step: String,
    /// That step's run id.
    pub frequencies_run: String,
    /// The step its electronic energy was read from, when not the same.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_step: Option<String>,
    /// That step's run id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub energy_run: Option<String>,
    /// The level of theory its energy and error terms come from.
    pub level: String,
    /// A short hash of that level's resolved method and engine blocks: two
    /// species share a source only when these are equal.
    pub level_id: String,
    /// Its chemical formula.
    pub formula: String,
    /// Its charge.
    pub charge: i32,
    /// Temperature of its thermochemistry, in Kelvin.
    pub temperature: f64,
    /// Electronic energy, in Hartree.
    pub electronic_energy: f64,
    /// Enthalpy `E + H_corr`, in Hartree.
    pub enthalpy: f64,
    /// Gibbs free energy `E + G_corr` at its own standard state, in Hartree.
    pub gibbs: f64,
    /// Its imaginary wavenumber, for a saddle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imaginary_wavenumber: Option<f64>,
    /// Its error terms, with the identities the network gave them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub terms: Vec<NetworkTerm>,
    /// Known contributions to its error nobody estimated.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted: Vec<String>,
}

/// One error source more than one species carries, and why.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SharedSource {
    /// The source's identity.
    pub id: String,
    /// Which approximation it accounts for.
    pub kind: TermKind,
    /// The species that carry it.
    pub species: Vec<String>,
    /// Why they are one source.
    pub justification: String,
}

/// How the network decided which error terms are one source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NetworkSharing {
    /// The rule, in words.
    pub rule: String,
    /// The kinds the request listed.
    pub kinds: Vec<TermKind>,
    /// The sources carried by more than one species.
    pub sources: Vec<SharedSource>,
}

/// The rate constant of a reaction with a saddle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ReactionRate {
    /// The saddle species.
    pub saddle: String,
    /// The answer step that computed it.
    pub step: String,
    /// That step's run id.
    pub run_id: String,
    /// `k(T)`, with its interval and units.
    pub constant: AnswerValue,
    /// `ΔG‡`, in Hartree.
    pub free_energy_of_activation: AnswerValue,
    /// Zero-point-corrected barrier from the reactants, in Hartree.
    pub forward_barrier: f64,
    /// The tunnelling model.
    pub tunnelling: String,
    /// The transmission coefficient `κ`.
    pub transmission: f64,
    /// The weakest confidence basis among the inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<ConfidenceBasis>,
    /// The verdict on the reaction's `rate_target`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<AnswerTarget>,
}

/// The thermodynamics of one reaction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ReactionThermodynamics {
    /// The answer step that computed the equilibrium constant.
    pub step: String,
    /// That step's run id.
    pub run_id: String,
    /// Temperature, in Kelvin.
    pub temperature: f64,
    /// `ΔE`, electronic, in Hartree.
    pub energy: AnswerValue,
    /// `ΔH°`, in Hartree.
    pub enthalpy: AnswerValue,
    /// `ΔG°`, in Hartree.
    pub free_energy: AnswerValue,
    /// `K`, dimensionless.
    pub constant: AnswerValue,
    /// The weakest confidence basis among the inputs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<ConfidenceBasis>,
    /// Every error source's share of the interval of `ΔG°`, largest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contributions: Vec<AnswerContribution>,
    /// Known contributions nobody estimated: non-empty means no interval.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted: Vec<String>,
    /// The verdict on the reaction's `target`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<AnswerTarget>,
}

/// One reaction's answers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NetworkReactionResult {
    /// Its name.
    pub name: String,
    /// The reaction as written: `A + B -> C`.
    pub equation: String,
    /// Net coefficient of every species: negative for a reactant.
    pub stoichiometry: BTreeMap<String, i32>,
    /// Its thermodynamics. Absent when a step it reads failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermodynamics: Option<ReactionThermodynamics>,
    /// Its rate, when it names a saddle and the steps it reads succeeded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate: Option<ReactionRate>,
    /// The steps whose failure left an answer out.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocked_by: Vec<String>,
}

/// The closure of one thermodynamic cycle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NetworkCycleResult {
    /// Its name.
    pub name: String,
    /// Its legs, as declared.
    pub reactions: Vec<String>,
    /// The net coefficient of every species the legs do not cancel; empty for
    /// a cycle that is closed species by species.
    pub net: BTreeMap<String, i32>,
    /// `Σ ΔE` around the cycle, in Hartree.
    pub energy: AnswerValue,
    /// `Σ ΔH°`, in Hartree.
    pub enthalpy: AnswerValue,
    /// `Σ ΔG°`, in Hartree, with every error source entered once under its
    /// identity: what the legs share cancels.
    pub free_energy: AnswerValue,
    /// `Σ ΔG°` with every leg's interval taken as an independent quantity:
    /// what the interval would be were nothing shared between reactions.
    pub independent: AnswerValue,
    /// Whether zero lies within the interval of `free_energy`.
    pub closes: bool,
    /// The steps whose failure left the cycle unevaluated.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocked_by: Vec<String>,
}

/// One point of a mechanism's free-energy profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ProfilePoint {
    /// The state (`A + B`) or the saddle species.
    pub label: String,
    /// `state` or `saddle`.
    pub kind: String,
    /// The elementary step a saddle belongs to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reaction: Option<String>,
    /// Free energy relative to the first state, in Hartree, with the
    /// interval of that difference.
    pub free_energy: AnswerValue,
}

/// A saddle and the state it is measured from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EnergySpan {
    /// The elementary step whose saddle it is.
    pub reaction: String,
    /// The saddle species.
    pub saddle: String,
    /// The state it is measured from.
    pub resting_state: String,
    /// `G(saddle) − G(resting state)`, in Hartree, with its interval.
    pub span: AnswerValue,
}

/// The rate-limiting step of a linear mechanism.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct RateLimiting {
    /// The largest span: the rate-limiting saddle and its resting state.
    pub limiting: EnergySpan,
    /// The second largest span over a different saddle, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runner_up: Option<EnergySpan>,
    /// The difference of the two spans, in Hartree, with the interval the
    /// shared error sources give it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub margin: Option<AnswerValue>,
    /// Whether that interval excludes zero: whether the error budget is
    /// tight enough to say which step limits the rate. True for a mechanism
    /// of one step.
    pub decided: bool,
    /// The definition used, in words.
    pub rule: String,
}

/// One mechanism's report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NetworkMechanismResult {
    /// Its name.
    pub name: String,
    /// Its elementary steps, in order.
    pub steps: Vec<String>,
    /// The free-energy profile: states and saddles in order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub profile: Vec<ProfilePoint>,
    /// The elementary step with the smallest forward rate constant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slowest_step: Option<String>,
    /// The rate-limiting step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_limiting: Option<RateLimiting>,
    /// The steps whose failure left the mechanism unevaluated.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocked_by: Vec<String>,
}

/// One target the present budget does not meet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct UnmetTarget {
    /// The reaction.
    pub reaction: String,
    /// The quantity the target is on: `K` or `k`.
    pub quantity: String,
    /// The target as the network spelled it.
    pub requested: String,
    /// The tolerance on the governing free-energy difference, in Hartree.
    pub tolerance: f64,
    /// The budget's half-width on that energy, in Hartree; absent for an
    /// incomplete budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub achieved: Option<f64>,
    /// The source to improve first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// The species that carry it.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub species: Vec<String>,
    /// Its present reach, in Hartree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current: Option<f64>,
    /// The reach it must come down to with every other source unchanged, in
    /// Hartree; absent when removing it would still not meet the target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required: Option<f64>,
    /// What to do, in words.
    pub action: String,
}

/// The contract applied to the network: whether every target is met, and
/// what must improve where one is not.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NetworkVerdict {
    /// Targets the network carried.
    pub targets: usize,
    /// Whether every one is met. False when an answer a target is on was
    /// not computed.
    pub met: bool,
    /// The targets not met, in reaction order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unmet: Vec<UnmetTarget>,
    /// The first unmet target's action.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_action: Option<String>,
}

/// A network's answers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NetworkResult {
    /// The rule that combined distinct error sources.
    pub combination: Combination,
    /// Which error terms were treated as one source, and why.
    pub sharing: NetworkSharing,
    /// The species.
    pub species: Vec<NetworkSpeciesResult>,
    /// The reactions.
    pub reactions: Vec<NetworkReactionResult>,
    /// The cycles.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cycles: Vec<NetworkCycleResult>,
    /// The mechanisms.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mechanisms: Vec<NetworkMechanismResult>,
    /// The contract's verdict.
    pub verdict: NetworkVerdict,
    /// What climbing the accuracy contract did, when the network asked for
    /// it. Everything above is then the network evaluated after the climb.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub climb: Option<NetworkClimb>,
}

/// One target of a network as a climb of the accuracy contract saw it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NetworkClimbReaction {
    /// The reaction.
    pub reaction: String,
    /// The quantity the target is on: `K` or `k`.
    pub quantity: String,
    /// The target as the network spelled it.
    pub requested: String,
    /// The coefficient of each species in the governing free energy: the
    /// net stoichiometry for `K`; the saddle and the reactants for `k`.
    pub coefficients: BTreeMap<String, i32>,
    /// The tolerance on the governing free energy, in Hartree, which under
    /// the one-level rule is not divided between the species; absent when
    /// the target has no tolerance because its answer was not computed.
    /// (Until 2026-11-29 this was each species' share, `T / Σ|ν|`.)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub species_tolerance: Option<f64>,
    /// The one level its species were re-run at, with every target it
    /// shares species with; absent for a target that was not climbed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<String>,
    /// The contract's verdict on the first pass; absent when the answer was
    /// not computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<ContractCheck>,
    /// Whether its species were re-run for it.
    pub climbed: bool,
    /// The verdict after the climb, for a target that was climbed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub after: Option<ContractCheck>,
    /// Why it was not climbed: met already, its answer not computed, no
    /// level that holds it, or a species refused, by name. Its first-pass
    /// verdict then stands. On a climbed target: why it is still not met —
    /// the runs' own terms, with the margin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// A network's climb of the accuracy contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct NetworkClimb {
    /// The rule the climb follows, and why: one level for every species of
    /// a target and of the targets it shares species with, the level's claim
    /// taken once.
    pub rule: String,
    /// The network's verdict on the first pass, before anything was re-run.
    pub before: NetworkVerdict,
    /// Every target, in reaction order.
    pub reactions: Vec<NetworkClimbReaction>,
    /// Every species re-run or refused, by name.
    pub species: Vec<ClimbedSpecies>,
    /// The steps the climb took: the single points and the answer steps
    /// evaluated again over them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<StepRecord>,
}

impl NetworkResult {
    /// The rate-limiting step of a declared mechanism.
    #[must_use]
    pub fn rate_limiting(&self, mechanism: &str) -> Option<&RateLimiting> {
        self.mechanisms
            .iter()
            .find(|found| found.name == mechanism)
            .and_then(|found| found.rate_limiting.as_ref())
    }

    /// One reaction's answers.
    #[must_use]
    pub fn reaction(&self, name: &str) -> Option<&NetworkReactionResult> {
        self.reactions.iter().find(|found| found.name == name)
    }

    /// One cycle's closure.
    #[must_use]
    pub fn cycle(&self, name: &str) -> Option<&NetworkCycleResult> {
        self.cycles.iter().find(|found| found.name == name)
    }
}

/// One stationary point of the barrier workflow.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct StationaryPoint {
    /// `reactant`, `saddle` or `product`.
    pub role: String,
    /// The step that converged its structure.
    pub optimization_step: String,
    /// The step that computed its frequencies.
    pub frequencies_step: String,
    /// Total energy at the geometry level, in Hartree.
    pub energy: f64,
    /// Imaginary modes of its Hessian.
    pub imaginary_modes: usize,
    /// Element symbols, in input order.
    pub symbols: Vec<String>,
    /// Converged coordinates, in Bohr.
    pub geometry: Vec<[f64; 3]>,
}

/// One relaxed end of the reaction path, and the minimum it reached.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PathEnd {
    /// `forward` or `reverse`.
    pub direction: String,
    /// The step that relaxed the path's end.
    pub step: String,
    /// Energy of the relaxed end, in Hartree.
    pub energy: f64,
    /// Largest difference of any interatomic distance from the optimised
    /// reactant's, in Bohr.
    pub deviation_from_reactant: f64,
    /// The same, from the optimised product's.
    pub deviation_from_product: f64,
    /// The minimum it is within tolerance of: `reactant`, `product`, both
    /// (`reactant, product`, for a degenerate rearrangement) or neither.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matches: Option<String>,
}

/// Whether the saddle connects the two minima.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct PathConnection {
    /// The reaction-path step.
    pub step: String,
    /// The tolerance, in Bohr.
    pub tolerance: f64,
    /// Whether the path's two ends differ, as the path job itself reports.
    pub ends_differ: bool,
    /// The two relaxed ends.
    pub ends: Vec<PathEnd>,
    /// Whether one end relaxes to the reactant and the other to the product.
    pub connects: bool,
    /// The verdict, in words.
    pub statement: String,
}

/// A barrier and a reaction energy at one classical level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ClassicalProfile {
    /// The level's name: `geometry` for the level of the geometry steps, or
    /// a single point's name.
    pub name: String,
    /// The level, as the results state it.
    pub level: String,
    /// The steps the three energies were read from: reactant, saddle,
    /// product.
    pub steps: Vec<String>,
    /// `E(saddle) − E(reactant)`, electronic, in Hartree.
    pub forward_barrier: AnswerValue,
    /// `E(saddle) − E(product)`, in Hartree.
    pub reverse_barrier: AnswerValue,
    /// `E(product) − E(reactant)`, in Hartree.
    pub reaction_energy: AnswerValue,
}

/// One block encoding's cost at one stationary point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct EncodingTotals {
    /// The encoding.
    pub encoding: String,
    /// Toffoli gates of the whole phase estimation.
    pub toffolis: u64,
    /// Logical qubits.
    pub logical_qubits: u64,
    /// Physical qubits under the default device.
    pub physical_qubits: u64,
    /// Runtime under the default device, in seconds.
    pub seconds: f64,
}

/// The quantum single point estimated at one stationary point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct QuantumPoint {
    /// `reactant`, `saddle` or `product`.
    pub role: String,
    /// The resource step.
    pub step: String,
    /// Its run id.
    pub run_id: String,
    /// Active electrons.
    pub electrons: usize,
    /// Active orbitals.
    pub orbitals: usize,
    /// The selection rule.
    pub selection: String,
    /// Qubits holding the electronic state.
    pub system_qubits: u64,
    /// One-norm of the Hamiltonian, in Hartree.
    pub lambda: f64,
    /// Target phase-estimation precision, in Hartree.
    pub precision: f64,
    /// Walk-operator applications of the phase estimation.
    pub queries: f64,
    /// Physical data qubits under the default device.
    pub physical_qubits: u64,
    /// Runtime under the default device, in seconds.
    pub seconds: f64,
    /// Each block encoding's totals, when the job carried a factorization.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub encodings: Vec<EncodingTotals>,
    /// The estimated error terms of its budget, in Hartree.
    pub terms: Vec<ErrorTerm>,
    /// What its budget leaves out.
    pub omitted: Vec<String>,
    /// The quantum-force cost at this structure, when it was asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force_cost: Option<ForceCostInfo>,
}

/// The overlap of the active subspaces at two structures.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct SubspaceOverlap {
    /// The first structure's role.
    pub from: String,
    /// The second structure's role.
    pub to: String,
    /// The singular values of the overlap matrix between the two sets of
    /// active orbitals, largest first; each lies in `[0, 1]`.
    pub singular_values: Vec<f64>,
    /// The smallest of them.
    pub smallest: f64,
    /// Whether it reaches the threshold.
    pub corresponds: bool,
}

/// Whether the three estimates are over one active space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct ActiveConsistency {
    /// Active electrons, at all three.
    pub electrons: usize,
    /// Active orbitals, at all three.
    pub orbitals: usize,
    /// The selection rule, at all three.
    pub selection: String,
    /// The threshold on the smallest singular value.
    pub threshold: f64,
    /// Reactant against saddle, saddle against product.
    pub overlaps: Vec<SubspaceOverlap>,
    /// Whether both pairs reach the threshold.
    pub corresponds: bool,
    /// How the overlap is defined, in words.
    pub rule: String,
}

/// One error source of a quantum energy difference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BarrierTerm {
    /// The source's identity.
    pub id: String,
    /// Which approximation it accounts for.
    pub kind: TermKind,
    /// How much to trust it.
    pub basis: ConfidenceBasis,
    /// `shared` when the two structures' terms entered as one source, or
    /// `independent`.
    pub sharing: String,
    /// The evidence for that treatment.
    pub evidence: String,
    /// Signed deviation of the difference with the source at its upper
    /// extreme, in Hartree.
    pub at_upper: f64,
    /// The same at its lower extreme.
    pub at_lower: f64,
}

/// The one budget of a quantum energy difference.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BarrierBudget {
    /// Every estimated source, with how it was entered.
    pub terms: Vec<BarrierTerm>,
    /// Lower deviation of the difference over the estimated sources under
    /// the stated sharing, in Hartree.
    pub minus: f64,
    /// Upper deviation, likewise.
    pub plus: f64,
    /// Lower deviation with every source entered as independent: the
    /// conservative combination.
    pub uncorrelated_minus: f64,
    /// Upper deviation, likewise.
    pub uncorrelated_plus: f64,
    /// The rule that combined distinct sources.
    pub combination: Combination,
    /// The weakest confidence basis among the estimated sources.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<ConfidenceBasis>,
    /// Contributions nobody estimated, at either structure. Non-empty means
    /// `minus` and `plus` are the reach of the estimated sources only, not
    /// an interval on the difference.
    pub omitted: Vec<String>,
    /// Whether nothing is omitted.
    pub complete: bool,
    /// What the numbers are, in words.
    pub statement: String,
}

/// The resources of the estimations one energy difference requires.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct DifferenceResources {
    /// How many phase estimations: one per structure.
    pub estimations: usize,
    /// The larger register of them: the runs are sequential on one device.
    pub system_qubits: u64,
    /// The larger physical-qubit count.
    pub physical_qubits: u64,
    /// The sum of the walk-operator applications.
    pub queries: f64,
    /// The sum of the runtimes, in seconds.
    pub seconds: f64,
    /// Per encoding, the sum of the Toffoli counts.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub toffolis: BTreeMap<String, u64>,
    /// How the totals were formed, in words.
    pub rule: String,
}

/// One quantum energy difference between two stationary points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct QuantumDifference {
    /// `forward_barrier`, `reverse_barrier` or `reaction_energy`.
    pub label: String,
    /// The structure whose energy is taken positive.
    pub upper: String,
    /// The structure whose energy is subtracted.
    pub lower: String,
    /// Its budget.
    pub budget: BarrierBudget,
    /// The estimations it requires.
    pub resources: DifferenceResources,
}

/// The reaction-level quantum estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct QuantumBarrier {
    /// Whether the three estimates are over one active space.
    pub active_space: ActiveConsistency,
    /// The basis the three Hamiltonians are built in.
    pub basis: String,
    /// The factorization threshold of all three, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cholesky_threshold: Option<f64>,
    /// The three estimates.
    pub points: Vec<QuantumPoint>,
    /// The differences, each with one budget.
    pub differences: Vec<QuantumDifference>,
    /// All three estimations together.
    pub profile_resources: DifferenceResources,
}

/// The barrier workflow's report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct BarrierResult {
    /// The workflow: `barrier`.
    pub workflow: String,
    /// The three stationary points. Empty when a geometry step failed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub points: Vec<StationaryPoint>,
    /// Whether the saddle connects the two minima.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub connection: Option<PathConnection>,
    /// The classical barrier at the geometry level and at every single
    /// point. Empty unless the saddle connects.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub classical: Vec<ClassicalProfile>,
    /// The name of the reaction in the result's network that carries the
    /// free energies and the rate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reaction: Option<String>,
    /// The quantum estimate, when it was asked for and the saddle connects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantum: Option<QuantumBarrier>,
    /// Why the quantum estimate is not reported when it was asked for and
    /// the classical barrier is: a resource step that failed, or active
    /// spaces of different sizes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantum_withheld: Option<String>,
    /// Why the barrier is not reported, when it is not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub withheld: Option<String>,
}

/// One electronic state of the vibronic workflow, at its minimum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct VibronicStatePoint {
    /// `initial` or `final`.
    pub role: String,
    /// Total charge.
    pub charge: i32,
    /// Spin multiplicity.
    pub mult: u32,
    /// The step that converged its structure.
    pub optimization_step: String,
    /// The step that computed its frequencies.
    pub frequencies_step: String,
    /// The frequency step's run id.
    pub run_id: String,
    /// The level, as the frequency step's result states it.
    pub level: String,
    /// Total electronic energy at the minimum, in Hartree.
    pub energy: f64,
    /// Harmonic zero-point energy, in Hartree.
    pub zero_point_energy: f64,
    /// Imaginary modes of its Hessian.
    pub imaginary_modes: usize,
    /// Harmonic wavenumbers, in cm⁻¹, ascending; imaginary ones negative.
    pub wavenumbers: Vec<f64>,
    /// Element symbols, in input order.
    pub symbols: Vec<String>,
    /// The structure the frequencies were taken at, in Bohr.
    pub geometry: Vec<[f64; 3]>,
}

/// The 0–0 transition energy, adiabatic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct VibronicOrigin {
    /// `E(final) − E(initial)` at the two minima, electronic, in Hartree.
    pub electronic: f64,
    /// The same in eV.
    pub electronic_ev: f64,
    /// `ZPE(final) − ZPE(initial)`, harmonic, in Hartree.
    pub zero_point_change: f64,
    /// The 0–0 line: the electronic difference plus the zero-point change,
    /// in Hartree.
    pub zero_zero: f64,
    /// The same in eV.
    pub zero_zero_ev: f64,
    /// The same in cm⁻¹.
    pub zero_zero_cm1: f64,
}

/// One line of the Franck–Condon progression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct VibronicLine {
    /// Quanta in each final-state mode, modes in ascending wavenumber.
    pub quanta: Vec<usize>,
    /// The Franck–Condon factor `|⟨v′|0⟩|²`.
    pub factor: f64,
    /// Energy above the 0–0 line, `Σ v′ᵢ ω′ᵢ`, in cm⁻¹.
    pub offset_cm1: f64,
    /// Transition energy from the initial vibrationless level, in eV: the
    /// 0–0 line plus the offset.
    pub position_ev: f64,
}

/// A broadened envelope over the stick spectrum: presentation, not a
/// computed line shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct VibronicEnvelope {
    /// `gaussian`.
    pub shape: String,
    /// Full width at half maximum, in cm⁻¹, as requested.
    pub fwhm_cm1: f64,
    /// First grid point, in cm⁻¹ above the 0–0 line.
    pub start_cm1: f64,
    /// Grid spacing, in cm⁻¹.
    pub step_cm1: f64,
    /// The envelope at each grid point, in cm (per cm⁻¹): each line a
    /// unit-area Gaussian times its factor.
    pub intensity: Vec<f64>,
    /// What it is, in words.
    pub label: String,
}

/// The Duschinsky relation between two states and what follows from it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct VibronicAnalysis {
    /// Vibrational modes of each state.
    pub modes: usize,
    /// `J = L′ᵀL`: rows are final-state modes, columns initial-state modes.
    pub rotation: Vec<Vec<f64>>,
    /// `K` in `√mₑ·bohr`, one entry per final-state mode.
    pub displacement: Vec<f64>,
    /// `d = Γ′^{1/2} K`, dimensionless, per final-state mode.
    pub dimensionless_displacement: Vec<f64>,
    /// Huang–Rhys factor `S = d²/2` of each final-state mode.
    pub huang_rhys: Vec<f64>,
    /// The final surface's energy at the initial geometry above its own
    /// minimum, harmonic, in cm⁻¹.
    pub reorganisation_final_cm1: f64,
    /// The initial surface's energy at the final geometry above its own
    /// minimum, harmonic, in cm⁻¹.
    pub reorganisation_initial_cm1: f64,
    /// `max |JJᵀ − 1|` and `max |JᵀJ − 1|`, whichever is larger.
    pub orthogonality_defect: f64,
    /// The ceiling it was held to.
    pub max_orthogonality_defect: f64,
    /// The Eckart condition's residual after alignment, in `mₑ·bohr²`.
    pub eckart_residual: f64,
    /// The geometry change outside the final state's vibrational space, in
    /// `√mₑ·bohr`.
    pub unprojected_displacement: f64,
    /// The proper rotation applied to the final state's frame.
    pub frame_rotation: [[f64; 3]; 3],
    /// The 0–0 energy.
    pub origin: VibronicOrigin,
    /// The ceiling on total quanta of a final level.
    pub max_quanta: usize,
    /// `⟨0′|0⟩`, positive.
    pub overlap_00: f64,
    /// Sum of the factors listed: the fraction of the band the ceiling holds.
    pub captured: f64,
    /// Every final level with at most `max_quanta` quanta, by ascending
    /// total and then lexicographically.
    pub progression: Vec<VibronicLine>,
    /// The broadened envelope, when one was asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub envelope: Option<VibronicEnvelope>,
    /// What the profile leaves out.
    pub omitted: Vec<String>,
}

/// The vibronic workflow's report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "json-schema", derive(schemars::JsonSchema))]
pub struct VibronicResult {
    /// The workflow: `duschinsky`.
    pub workflow: String,
    /// The two states, initial first. Empty when a step failed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub states: Vec<VibronicStatePoint>,
    /// The relation, when both states were found and it was not refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub analysis: Option<VibronicAnalysis>,
    /// Why there is no relation, when there is none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub withheld: Option<String>,
    /// The refusal behind `withheld`, when the analysis refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refusal: Option<QError>,
    /// The orthogonality defect of a relation refused for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refused_defect: Option<f64>,
    /// Warnings on the analysis.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<crate::error::Warning>,
    /// The way through each warning and refusal that has one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remediations: Vec<crate::schema::remediation::Remediation>,
    /// The profile by Gaussian boson sampling, when `vibronic.quantum`
    /// asked for it and the relation was found (research track).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantum: Option<Box<super::quantum_solvers::VibronicQuantum>>,
}
