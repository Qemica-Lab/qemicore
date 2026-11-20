//! Held-out error models keyed by a class that is decided before a run.
//!
//! # What a class is here
//!
//! One rule, [`RULE`]: an observation is **closed-shell** when the species it
//! is about (its *substrate*) has spin multiplicity one, and **open-shell**
//! otherwise. Multiplicity is part of a job's specification, so a job's class
//! is known before anything is computed and nothing about a result can move it.
//! No chemistry is inferred: a singlet with strong static correlation is
//! closed-shell under this rule, and that is a limit of the rule, not a
//! finding about the molecule.
//!
//! # What is held out
//!
//! Each class gets its own [`split`](super::split) artifact over **only its
//! own observations**, and so does the pooled population. Inside an artifact
//! the bias is the median of the training part, the half-width is an order
//! statistic of the calibration part, and the validation part touches neither:
//! it is only assessed. The partition is predeclared ([`PARTITION`]) and is a
//! function of the substrates' formulas alone, never of a residual: the
//! distinct formulas of a class are sorted bytewise and dealt in turn, one to
//! training, three to calibration, one to validation. Isomers share a formula,
//! so they share a part, and one score is taken per formula
//! ([`Unit::Group`]).
//!
//! # What is not claimed
//!
//! The split-conformal bound is marginal over exchangeable formula groups of
//! the benchmark. Nothing here shows that a new molecule is exchangeable with
//! them, that the benchmark's reference is the truth, or that a class label
//! transfers a width to a job: `coverage_verified` is false in every bundle
//! and a bundle that says otherwise is refused. Dependence that crosses
//! groups (one species entering many reactions) is not addressed. Looking at
//! a benchmark by class at all is a choice made after seeing that its spread
//! differs by class; the rule is the one a specification can decide, which is
//! why it was chosen, and the bundle's note says so.
//!
//! # A class too small for its coverage
//!
//! A class whose calibration groups cannot support the requested coverage at
//! the estimator's exact rank gets **no model** and is recorded as
//! unsupported with the reason. [`ClassBundle::adopt`] then answers with the
//! pooled model and says that it did; when the pooled population cannot
//! support the coverage either, it refuses. A width is never invented for a
//! class and never borrowed without the record saying whose it is.
//!
//! # Replay
//!
//! A bundle carries labels, partitions and summaries, not residuals: those
//! stay in the calibration files they were measured into. [`ClassBundle::from_json`]
//! is given those files, rebuilds every class model from them and refuses a
//! bundle whose recorded evidence is not what the rebuild produces: a changed
//! residual, a moved observation, a flipped label, a missing class.
//! [`ClassBundle::hold_to_population`] holds the recorded multiplicities and
//! formulas to the benchmark set itself, for callers that have it in hand.
//!
//! # More than one rule
//!
//! Everything above except the first section is the same for any rule that
//! labels observations, so it is written once, over [`Rule`]: the partition,
//! the per-population sub-calibration, the unsupported record, the fallback
//! and the replay belong to [`Bundle`], and a rule supplies its populations,
//! its members and the check that a recorded label is its own.
//! [`ClassBundle`] is the bundle under [`SubstrateMultiplicity`], and its
//! serialized form and hashes are what they were before the machinery was
//! generic. [`reference_class`](crate::reference_class) is a second rule,
//! decided from a run's diagnostics instead of its specification.

use std::collections::{BTreeMap, BTreeSet};

use qemicore_common::{QError, Result, ctx::Ctx, hash::content_hash};
use qemicore_tensor::workspace::Reservation;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::DeserializeOwned};

use super::split::{Artifact, Model, PLAN_SCHEMA, Plan, Unit};
use crate::{
    Calibration, ErrorModel,
    conformal::minimum_sample,
    estimator::{
        self, ErrorEstimator, GroupSplitEstimator, RecordedEstimate, ResidualUnits, group,
    },
};

/// Bundle schema.
pub const SCHEMA: &str = "class-calibration/1";
/// The class rule: closed-shell exactly when the substrate's multiplicity is
/// one. Its version moves whenever what decides a label does.
pub const RULE: &str = "substrate-multiplicity/1";
/// The partition rule: a class's distinct substrate formulas, sorted
/// bytewise, are dealt in turn to training, calibration, calibration,
/// calibration and validation.
pub const PARTITION: &str = "formula-round-robin-1-3-1/1";
/// Largest bundle text the reader accepts.
pub const MAX_JSON_BYTES: usize = 8 << 20;
const MAX_QUANTITIES: usize = 16;
const MAX_MEMBERS: usize = 65_536;
const MAX_TEXT: usize = 1024;
/// Length of the partition's cycle and the slots that are not calibration.
const CYCLE: usize = 5;
const TRAINING_SLOT: usize = 0;
const VALIDATION_SLOT: usize = 4;

/// What the bundle machinery reads of one member, whatever its rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Key<'a> {
    /// The observation's name in its source calibration.
    pub observation: &'a str,
    /// The species the observation is about.
    pub substrate: &'a str,
    /// The substrate's formula: the partition's dependency group.
    pub formula: &'a str,
}

/// A rule that labels observations, as [`Bundle`] needs it.
///
/// A rule owns what a label *is*: the populations, what a member records and
/// whether a recorded label is the rule's own. It owns nothing of how a
/// population is partitioned, fitted, recorded or replayed.
pub trait Rule: Clone + std::fmt::Debug + PartialEq + Sized {
    /// A population a model is fitted on, the pooled one among them.
    type Class: Copy + Ord + std::fmt::Debug + Serialize + DeserializeOwned + 'static;
    /// One observation and what its label was decided from.
    type Member: Clone + std::fmt::Debug + PartialEq + Serialize + DeserializeOwned;
    /// What a bundle records of the rule beyond its name, when a label is
    /// decided from more than its member holds. [`NoEvidence`] for a rule
    /// that records nothing.
    type Evidence: Clone + std::fmt::Debug + PartialEq + Serialize + DeserializeOwned;

    /// Bundle schema under this rule.
    const SCHEMA: &'static str;
    /// The rule's versioned name.
    const RULE: &'static str;
    /// The field a refusal names.
    const FIELD: &'static str;
    /// What a bundle under this rule is called in a refusal.
    const KIND: &'static str;
    /// Every population a bundle holds, in its recorded order.
    const CLASSES: &'static [Self::Class];
    /// The population the rule is not applied to.
    const POOLED: Self::Class;
    /// What the pooled model is over, to complete "the pooled model ...".
    const POOLED_OVER: &'static str;
    /// What a substrate declared two ways disagrees in, to complete "is
    /// recorded with ...".
    const DECLARED_TWICE: &'static str;

    /// The population in a sentence.
    fn label(class: Self::Class) -> &'static str;
    /// The population as an estimator request names it. Part of each model's
    /// identity, so whatever a label depends on belongs in it.
    ///
    /// # Errors
    /// A rule whose record cannot be identified.
    fn system_class(&self, class: Self::Class) -> Result<String>;
    /// What the machinery reads of a member.
    fn key(member: &Self::Member) -> Key<'_>;
    /// Whether a member belongs to a population.
    fn admits(class: Self::Class, member: &Self::Member) -> bool;
    /// Whether two members about one substrate declare it the same way.
    fn same_declaration(a: &Self::Member, b: &Self::Member) -> bool;
    /// Whether a member's recorded label is the rule's.
    ///
    /// # Errors
    /// What is wrong with it, to follow the file's name in a refusal.
    fn check_label(&self, member: &Self::Member) -> std::result::Result<(), String>;
    /// What a bundle records of the rule.
    fn evidence(&self) -> Option<Self::Evidence>;
    /// The rule a bundle recorded.
    ///
    /// # Errors
    /// Evidence that is missing, unexpected or not the rule's own.
    fn restore(evidence: Option<Self::Evidence>) -> Result<Self>;
    /// Bytes the rule's own record retains, validated.
    ///
    /// # Errors
    /// A record outside the rule's bounds.
    fn retained_bytes(&self) -> Result<u64>;
}

/// The evidence of a rule that records none. Uninhabited: a bundle under such
/// a rule that carries the key, even as `null`, is refused when parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoEvidence {}

impl Serialize for NoEvidence {
    fn serialize<S: Serializer>(&self, _: S) -> std::result::Result<S::Ok, S::Error> {
        match *self {}
    }
}

impl<'de> Deserialize<'de> for NoEvidence {
    fn deserialize<D: Deserializer<'de>>(_: D) -> std::result::Result<Self, D::Error> {
        Err(serde::de::Error::custom(
            "this rule records no evidence beside its members",
        ))
    }
}

/// A recorded key holds a value: `null` is not the key left out.
fn present<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> std::result::Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

/// [`RULE`]: the class is the substrate's multiplicity and nothing else.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SubstrateMultiplicity;

impl Rule for SubstrateMultiplicity {
    type Class = Class;
    type Member = Member;
    type Evidence = NoEvidence;

    const SCHEMA: &'static str = SCHEMA;
    const RULE: &'static str = RULE;
    const FIELD: &'static str = "class_calibration";
    const KIND: &'static str = "class bundle";
    const CLASSES: &'static [Class] = &Class::ALL;
    const POOLED: Class = Class::Pooled;
    const POOLED_OVER: &'static str = "over every multiplicity";
    const DECLARED_TWICE: &'static str = "two multiplicities or formulas";

    fn label(class: Class) -> &'static str {
        class.label()
    }

    fn system_class(&self, class: Class) -> Result<String> {
        Ok(class.system_class().to_owned())
    }

    fn key(member: &Member) -> Key<'_> {
        Key {
            observation: &member.observation,
            substrate: &member.substrate,
            formula: &member.formula,
        }
    }

    fn admits(class: Class, member: &Member) -> bool {
        class.admits(member.multiplicity)
    }

    fn same_declaration(a: &Member, b: &Member) -> bool {
        a.multiplicity == b.multiplicity && a.formula == b.formula
    }

    fn check_label(&self, member: &Member) -> std::result::Result<(), String> {
        if Class::of_multiplicity(member.multiplicity) == Some(member.class) {
            return Ok(());
        }
        Err(format!(
            "{:?} is labelled {} and its substrate {:?} has multiplicity {}; the label is not \
             {RULE}'s",
            member.observation,
            member.class.label(),
            member.substrate,
            member.multiplicity
        ))
    }

    fn evidence(&self) -> Option<NoEvidence> {
        None
    }

    fn restore(evidence: Option<NoEvidence>) -> Result<Self> {
        match evidence {
            None => Ok(Self),
            Some(never) => match never {},
        }
    }

    fn retained_bytes(&self) -> Result<u64> {
        Ok(0)
    }
}

/// A population a model is fitted on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Class {
    /// Substrates of multiplicity one.
    ClosedShell,
    /// Substrates of any higher multiplicity.
    OpenShell,
    /// Every substrate: the rule not applied.
    Pooled,
}

impl Class {
    /// Every population a bundle holds, in its recorded order.
    pub const ALL: [Self; 3] = [Self::ClosedShell, Self::OpenShell, Self::Pooled];

    /// [`RULE`]: the label of a substrate with this multiplicity. `None` for
    /// zero, which is not a multiplicity. Never [`Class::Pooled`].
    #[must_use]
    pub const fn of_multiplicity(multiplicity: u32) -> Option<Self> {
        match multiplicity {
            0 => None,
            1 => Some(Self::ClosedShell),
            _ => Some(Self::OpenShell),
        }
    }

    /// Whether a substrate of this multiplicity belongs to this population.
    #[must_use]
    pub const fn admits(self, multiplicity: u32) -> bool {
        match self {
            Self::ClosedShell => multiplicity == 1,
            Self::OpenShell => multiplicity > 1,
            Self::Pooled => multiplicity > 0,
        }
    }

    /// The class in a sentence.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ClosedShell => "closed-shell",
            Self::OpenShell => "open-shell",
            Self::Pooled => "pooled",
        }
    }

    /// The population as an estimator request names it.
    #[must_use]
    pub const fn system_class(self) -> &'static str {
        match self {
            Self::ClosedShell => "closed-shell substrates (substrate-multiplicity/1)",
            Self::OpenShell => "open-shell substrates (substrate-multiplicity/1)",
            Self::Pooled => "substrates of every multiplicity, pooled",
        }
    }
}

/// One observation and what its label was decided from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Member {
    /// The observation's name in its source calibration.
    pub observation: String,
    /// The species the observation is about. The observation names it as one
    /// of its space-separated words, which is checked and is only that.
    pub substrate: String,
    /// The substrate's spin multiplicity, as its benchmark set declares it.
    pub multiplicity: u32,
    /// The substrate's formula: the partition's dependency group.
    pub formula: String,
    /// The label [`RULE`] gives that multiplicity. Recorded so the file can be
    /// read; recomputed and held to the rule whenever it is loaded.
    pub class: Class,
}

impl Member {
    /// A member with the label [`RULE`] gives its multiplicity.
    ///
    /// # Errors
    /// A multiplicity of zero.
    pub fn new(
        observation: &str,
        substrate: &str,
        multiplicity: u32,
        formula: &str,
    ) -> Result<Self> {
        let class = Class::of_multiplicity(multiplicity).ok_or_else(|| {
            invalid::<SubstrateMultiplicity>(format!(
                "{substrate:?} has multiplicity 0, which is not a multiplicity"
            ))
        })?;
        Ok(Self {
            observation: observation.to_owned(),
            substrate: substrate.to_owned(),
            multiplicity,
            formula: formula.to_owned(),
            class,
        })
    }
}

/// A benchmark species as [`ClassBundle::hold_to_population`] compares it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Species {
    /// Spin multiplicity declared by the set.
    pub multiplicity: u32,
    /// Formula derived from the set's geometry.
    pub formula: String,
}

/// Where a bundle's labels came from. Declarations: this module compares
/// them on replay and interprets none of them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Provenance {
    /// Name of the benchmark set the substrates belong to.
    pub population: String,
    /// The set's file.
    pub population_file: String,
    /// BLAKE3 of that file's bytes when the labels were derived.
    pub population_blake3: String,
    /// The command that writes the bundle.
    pub command: String,
    /// What the bundle is and is not, for a reader who has only the file.
    pub note: String,
}

/// One quantity's residuals and the label of each. `M` is the rule's member.
#[derive(Debug)]
pub struct Input<'a, M = Member> {
    /// The measured residuals: one model, whose quantity keys the bundle.
    pub source: &'a Calibration,
    /// The file the residuals are vendored in; recorded as the dataset.
    pub source_file: &'a str,
    /// Unit of the residuals.
    pub units: ResidualUnits,
    /// One member per source observation, in the source's order.
    pub members: &'a [M],
}

/// Everything a bundle is built from.
#[derive(Debug)]
pub struct Request<'a, M = Member> {
    /// Nominal coverage of every model, as its exact binary value.
    pub coverage: f64,
    /// Where the labels came from.
    pub provenance: &'a Provenance,
    /// One input per quantity.
    pub inputs: &'a [Input<'a, M>],
}

// Both hold references only, so they copy whatever the member is; a derive
// would ask the member itself to be `Copy`.
impl<M> Clone for Input<'_, M> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<M> Copy for Input<'_, M> {}

impl<M> Clone for Request<'_, M> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<M> Copy for Request<'_, M> {}

/// One population's outcome for one quantity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum ClassRecord {
    /// A held-out model was fitted.
    Supported {
        /// Observations in the population.
        members: usize,
        /// Distinct substrate formulas among them.
        formula_groups: usize,
        /// The predeclared partition, complete.
        plan: Plan,
        /// Identity of the population's residuals and that partition.
        source_plan_hash: String,
        /// The fitted model and its untouched validation assessment.
        models: BTreeMap<String, Model>,
    },
    /// No model: the population cannot support the coverage.
    Unsupported {
        /// Observations in the population.
        members: usize,
        /// Distinct substrate formulas among them.
        formula_groups: usize,
        /// Formula groups the partition sends to calibration.
        calibration_groups: usize,
        /// Why there is no model.
        reason: String,
    },
}

/// One quantity of a bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound = "")]
pub struct Record<R: Rule = SubstrateMultiplicity> {
    /// The file the residuals are vendored in.
    pub source_file: String,
    /// Content identity of that calibration when the bundle was built.
    pub source_hash: String,
    /// `METHOD/BASIS` of the measured level.
    pub model: String,
    /// Unit of the residuals.
    pub units: ResidualUnits,
    /// Every source observation and its label, in the source's order.
    pub members: Vec<R::Member>,
    /// One outcome per population.
    pub classes: BTreeMap<R::Class, ClassRecord>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields, bound = "")]
struct Payload<R: Rule> {
    schema: String,
    coverage_verified: bool,
    engine: String,
    rule: String,
    partition: String,
    coverage: f64,
    provenance: Provenance,
    /// What the rule records beside its members. Never written for a rule
    /// that records nothing, so such a bundle serializes as it always did.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    evidence: Option<R::Evidence>,
    quantities: BTreeMap<String, Record<R>>,
}

/// Descriptive counts of the model an adoption used. Validation counts are
/// measurements on the benchmark, never coverage of a job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Evidence {
    /// Identity of the population's residuals and partition.
    pub source_plan_hash: String,
    /// Observations in the population.
    pub members: usize,
    /// Observations that fitted the bias.
    pub training: usize,
    /// Observations that sized the interval.
    pub calibration: usize,
    /// Formula groups among them: the sample that set the rank.
    pub calibration_groups: usize,
    /// Untouched validation observations.
    pub validation: usize,
    /// Validation observations inside the interval.
    pub covered: usize,
    /// Untouched validation formula groups.
    pub validation_groups: usize,
    /// Validation groups with every member inside the interval.
    pub covered_groups: usize,
}

/// The model [`Bundle::adopt`] answered with, and whose it is. `C` is the
/// rule's population.
#[derive(Debug, Clone, PartialEq)]
pub struct Adoption<C = Class> {
    /// The population asked for.
    pub requested: C,
    /// The population whose model this is.
    pub used: C,
    /// Why `used` is not `requested`, when it is not.
    pub fallback: Option<String>,
    /// The replayed estimate, through the recorded estimator boundary.
    pub estimate: RecordedEstimate,
    /// The model's counts.
    pub evidence: Evidence,
}

/// A validated bundle under one rule. Its artifacts stay funded by the
/// context that built them for as long as it lives.
#[derive(Debug)]
pub struct Bundle<R: Rule> {
    rule: R,
    payload: Payload<R>,
    artifacts: BTreeMap<(String, R::Class), Artifact>,
    _storage: Ctx,
}

/// The bundle under [`RULE`], the substrate's multiplicity.
pub type ClassBundle = Bundle<SubstrateMultiplicity>;

impl Bundle<SubstrateMultiplicity> {
    /// Fit every population of every quantity from explicit labels.
    ///
    /// # Errors
    /// As [`Bundle::build_under`], the label being [`RULE`]'s.
    pub fn build(ctx: &Ctx, request: &Request<'_>) -> Result<Self> {
        Self::build_under(ctx, SubstrateMultiplicity, request)
    }

    /// Hold every recorded substrate to the benchmark set: it must be a
    /// species of the set with the recorded multiplicity and formula.
    ///
    /// # Errors
    /// The first member that is not, by name.
    pub fn hold_to_population(&self, species: &BTreeMap<String, Species>) -> Result<()> {
        for (quantity, record) in &self.payload.quantities {
            for member in &record.members {
                let declared = species.get(&member.substrate).ok_or_else(|| {
                    invalid::<SubstrateMultiplicity>(format!(
                        "{quantity}: substrate {:?} of {:?} is not a species of {}",
                        member.substrate, member.observation, self.payload.provenance.population
                    ))
                })?;
                if declared.multiplicity != member.multiplicity
                    || declared.formula != member.formula
                {
                    return Err(invalid::<SubstrateMultiplicity>(format!(
                        "{quantity}: {:?} is recorded with multiplicity {} and formula {:?}, \
                         and {} declares {} and {:?}",
                        member.substrate,
                        member.multiplicity,
                        member.formula,
                        self.payload.provenance.population,
                        declared.multiplicity,
                        declared.formula
                    )));
                }
            }
        }
        Ok(())
    }
}

impl<R: Rule> Bundle<R> {
    /// Fit every population of every quantity from explicit labels under a
    /// rule.
    ///
    /// # Errors
    /// Refuses an impossible coverage, inputs that disagree on the engine or
    /// repeat a quantity, a source that is not one model, members that are not
    /// an exact in-order cover of the source, a label that is not the rule's,
    /// a substrate declared two ways, resource exhaustion and cancellation.
    /// A population too small for the coverage is not an error: it is
    /// recorded as [`ClassRecord::Unsupported`].
    pub fn build_under(ctx: &Ctx, rule: R, request: &Request<'_, R::Member>) -> Result<Self> {
        ctx.check_cancelled()?;
        let storage = ctx.reserve_memory(
            retained_bytes::<R>(ctx, request)?
                .saturating_add(rule.retained_bytes()?)
                .next_multiple_of(1 << 20),
        )?;
        let engine = request.inputs[0].source.engine.clone();
        let mut quantities = BTreeMap::new();
        let mut artifacts = BTreeMap::new();
        for input in request.inputs {
            if input.source.engine != engine {
                return Err(invalid::<R>(format!(
                    "{} was measured by engine {:?} and another input by {engine:?}",
                    input.source_file, input.source.engine
                )));
            }
            let (key, model) = single_model::<R>(input)?;
            if quantities.contains_key(&model.quantity) {
                return Err(invalid::<R>(format!(
                    "two inputs measure {:?}; a bundle holds one per quantity",
                    model.quantity
                )));
            }
            check_members(ctx, &rule, input)?;
            let mut classes = BTreeMap::new();
            for &class in R::CLASSES {
                let (record, artifact) = fit_class(ctx, &rule, request.coverage, input, class)?;
                if let Some(artifact) = artifact {
                    artifacts.insert((model.quantity.clone(), class), artifact);
                }
                classes.insert(class, record);
            }
            quantities.insert(
                model.quantity.clone(),
                Record {
                    source_file: input.source_file.to_owned(),
                    source_hash: source_hash(input.source)?,
                    model: key.clone(),
                    units: input.units,
                    members: input.members.to_vec(),
                    classes,
                },
            );
        }
        ctx.check_cancelled()?;
        Ok(Self {
            payload: Payload {
                schema: R::SCHEMA.into(),
                coverage_verified: false,
                engine,
                rule: R::RULE.into(),
                partition: PARTITION.into(),
                coverage: request.coverage,
                provenance: request.provenance.clone(),
                evidence: rule.evidence(),
                quantities,
            },
            rule,
            artifacts,
            _storage: storage,
        })
    }

    /// Parse a bundle and rebuild it from the calibration files it names,
    /// refusing recorded evidence the rebuild does not reproduce.
    ///
    /// `sources` pairs each file name with its parsed calibration. Labels are
    /// recomputed from what the bundle records they were decided from (for
    /// [`ClassBundle`] the recorded multiplicities, and holding those to the
    /// benchmark set is [`ClassBundle::hold_to_population`]).
    ///
    /// # Errors
    /// Refuses oversized or malformed JSON, another schema or rule, a bundle
    /// that claims verified coverage, rule evidence that is missing or not
    /// the rule's own, a source that is missing or is not the one the bundle
    /// was built from, a missing class, a partition that is not the
    /// predeclared one, any other disagreement with the rebuild, and
    /// everything [`Self::build_under`] refuses.
    pub fn from_json(ctx: &Ctx, json: &str, sources: &[(&str, &Calibration)]) -> Result<Self> {
        ctx.check_cancelled()?;
        if json.len() > MAX_JSON_BYTES {
            return Err(invalid::<R>("bundle JSON exceeds 8 MiB".into()));
        }
        let _parse = Reservation::new(
            ctx,
            (json.len() as u64 * 32 + (1 << 20)).next_multiple_of(1 << 20),
        )?;
        let payload: Payload<R> = serde_json::from_str(json)
            .map_err(|e| invalid::<R>(format!("not a {}: {e}", R::KIND)))?;
        if payload.schema != R::SCHEMA || payload.rule != R::RULE || payload.partition != PARTITION
        {
            return Err(invalid::<R>(format!(
                "expected {} under {} and {PARTITION}, found {} under {} and {}",
                R::SCHEMA,
                R::RULE,
                payload.schema,
                payload.rule,
                payload.partition
            )));
        }
        if payload.coverage_verified {
            return Err(invalid::<R>(format!(
                "a {} never certifies coverage; this one says it does",
                R::KIND
            )));
        }
        let rule = R::restore(payload.evidence.clone())?;
        let mut inputs = Vec::with_capacity(payload.quantities.len());
        for record in payload.quantities.values() {
            let source = sources
                .iter()
                .find(|(file, _)| *file == record.source_file)
                .map(|(_, source)| *source)
                .ok_or_else(|| {
                    invalid::<R>(format!(
                        "no calibration was supplied for {}",
                        record.source_file
                    ))
                })?;
            if source_hash(source)? != record.source_hash {
                return Err(invalid::<R>(format!(
                    "the residuals in {} are not the ones this bundle was built from",
                    record.source_file
                )));
            }
            inputs.push(Input {
                source,
                source_file: &record.source_file,
                units: record.units,
                members: &record.members,
            });
        }
        let expected = Self::build_under(
            ctx,
            rule,
            &Request {
                coverage: payload.coverage,
                provenance: &payload.provenance,
                inputs: &inputs,
            },
        )?;
        disagreement(&payload, &expected.payload)?;
        if content_hash(&payload, R::SCHEMA)? != content_hash(&expected.payload, R::SCHEMA)? {
            return Err(invalid::<R>(
                "saved class evidence disagrees with native replay".into(),
            ));
        }
        ctx.check_cancelled()?;
        Ok(expected)
    }

    /// The bundle as pretty JSON, without a trailing newline.
    ///
    /// # Errors
    /// Serialization failure or a text beyond the reader's bound.
    pub fn to_json(&self) -> Result<String> {
        let json = serde_json::to_string_pretty(&self.payload)
            .map_err(|e| invalid::<R>(format!("cannot serialize the bundle: {e}")))?;
        if json.len() > MAX_JSON_BYTES {
            return Err(invalid::<R>("bundle JSON exceeds 8 MiB".into()));
        }
        Ok(json)
    }

    /// The rule the labels were decided under, with whatever it records.
    #[must_use]
    pub fn rule(&self) -> &R {
        &self.rule
    }

    /// Nominal coverage of every model.
    #[must_use]
    pub fn coverage(&self) -> f64 {
        self.payload.coverage
    }

    /// Engine version that measured the residuals.
    #[must_use]
    pub fn engine(&self) -> &str {
        &self.payload.engine
    }

    /// Where the labels came from, as declared.
    #[must_use]
    pub fn provenance(&self) -> &Provenance {
        &self.payload.provenance
    }

    /// Every quantity's record, by quantity.
    #[must_use]
    pub fn quantities(&self) -> &BTreeMap<String, Record<R>> {
        &self.payload.quantities
    }

    /// The replayed artifact of one population, when it has a model.
    #[must_use]
    pub fn artifact(&self, quantity: &str, class: R::Class) -> Option<&Artifact> {
        self.artifacts.get(&(quantity.to_owned(), class))
    }

    /// The held-out model for a population: its own when it has one, the
    /// pooled one with the reason recorded when it does not.
    ///
    /// The estimate is replayed through the estimator boundary, so it carries
    /// the model and request identity. It is a benchmark statistic; nothing
    /// here assesses a job.
    ///
    /// # Errors
    /// Refuses an unknown quantity, and a population with no model when the
    /// pooled population has none either. Propagates resource contention and
    /// cancellation from the artifact.
    pub fn adopt(&self, quantity: &str, class: R::Class) -> Result<Adoption<R::Class>> {
        let record = self
            .payload
            .quantities
            .get(quantity)
            .ok_or_else(|| invalid::<R>(format!("the bundle holds no {quantity:?} model")))?;
        let reason_of = |class: R::Class| match record.classes.get(&class) {
            Some(ClassRecord::Unsupported { reason, .. }) => Some(reason.as_str()),
            _ => None,
        };
        let (used, fallback) = match (reason_of(class), reason_of(R::POOLED)) {
            (None, _) => (class, None),
            (Some(reason), None) => (
                R::POOLED,
                Some(format!(
                    "the {} class has no held-out model at nominal coverage {}: {reason}; the \
                     pooled model {} is used in its place, which is not a statement about that \
                     class",
                    R::label(class),
                    self.payload.coverage,
                    R::POOLED_OVER
                )),
            ),
            (Some(reason), Some(pooled)) => {
                return Err(invalid::<R>(format!(
                    "{quantity}: the {} class has no held-out model at nominal coverage {} \
                     ({reason}) and neither has the pooled population ({pooled}); no width is \
                     reported",
                    R::label(class),
                    self.payload.coverage
                )));
            }
        };
        let (Some(artifact), Some(ClassRecord::Supported { members, .. })) =
            (self.artifact(quantity, used), record.classes.get(&used))
        else {
            return Err(QError::Internal {
                location: "qemicore-uq/calibration/classed".into(),
                message: format!("a supported class of {quantity} has no artifact"),
            });
        };
        let plan = artifact.plan();
        let (key, model) = artifact
            .source()
            .models
            .iter()
            .next()
            .ok_or_else(|| invalid::<R>("a class artifact holds no model".into()))?;
        let estimate = artifact.estimate(&estimator::Request {
            method: model.method.clone(),
            basis: model.basis.clone(),
            quantity: model.quantity.clone(),
            system_class: plan.system_class.clone(),
            units: plan.units,
            coverage: plan.coverage,
        })?;
        let fitted = &artifact.models()[key];
        let groups = fitted
            .groups
            .as_ref()
            .ok_or_else(|| invalid::<R>("a class artifact has no group-level evidence".into()))?;
        Ok(Adoption {
            requested: class,
            used,
            fallback,
            estimate,
            evidence: Evidence {
                source_plan_hash: artifact.source_plan_hash().to_owned(),
                members: *members,
                training: plan.training.len(),
                calibration: plan.calibration.len(),
                calibration_groups: groups.calibration_groups,
                validation: fitted.validation.len(),
                covered: fitted.covered_count,
                validation_groups: groups.validation.len(),
                covered_groups: groups.covered_count,
            },
        })
    }
}

/// Name the first piece of recorded evidence the rebuild contradicts, so the
/// refusal says what moved and not only that something did.
fn disagreement<R: Rule>(saved: &Payload<R>, rebuilt: &Payload<R>) -> Result<()> {
    for (quantity, record) in &saved.quantities {
        let Some(expected) = rebuilt.quantities.get(quantity) else {
            return Err(invalid::<R>(format!(
                "{quantity:?} is not the quantity of the model in {}",
                record.source_file
            )));
        };
        for &class in R::CLASSES {
            match (record.classes.get(&class), expected.classes.get(&class)) {
                (None, _) => {
                    return Err(invalid::<R>(format!(
                        "{quantity}: the {} class is missing; a bundle records all of {}, \
                         supported or not",
                        R::label(class),
                        R::CLASSES
                            .iter()
                            .map(|&class| R::label(class))
                            .collect::<Vec<_>>()
                            .join(", ")
                    )));
                }
                (
                    Some(ClassRecord::Supported { plan: recorded, .. }),
                    Some(ClassRecord::Supported { plan: derived, .. }),
                ) if parts(recorded) != parts(derived) => {
                    return Err(invalid::<R>(format!(
                        "{quantity}: the {} partition is not the predeclared {PARTITION} one; \
                         an observation was moved or a group relabelled",
                        R::label(class)
                    )));
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Where a plan puts every observation, apart from the coverage it is fitted at.
fn parts(plan: &Plan) -> (&[String], &[String], &[String], &BTreeMap<String, String>) {
    (
        &plan.training,
        &plan.calibration,
        &plan.validation,
        &plan.groups,
    )
}

fn source_hash(source: &Calibration) -> Result<String> {
    Ok(content_hash(source, super::SCHEMA)?.to_string())
}

/// The one model a quantity's input must hold, under its canonical key.
fn single_model<'a, R: Rule>(input: &Input<'a, R::Member>) -> Result<(&'a String, &'a ErrorModel)> {
    let mut models = input.source.models.iter();
    match (models.next(), models.next()) {
        (Some((key, model)), None) if *key == Calibration::key(&model.method, &model.basis) => {
            Ok((key, model))
        }
        _ => Err(invalid::<R>(format!(
            "{} must hold exactly one model under its canonical key",
            input.source_file
        ))),
    }
}

/// The members are the source's observations, each once and in order, each
/// labelled by the rule and each substrate declared one way.
fn check_members<R: Rule>(ctx: &Ctx, rule: &R, input: &Input<'_, R::Member>) -> Result<()> {
    let file = input.source_file;
    if input.members.len() != input.source.reactions.len() {
        return Err(invalid::<R>(format!(
            "{file}: {} members for {} observations; the cover must be exhaustive",
            input.members.len(),
            input.source.reactions.len()
        )));
    }
    let mut seen = BTreeSet::new();
    let mut substrates: BTreeMap<&str, &R::Member> = BTreeMap::new();
    for (member, name) in input.members.iter().zip(&input.source.reactions) {
        ctx.check_cancelled()?;
        let key = R::key(member);
        if key.observation != *name || !seen.insert(name.as_str()) {
            return Err(invalid::<R>(format!(
                "{file}: member {:?} stands where the source has {name:?}, or repeats it; the \
                 cover must be exhaustive and in the source's order",
                key.observation
            )));
        }
        if !key.observation.split(' ').any(|word| word == key.substrate) {
            return Err(invalid::<R>(format!(
                "{file}: {:?} does not name its substrate {:?}",
                key.observation, key.substrate
            )));
        }
        if let Err(reason) = rule.check_label(member) {
            return Err(invalid::<R>(format!("{file}: {reason}")));
        }
        if !R::same_declaration(*substrates.entry(key.substrate).or_insert(member), member) {
            return Err(invalid::<R>(format!(
                "{file}: substrate {:?} is recorded with {}",
                key.substrate,
                R::DECLARED_TWICE
            )));
        }
    }
    Ok(())
}

/// One population of one quantity: its predeclared partition, and its model
/// when the partition and the coverage allow one.
fn fit_class<R: Rule>(
    ctx: &Ctx,
    rule: &R,
    coverage: f64,
    input: &Input<'_, R::Member>,
    class: R::Class,
) -> Result<(ClassRecord, Option<Artifact>)> {
    let (key, model) = single_model::<R>(input)?;
    let chosen: Vec<usize> = (0..input.members.len())
        .filter(|&index| R::admits(class, &input.members[index]))
        .collect();
    // `str` orders bytewise, so the set is the sorted order the rule names.
    let formulas: BTreeSet<&str> = chosen
        .iter()
        .map(|&index| R::key(&input.members[index]).formula)
        .collect();
    let slot: BTreeMap<&str, usize> = formulas
        .iter()
        .enumerate()
        .map(|(position, formula)| (*formula, position % CYCLE))
        .collect();
    let (mut training, mut calibration, mut validation) = (Vec::new(), Vec::new(), Vec::new());
    let mut calibration_groups = BTreeSet::new();
    let mut groups = BTreeMap::new();
    for &index in &chosen {
        ctx.check_cancelled()?;
        let member = R::key(&input.members[index]);
        match slot[member.formula] {
            TRAINING_SLOT => training.push(member.observation.to_owned()),
            VALIDATION_SLOT => validation.push(member.observation.to_owned()),
            _ => {
                calibration_groups.insert(member.formula);
                calibration.push(member.observation.to_owned());
            }
        }
        groups.insert(member.observation.to_owned(), member.formula.to_owned());
    }
    let unsupported = |reason: String| {
        Ok((
            ClassRecord::Unsupported {
                members: chosen.len(),
                formula_groups: formulas.len(),
                calibration_groups: calibration_groups.len(),
                reason,
            },
            None,
        ))
    };
    if training.is_empty() || calibration.is_empty() || validation.is_empty() {
        return unsupported(format!(
            "{} formula groups leave a part of the {PARTITION} partition empty; five are the \
             fewest that fill training, calibration and validation",
            formulas.len()
        ));
    }
    if minimum_sample(model.coverage) > chosen.len() {
        return unsupported(format!(
            "{} observations cannot carry the source's own summary at its coverage {}",
            chosen.len(),
            model.coverage
        ));
    }
    let source = subset::<R>(input.source, key, model, &chosen)?;
    let plan = Plan {
        schema: PLAN_SCHEMA.into(),
        dataset: input.source_file.to_owned(),
        system_class: rule.system_class(class)?,
        units: input.units,
        coverage,
        training,
        calibration,
        validation,
        groups,
        unit: Unit::Group,
    };
    if let Some(reason) = rank_refusal::<R>(ctx, &source, &plan)? {
        return unsupported(reason);
    }
    let artifact = Artifact::build(ctx, &source, &plan)?;
    let record = ClassRecord::Supported {
        members: chosen.len(),
        formula_groups: formulas.len(),
        source_plan_hash: artifact.source_plan_hash().to_owned(),
        models: artifact.models().clone(),
        plan,
    };
    Ok((record, Some(artifact)))
}

/// The population's own calibration: its observations and residuals in the
/// source's order, with the source's summary refitted on them. The pooled
/// population is the source itself, unchanged.
fn subset<R: Rule>(
    source: &Calibration,
    key: &str,
    model: &ErrorModel,
    chosen: &[usize],
) -> Result<Calibration> {
    if chosen.len() == source.reactions.len() {
        return Ok(source.clone());
    }
    if model.residuals.len() != source.reactions.len() {
        return Err(invalid::<R>(
            "a source model has another count than its observations".into(),
        ));
    }
    let fitted = ErrorModel::fit(
        &model.method,
        &model.basis,
        &model.reference,
        &model.quantity,
        chosen.iter().map(|&index| model.residuals[index]).collect(),
        model.coverage,
    )?;
    Ok(Calibration {
        schema: source.schema.clone(),
        engine: source.engine.clone(),
        reference: source.reference.clone(),
        reference_note: source.reference_note.clone(),
        reactions: chosen
            .iter()
            .map(|&index| source.reactions[index].clone())
            .collect(),
        models: BTreeMap::from([(key.to_owned(), fitted)]),
    })
}

/// Ask the group-level estimator itself whether the partition's calibration
/// groups reach its exact rank at this coverage: `None` when they do, its own
/// refusal when they do not. The rank rule is the estimator's and is not
/// restated here.
fn rank_refusal<R: Rule>(ctx: &Ctx, source: &Calibration, plan: &Plan) -> Result<Option<String>> {
    if !(plan.coverage.is_finite() && plan.coverage > 0.0 && plan.coverage < 1.0) {
        return Err(invalid::<R>(
            "coverage must be strictly between zero and one".into(),
        ));
    }
    let model = source
        .models
        .values()
        .next()
        .ok_or_else(|| invalid::<R>("a class source holds no model".into()))?;
    let lookup: BTreeMap<&str, usize> = source
        .reactions
        .iter()
        .enumerate()
        .map(|(index, name)| (name.as_str(), index))
        .collect();
    // The pooled source arrives with its count unchecked: refuse a name whose
    // residual is missing before `grouped_rows` indexes it.
    let held = model.residuals.len();
    let mut placed = plan.training.iter().chain(&plan.calibration);
    if placed.any(|name| lookup[name.as_str()] >= held) {
        return Err(invalid::<R>(
            "a source model has another count than its observations".into(),
        ));
    }
    let rows = |names| grouped_rows(names, plan, model, &lookup);
    let (training, calibration) = (rows(&plan.training), rows(&plan.calibration));
    let fitted = GroupSplitEstimator::new(
        ctx,
        group::Source {
            training: &training,
            calibration: &calibration,
            dataset: &plan.dataset,
            engine: &source.engine,
            method: &model.method,
            basis: &model.basis,
            reference: &model.reference,
            quantity: &model.quantity,
            system_class: &plan.system_class,
            units: plan.units,
        },
    )?;
    // With the model built and the coverage in range, the request can fail
    // only at the rank.
    Ok(fitted
        .workspace_bytes(&fitted.request(plan.coverage))
        .err()
        .map(|refusal| {
            format!(
                "{} calibration formula groups: {refusal}",
                fitted.calibration_groups()
            )
        }))
}

/// One part of a partition as the group-level estimator takes it.
fn grouped_rows<'a>(
    names: &'a [String],
    plan: &'a Plan,
    model: &ErrorModel,
    lookup: &BTreeMap<&str, usize>,
) -> Vec<group::Observation<'a>> {
    names
        .iter()
        .map(|name| group::Observation {
            id: name,
            // `fit_class` labelled every name it placed in a part.
            group: &plan.groups[name],
            residual: model.residuals[lookup[name.as_str()]],
        })
        .collect()
}

/// Validate dimensions and text, and size the bundle's own retained record:
/// members, the partitions that repeat their names, and provenance. The
/// artifacts reserve their own regions on top of this.
fn retained_bytes<R: Rule>(ctx: &Ctx, request: &Request<'_, R::Member>) -> Result<u64> {
    if !(request.coverage.is_finite() && request.coverage > 0.0 && request.coverage < 1.0) {
        return Err(invalid::<R>(
            "coverage must be strictly between zero and one".into(),
        ));
    }
    if request.inputs.is_empty() || request.inputs.len() > MAX_QUANTITIES {
        return Err(invalid::<R>(format!(
            "a bundle holds between one and {MAX_QUANTITIES} quantities"
        )));
    }
    let provenance = request.provenance;
    let mut text = 0_usize;
    for value in [
        &provenance.population,
        &provenance.population_file,
        &provenance.population_blake3,
        &provenance.command,
    ] {
        text = text.saturating_add(bounded::<R>(value, MAX_TEXT)?);
    }
    text = text.saturating_add(bounded::<R>(&provenance.note, 16 * MAX_TEXT)?);
    for input in request.inputs {
        text = text.saturating_add(bounded::<R>(input.source_file, MAX_TEXT)?);
        if input.members.is_empty() || input.members.len() > MAX_MEMBERS {
            return Err(invalid::<R>(format!(
                "{}: a quantity holds between one and {MAX_MEMBERS} members",
                input.source_file
            )));
        }
        for member in input.members {
            ctx.check_cancelled()?;
            let member = R::key(member);
            for value in [member.observation, member.substrate, member.formula] {
                text = text.saturating_add(bounded::<R>(value, MAX_TEXT)?.saturating_add(64));
            }
            if member.formula != member.formula.trim() {
                return Err(invalid::<R>(format!(
                    "formula {:?} has leading or trailing whitespace",
                    member.formula
                )));
            }
        }
    }
    Ok((text as u64 * 16 + (1 << 20)).next_multiple_of(1 << 20))
}

fn bounded<R: Rule>(value: &str, maximum: usize) -> Result<usize> {
    if value.trim().is_empty() || value.len() > maximum {
        return Err(invalid::<R>(format!(
            "empty text or text over {maximum} bytes in a class bundle"
        )));
    }
    Ok(value.len())
}

fn invalid<R: Rule>(message: String) -> QError {
    QError::InvalidInput {
        field: R::FIELD.into(),
        message,
    }
}

#[cfg(test)]
mod tests;
