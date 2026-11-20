//! Replayable, explicitly grouped training/calibration/validation artifacts.
//! Declared groups prevent known cross-split leakage, not undeclared dependence.
//! Validation fractions are measurements on this sample, not coverage proofs.
//! A plan scores observations one by one unless it declares [`Unit::Group`],
//! which takes one score per declared group; that changes what exchangeability
//! is asked of (groups), not whether anything here establishes it.

use std::collections::{BTreeMap, BTreeSet};

use qemicore_common::{QError, Result, ctx::Ctx, hash::content_hash};
use qemicore_tensor::workspace::Reservation;
use serde::{Deserialize, Deserializer, Serialize, de::Error as _};

use crate::{
    Calibration,
    estimator::{self, GroupSplitEstimator, ResidualUnits, SplitEstimator},
};
use estimator::split::{Observation, Source};

/// Artifact schema; legacy calibration files retain their existing schema.
pub const SCHEMA: &str = "split-calibration/1";
/// Explicit partition-plan schema.
pub const PLAN_SCHEMA: &str = "split-calibration-plan/1";
/// Maximum serialized input accepted by the artifact reader and tool.
pub const MAX_JSON_BYTES: usize = 32 << 20;
const MAX_OBSERVATIONS: usize = 65_536;
const MAX_MODELS: usize = 128;
const MAX_RESIDUALS: usize = 1_048_576;
const MAX_METADATA: usize = 1 << 20;

/// What one calibration score stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    /// One score per observation; declared groups only guard the partitions.
    #[default]
    Observation,
    /// One score per declared group, its largest member score, with the rank
    /// taken over calibration groups ([`estimator::group`]).
    Group,
}

impl Unit {
    // serde hands `skip_serializing_if` a reference.
    #[allow(clippy::trivially_copy_pass_by_ref)]
    fn is_observation(&self) -> bool {
        *self == Self::Observation
    }

    /// The default has one spelling, omission. A plan that names it would be
    /// the same fit in a different document, and a job takes its identity from
    /// the artifact object it is given, so the named default is refused, as
    /// the key was before the field existed.
    fn declared<'de, D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        match Self::deserialize(deserializer)? {
            Self::Observation => Err(D::Error::custom(
                "unit \"observation\" is the default and is declared by omitting `unit`",
            )),
            unit @ Self::Group => Ok(unit),
        }
    }
}

/// A group report that is present is a report: `null` is not a second spelling
/// of its absence.
fn present<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<GroupEvidence>, D::Error> {
    GroupEvidence::deserialize(deserializer).map(Some)
}

/// A predeclared partition, not a classifier or an automatic random split.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    /// Must equal [`PLAN_SCHEMA`].
    pub schema: String,
    /// Dataset identifier.
    pub dataset: String,
    /// Caller-declared common population; no membership inference is performed.
    pub system_class: String,
    /// Common unit of every model's residuals.
    pub units: ResidualUnits,
    /// Nominal requested coverage, interpreted as its exact binary f64 value.
    pub coverage: f64,
    /// Observation names used to fit the bias.
    pub training: Vec<String>,
    /// Observation names used to select the score quantile.
    pub calibration: Vec<String>,
    /// Observation names used only to assess the completed fit.
    pub validation: Vec<String>,
    /// Complete observation-to-dependency-group mapping; groups cannot cross splits.
    pub groups: BTreeMap<String, String>,
    /// Score unit. The default is never serialized and is refused when named,
    /// so a plan written without this field keeps its bytes, its hashes and its
    /// observation-level models, and no plan has two spellings.
    #[serde(
        default,
        skip_serializing_if = "Unit::is_observation",
        deserialize_with = "Unit::declared"
    )]
    pub unit: Unit,
}

/// One untouched validation observation evaluated against the fitted interval.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Assessment {
    /// Source observation name.
    pub observation: String,
    /// Absolute residual about the training-only median, in source units.
    pub score: f64,
    /// Whether the score is at most the fitted half-width (ties included).
    pub covered: bool,
}

/// One untouched validation group, assessed as a whole.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupAssessment {
    /// Declared group label.
    pub group: String,
    /// Number of validation observations carrying this label.
    pub members: usize,
    /// Largest member score about the training-only median, in source units.
    pub score: f64,
    /// Whether every member is covered: the largest score is at most the
    /// fitted half-width (ties included).
    pub covered: bool,
}

/// Group-level evidence of a [`Unit::Group`] fit; descriptive, like the rest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupEvidence {
    /// Calibration groups that set the rank: the estimator's sample count.
    pub calibration_groups: usize,
    /// Every validation group in label order, including uncovered ones.
    pub validation: Vec<GroupAssessment>,
    /// Number of validation groups with every member covered.
    pub covered_count: usize,
    /// Observed wholly covered fraction of validation groups, not certified
    /// predictive coverage.
    pub observed_fraction: f64,
}

/// Reproducible model summary and descriptive validation evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    /// Native estimator implementation.
    pub implementation: String,
    /// Identity of the training/calibration model (validation data excluded).
    pub model_hash: String,
    /// Identity of the coverage/domain request.
    pub request_hash: String,
    /// Bias fitted only on training residuals.
    pub median: f64,
    /// Half-width fitted only on calibration scores.
    pub half_width: f64,
    /// Every validation observation, including uncovered ones.
    pub validation: Vec<Assessment>,
    /// Number covered, not an inferred population parameter.
    pub covered_count: usize,
    /// Observed covered fraction, not certified predictive coverage.
    pub observed_fraction: f64,
    /// Whole-group assessment, present exactly when the plan's unit is
    /// [`Unit::Group`]; an explicit `null` is refused. The fields above stay
    /// per observation in either case.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present"
    )]
    pub groups: Option<GroupEvidence>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Payload {
    schema: String,
    coverage_verified: bool,
    source: Calibration,
    plan: Plan,
    source_plan_hash: String,
    models: BTreeMap<String, Model>,
}

/// Validated artifact. Loaders recompute every summary and validation score.
/// The conservative construction region remains parent-funded for the artifact's
/// lifetime, including retained source/report data and serialization workspace.
#[derive(Debug)]
pub struct Artifact {
    payload: Payload,
    storage: Ctx,
    retained_bytes: u64,
}

impl Artifact {
    /// Build all models from an explicit complete partition of the source.
    /// # Errors
    /// Refuses invalid source/plan, leakage, insufficient samples, overflow,
    /// resource exhaustion and cancellation. No observations are dropped.
    pub fn build(ctx: &Ctx, source: &Calibration, plan: &Plan) -> Result<Self> {
        let bytes = workspace_bytes(ctx, source, plan)?;
        let storage = ctx.reserve_memory(bytes)?;
        let work = storage
            .child("split-calibration")
            .reserve_memory(bytes / 2)?;
        let models = fit(&work, source, plan)?;
        let source_plan_hash = identity(source, plan)?;
        ctx.check_cancelled()?;
        Ok(Self {
            retained_bytes: bytes,
            storage: work,
            payload: Payload {
                schema: SCHEMA.into(),
                coverage_verified: false,
                source: source.clone(),
                plan: plan.clone(),
                source_plan_hash,
                models,
            },
        })
    }

    /// Parse and fully replay an artifact, refusing any stale or altered evidence.
    /// # Errors
    /// Refuses oversized/malformed JSON, incompatible schemas, inconsistent
    /// source/plan/evidence, memory exhaustion and cancellation.
    pub fn from_json(ctx: &Ctx, json: &str) -> Result<Self> {
        ctx.check_cancelled()?;
        if json.len() > MAX_JSON_BYTES {
            return Err(invalid("artifact JSON exceeds 32 MiB"));
        }
        let bytes = parse_bytes(json.len())?;
        let _memory = Reservation::new(ctx, bytes)?;
        let payload: Payload = serde_json::from_str(json)
            .map_err(|e| invalid(&format!("invalid artifact JSON: {e}")))?;
        if payload.schema != SCHEMA {
            return Err(invalid("unsupported split artifact schema"));
        }
        // Reserve native replay independently; the parse region is still live.
        let expected = Self::build(ctx, &payload.source, &payload.plan)?;
        if content_hash(&payload, SCHEMA)? != content_hash(&expected.payload, SCHEMA)? {
            return Err(invalid("saved split evidence disagrees with native replay"));
        }
        ctx.check_cancelled()?;
        Ok(expected)
    }

    /// Serialize the validated artifact with all inputs needed for replay.
    /// Serialization scratch is included in the retained region; the returned
    /// text is caller-owned and is bounded by the reader's input limit.
    /// # Errors
    /// Refuses serialization failure, oversized output or cancellation.
    pub fn to_json(&self) -> Result<String> {
        self.storage.check_cancelled()?;
        // One shared scratch budget prevents simultaneous serializations from
        // spending the same retained funding more than once.
        let _scratch = Reservation::new(&self.storage, self.storage.memory().limit())?;
        let json =
            serde_json::to_string_pretty(&self.payload).map_err(|e| invalid(&e.to_string()))?;
        if json.len() > MAX_JSON_BYTES {
            return Err(invalid("artifact JSON exceeds 32 MiB"));
        }
        self.storage.check_cancelled()?;
        Ok(json)
    }

    /// Original calibration, unchanged by splitting.
    #[must_use]
    pub fn source(&self) -> &Calibration {
        &self.payload.source
    }
    /// Complete caller-supplied partition and group declarations.
    #[must_use]
    pub fn plan(&self) -> &Plan {
        &self.payload.plan
    }
    /// Model and validation evidence keyed by canonical method/basis.
    #[must_use]
    pub fn models(&self) -> &BTreeMap<String, Model> {
        &self.payload.models
    }
    /// Full input identity, including validation observations and group labels.
    #[must_use]
    pub fn source_plan_hash(&self) -> &str {
        &self.payload.source_plan_hash
    }

    /// Complete parent-funded retained source/report/scratch allowance.
    #[must_use]
    pub fn retained_bytes(&self) -> u64 {
        self.retained_bytes
    }

    /// Peak native replay allowance for this artifact at a supplied JSON size.
    /// Caller-owned input text and returned small records are additional.
    /// # Errors
    /// Refuses serialized input beyond the reader's bound.
    pub fn replay_workspace_bytes(&self, json_bytes: usize) -> Result<u64> {
        Ok(parse_bytes(json_bytes)? + self.retained_bytes)
    }

    /// Query the fitted domain at its recorded coverage through the native
    /// estimator boundary. Only method case is canonicalized. Validation
    /// observations never fit the estimate or certify coverage for a new job.
    /// Scratch shares the retained artifact's funding and cancellation token;
    /// simultaneous serialization/queries can refuse admission. The returned
    /// small record is caller-owned, like [`estimator::estimate`] output.
    ///
    /// # Errors
    /// Refuses a mismatched domain/coverage, resource contention or cancellation.
    pub fn estimate(&self, request: &estimator::Request) -> Result<estimator::RecordedEstimate> {
        self.storage.check_cancelled()?;
        let source = self.source();
        let plan = self.plan();
        // Compare borrowed metadata before allocating even a model lookup key.
        let model = source.models.values().find(|model| {
            request.method.eq_ignore_ascii_case(&model.method)
                && request.basis == model.basis
                && request.quantity == model.quantity
        });
        let model = model.ok_or_else(|| invalid("no exact artifact model for this request"))?;
        if request.system_class != plan.system_class
            || request.units != plan.units
            || request.coverage.to_bits() != plan.coverage.to_bits()
        {
            return Err(invalid(
                "request differs from the recorded artifact domain/coverage",
            ));
        }
        let work = self.storage.reserve_memory(self.storage.memory().limit())?;
        let lookup = assignment(&work, source, plan)?;
        let recorded = record_model(&work, source, plan, &lookup, model)?;
        self.storage.check_cancelled()?;
        Ok(recorded)
    }
}

fn parse_bytes(json_bytes: usize) -> Result<u64> {
    if json_bytes > MAX_JSON_BYTES {
        return Err(invalid("artifact JSON exceeds 32 MiB"));
    }
    Ok((json_bytes as u64 * 32 + (32 << 20)).next_multiple_of(1 << 20))
}

fn identity(source: &Calibration, plan: &Plan) -> Result<String> {
    Ok(content_hash(&(SCHEMA, source, plan), "split-calibration-input/1")?.to_string())
}

fn assignment<'a>(
    ctx: &Ctx,
    source: &'a Calibration,
    plan: &Plan,
) -> Result<BTreeMap<&'a str, usize>> {
    let mut lookup = BTreeMap::new();
    for (index, name) in source.reactions.iter().enumerate() {
        ctx.check_cancelled()?;
        if lookup.insert(name.as_str(), index).is_some() {
            return Err(invalid("duplicate source observation identity"));
        }
    }
    let mut assigned = BTreeSet::new();
    let mut groups = BTreeMap::new();
    for (partition, names) in [&plan.training, &plan.calibration, &plan.validation]
        .into_iter()
        .enumerate()
    {
        if names.is_empty() {
            return Err(invalid("all three partitions must be nonempty"));
        }
        for name in names {
            ctx.check_cancelled()?;
            if !lookup.contains_key(name.as_str()) || !assigned.insert(name) {
                return Err(invalid("unknown or repeated partition observation"));
            }
            let group = plan
                .groups
                .get(name)
                .ok_or_else(|| invalid("missing observation group"))?;
            if groups
                .insert(group, partition)
                .is_some_and(|previous| previous != partition)
            {
                return Err(invalid("declared dependency group crosses partitions"));
            }
        }
    }
    if assigned.len() != lookup.len() || plan.groups.len() != lookup.len() {
        return Err(invalid(
            "partitions and group map must cover every source observation exactly",
        ));
    }
    Ok(lookup)
}

fn fit(ctx: &Ctx, source: &Calibration, plan: &Plan) -> Result<BTreeMap<String, Model>> {
    let lookup = assignment(ctx, source, plan)?;
    if plan.unit == Unit::Group {
        group_labels(ctx, plan)?;
    }
    let mut models = BTreeMap::new();
    for (key, legacy) in &source.models {
        ctx.check_cancelled()?;
        if *key != Calibration::key(&legacy.method, &legacy.basis) {
            return Err(invalid("source model key is not canonical"));
        }
        // Validate all source residuals and the inherited summary, not only the
        // observations selected for the new calibration portion.
        estimator::EmpiricalEstimator::new(
            ctx,
            estimator::Source {
                calibration: source,
                dataset: &plan.dataset,
                engine: &source.engine,
                system_class: &plan.system_class,
                units: plan.units,
            },
            &legacy.method,
            &legacy.basis,
        )?;
        let recorded = record_model(ctx, source, plan, &lookup, legacy)?;
        let fitted = recorded.prediction();
        let mut validation = Vec::with_capacity(plan.validation.len());
        let mut covered_count = 0;
        for name in &plan.validation {
            ctx.check_cancelled()?;
            let score = (legacy.residuals[lookup[name.as_str()]] - fitted.median).abs();
            if !score.is_finite() {
                return Err(invalid("validation score overflows"));
            }
            let covered = score <= fitted.half_width;
            covered_count += usize::from(covered);
            validation.push(Assessment {
                observation: name.clone(),
                score,
                covered,
            });
        }
        models.insert(
            key.clone(),
            Model {
                implementation: recorded.record().implementation.clone(),
                model_hash: recorded.record().model_hash.clone(),
                request_hash: recorded.record().request_hash.clone(),
                median: fitted.median,
                half_width: fitted.half_width,
                groups: match plan.unit {
                    Unit::Observation => None,
                    Unit::Group => Some(group_evidence(ctx, plan, fitted, &validation)?),
                },
                validation,
                covered_count,
                observed_fraction: covered_count as f64 / plan.validation.len() as f64,
            },
        );
    }
    Ok(models)
}

/// Under the group unit a label decides how many scores there are, in the
/// rank and in the validation report alike. Labels are compared byte for byte,
/// so one that differs from another only by surrounding whitespace would add
/// a group without saying so; it is refused in every partition. The bound is
/// the estimator's, applied to validation labels too.
fn group_labels(ctx: &Ctx, plan: &Plan) -> Result<()> {
    for label in plan.groups.values() {
        ctx.check_cancelled()?;
        if label.len() > 1024 || label != label.trim() {
            return Err(invalid(
                "group-unit label is over 1024 bytes or has leading or trailing whitespace",
            ));
        }
    }
    Ok(())
}

/// Assess each validation group as a whole against the fitted half-width.
fn group_evidence(
    ctx: &Ctx,
    plan: &Plan,
    fitted: &estimator::Prediction,
    validation: &[Assessment],
) -> Result<GroupEvidence> {
    let mut largest: BTreeMap<&str, (usize, f64)> = BTreeMap::new();
    for row in validation {
        ctx.check_cancelled()?;
        let entry = largest
            .entry(plan.groups[&row.observation].as_str())
            .or_insert((0, row.score));
        entry.0 += 1;
        if row.score > entry.1 {
            entry.1 = row.score;
        }
    }
    let validation: Vec<_> = largest
        .into_iter()
        .map(|(group, (members, score))| GroupAssessment {
            group: group.into(),
            members,
            score,
            covered: score <= fitted.half_width,
        })
        .collect();
    let covered_count = validation.iter().filter(|group| group.covered).count();
    Ok(GroupEvidence {
        calibration_groups: fitted.sample_count,
        observed_fraction: covered_count as f64 / validation.len() as f64,
        validation,
        covered_count,
    })
}

fn record_model(
    ctx: &Ctx,
    source: &Calibration,
    plan: &Plan,
    lookup: &BTreeMap<&str, usize>,
    legacy: &crate::ErrorModel,
) -> Result<estimator::RecordedEstimate> {
    if plan.unit == Unit::Group {
        return record_group_model(ctx, source, plan, lookup, legacy);
    }
    let rows = |names: &[String]| -> Vec<Observation<'_>> {
        names
            .iter()
            .map(|name| {
                let index = lookup[name.as_str()];
                Observation {
                    id: &source.reactions[index],
                    residual: legacy.residuals[index],
                }
            })
            .collect()
    };
    let training = rows(&plan.training);
    let calibration = rows(&plan.calibration);
    let model = SplitEstimator::new(
        ctx,
        Source {
            training: &training,
            calibration: &calibration,
            dataset: &plan.dataset,
            engine: &source.engine,
            method: &legacy.method,
            basis: &legacy.basis,
            reference: &legacy.reference,
            quantity: &legacy.quantity,
            system_class: &plan.system_class,
            units: plan.units,
        },
    )?;
    estimator::estimate(ctx, &model, &model.request(plan.coverage))
}

/// The same fit with the plan's group labels attached: one score per group.
fn record_group_model(
    ctx: &Ctx,
    source: &Calibration,
    plan: &Plan,
    lookup: &BTreeMap<&str, usize>,
    legacy: &crate::ErrorModel,
) -> Result<estimator::RecordedEstimate> {
    use estimator::group;
    let rows = |names: &[String]| -> Vec<group::Observation<'_>> {
        names
            .iter()
            .map(|name| {
                let index = lookup[name.as_str()];
                group::Observation {
                    id: &source.reactions[index],
                    // `assignment` has required a label for every partition name.
                    group: &plan.groups[name],
                    residual: legacy.residuals[index],
                }
            })
            .collect()
    };
    let training = rows(&plan.training);
    let calibration = rows(&plan.calibration);
    let model = GroupSplitEstimator::new(
        ctx,
        group::Source {
            training: &training,
            calibration: &calibration,
            dataset: &plan.dataset,
            engine: &source.engine,
            method: &legacy.method,
            basis: &legacy.basis,
            reference: &legacy.reference,
            quantity: &legacy.quantity,
            system_class: &plan.system_class,
            units: plan.units,
        },
    )?;
    estimator::estimate(ctx, &model, &model.request(plan.coverage))
}

fn workspace_bytes(ctx: &Ctx, source: &Calibration, plan: &Plan) -> Result<u64> {
    ctx.check_cancelled()?;
    if source.schema != super::SCHEMA
        || plan.schema != PLAN_SCHEMA
        || source.reactions.is_empty()
        || source.reactions.len() > MAX_OBSERVATIONS
        || source.models.is_empty()
        || source.models.len() > MAX_MODELS
        || !(plan.coverage > 0.0 && plan.coverage < 1.0)
        || [&plan.training, &plan.calibration, &plan.validation]
            .iter()
            .any(|s| s.len() > MAX_OBSERVATIONS)
        || plan.groups.len() > MAX_OBSERVATIONS
    {
        return Err(invalid(
            "invalid split schema, coverage or source/plan dimensions",
        ));
    }
    let mut residuals = 0_usize;
    let mut metadata = 0_usize;
    let mut add = |value: &str| -> Result<()> {
        ctx.check_cancelled()?;
        if value.trim().is_empty() || value.len() > MAX_METADATA {
            return Err(invalid("invalid split metadata"));
        }
        metadata = metadata.saturating_add(value.len());
        if metadata > MAX_METADATA {
            return Err(invalid("split metadata exceeds one MiB"));
        }
        Ok(())
    };
    for value in [
        &source.engine,
        &source.reference,
        &source.reference_note,
        &plan.dataset,
        &plan.system_class,
    ]
    .into_iter()
    .chain(source.reactions.iter())
    .chain(plan.training.iter())
    .chain(plan.calibration.iter())
    .chain(plan.validation.iter())
    .chain(plan.groups.iter().flat_map(|(a, b)| [a, b]))
    {
        add(value)?;
    }
    for (key, model) in &source.models {
        if model.residuals.len() != source.reactions.len() {
            return Err(invalid("model observation counts disagree"));
        }
        residuals = residuals.saturating_add(model.residuals.len());
        if residuals > MAX_RESIDUALS {
            return Err(invalid("too many source residuals"));
        }
        for value in [
            key,
            &model.method,
            &model.basis,
            &model.reference,
            &model.quantity,
        ] {
            add(value)?;
        }
    }
    // A group-unit report repeats each validation group label once per model.
    // The observation unit adds nothing, so its allowance is what it always was.
    let report = match plan.unit {
        Unit::Observation => 0,
        Unit::Group => {
            source.models.len() as u64 * (plan.validation.len() as u64 * 128 + metadata as u64)
        }
    };
    // Includes cloned output, maps, rows, estimator scratch and canonical hash
    // serialization; half is available to the isolated native estimator region.
    Ok(
        (residuals as u64 * 1024 + metadata as u64 * 64 + report + (32 << 20))
            .next_multiple_of(1 << 20),
    )
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "split_calibration".into(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests;
