//! A learned "next knob" planner, and inverse-mode allocation as a
//! recommendation (`WorkflowPlanner`).
//!
//! # What the planner may change
//!
//! The never-worse check of [`qemicore_workflow::planner`] lets a planner
//! change one thing about a job whose level the accuracy contract chose: its
//! `method`, to another rung of the ladder whose *calibrated* error for the
//! job's spin class is within the target and whose predicted cost is within
//! the budget. The contract itself picks the cheapest such rung. Its error
//! figure is one number per rung and spin class, a statistic over the
//! calibration reactions, the same for every molecule.
//!
//! This planner adds a **system-specific** error model. For each rung of the
//! ladder with per-reaction residuals in the vendored calibrations
//! (`data/benchmarks/ladder-reactions.json` and
//! `dft-ladder-reactions.json`: 21 closed-shell reactions, every rung
//! against MP2/cc-pV\[DT\]Z, computed by this engine), a Gaussian process
//! ([`crate::model`]) regresses the absolute residual on three features of
//! the reaction: the hydrogen molecules it consumes or releases, its heavy
//! atoms, and its second-row heavy atoms. A job's molecule is described by
//! its own hydrogenation to the elements' hydrides — `X + n H₂ → hydrides`,
//! with the hydride valences of [`hydride_valence`] — which is the relative
//! energy a single molecule most commonly enters. Among the rungs the
//! contract admits, cheapest first, the planner proposes the first whose
//! learned error *upper end* (centre plus conformal half-width) is within
//! the target; when none is, the admitted rung of smallest learned upper
//! end. When that is the contract's own choice the proposal is the default
//! plan, unchanged; otherwise it is the deterministic plan of the job pinned
//! to the chosen rung, which the check verifies.
//!
//! So the planner can only **escalate**: it never proposes a rung the
//! contract would not accept, and it moves past the contract's cheapest
//! choice only when its own model says that choice is likely to miss for
//! this molecule.
//!
//! # Inverse mode
//!
//! [`allocate`] answers the inverse question for the knobs that exist: given
//! the target and the budget, the rung the planner chooses, its learned and
//! calibrated errors, and what is left of the target for the terms a quantum
//! step downstream would add (active-space truncation, factorisation rank,
//! phase-estimation precision), split evenly as a starting allocation. The
//! never-worse check allows the planner to change `method` only, so the
//! allocation is a **recommendation report**: it changes no plan, and none
//! of its downstream figures is applied by anything.
//!
//! # What is not here
//!
//! - **Learned costs.** The cost of a rung is the contract's own model,
//!   read from the plan; measured wall times are not reproducible bit for
//!   bit and are not learned.
//! - **More than 21 reactions.** Six are held out, so the interval is at 80%
//!   nominal coverage and the envelope keeps at 80%; both are wide.
//! - **Open shells.** The calibrations are closed-shell; an open-shell job
//!   is refused and the deterministic plan stands.

use std::collections::BTreeMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::provenance::model_card::ModelCard;
use qemicore_common::provenance::record::{ProviderIdentity, ProviderKind, Recorded};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::plan::{CostEstimate, PlanDocument};
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_workflow::contract::{LADDER, Rung, SpinClass, effective_error_for};
use qemicore_workflow::plan_with_ctx;
use qemicore_workflow::planner::{self, DETERMINISTIC_ID, PlanningRequest, WorkflowPlanner};
use serde::{Deserialize, Serialize};

use crate::model::{self, CardText, Domain, Example, Regressor, Settings};

/// Schema of the weights file.
pub const SCHEMA: &str = "qemicore.ai.planner/1";
/// Versioned model identifier.
pub const MODEL_ID: &str = "qemicore.ai.planner.next-knob/1";
/// Provider id.
pub const PROVIDER_ID: &str = "qemicore.ai.planner.next-knob";
/// Nominal coverage of the error intervals: six held-out reactions support
/// no more.
pub const COVERAGE: f64 = 0.8;
/// Keep probability of the envelope.
pub const KEEP: f64 = 0.8;
/// The calibration files, relative to the workspace root.
pub const SOURCES: [&str; 2] = [
    "data/benchmarks/ladder-reactions.json",
    "data/benchmarks/dft-ladder-reactions.json",
];

/// The committed weights.
pub const COMMITTED: &str = include_str!("../models/planner.json");

/// One rung's error model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RungModel {
    /// The calibration key, `method/basis`.
    pub level: String,
    /// The training examples: one per reaction.
    pub examples: Vec<Example>,
    /// The regressor of the absolute residual, Hartree.
    pub regressor: Regressor,
}

/// The weights file's model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlannerModel {
    /// [`MODEL_ID`].
    pub implementation: String,
    /// blake3 of each calibration file read, in [`SOURCES`] order.
    pub sources: Vec<String>,
    /// One model per rung.
    pub rungs: Vec<RungModel>,
    /// What the flywheel added; absent for the committed weights.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retrained: Option<model::Retrained>,
}

/// A rung as the planner saw it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    /// `method/basis`.
    pub level: String,
    /// The contract's calibrated error for the job's spin class, Hartree.
    pub contract_error: f64,
    /// The learned error centre, Hartree; `None` without a model.
    pub learned_error: Option<f64>,
    /// The learned upper end, Hartree.
    pub learned_upper: Option<f64>,
    /// The contract's predicted seconds.
    pub seconds: f64,
    /// Whether the contract admits it for this job.
    pub admitted: bool,
}

/// The inverse-mode recommendation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Allocation {
    /// The target, Hartree.
    pub target: f64,
    /// The budget, seconds, when one was given.
    pub budget_seconds: Option<f64>,
    /// The level the contract chose.
    pub default_level: String,
    /// The level the planner chooses.
    pub level: String,
    /// The learned error upper end of that level, Hartree.
    pub method_error: f64,
    /// What is left of the target for downstream terms, Hartree.
    pub remainder: f64,
    /// A starting split of the remainder over the terms a quantum step
    /// would add, each `(term, Hartree)`.
    pub downstream: Vec<(String, f64)>,
    /// Every rung considered.
    pub candidates: Vec<Candidate>,
    /// What this report is and is not.
    pub note: String,
}

/// The learned planner.
#[derive(Debug, Clone)]
pub struct LearnedPlanner {
    identity: ProviderIdentity,
    card: ModelCard,
    model: PlannerModel,
}

/// Hydrides the hydrogenation closes each element to: `XHₙ`, `n` returned.
#[must_use]
pub fn hydride_valence(z: u32) -> Option<u32> {
    Some(match z {
        3 | 9 | 11 | 17 => 1,
        4 | 8 | 12 | 16 => 2,
        5 | 7 | 13 | 15 => 3,
        6 | 14 => 4,
        _ => return None,
    })
}

/// The features of a composition: `[|n H₂|, heavy atoms, second-row heavy
/// atoms]` of its hydrogenation.
fn composition_features(heavy: &[u32], hydrogens: i64) -> Option<Vec<f64>> {
    let mut wanted = 0_i64;
    for &z in heavy {
        wanted += i64::from(hydride_valence(z)?);
    }
    let twice = wanted - hydrogens;
    let second = heavy.iter().filter(|&&z| z > 10).count();
    Some(vec![
        (twice as f64 / 2.0).abs(),
        heavy.len() as f64,
        second as f64,
    ])
}

/// The features of a molecule's hydrogenation.
///
/// # Errors
/// [`QError::Unsupported`] for an element without a hydride valence here.
pub fn molecule_features(mol: &Molecule) -> Result<Vec<f64>> {
    let heavy: Vec<u32> = mol.atoms.iter().map(|a| a.z).filter(|&z| z != 1).collect();
    let hydrogens = i64::try_from(mol.atoms.iter().filter(|a| a.z == 1).count())
        .map_err(|_| model::invalid("planner.molecule", "too many atoms"))?;
    composition_features(&heavy, hydrogens).ok_or_else(|| {
        model::out_of_distribution("an element outside Li-F and Na-Cl has no hydride valence here")
    })
}

/// Parse `"CO2 + 4 H2 -> CH4 + 2 H2O"` to its features: `[|n H₂|, heavy
/// atoms, second-row heavy atoms]` of the reactant side.
///
/// # Errors
/// [`QError::InvalidInput`] for a reaction that cannot be read.
pub fn reaction_features(reaction: &str) -> Result<Vec<f64>> {
    let bad = || model::invalid("planner.reaction", format!("cannot read {reaction:?}"));
    let (left, right) = reaction.split_once("->").ok_or_else(bad)?;
    let side = |text: &str| -> Result<(BTreeMap<u32, i64>, i64)> {
        let mut atoms = BTreeMap::new();
        let mut h2 = 0;
        for term in text.split('+') {
            let term = term.trim();
            let (count, formula) = match term.split_once(' ') {
                Some((n, f)) => (n.parse::<i64>().map_err(|_| bad())?, f.trim()),
                None => (1, term),
            };
            if formula == "H2" {
                h2 += count;
                continue;
            }
            for (z, n) in parse_formula(formula).ok_or_else(bad)? {
                *atoms.entry(z).or_insert(0) += count * n;
            }
        }
        Ok((atoms, h2))
    };
    let (reactants, h2_in) = side(left)?;
    let (_, h2_out) = side(right)?;
    let mut heavy = Vec::new();
    let mut hydrogens = 0;
    for (&z, &n) in &reactants {
        if z == 1 {
            hydrogens += n;
        } else {
            for _ in 0..n {
                heavy.push(z);
            }
        }
    }
    let mut features = composition_features(&heavy, hydrogens).ok_or_else(bad)?;
    // The reactant side's own hydrogenation need, corrected by the H2 the
    // written reaction moves; its magnitude is the feature.
    features[0] = (h2_in - h2_out).abs() as f64;
    Ok(features)
}

/// `"SiH4"` → `[(14, 1), (1, 4)]`.
fn parse_formula(formula: &str) -> Option<Vec<(u32, i64)>> {
    let chars: Vec<char> = formula.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if !chars[i].is_ascii_uppercase() {
            return None;
        }
        let mut symbol = chars[i].to_string();
        i += 1;
        if i < chars.len() && chars[i].is_ascii_lowercase() {
            symbol.push(chars[i]);
            i += 1;
        }
        let start = i;
        while i < chars.len() && chars[i].is_ascii_digit() {
            i += 1;
        }
        let count = if start == i {
            1
        } else {
            chars[start..i].iter().collect::<String>().parse().ok()?
        };
        out.push((qemicore_mol::element::atomic_number(&symbol).ok()?, count));
    }
    Some(out)
}

fn level_of(rung: &Rung) -> String {
    format!("{}/{}", rung.model_method(), rung.basis)
}

/// The level every rung's residual is measured against, as a result's
/// `plan.level` spells it: the top of the ladder.
#[must_use]
pub fn reference_level() -> String {
    level_of(qemicore_workflow::contract::reference_rung())
}

fn molecule_of(spec: &JobSpec) -> Result<Molecule> {
    let format = match spec.mol.format.as_deref() {
        Some(name) => qemicore_mol::io::Format::from_name(name)?,
        None => qemicore_mol::io::Format::classify(&spec.mol.geom)?,
    };
    qemicore_mol::io::parse(&spec.mol.geom, format, spec.mol.charge, spec.mol.mult)
}

fn seconds_of(plan: &PlanDocument) -> f64 {
    match &plan.cost {
        CostEstimate::Predicted { seconds, .. } => *seconds,
        CostEstimate::NotYet { .. } => f64::INFINITY,
    }
}

/// The planner's view of a targeted job: the default plan, every rung
/// considered, and the chosen rung, when the job is one it plans.
struct Choice {
    default: PlanDocument,
    candidates: Vec<Candidate>,
    chosen: Option<(Rung, f64)>,
}

impl PlannerModel {
    fn rung(&self, level: &str) -> Option<&RungModel> {
        self.rungs.iter().find(|r| r.level == level)
    }

    fn choose(&self, ctx: &Ctx, spec: &JobSpec) -> Result<Choice> {
        let default = plan_with_ctx(ctx, spec)?;
        let Some(contract) = default.plan.contract.as_ref() else {
            return Ok(Choice {
                default,
                candidates: Vec::new(),
                chosen: None,
            });
        };
        if contract.learned.is_some() {
            return Ok(Choice {
                default,
                candidates: Vec::new(),
                chosen: None,
            });
        }
        let class = SpinClass::of(&default.spec);
        if default.spec.mol.mult != 1 {
            return Err(model::out_of_distribution(
                "an open-shell job; the error models are closed-shell",
            ));
        }
        let features = molecule_features(&molecule_of(&default.spec)?)?;
        let (target, budget) = (contract.target, contract.budget_seconds);
        let mut candidates = Vec::new();
        let mut admitted: Vec<(Rung, f64, f64)> = Vec::new();
        for rung in LADDER {
            let mut pinned = default.spec.clone();
            rung.apply_to(&mut pinned);
            let seconds = match plan_with_ctx(ctx, &pinned) {
                Ok(plan) => seconds_of(&plan),
                Err(QError::Cancelled { .. }) => return Err(ctx.check_cancelled().unwrap_err()),
                Err(_) => f64::INFINITY,
            };
            let contract_error = effective_error_for(&rung, class);
            let ok = contract_error <= target
                && seconds.is_finite()
                && seconds >= 0.0
                && budget.is_none_or(|b| seconds <= b);
            let level = level_of(&rung);
            let (learned_error, learned_upper) = match self.rung(&level) {
                Some(model) => {
                    let answer = model.regressor.answer(&features)?;
                    if ok && !answer.in_distribution() {
                        return Err(model::out_of_distribution(format!(
                            "the molecule lies outside the {level} error model's envelope \
                             (statistic {:.4} > threshold {:.4})",
                            answer.statistic, answer.threshold
                        )));
                    }
                    let centre = answer.centre.max(0.0);
                    (Some(centre), Some(centre + answer.half_width))
                }
                None => (None, None),
            };
            if ok && let Some(upper) = learned_upper {
                admitted.push((rung, upper, seconds));
            }
            candidates.push(Candidate {
                level,
                contract_error,
                learned_error,
                learned_upper,
                seconds,
                admitted: ok,
            });
        }
        // Cheapest first, the ladder's order breaking ties.
        admitted.sort_by(|a, b| a.2.total_cmp(&b.2));
        let chosen = admitted
            .iter()
            .find(|(_, upper, _)| *upper <= target)
            .or_else(|| admitted.iter().min_by(|a, b| a.1.total_cmp(&b.1)))
            .map(|(rung, upper, _)| (*rung, *upper));
        Ok(Choice {
            default,
            candidates,
            chosen,
        })
    }
}

impl LearnedPlanner {
    /// The planner over the committed weights.
    ///
    /// # Errors
    /// As [`LearnedPlanner::from_json`].
    pub fn committed(ctx: &Ctx) -> Result<Self> {
        Self::from_json(ctx, COMMITTED)
    }

    /// The planner over a weights file, hash checked and every calibration
    /// replayed.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a file that is not a sealed planner
    /// model or does not replay.
    pub fn from_json(ctx: &Ctx, text: &str) -> Result<Self> {
        let (model, hash): (PlannerModel, String) = model::open(text, SCHEMA)?;
        if model.implementation != MODEL_ID {
            return Err(model::invalid(
                "planner.implementation",
                format!("{:?} is not {MODEL_ID:?}", model.implementation),
            ));
        }
        for rung in &model.rungs {
            rung.regressor.replay(ctx)?;
        }
        let card = card(&model, &hash);
        let version = model
            .retrained
            .as_ref()
            .map_or_else(|| "1".to_owned(), |r| r.version.clone());
        Ok(Self {
            identity: ProviderIdentity {
                id: PROVIDER_ID.to_owned(),
                version,
                kind: ProviderKind::Learned,
                model_card: Some(card.reference()?),
            },
            card,
            model,
        })
    }

    /// The model card.
    #[must_use]
    pub fn card(&self) -> &ModelCard {
        &self.card
    }

    /// The model.
    #[must_use]
    pub fn model(&self) -> &PlannerModel {
        &self.model
    }

    /// Run under the never-worse check of
    /// [`qemicore_workflow::planner::recorded`].
    ///
    /// # Errors
    /// As that function.
    pub fn recorded(&self, ctx: &Ctx, spec: &JobSpec) -> Result<Recorded<PlanDocument>> {
        planner::recorded(ctx, self, spec)
    }
}

impl WorkflowPlanner for LearnedPlanner {
    fn identity(&self) -> &ProviderIdentity {
        &self.identity
    }

    fn plan(&self, ctx: &Ctx, request: &PlanningRequest<'_>) -> Result<PlanDocument> {
        let choice = self.model.choose(ctx, request.spec)?;
        let Some((rung, _)) = choice.chosen else {
            return Ok(choice.default);
        };
        let mut pinned = choice.default.spec.clone();
        rung.apply_to(&mut pinned);
        if pinned.method == choice.default.spec.method {
            return Ok(choice.default);
        }
        plan_with_ctx(ctx, &pinned)
    }
}

/// Inverse mode for the knobs that exist; see the module documentation.
///
/// # Errors
/// [`QError::InvalidInput`] for a job whose level the contract did not
/// choose; as the planner otherwise.
pub fn allocate(ctx: &Ctx, planner: &LearnedPlanner, spec: &JobSpec) -> Result<Allocation> {
    let choice = planner.model.choose(ctx, spec)?;
    let Some(contract) = choice.default.plan.contract.as_ref() else {
        return Err(model::invalid(
            "planner.allocate",
            "the job pins its level; inverse mode needs a target",
        ));
    };
    let (level, method_error) = match choice.chosen {
        Some((rung, upper)) => (level_of(&rung), upper),
        None => (
            choice.default.plan.level.clone(),
            contract.level.minus.max(contract.level.plus),
        ),
    };
    let remainder = (contract.target - method_error).max(0.0);
    let terms = ["active_space", "factorization", "qpe"];
    let downstream = terms
        .iter()
        .map(|t| ((*t).to_owned(), remainder / terms.len() as f64))
        .collect();
    Ok(Allocation {
        target: contract.target,
        budget_seconds: contract.budget_seconds,
        default_level: choice.default.plan.level.clone(),
        level,
        method_error,
        remainder,
        downstream,
        candidates: choice.candidates,
        note: "recommendation only: the never-worse check lets a planner change `method` and \
               nothing else, so no plan is changed here and the downstream split (even, over \
               active-space truncation, factorisation rank and phase-estimation precision) is \
               a starting allocation for a quantum step, applied by nothing in this build"
            .to_owned(),
    })
}

fn card(model: &PlannerModel, hash: &str) -> ModelCard {
    let statements: Vec<String> = model
        .rungs
        .iter()
        .map(|r| model::calibration_statement(&r.level, &r.regressor))
        .collect();
    let committed = format!(
        "absolute per-reaction residuals of each ladder rung against MP2/cc-pV[DT]Z on the 21 \
         closed-shell reactions of {SOURCES:?} (computed by this engine; files {:?})",
        model.sources
    );
    let (model_id, data) = match &model.retrained {
        None => (MODEL_ID.to_owned(), committed),
        Some(r) => (
            model::retrained_id(PROVIDER_ID, &r.version),
            r.statement(&format!(
                "{committed}; each stored molecule's hydrogenation to the elements' hydrides, \
                 every species of it stored at the rung and at MP2/cc-pV[DT]Z on one geometry, \
                 its residual formed from the stored total energies"
            )),
        ),
    };
    CardText {
        model_id,
        weights_hash: hash.to_owned(),
        training_data: format!("{data}; {}", statements.join("; ")),
        validity_domain: vec![
            "closed-shell jobs whose level the accuracy contract chose (a target), not a \
             learned rung"
                .into(),
            "molecules of H, Li-F and Na-Cl, described by their hydrogenation (|n H2|, heavy \
             atoms, second-row heavy atoms) within each rung model's envelope"
                .into(),
            "proposals only among rungs the contract admits; escalation only".into(),
        ],
        out_of_distribution: "a molecule outside any admitted rung model's envelope is refused \
                              and the contract's plan stands; the envelope threshold is each \
                              model's held-out 80% quantile of the unexplained-variance \
                              fraction"
            .into(),
        fallback_conditions: vec![
            "a pinned job or a learned-rung plan (the default plan is returned)".into(),
            "an open-shell job".into(),
            "an element without a hydride valence".into(),
            "a molecule outside an admitted rung model's envelope".into(),
            "a proposal the never-worse check refuses".into(),
        ],
        deterministic_default: DETERMINISTIC_ID.to_owned(),
    }
    .card()
}

// ---------------------------------------------------------------- training

#[derive(Deserialize)]
struct CalibrationFile {
    reactions: Vec<String>,
    models: BTreeMap<String, CalibrationModel>,
}

#[derive(Deserialize)]
struct CalibrationModel {
    residuals: Vec<f64>,
}

/// The domain of one rung's regressor.
#[must_use]
pub fn domain(level: &str) -> Domain {
    Domain {
        dataset: "qemicore ladder reactions".into(),
        engine: env!("CARGO_PKG_VERSION").into(),
        method: MODEL_ID.into(),
        level: level.into(),
        reference: "MP2/cc-pV[DT]Z".into(),
        quantity: "absolute reaction-energy residual".into(),
        system_class: "closed-shell main-group reactions".into(),
        hartree: true,
    }
}

/// The training settings: 80% coverage and keep, which six held-out
/// reactions support.
#[must_use]
pub fn settings() -> Settings {
    Settings {
        coverage: COVERAGE,
        keep: KEEP,
        ..Settings::default()
    }
}

/// The examples of every rung with residuals, from the calibration files'
/// text, in [`SOURCES`] order.
///
/// # Errors
/// [`QError::InvalidInput`] for a file that does not parse or a reaction
/// that cannot be read.
pub fn examples(texts: &[&str]) -> Result<BTreeMap<String, Vec<Example>>> {
    let mut out = BTreeMap::new();
    for text in texts {
        let file: CalibrationFile = serde_json::from_str(text)
            .map_err(|e| model::invalid("planner.source", e.to_string()))?;
        for (level, calibration) in &file.models {
            if calibration.residuals.len() != file.reactions.len() {
                return Err(model::invalid("planner.source", "ragged residuals"));
            }
            let mut rows = Vec::new();
            for (reaction, residual) in file.reactions.iter().zip(&calibration.residuals) {
                rows.push(Example {
                    id: reaction.clone(),
                    group: reaction.clone(),
                    features: reaction_features(reaction)?,
                    target: residual.abs(),
                });
            }
            out.insert(level.clone(), rows);
        }
    }
    Ok(out)
}

/// Fit one rung's regressor.
///
/// # Errors
/// As [`model::train`].
pub fn fit(ctx: &Ctx, level: &str, examples: &[Example]) -> Result<Regressor> {
    model::train(ctx, examples, &domain(level), &settings())
}

/// Read the calibrations and fit every rung on the ladder that has
/// residuals: the content of `models/planner.json`.
///
/// # Errors
/// [`QError::Io`] for an unreadable file; as [`examples`] and [`fit`].
pub fn train(ctx: &Ctx) -> Result<PlannerModel> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let mut texts = Vec::new();
    for source in SOURCES {
        let path = format!("{root}/{source}");
        texts.push(std::fs::read_to_string(&path).map_err(|e| QError::Io {
            path: path.clone(),
            message: e.to_string(),
        })?);
    }
    let sources = texts
        .iter()
        .map(|t| model::weights_hash(t, "planner-source/1"))
        .collect::<Result<Vec<_>>>()?;
    let by_level = examples(&texts.iter().map(String::as_str).collect::<Vec<_>>())?;
    let mut rungs = Vec::new();
    for rung in LADDER {
        let level = level_of(&rung);
        if let Some(examples) = by_level.get(&level) {
            rungs.push(RungModel {
                regressor: fit(ctx, &level, examples)?,
                level,
                examples: examples.clone(),
            });
        }
    }
    Ok(PlannerModel {
        implementation: MODEL_ID.to_owned(),
        sources,
        rungs,
        retrained: None,
    })
}

/// Refit each rung of `base` that `added` (examples by `method/basis`
/// level) gives a new reaction for, on its committed examples plus the new
/// ones, deduplicated by id (the committed example kept), as a retrained
/// version; every other rung is kept as it is.
///
/// # Errors
/// [`QError::InvalidInput`] when no rung gains an example or `added` names
/// a level with no rung model; as [`fit`].
pub fn retrain(
    ctx: &Ctx,
    base: &PlannerModel,
    added: &BTreeMap<String, Vec<Example>>,
    retrained: model::Retrained,
) -> Result<PlannerModel> {
    if let Some(level) = added.keys().find(|l| base.rung(l).is_none()) {
        return Err(model::invalid(
            "planner.retrain",
            format!("{level} has no error model to retrain"),
        ));
    }
    let mut rungs = Vec::with_capacity(base.rungs.len());
    let mut changed = false;
    for rung in &base.rungs {
        let new = added.get(&rung.level).filter(|examples| {
            examples
                .iter()
                .any(|e| !rung.examples.iter().any(|c| c.id == e.id))
        });
        let Some(new) = new else {
            rungs.push(rung.clone());
            continue;
        };
        let examples = model::merged_examples(&rung.examples, new)?;
        changed = true;
        rungs.push(RungModel {
            regressor: fit(ctx, &rung.level, &examples)?,
            level: rung.level.clone(),
            examples,
        });
    }
    if !changed {
        return Err(model::invalid(
            "planner.retrain",
            "no rung gained a reaction it does not already have; nothing to retrain on",
        ));
    }
    Ok(PlannerModel {
        implementation: MODEL_ID.to_owned(),
        sources: base.sources.clone(),
        rungs,
        retrained: Some(retrained),
    })
}
