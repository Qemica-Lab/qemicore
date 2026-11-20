//! Jobs that name a learned Δ-rung (`task.learned`).
//!
//! # The route
//!
//! A job names a rung inline (`task.learned.rung`, the `learned-rung/1` file
//! [`qemicore_uq::learned`] writes) beside a `task.target`. A job file may
//! name it by path instead (`task.learned.model_file`), which the file's
//! reader ([`JobSpec::from_container`]) resolves into the inline form before
//! the job reaches this module, so the two are one job with one run id; an
//! unresolved path, or a path beside an inline model, is refused here. This
//! module
//! loads it (schema, content hash, replayed calibration, descriptor), reads
//! the input geometry as the rung's descriptor, lets the accuracy contract
//! consult it ([`crate::contract::learned`]) and then runs one of two jobs,
//! both through the ordinary executor:
//!
//! * **chosen**: the rung's low level, pinned, and the correction added to
//!   its energy. The interval enters `unc` as a calibrated method term
//!   labelled as the learned rung's; the low level's own method and basis
//!   terms leave the budget, since they describe its distance from the
//!   truth and the corrected energy is an estimate of the high level; the
//!   high level's own distance from the truth is not known without running
//!   it and is named in `unc.omitted`, so the absolute budget is partial
//!   rather than narrower than the high level's own would be. The run id is
//!   the low level's canonical document with the rung in it: a different
//!   number from the low level's, under a different identity.
//! * **not chosen**: the job without `task.learned`, exactly: same level,
//!   same energy to the bit, same run id. Only the record of the
//!   consultation is added to `plan.contract.learned`, with an informational
//!   warning.
//!
//! The contract acts on the rung's [`Ruling`]: the envelope and an unseen
//! element first, then the descriptor-space exchangeability test (a query
//! inside the envelope but farther from every held-out record than they are
//! from each other is `not_exchangeable`), then the target. Both
//! exchangeability p-values and their levels are recorded whatever the
//! outcome.
//!
//! # Gradients and optimisations
//!
//! `task.prop = "gradient"` and `"optimize"` beside a rung run the same
//! consultation at the input geometry. Chosen, the total gradient is the low
//! level's plus the nuclear gradient of the correction,
//! [`LearnedRung::force`] through the descriptor's Jacobian, added term by
//! term; an optimisation walks that corrected surface, the rung consulted
//! again at every geometry it evaluates, and the energy and gradient it
//! reports are the low level's plus the correction at the geometry reached.
//! The record (`plan.contract.learned`) stays the consultation at the input
//! geometry; the correction and interval in an optimisation's energy and its
//! budget term are those at the geometry reached.
//! The force's interval is recorded beside the gradient
//! (`gradient.learned`): a radius measured on held-out gradients, or
//! `uncalibrated` with the reason, never an energy term and never the energy
//! interval transferred. Not chosen, the job is the plain target job as for
//! an energy: the ladder's level runs its own gradient or optimisation, or
//! refuses it as it would without the rung. When an optimisation reaches a
//! geometry the rung's ruling does not use (outside the envelope, not
//! exchangeable, or an interval over the allowance), it stops there and the
//! plain target job runs instead, recorded under that outcome; a pinned rung
//! has no ladder and is refused. Frequencies stay refused: the rung has no
//! second derivative.
//!
//! # The descriptor
//!
//! Absent `task.learned.descriptor`, the geometry is read as the reference
//! Coulomb-matrix spectrum, as before the field existed, so those jobs keep
//! their run ids. `pair-power-means:<composition>` reads it as the smooth,
//! permutation-invariant pair power means of
//! [`qemicore_uq::learned::invariants`], which describe a molecule of more
//! than four atoms and have a Jacobian at symmetric geometries; the
//! composition is the rung's contract's and must be the molecule's.
//!
//! When a chosen rung's run then reports error terms of its own that push
//! its claim past the target, the job climbs: it is rerun as the plain
//! target job, as the contract's own escalation would, and the record says
//! `missed_after_run`.
//!
//! # A pinned learned rung
//!
//! The canonical document of a chosen rung is the low level, pinned, with
//! the rung and no target. Submitted again it is a **pinned** learned rung:
//! the model is consulted for its envelope only, and a geometry outside it
//! is refused, there being no ladder to climb for a job that pinned its
//! level. Inside, the result is the chosen rung's, under the same id.
//!
//! # What is refused
//!
//! Everything the corrected energy and gradient would not describe: a
//! property other than the energy, the gradient and an optimisation
//! (frequencies are refused by name), any other task
//! control (a cube or a set of charges would be the low level's while the
//! energy claims the high one), a method control beside the contract, and
//! every other route (cells, embedding, fragmentation, reactions, answers).
//! A rung written by another engine version is refused, as an explicit
//! split calibration is: its energies are not this build's.
//!
//! The ordinary executor dispatches here before any other door, and
//! [`crate::settings::resolve`] refuses `task.learned`, so that no other
//! door accepts it and ignores it.

use std::cell::RefCell;

use qemicore_common::ctx::Ctx;
use qemicore_common::error::{Severity, Warning};
use qemicore_common::schema::error_term::TermKind;
use qemicore_common::schema::job::{JobSpec, LearnedRungSpec, MethodSpec, TaskSpec};
use qemicore_common::schema::plan::PlanDocument;
use qemicore_common::schema::result::{
    CalcResult, LearnedForceInfo, LearnedForceInterval, LearnedRungInfo, PlanInfo, Status,
};
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_uq::learned::descriptor::{self, Contract};
use qemicore_uq::learned::forces::ForceInterval;
use qemicore_uq::learned::rung::{self, Correction, ForceAnswer, MAX_JSON_BYTES, Ruling};
use qemicore_uq::learned::{LearnedRung, invariants};
use serde_json::{Value, json};

use crate::Exports;
use crate::contract::learned::{Candidate, Consultation, Ordinary, Outcome, Request, consult, key};
use crate::contract::{Selection, SpinClass};

/// The properties a job beside a learned rung may ask for.
pub const PROPERTIES: [&str; 3] = ["energy", "gradient", "optimize"];

/// Deepest nesting a rung object may have; the file's own is five.
const MAX_DEPTH: usize = 32;
/// Most JSON nodes a rung object may have: a stored Cholesky factor at the
/// observation ceiling, and slack.
const MAX_NODES: usize = 8 << 20;

/// Whether the job names a learned rung.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task.learned.is_some()
}

/// The refusal every door but this route's gives a job that names a rung.
///
/// # Errors
/// [`QError::InvalidInput`] under `task.learned` when one is named.
pub(crate) fn refuse_unrouted(spec: &JobSpec) -> Result<()> {
    if requested(spec) {
        return Err(invalid(
            "a learned rung is consulted by the accuracy contract's learned-rung route \
             (qemicore_workflow::learned_rung::execute, and plan), which resolves the job \
             without it; this entry point runs the ordinary ladder only and would ignore it",
        ));
    }
    Ok(())
}

fn invalid(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "task.learned".into(),
        message: message.into(),
    }
}

/// The job without its rung: what runs when the rung is not chosen.
fn stripped(spec: &JobSpec) -> JobSpec {
    let mut plain = spec.clone();
    plain.task.learned = None;
    plain
}

/// Refuse everything the corrected energy would not describe.
fn validate_request(spec: &JobSpec) -> Result<()> {
    if spec.task.prop.eq_ignore_ascii_case("frequencies") {
        return Err(QError::Unsupported {
            what: "task.prop = \"frequencies\" with a learned rung: frequencies need the \
                   second derivatives of the correction, and the rung supplies its value and \
                   its gradient only, so the Hessian would be the low level's while the energy \
                   claimed the high one"
                .into(),
            hint: Some(
                "drop task.learned, or ask for the energy, the gradient or an optimisation".into(),
            ),
        });
    }
    if !PROPERTIES
        .iter()
        .any(|prop| spec.task.prop.eq_ignore_ascii_case(prop))
    {
        return Err(QError::Unsupported {
            what: format!(
                "task.prop = {:?} with a learned rung: the rung corrects the energy and its \
                 nuclear gradient, so any other property would be the low level's while the \
                 energy claimed the high one",
                spec.task.prop
            ),
            hint: Some(
                "drop task.learned, or ask for the energy, the gradient or an optimisation".into(),
            ),
        });
    }
    let others = [
        ("cell", spec.cell.is_some()),
        ("product", spec.product.is_some()),
        ("embedding", spec.embedding.is_some()),
        ("fragmentation", spec.fragmentation.is_some()),
        ("answer", spec.answer.is_some()),
        ("params", !spec.params.is_empty()),
    ];
    if let Some((block, _)) = others.iter().find(|(_, present)| *present) {
        return Err(invalid(format!(
            "a learned rung corrects the energy of one molecule at one geometry; the job \
             also carries `{block}`, which this route does not run"
        )));
    }
    let allowed = TaskSpec {
        prop: spec.task.prop.clone(),
        target: spec.task.target.clone(),
        budget: spec.task.budget.clone(),
        learned: spec.task.learned.clone(),
        intent: spec.task.intent.clone(),
        experiment: spec.task.experiment.clone(),
        ..TaskSpec::default()
    };
    if allowed != spec.task {
        return Err(invalid(
            "a learned rung admits only task.prop = \"energy\", \"gradient\" or \"optimize\", \
             task.target, task.budget, task.intent and task.experiment beside it: any other \
             task control would be computed at the low level while the energy claims the \
             high one",
        ));
    }
    if spec.task.target.is_some() && spec.method != MethodSpec::default() {
        return Err(invalid(
            "a learned rung beside a target is the contract's to choose, and the job pins \
             method controls; give one or the other",
        ));
    }
    if spec.task.target.is_none() && spec.task.budget.is_some() {
        return Err(invalid(
            "a budget is the contract's to spend and there is no task.target",
        ));
    }
    Ok(())
}

/// Bounded traversal of the caller's object before it is serialised.
fn bound(ctx: &Ctx, value: &Value, depth: usize, nodes: &mut usize) -> Result<u64> {
    *nodes += 1;
    if nodes.is_multiple_of(65_536) {
        ctx.check_cancelled()?;
    }
    if depth > MAX_DEPTH || *nodes > MAX_NODES {
        return Err(invalid(
            "the rung object exceeds the nesting or size bounds",
        ));
    }
    let mut bytes: u64 = match value {
        Value::Null | Value::Bool(_) => 5,
        Value::Number(_) => 32,
        Value::String(text) => (text.len() as u64).saturating_mul(6).saturating_add(2),
        Value::Array(_) | Value::Object(_) => 2,
    };
    match value {
        Value::Array(values) => {
            for child in values {
                bytes = bytes.saturating_add(bound(ctx, child, depth + 1, nodes)? + 1);
            }
        }
        Value::Object(values) => {
            for (name, child) in values {
                bytes = bytes
                    .saturating_add((name.len() as u64).saturating_mul(6).saturating_add(4))
                    .saturating_add(bound(ctx, child, depth + 1, nodes)?);
            }
        }
        _ => {}
    }
    if bytes > MAX_JSON_BYTES as u64 {
        return Err(QError::Unsupported {
            what: format!("a rung object over the {MAX_JSON_BYTES}-byte ceiling"),
            hint: None,
        });
    }
    Ok(bytes)
}

/// How the route reads a geometry as the rung's descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reader {
    /// The reference descriptor: the Coulomb-matrix spectrum, padded to the
    /// rung's length.
    Coulomb {
        /// The descriptor's length, the most atoms it describes.
        length: usize,
    },
    /// Pair power means of inverse distances, for one composition
    /// ([`invariants`]).
    PairPowerMeans {
        /// Atomic numbers with their counts, ascending.
        composition: Vec<(u8, usize)>,
    },
}

fn descriptor_invalid(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "task.learned.descriptor".into(),
        message: message.into(),
    }
}

/// A composition as a descriptor contract writes it: `1x2,8x1`.
fn label(composition: &[(u8, usize)]) -> String {
    composition
        .iter()
        .map(|(z, count)| format!("{z}x{count}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// The composition of `pair-power-means:<composition>`.
fn parse_composition(text: &str) -> Result<Vec<(u8, usize)>> {
    let refuse = || {
        descriptor_invalid(format!(
            "{text:?}: a job names {name}:<composition>, atomic number x count by element in \
             ascending atomic number ({name}:1x2,8x1 for water); omit the field for the \
             reference descriptor {reference}",
            name = invariants::NAME,
            reference = descriptor::NAME
        ))
    };
    let rest = text
        .strip_prefix(invariants::NAME)
        .and_then(|rest| rest.strip_prefix(':'))
        .ok_or_else(refuse)?;
    rest.split(',')
        .map(|entry| {
            let (z, count) = entry.split_once('x').ok_or_else(refuse)?;
            Ok((
                z.parse().map_err(|_| refuse())?,
                count.parse().map_err(|_| refuse())?,
            ))
        })
        .collect()
}

/// The descriptor the job reads its geometry as, which must be the one the
/// rung declares.
fn reader(learned: &LearnedRungSpec, declared: &Contract) -> Result<Reader> {
    let Some(text) = learned.descriptor.as_deref() else {
        if declared.name != descriptor::NAME || declared.version != descriptor::VERSION {
            let named = if declared.name.starts_with(invariants::NAME) {
                format!(
                    "; a rung trained on {} is read so when the job names it, \
                     task.learned.descriptor = {:?}",
                    invariants::NAME,
                    declared.name
                )
            } else {
                String::new()
            };
            return Err(invalid(format!(
                "the rung was trained on the descriptor {declared}; without \
                 task.learned.descriptor this route computes only {}/{} from the geometry{named}",
                descriptor::NAME,
                descriptor::VERSION
            )));
        }
        return Ok(Reader::Coulomb {
            length: declared.length,
        });
    };
    let composition = parse_composition(text)?;
    let contract = invariants::contract(&composition)
        .map_err(|error| descriptor_invalid(format!("{text:?}: {error}")))?;
    if contract.name != text {
        return Err(descriptor_invalid(format!(
            "{text:?}: write it {:?}, each element once, in ascending atomic number",
            contract.name
        )));
    }
    if contract != *declared {
        return Err(descriptor_invalid(format!(
            "the job reads its geometry as {contract}, and the rung was trained on {declared}"
        )));
    }
    Ok(Reader::PairPowerMeans { composition })
}

/// Load the job's rung: bounded, parsed, re-hashed, replayed, bound to the
/// descriptor the job names and to the ladder.
fn load(ctx: &Ctx, spec: &JobSpec) -> Result<(Candidate, Reader)> {
    let learned = spec
        .task
        .learned
        .as_ref()
        .ok_or_else(|| invalid("absent"))?;
    if let Some(file) = &learned.model_file {
        return Err(invalid(if learned.rung.is_null() {
            format!(
                "task.learned.model_file = {file:?} was not read: a model file is resolved \
                 by the reader of a job file, relative to that file (qemicore run and plan, \
                 JobSpec::from_container); a job that arrives without a file — the served \
                 interface, a library call — carries the model inline in task.learned.rung"
            )
        } else {
            "the job names its learned rung both inline (rung) and by file (model_file); \
             give one"
                .to_owned()
        }));
    }
    let object = &learned.rung;
    if !object.is_object() {
        return Err(invalid(
            "task.learned.rung must be the inline learned-rung/1 object, never a path or a \
             provider name",
        ));
    }
    bound(ctx, object, 0, &mut 0)?;
    let declared: Contract = object
        .pointer("/model/descriptor")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|error| invalid(format!("the rung's descriptor does not parse: {error}")))?
        .ok_or_else(|| invalid("the rung object has no model.descriptor"))?;
    let reader = reader(learned, &declared)?;
    let text = serde_json::to_string(object).map_err(|error| invalid(error.to_string()))?;
    let rung = LearnedRung::from_json(ctx, &text, &declared)?;
    if rung.model().domain.engine != env!("CARGO_PKG_VERSION") {
        return Err(invalid(format!(
            "the rung declares engine {:?}; this build is {}, and a correction fitted to \
             another build's energies is not a correction to this one's",
            rung.model().domain.engine,
            env!("CARGO_PKG_VERSION")
        )));
    }
    Ok((Candidate::new(rung)?, reader))
}

/// A geometry read as the rung's descriptor.
struct Described {
    /// The descriptor; `None` when the molecule has more atoms than the
    /// reference descriptor has entries.
    features: Option<Vec<f64>>,
    /// Its Jacobian, row-major, one row per Cartesian coordinate, when asked.
    jacobian: Option<Vec<f64>>,
    /// The atomic numbers present, ascending.
    elements: Vec<u8>,
}

/// Read `mol` as the rung's descriptor, and on request its Jacobian.
fn describe(ctx: &Ctx, reader: &Reader, mol: &Molecule, jacobian: bool) -> Result<Described> {
    let mut numbers = Vec::with_capacity(mol.atoms.len());
    for atom in &mol.atoms {
        numbers.push(u8::try_from(atom.z).map_err(|_| {
            invalid(format!(
                "atomic number {} has no learned-rung element",
                atom.z
            ))
        })?);
    }
    let mut elements = numbers.clone();
    elements.sort_unstable();
    elements.dedup();
    let coordinates: Vec<[f64; 3]> = mol
        .atoms
        .iter()
        .map(|atom| [atom.position.x, atom.position.y, atom.position.z])
        .collect();
    let read = match reader {
        Reader::Coulomb { length } => {
            if mol.atoms.len() > *length {
                return Ok(Described {
                    features: None,
                    jacobian: None,
                    elements,
                });
            }
            let charges: Vec<f64> = mol.atoms.iter().map(|atom| f64::from(atom.z)).collect();
            descriptor::run(
                ctx,
                &charges,
                &coordinates,
                &descriptor::Settings {
                    max_atoms: *length,
                    jacobian,
                },
            )?
        }
        Reader::PairPowerMeans { composition } => {
            let mut found: Vec<(u8, usize)> = Vec::new();
            for &z in &numbers {
                match found.iter_mut().find(|entry| entry.0 == z) {
                    Some(entry) => entry.1 += 1,
                    None => found.push((z, 1)),
                }
            }
            found.sort_unstable();
            if found != *composition {
                return Err(descriptor_invalid(format!(
                    "the molecule's composition is {} and the descriptor's is {}: a \
                     pair-power-means rung describes one stoichiometry",
                    label(&found),
                    label(composition)
                )));
            }
            invariants::run(
                ctx,
                &numbers,
                &coordinates,
                &invariants::Settings {
                    composition: composition.clone(),
                    jacobian,
                },
            )?
        }
    };
    Ok(Described {
        features: Some(read.features),
        jacobian: read.jacobian,
        elements,
    })
}

/// A consultation and everything that decided it.
#[derive(Debug, Clone)]
pub struct Consulted {
    /// The rung, bound to the ladder.
    pub candidate: Candidate,
    /// What the contract made of it.
    pub consultation: Consultation,
    /// The ordinary ladder's choice for the job without the rung; `None`
    /// for a pinned rung, and for a target the ladder cannot meet.
    pub ordinary: Option<Selection>,
    /// The ladder's refusal, when it could not meet the target.
    pub refusal: Option<QError>,
    /// The job's spin class.
    pub class: Option<SpinClass>,
    /// The target, in Hartree; `None` for a pinned rung.
    pub target: Option<f64>,
    /// The budget, in seconds.
    pub budget: Option<f64>,
    /// How the geometry is read as the rung's descriptor.
    pub reader: Reader,
    /// The atomic numbers present, ascending.
    pub elements: Vec<u8>,
}

impl Consulted {
    /// The record a result or plan carries.
    #[must_use]
    pub fn info(&self) -> LearnedRungInfo {
        self.consultation.info(&self.candidate)
    }

    fn chosen(&self) -> bool {
        self.consultation.outcome == Outcome::Chosen
    }

    /// The contract's claim for a correction: the high level's expected
    /// error plus its half-width.
    fn high_error_plus(&self, correction: &Correction) -> f64 {
        self.consultation.high_error + correction.half_width
    }

    /// The half-width the model was asked to meet: the allowance when the
    /// contract had one, nothing for a pinned rung.
    fn query_target(&self) -> Option<f64> {
        let allowance = self.consultation.allowance;
        (self.target.is_some() && allowance.is_finite() && allowance > 0.0).then_some(allowance)
    }

    /// The rung's answer at a geometry under the consultation's own rules:
    /// its ruling, and when that uses the rung the nuclear gradient of the
    /// correction and its interval ([`LearnedRung::force`]).
    ///
    /// # Errors
    /// The descriptor's refusals (a Jacobian at a degenerate Coulomb
    /// spectrum among them), and [`QError::Unsupported`] for a molecule the
    /// reference descriptor is too short for.
    pub fn force_at(&self, ctx: &Ctx, mol: &Molecule) -> Result<ForceAnswer> {
        let read = describe(ctx, &self.reader, mol, true)?;
        let (Some(features), Some(jacobian)) = (read.features, read.jacobian) else {
            return Err(QError::Unsupported {
                what: "a learned gradient for a molecule with more atoms than the rung's \
                       descriptor has entries"
                    .into(),
                hint: None,
            });
        };
        self.candidate.rung.force(
            &rung::Query {
                features: &features,
                elements: Some(&read.elements),
                target: self.query_target(),
            },
            &jacobian,
        )
    }
}

/// Let the accuracy contract consult the job's rung, before anything runs.
///
/// # Errors
/// The route's refusals (`validate_request`), a rung that does not load,
/// the ordinary contract's refusals other than an unreachable target, and,
/// for a pinned rung, a geometry outside the envelope.
pub fn consult_job(ctx: &Ctx, spec: &JobSpec) -> Result<Consulted> {
    ctx.check_cancelled()?;
    validate_request(spec)?;
    let stage = ctx.stage("contract/learned");
    let ctx = stage.ctx();
    let (candidate, reader) = load(ctx, spec)?;
    let Described {
        features, elements, ..
    } = describe(ctx, &reader, &crate::settings::molecule_of(spec)?, false)?;
    let class = SpinClass::of(spec);
    let predict = crate::settings::rung_predictor(spec);
    let Some(target_text) = spec.task.target.as_deref() else {
        return pinned(
            ctx,
            spec,
            candidate,
            reader,
            features.as_deref(),
            elements,
            class,
        );
    };
    let target = crate::contract::parse_target(target_text)?;
    let budget = spec
        .task
        .budget
        .as_deref()
        .map(crate::contract::parse_budget)
        .transpose()?;
    let plain = stripped(spec);
    let (ordinary, refusal) = match crate::settings::resolve_contract(&plain) {
        Ok(selection) => (selection, None),
        Err(error @ QError::TargetUnreachable { .. }) => (None, Some(error)),
        Err(error) => return Err(error),
    };
    let request = Request {
        features: features.as_deref(),
        elements: &elements,
        class,
        target,
        budget,
    };
    let consultation = consult(
        &candidate,
        &request,
        ordinary
            .as_ref()
            .map_or(Ordinary::Unreachable, Ordinary::Chosen),
        &predict,
    )?;
    ctx.check_cancelled()?;
    Ok(Consulted {
        candidate,
        consultation,
        ordinary,
        refusal,
        class,
        target: Some(target),
        budget,
        reader,
        elements,
    })
}

/// A pinned rung: the job pins the rung's low level and gives no target.
fn pinned(
    ctx: &Ctx,
    spec: &JobSpec,
    candidate: Candidate,
    reader: Reader,
    features: Option<&[f64]>,
    elements: Vec<u8>,
    class: Option<SpinClass>,
) -> Result<Consulted> {
    let mut expected = spec.clone();
    expected.method = MethodSpec::default();
    candidate.low.apply_to(&mut expected);
    if expected.method != spec.method {
        return Err(invalid(format!(
            "a learned rung without a task.target is a pinned rung, and must pin exactly its \
             low level, method.method = {:?} and method.basis = {:?}, with no other method \
             control; give a target to let the contract choose",
            candidate.low.method, candidate.low.basis
        )));
    }
    let low = key(&candidate.low);
    let refuse = |why: String| QError::Unsupported {
        what: format!(
            "the pinned learned rung {} at this geometry: {why}",
            candidate.short_hash()
        ),
        hint: Some(
            "a pinned rung has no ladder to climb; give a task.target and leave the level \
             unpinned to let the contract fall back to a computed level"
                .into(),
        ),
    };
    let Some(features) = features else {
        return Err(refuse(
            "the molecule has more atoms than the rung's descriptor has entries".into(),
        ));
    };
    let decision = candidate.rung.decide(&rung::Query {
        features,
        elements: Some(&elements),
        target: None,
    })?;
    let correction = match decision.ruling() {
        Ruling::Use(correction) => correction,
        other => return Err(refuse(pinned_reason(&other))),
    };
    let predict = crate::settings::rung_predictor(spec);
    let consultation = Consultation {
        outcome: Outcome::Chosen,
        decision: Some(decision),
        correction: Some(correction),
        high_error: f64::NAN,
        allowance: f64::NAN,
        low_seconds: predict(&candidate.low),
        reason: format!(
            "pinned: {low} plus the learned correction, inside the envelope \
             (unexplained-variance fraction {:.3e}, threshold {:.3e}), half-width {:.3e} Ha",
            correction.statistic,
            candidate.rung.model().calibration.threshold,
            correction.half_width
        ),
    };
    ctx.check_cancelled()?;
    Ok(Consulted {
        candidate,
        consultation,
        ordinary: None,
        refusal: None,
        class,
        target: None,
        budget: None,
        reader,
        elements,
    })
}

/// Why a pinned rung is refused at a geometry, in a phrase.
fn pinned_reason(ruling: &Ruling) -> String {
    match *ruling {
        Ruling::Use(_) => "used".into(),
        Ruling::Dropped(rung::DropReason::OutOfDistribution {
            statistic,
            threshold,
        }) => format!(
            "out of distribution, unexplained-variance fraction {statistic:.3e} over the \
             threshold {threshold:.3e}"
        ),
        Ruling::Dropped(rung::DropReason::UnseenElement { atomic_number }) => {
            format!("element Z = {atomic_number} is in no training record")
        }
        Ruling::Dropped(rung::DropReason::IntervalExceedsTarget { .. }) => {
            "no target was given, so no interval can exceed one".into()
        }
        Ruling::NotExchangeable {
            p_value,
            level,
            nearest_distance,
        } => format!(
            "not exchangeable with the held-out records: nearest held-out descriptor \
             {nearest_distance:.3e} away, nearest-neighbour p-value {p_value:.3} at or below \
             the level {level:.3}"
        ),
    }
}

/// The pinned low-level job a chosen rung runs.
fn low_job(spec: &JobSpec, candidate: &Candidate) -> JobSpec {
    let mut low = stripped(spec);
    low.task.target = None;
    low.task.budget = None;
    candidate.low.apply_to(&mut low);
    low
}

/// The canonical document of a chosen rung and its run id: the low level's
/// canonical document with the rung in it.
fn identity(spec: &JobSpec, low: &JobSpec) -> Result<(JobSpec, String)> {
    let mut canonical = crate::settings::resolve(low)?.spec;
    canonical.task.learned.clone_from(&spec.task.learned);
    let id = canonical.content_hash()?.short();
    Ok((canonical, id))
}

/// The level label a chosen rung reports.
fn level_label(candidate: &Candidate) -> String {
    format!(
        "{} + learned Δ [{}] -> {}",
        key(&candidate.low),
        candidate.short_hash(),
        key(&candidate.high)
    )
}

/// The plan block a chosen rung reports.
fn chosen_plan(
    spec: &JobSpec,
    consulted: &Consulted,
    info: LearnedRungInfo,
    met: bool,
) -> Result<PlanInfo> {
    let candidate = &consulted.candidate;
    let Some(target) = consulted.target else {
        return Ok(PlanInfo {
            level: level_label(candidate),
            rationale: format!(
                "pinned learned rung {}: {}",
                candidate.short_hash(),
                consulted.consultation.reason
            ),
            contract: None,
        });
    };
    let predict = crate::settings::rung_predictor(spec);
    let selection = crate::contract::selection_of(
        consulted.class,
        candidate.high,
        target,
        consulted.budget,
        &predict,
    )?
    .screened(crate::settings::molecule_of(spec).ok().as_ref());
    let mut contract = crate::execute::contract_info(&selection);
    contract.predicted_seconds = consulted.consultation.low_seconds;
    contract.met = met;
    contract.learned = Some(info);
    Ok(PlanInfo {
        level: level_label(candidate),
        rationale: format!(
            "auto <- target {:.2} kcal/mol; learned rung {} chosen: {}",
            Energy::hartree(target).as_kcal_per_mol(),
            candidate.short_hash(),
            consulted.consultation.reason
        ),
        contract: Some(contract),
    })
}

/// The part of a run's budget the contract could not know before running:
/// every term but the method and basis ones, summed linearly, as the
/// contract's own escalation reads it.
fn own_terms(result: &CalcResult) -> f64 {
    result
        .unc
        .terms
        .iter()
        .filter(|term| !matches!(term.kind, TermKind::Method | TermKind::Basis))
        .map(|term| term.minus.max(term.plus))
        .sum()
}

/// Turn the low level's result into the chosen rung's.
fn correct(result: &mut CalcResult, candidate: &Candidate, correction: &Correction) {
    result.energy.total += correction.correction;
    result
        .unc
        .terms
        .retain(|term| !matches!(term.kind, TermKind::Method | TermKind::Basis));
    let mut term = candidate.rung.error_term(correction);
    term.source = Some(format!(
        "learned rung: {}; it bounds the distance from {} only",
        term.source.unwrap_or_default(),
        key(&candidate.high)
    ));
    result.unc.push(term);
    result.unc.omitted.push(format!(
        "{}'s own error against the exact solution and the basis limit: the terms its own \
         run would report, not known without running it; the learned term bounds only the \
         distance from that level",
        key(&candidate.high)
    ));
}

/// The force record a gradient block carries.
fn force_info(
    candidate: &Candidate,
    gradient: &[f64],
    interval: &ForceInterval,
) -> LearnedForceInfo {
    LearnedForceInfo {
        model_hash: candidate.rung.hash().to_owned(),
        components: triples(gradient),
        interval: match interval {
            ForceInterval::Calibrated {
                radius,
                coverage,
                held_out,
            } => LearnedForceInterval::Calibrated {
                radius: *radius,
                coverage: *coverage,
                held_out: *held_out,
            },
            ForceInterval::Uncalibrated { reason } => LearnedForceInterval::Uncalibrated {
                reason: reason.clone(),
            },
        },
    }
}

/// A flat Cartesian gradient as one triple per atom.
fn triples(gradient: &[f64]) -> Vec<[f64; 3]> {
    gradient
        .chunks_exact(3)
        .map(|axis| [axis[0], axis[1], axis[2]])
        .collect()
}

/// The correction an optimisation beside a chosen rung adds at every
/// geometry it evaluates, and the first ruling that did not use the rung.
struct LearnedSurface<'a> {
    consulted: &'a Consulted,
    departure: RefCell<Option<Ruling>>,
}

impl crate::execute::SurfaceCorrection for LearnedSurface<'_> {
    fn at(&self, ctx: &Ctx, mol: &Molecule) -> Result<(f64, Vec<[f64; 3]>)> {
        let answer = self.consulted.force_at(ctx, mol)?;
        if let (Some(correction), Some(gradient)) = (answer.ruling.correction(), &answer.gradient) {
            return Ok((correction.correction, triples(gradient)));
        }
        let reason = pinned_reason(&answer.ruling);
        self.departure.borrow_mut().get_or_insert(answer.ruling);
        Err(QError::Unsupported {
            what: format!(
                "the optimisation beside the learned rung {} reached a geometry the rung does \
                 not answer at: {reason}",
                self.consulted.candidate.short_hash()
            ),
            hint: None,
        })
    }
}

/// The answer at a geometry, required to use the rung: the route consulted
/// it there, or walked there under a correction that did.
fn used(answer: ForceAnswer) -> Result<(Correction, Vec<f64>, ForceInterval)> {
    match (answer.ruling, answer.gradient, answer.interval) {
        (Ruling::Use(correction), Some(gradient), Some(interval)) => {
            Ok((correction, gradient, interval))
        }
        _ => Err(QError::Internal {
            location: "learned_rung::used".into(),
            message: "the rung's ruling changed between the consultation and the run at one \
                      geometry"
                .into(),
        }),
    }
}

/// The geometry a result reports: the optimised one, or the input.
fn reported_geometry(spec: &JobSpec, result: &CalcResult) -> Result<Molecule> {
    let mut mol = crate::settings::molecule_of(spec)?;
    if let Some(opt) = &result.opt {
        if opt.geometry.len() != mol.atoms.len() {
            return Err(QError::Internal {
                location: "learned_rung::reported_geometry".into(),
                message: "the optimisation block's geometry is not the molecule's".into(),
            });
        }
        for (atom, position) in mol.atoms.iter_mut().zip(&opt.geometry) {
            atom.position.x = position[0];
            atom.position.y = position[1];
            atom.position.z = position[2];
        }
    }
    Ok(mol)
}

/// Run a job that names a learned rung.
///
/// # Errors
/// As [`consult_job`], and as [`crate::execute::execute`] for the job that
/// runs; when the rung is dropped and the ladder cannot meet the target,
/// the ladder's refusal, with the rung's record appended.
pub fn execute(ctx: &Ctx, spec: &JobSpec) -> Result<CalcResult> {
    execute_with_exports(ctx, spec).map(|(result, _)| result)
}

/// [`execute`], with the files the job asked for (none: every export is
/// refused beside a learned rung, so this is always empty).
///
/// # Errors
/// As [`execute`].
#[allow(
    clippy::too_many_lines,
    reason = "one sequence: run, check, correct energy and gradient, label"
)]
pub fn execute_with_exports(ctx: &Ctx, spec: &JobSpec) -> Result<(CalcResult, Exports)> {
    let consulted = consult_job(ctx, spec)?;
    if !consulted.chosen() {
        return dropped(ctx, spec, &consulted, consulted.info());
    }
    let candidate = &consulted.candidate;
    let consulted_correction =
        consulted
            .consultation
            .correction
            .ok_or_else(|| QError::Internal {
                location: "learned_rung::execute".into(),
                message: "a chosen rung carries its correction".into(),
            })?;
    let prop = spec.task.prop.to_ascii_lowercase();
    let low = low_job(spec, candidate);
    let (_, id) = identity(spec, &low)?;
    let (mut result, exports) = if prop == "optimize" {
        let surface = LearnedSurface {
            consulted: &consulted,
            departure: RefCell::new(None),
        };
        let ran = crate::execute::execute_corrected(ctx, &low, &surface)?;
        if let Some(ruling) = surface.departure.into_inner() {
            return departed(ctx, spec, &consulted, &ruling);
        }
        ran
    } else {
        crate::execute::execute_with_exports(ctx, &low)?
    };
    let succeeded =
        result.status != Status::Fail && result.error.is_none() && result.diag.converged;
    // The correction at the geometry the result reports, with its gradient
    // when the job differentiates: the input geometry's is the consultation's.
    let force = if succeeded && prop != "energy" {
        let mol = reported_geometry(&low, &result)?;
        Some(used(consulted.force_at(ctx, &mol)?)?)
    } else {
        None
    };
    let correction = force
        .as_ref()
        .map_or(consulted_correction, |(correction, _, _)| *correction);
    let own = own_terms(&result);
    let met = consulted.target.is_none_or(|target| {
        consulted.consultation.high_error + correction.half_width + own <= target
    });
    if succeeded && !met {
        let mut info = consulted.info();
        info.chosen = false;
        Outcome::MissedAfterRun.word().clone_into(&mut info.outcome);
        info.reason = format!(
            "chosen, and the run of {} then reported {own:.3e} Ha of its own error terms, \
             which with the claim of {:.3e} Ha exceed the target; the ladder runs instead",
            key(&candidate.low),
            consulted.high_error_plus(&correction)
        );
        return dropped(ctx, spec, &consulted, info);
    }
    result.plan = chosen_plan(spec, &consulted, consulted.info(), met)?;
    result.run.id = id;
    if !succeeded {
        // The low level's failure document, under the rung's identity: no
        // correction is added to an energy that does not exist.
        result.remediation = crate::remediation::suggest(&result, spec);
        return Ok((result, exports));
    }
    correct(&mut result, candidate, &correction);
    if let Some((_, gradient, interval)) = &force {
        let block = result.gradient.as_mut().ok_or_else(|| QError::Internal {
            location: "learned_rung::execute".into(),
            message: format!("a {prop} job's result carries no gradient"),
        })?;
        if prop == "gradient" {
            // An optimisation's final gradient is already the corrected
            // surface's; a gradient job's is the low level's alone.
            let mut components = block.components.clone();
            for (triple, extra) in components.iter_mut().zip(gradient.chunks_exact(3)) {
                for (value, more) in triple.iter_mut().zip(extra) {
                    *value += more;
                }
            }
            let mut corrected =
                crate::execute::gradient_block(components, &block.method, block.step);
            corrected.charges = block.charges.take();
            *block = corrected;
        }
        block.learned = Some(force_info(candidate, gradient, interval));
    }
    if result.status == Status::Ok {
        result.status = Status::Warn;
    }
    let gradient_note = match prop.as_str() {
        "gradient" => format!(
            "; the gradient is {}'s plus the correction's, with the force interval in \
             gradient.learned",
            key(&candidate.low)
        ),
        "optimize" => format!(
            "; the geometry minimises {}'s energy plus the correction, the rung consulted at \
             every step, with the force interval at the geometry reached in gradient.learned",
            key(&candidate.low)
        ),
        _ => String::new(),
    };
    result.warnings.push(Warning {
        code: "LEARNED_RUNG_CHOSEN".into(),
        severity: Severity::Warning,
        stage: "contract/learned".into(),
        message: format!(
            "the energy is {} plus a learned correction towards {} (model {}), not a \
             computed {} energy: its interval is split-conformal on held-out records, \
             marginal, and holds only if this job is exchangeable with them, which is not \
             established; the absolute budget omits {}'s own error{gradient_note}",
            key(&candidate.low),
            key(&candidate.high),
            candidate.short_hash(),
            key(&candidate.high),
            key(&candidate.high)
        ),
    });
    result.remediation = crate::remediation::suggest(&result, spec);
    Ok((result, exports))
}

/// An optimisation that reached a geometry the rung does not answer at: the
/// plain target job, or a pinned rung's refusal.
fn departed(
    ctx: &Ctx,
    spec: &JobSpec,
    consulted: &Consulted,
    ruling: &Ruling,
) -> Result<(CalcResult, Exports)> {
    let high = key(&consulted.candidate.high);
    let (outcome, reason) = Outcome::of_ruling(ruling, &high, consulted.consultation.high_error)
        .ok_or_else(|| QError::Internal {
            location: "learned_rung::departed".into(),
            message: "a departure recorded under a ruling that uses the rung".into(),
        })?;
    if consulted.target.is_none() {
        return Err(QError::Unsupported {
            what: format!(
                "the pinned learned rung {} during the optimisation: {}",
                consulted.candidate.short_hash(),
                pinned_reason(ruling)
            ),
            hint: Some(
                "a pinned rung has no ladder to climb; give a task.target and leave the level \
                 unpinned to let the contract fall back to a computed level"
                    .into(),
            ),
        });
    }
    let mut info = consulted.info();
    info.chosen = false;
    outcome.word().clone_into(&mut info.outcome);
    info.reason = format!(
        "chosen at the input geometry, and the optimisation then reached a geometry where \
         the rung is {}: {reason}",
        outcome.word()
    );
    dropped(ctx, spec, consulted, info)
}

/// The plain target job, with the rung's record attached.
fn dropped(
    ctx: &Ctx,
    spec: &JobSpec,
    consulted: &Consulted,
    info: LearnedRungInfo,
) -> Result<(CalcResult, Exports)> {
    if let Some(refusal) = consulted.refusal.clone() {
        return Err(with_record(refusal, &info));
    }
    let plain = stripped(spec);
    let (mut result, exports) = crate::execute::execute_with_exports(ctx, &plain)?;
    result.warnings.push(Warning {
        code: "LEARNED_RUNG_NOT_CHOSEN".into(),
        severity: Severity::Info,
        stage: "contract/learned".into(),
        message: format!(
            "the learned rung {} was not used ({}): {}. The level and energy are the plain \
             target job's",
            consulted.candidate.short_hash(),
            info.outcome,
            info.reason
        ),
    });
    if let Some(contract) = result.plan.contract.as_mut() {
        contract.learned = Some(info);
    }
    Ok((result, exports))
}

/// The ladder's refusal with the rung's record appended to what it says.
fn with_record(refusal: QError, info: &LearnedRungInfo) -> QError {
    match refusal {
        QError::TargetUnreachable { target, achieved } => QError::TargetUnreachable {
            target,
            achieved: format!(
                "{achieved}. The learned rung {} was not used ({}): {}",
                &info.model_hash[..8],
                info.outcome,
                info.reason
            ),
        },
        other => other,
    }
}

/// Plan a job that names a learned rung: the consultation, and the plan of
/// the job that would run.
///
/// # Errors
/// As [`consult_job`] and [`crate::plan::plan_with_ctx`].
pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    let consulted = consult_job(ctx, spec)?;
    let info = consulted.info();
    if !consulted.chosen() {
        if let Some(refusal) = consulted.refusal.clone() {
            return Err(with_record(refusal, &info));
        }
        let mut document = crate::plan::plan_with_ctx(ctx, &stripped(spec))?;
        if let Some(contract) = document.plan.contract.as_mut() {
            contract.learned = Some(info);
        }
        return Ok(document);
    }
    let low = low_job(spec, &consulted.candidate);
    let mut document = crate::plan::plan_with_ctx(ctx, &low)?;
    let (canonical, id) = identity(spec, &low)?;
    document.run_id = id;
    document.spec = canonical;
    document.plan = chosen_plan(spec, &consulted, info, true)?;
    Ok(document)
}

/// What the capability document says about learned rungs.
pub(crate) fn capabilities() -> Value {
    json!({
        "control": "task.learned.rung, or task.learned.model_file in a job file",
        "artifact_schema": rung::SCHEMA,
        "implementation": rung::IMPLEMENTATION,
        "input": "inline object; schema, content hash, descriptor and replayed calibration (and force calibration and exchangeability reference, when stored) checked before use; no provider lookup. A job file (qemicore run/plan) may name the model by model_file, read relative to the job file into the inline form before anything else sees the job, so the run id is the model's content; both together, or an unresolved model_file in a job that arrived without a file (serve, library), are refused",
        "descriptor": {
            "default": format!("{}/{}", descriptor::NAME, descriptor::VERSION),
            "control": "task.learned.descriptor",
            "choices": [format!("{}:<composition> (version {}), e.g. {}:1x2,8x1 for water; the composition must be the molecule's and the rung's", invariants::NAME, invariants::VERSION, invariants::NAME)],
            "must_match": "the rung's declared descriptor contract (name, version, length)"
        },
        "properties": PROPERTIES,
        "requires": "task.target (the contract chooses), or the rung's low level pinned with no target (a pinned rung); prop = energy, gradient or optimize; no other task control; one molecule; a rung written by this engine version whose two levels are ladder levels",
        "chosen_when": "inside the held-out envelope, no unseen element, not rejected by the descriptor-space exchangeability test, calibrated half-width <= target - high level's expected error, low level runnable within the budget, and cheaper than the ladder's own choice (or the ladder has none)",
        "never_worse": "a rung not chosen leaves the job the plain target job: same level, energy, gradient and run id; a chosen rung whose run's own terms then miss the target, or whose optimisation reaches a geometry the rung does not answer at, is replaced by the ladder",
        "interval": "split-conformal on held-out records, marginal coverage, recorded as a calibrated method term with status unverified; the high level's own error is listed in unc.omitted",
        "exchangeability": "both conformal p-values (the envelope's rank and the nearest held-out neighbour's) with their levels, in plan.contract.learned.exchangeability",
        "record": "plan.contract.learned",
        "forces": {
            "gradient": "the low level's gradient plus the nuclear gradient of the correction through the descriptor's Jacobian, term by term",
            "optimize": "walks the low level's surface plus the correction, the rung consulted at every geometry evaluated",
            "interval": "gradient.learned: a radius on the Euclidean norm of the gradient error measured on held-out gradients, or uncalibrated with the reason; never an energy term",
            "frequencies": "refused: the rung has no second derivative"
        },
        "executor_dispatch": "qemicore_workflow::learned_rung::execute and plan; the ordinary run entry point refuses task.learned",
        "job_coverage_certified": false
    })
}
