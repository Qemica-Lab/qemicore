//! The two W4-11-measured levels' own errors, held out and keyed by the
//! heaviest row of a closed-shell job's elements: the coupled-cluster
//! composite's, and the reference rung's.
//!
//! # Why a second key
//!
//! The composite ([`super::COMPOSITE`]) is measured on the hydrogenation
//! energies of W4-11's closed-shell species. Its widest residuals are
//! hypervalent second-row molecules — SO₃, SiF₄, SO₂, AlF₃ — in a basis
//! without tight d functions, several times what it misses a first-row
//! molecule by. One pooled interval therefore overstated the error of a
//! first-row molecule and understated that of a second-row one. The models
//! here are fitted per row class ([`qemicore_uq::calibration::row`]) from
//! the same residuals: first-row, second-row, and pooled.
//!
//! The reference rung (`MP2/cc-pV[DT]Z`) has the same split, wider: it
//! misses P₄ by `+20.8` kcal/mol, with SO₃, CCl₂ and S₄ past ten, where its
//! one closed-shell interval ([`super::classes`]) claimed `−8.0/+11.3` for
//! every closed-shell job. Its residuals hold open shells too, so its models
//! are fitted on the closed-shell substrates alone
//! ([`qemicore_uq::calibration::closed_row`]); an open-shell job keeps its
//! spin-class model, whose error is set by spin contamination in either row.
//! Every rung below the reference composes its band with the reference's
//! term, so a second-row closed-shell job's claim widens at every one of
//! them.
//!
//! # The class is the specification's
//!
//! [`row_of`] reads the job's elements and nothing else: first-row when
//! every element is hydrogen to neon, second-row when the heaviest is sodium
//! to argon. It is decided before the level is chosen, so nothing a run
//! produces can move a job to the narrower figure. It is a label, not a
//! diagnostic: every molecule with a second-row element takes the width the
//! hypervalent ones set, hypervalent or not.
//!
//! # A job without a row class
//!
//! A job with an element past argon, or whose molecule cannot be read, has
//! no class. At the composite it is given the pooled model — the whole
//! closed-shell population — and the term is restricted to `out_of_domain`
//! with the reason: the population holds no such element. At the reference
//! rung it keeps the spin-class model it had, which is that same pooled
//! population's. Nothing is tightened.
//!
//! # Who gets a model at all
//!
//! Closed-shell jobs. Every member of the population is closed-shell, so an
//! open-shell job, and a selection with no job in hand, has no model here in
//! any row ([`super::COMPOSITE_CLOSED_SHELL_ONLY`]).
//!
//! # What is still not claimed
//!
//! As for the spin-class models ([`super::classes`]): every emitted term is
//! transferred as a heuristic; the validation counts are measurements on
//! W4-11; the key was chosen after the residuals were seen; a job is one
//! molecule and the statistic is a reaction energy; `coverage_verified`
//! stays false.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{
    CalibrationStatus, ErrorTerm, SplitArtifactInfo, TermKind,
};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use qemicore_uq::Calibration;
use qemicore_uq::calibration::classed::{Adoption, Bundle, Evidence, PARTITION, Rule};
use qemicore_uq::calibration::closed_row::ClosedShellRow;
use qemicore_uq::calibration::row::HeaviestRow;
pub use qemicore_uq::calibration::row::Row;

use super::classes::{HYDROGENATION, SetIdentity};
use super::{JobClass, SpinClass};

/// One level's vendored row models: where they are and how they are told.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Level {
    /// The vendored bundle, relative to the workspace root.
    pub file: &'static str,
    /// The calibration file the bundle is replayed from.
    pub residuals: &'static str,
    /// The class rule the bundle is under.
    pub rule: &'static str,
    /// The level in a sentence.
    pub what: &'static str,
    /// What sets the second-row width, to complete "takes the width ...".
    pub worst: &'static str,
}

/// The composite's row models.
pub(super) const COMPOSITE: Level = Level {
    file: "data/benchmarks/w4-11-composite-row-classes.json",
    residuals: "data/benchmarks/w4-11-composite-hydrogenation-calibration.json",
    rule: qemicore_uq::calibration::row::RULE,
    what: "the coupled-cluster composite",
    worst: "hypervalent ones set",
};
/// The reference rung's row models.
pub(super) const REFERENCE: Level = Level {
    file: "data/benchmarks/w4-11-row-classes.json",
    residuals: "data/benchmarks/w4-11-hydrogenation-calibration.json",
    rule: qemicore_uq::calibration::closed_row::RULE,
    what: "MP2/cc-pV[DT]Z",
    worst: "its worst members (P4, SO3, CCl2, S4) set",
};

/// The composite's vendored row models, relative to the workspace root.
pub const FILE: &str = COMPOSITE.file;
/// The reference rung's.
pub const REFERENCE_FILE: &str = REFERENCE.file;
/// How every reason this module records begins.
const MARKER: &str = "row-class model";
/// What is recorded on the pooled model given to a job with no row class.
const NO_ROW: &str = "the job has an element past argon, or its molecule could not be read, so \
     it has no row class; the pooled model of the whole closed-shell population is applied, \
     which holds no element past argon, and the term is out of domain for the job";

/// The row class of a job: its molecule's elements, read before anything is
/// resolved or run. `None` for an element past argon and for a molecule that
/// cannot be built.
#[must_use]
pub fn row_of(spec: &JobSpec) -> Option<Row> {
    let mol = crate::settings::molecule_of(spec).ok()?;
    Row::of_atomic_numbers(mol.atoms.iter().map(|atom| atom.z))
}

/// One population's replayed model as the contract uses it.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Adopted {
    /// The benchmark statistic as a term; demoted before a job receives it.
    pub term: ErrorTerm,
    /// The population whose model the term is.
    pub used: Row,
    /// The model's counts.
    pub evidence: Evidence,
    /// The level whose model it is.
    pub level: &'static Level,
}

impl Adopted {
    /// The larger of the two deviations, Hartree: the figure selection uses.
    pub(super) fn width(&self) -> f64 {
        self.term.minus.max(self.term.plus)
    }
}

type Models = BTreeMap<Row, std::result::Result<Adopted, String>>;

/// The composite's vendored bundle, replayed from the vendored residuals on
/// first use.
static MODELS: LazyLock<std::result::Result<Models, String>> = LazyLock::new(|| {
    super::classes::vendored_set()
        .and_then(|set| {
            load::<HeaviestRow>(
                &COMPOSITE,
                include_str!("../../../../data/benchmarks/w4-11-composite-row-classes.json"),
                set,
                &super::W4_COMPOSITE,
                &super::COMPOSITE,
            )
        })
        .map_err(|error| error.to_string())
});

/// The reference rung's vendored bundle, likewise.
static REFERENCE_MODELS: LazyLock<std::result::Result<Models, String>> = LazyLock::new(|| {
    super::classes::vendored_set()
        .and_then(|set| {
            load::<ClosedShellRow>(
                &REFERENCE,
                include_str!("../../../../data/benchmarks/w4-11-row-classes.json"),
                set,
                &super::W4_HYDROGENATION,
                super::reference_rung(),
            )
        })
        .map_err(|error| error.to_string())
});

/// Replay a row bundle of `level` from its residuals and keep one term per
/// population.
///
/// # Errors
/// Anything the replay refuses; a bundle derived from another set than
/// `set`; one at another nominal coverage than the ladder's bands; and one
/// whose model is not `rung`'s or whose engine is not this build's.
pub(super) fn load<R: Rule<Class = Row>>(
    level: &'static Level,
    json: &str,
    set: SetIdentity<'_>,
    residuals: &Calibration,
    rung: &super::Rung,
) -> Result<Models> {
    let file = level.file;
    let ctx = Ctx::new();
    let bundle = Bundle::<R>::from_json(&ctx, json, &[(level.residuals, residuals)])?;
    let recorded = bundle.provenance();
    if recorded.population_file != set.file || recorded.population_blake3 != set.blake3 {
        return Err(invalid(format!(
            "{file} was derived from {} with BLAKE3 {}, and this build's set is {} with BLAKE3 \
             {}; its labels are another set's. Re-run `{}`",
            recorded.population_file,
            recorded.population_blake3,
            set.file,
            set.blake3,
            recorded.command
        )));
    }
    super::classes::composable(bundle.coverage(), file)?;
    let record = bundle
        .quantities()
        .get(HYDROGENATION)
        .ok_or_else(|| invalid(format!("{file} holds no {HYDROGENATION} model")))?;
    let key = Calibration::key(rung.model_method(), rung.basis);
    if record.model != key {
        return Err(invalid(format!(
            "{file} measures {} and {} is {key}",
            record.model, level.what
        )));
    }
    let mut models = BTreeMap::new();
    for class in Row::ALL {
        let outcome = match bundle.adopt(HYDROGENATION, class) {
            Ok(adoption) => adopt(level, &adoption),
            Err(refusal @ QError::InvalidInput { .. }) => Err(refusal.to_string()),
            Err(other) => return Err(other),
        };
        models.insert(class, outcome);
    }
    if bundle.engine() != env!("CARGO_PKG_VERSION") {
        return Err(invalid(format!(
            "{file} was derived from residuals of engine {}, not this build's",
            bundle.engine()
        )));
    }
    Ok(models)
}

/// A replayed adoption as a benchmark term. A class the bundle answered with
/// another's model has none here: a row's figure is never borrowed.
fn adopt(level: &'static Level, adoption: &Adoption<Row>) -> std::result::Result<Adopted, String> {
    if adoption.used != adoption.requested {
        return Err(adoption.fallback.clone().unwrap_or_else(|| {
            format!(
                "the {} class has no model of its own",
                adoption.requested.label()
            )
        }));
    }
    let mut term = adoption
        .estimate
        .energy_term(TermKind::Method, None)
        .map_err(|error| error.to_string())?;
    let evidence = &adoption.evidence;
    let fitted = adoption.estimate.prediction();
    let info = term
        .calibration
        .as_mut()
        .ok_or("a recorded estimate produced a term without provenance")?;
    info.dataset = Some(level.residuals.to_owned());
    info.split_artifact = Some(SplitArtifactInfo {
        source_plan_hash: evidence.source_plan_hash.clone(),
        training_count: evidence.training,
        calibration_count: evidence.calibration,
        validation_count: evidence.validation,
        covered_count: evidence.covered,
    });
    term.source = Some(format!(
        "held-out {} model of {} residuals of {} against {} ({}; class by {}, partition \
         {PARTITION}): {} observations of closed-shell species, of which {} fit the bias, {} in \
         {} formula groups set the half-width and {} were left untouched, {} of them inside. {} \
         The reference is a published coupled-cluster benchmark, not experiment.",
        adoption.used.label(),
        fitted.request.quantity,
        level.what,
        fitted.reference,
        level.file,
        level.rule,
        evidence.members,
        evidence.training,
        evidence.calibration,
        evidence.calibration_groups,
        evidence.validation,
        evidence.covered,
        fitted.rationale,
    ));
    Ok(Adopted {
        term,
        used: adoption.used,
        evidence: evidence.clone(),
        level,
    })
}

fn models() -> Result<&'static Models> {
    MODELS.as_ref().map_err(|reason| QError::Internal {
        location: "contract::rows".into(),
        message: format!("the vendored composite row models do not replay: {reason}"),
    })
}

fn reference_models() -> Result<&'static Models> {
    REFERENCE_MODELS
        .as_ref()
        .map_err(|reason| QError::Internal {
            location: "contract::rows".into(),
            message: format!("the vendored reference row models do not replay: {reason}"),
        })
}

/// The population a job's model is taken from: its row class, or the pooled
/// one when it has none.
const fn requested(class: JobClass) -> Row {
    match class.row {
        Some(row) => row,
        None => Row::Pooled,
    }
}

/// The composite's held-out model for a job: its row class's, or the pooled
/// one for a closed-shell job with no row class.
///
/// # Errors
/// A vendored bundle that does not replay; a job that is not known to be
/// closed-shell; a class with no model of its own.
pub(super) fn composite(class: JobClass) -> Result<&'static Adopted> {
    if class.spin != Some(SpinClass::ClosedShell) {
        return Err(invalid(super::COMPOSITE_CLOSED_SHELL_ONLY.to_owned()));
    }
    match models()?.get(&requested(class)) {
        Some(Ok(adopted)) => Ok(adopted),
        Some(Err(reason)) => Err(invalid(reason.clone())),
        None => Err(invalid(format!("{FILE} holds no {HYDROGENATION} model"))),
    }
}

/// The reference rung's held-out model for a closed-shell job with a row
/// class: that class's. `None` for every other job — an open shell, a job
/// with no row class, no job in hand — whose model is the spin-class one
/// ([`super::classes::reference`]).
///
/// # Errors
/// A vendored bundle that does not replay; a row class with no model of its
/// own, which is never answered with another's.
pub(super) fn reference(class: JobClass) -> Result<Option<&'static Adopted>> {
    let (Some(SpinClass::ClosedShell), Some(row)) = (class.spin, class.row) else {
        return Ok(None);
    };
    if row == Row::Pooled {
        return Ok(None);
    }
    match reference_models()?.get(&row) {
        Some(Ok(adopted)) => Ok(Some(adopted)),
        Some(Err(reason)) => Err(invalid(reason.clone())),
        None => Err(invalid(format!(
            "{REFERENCE_FILE} holds no {HYDROGENATION} model"
        ))),
    }
}

/// How the reference rung's own error is known for a job [`reference`] has
/// a model for, for the rationale. `None` for every other job.
pub(super) fn describe_reference(class: JobClass) -> Option<String> {
    let kcal = |hartree: f64| Energy::hartree(hartree).as_kcal_per_mol();
    let adopted = reference(class).ok()??;
    let info = adopted.term.calibration.as_ref()?;
    let whose = match adopted.used {
        Row::FirstRow => "of hydrogen to neon",
        Row::SecondRow => "with a sodium-to-argon element",
        Row::Pooled => "of every row to argon",
    };
    let evidence = &adopted.evidence;
    Some(format!(
        "held-out {} model -{:.1}/+{:.1} kcal/mol at nominal {:.0}% against {} on {} \
         hydrogenation energies of closed-shell species {whose} ({} fit the bias, {} in {} \
         formula groups set the width, {}/{} untouched ones inside); the class is the job's \
         multiplicity and elements and nothing else",
        adopted.used.label(),
        kcal(adopted.term.minus),
        kcal(adopted.term.plus),
        100.0 * info.nominal_coverage,
        info.reference,
        evidence.members,
        evidence.training,
        evidence.calibration,
        evidence.calibration_groups,
        evidence.covered,
        evidence.validation,
    ))
}

/// How the composite's own error is known, for the rationale.
pub(super) fn describe(class: JobClass) -> String {
    let kcal = |hartree: f64| Energy::hartree(hartree).as_kcal_per_mol();
    let Ok(adopted) = composite(class) else {
        return "no held-out model".to_owned();
    };
    let Some(info) = adopted.term.calibration.as_ref() else {
        return "no held-out model".to_owned();
    };
    let whose = match adopted.used {
        Row::FirstRow => "of hydrogen to neon",
        Row::SecondRow => "with a sodium-to-argon element",
        Row::Pooled => "of every row to argon",
    };
    let evidence = &adopted.evidence;
    let mut text = format!(
        "held-out {} model -{:.1}/+{:.1} kcal/mol at nominal {:.0}% against {} on {} \
         hydrogenation energies of closed-shell species {whose} ({} fit the bias, {} in {} \
         formula groups set the width, {}/{} untouched ones inside), measured at this job: \
         frozen core, density-fitted; the class is the job's elements and nothing else",
        adopted.used.label(),
        kcal(adopted.term.minus),
        kcal(adopted.term.plus),
        100.0 * info.nominal_coverage,
        info.reference,
        evidence.members,
        evidence.training,
        evidence.calibration,
        evidence.calibration_groups,
        evidence.covered,
        evidence.validation,
    );
    if class.row.is_none() {
        text.push_str("; ");
        text.push_str(NO_ROW);
    }
    text
}

/// The model `term` is, when it is one of these bit for bit.
fn find(term: &ErrorTerm) -> Option<&'static Adopted> {
    let matches = |adopted: &&Adopted| {
        let (Some(expected), Some(info)) = (&adopted.term.calibration, &term.calibration) else {
            return false;
        };
        term.kind == adopted.term.kind
            && info.split_artifact.is_some()
            && info.split_artifact == expected.split_artifact
            && info.estimator.is_some()
            && info.estimator == expected.estimator
            && info.dataset == expected.dataset
            && info.model == expected.model
            && info.reference == expected.reference
            && info.quantity == expected.quantity
            && info.sample_count == expected.sample_count
            && info.nominal_coverage.to_bits() == expected.nominal_coverage.to_bits()
            && term.minus.to_bits() == adopted.term.minus.to_bits()
            && term.plus.to_bits() == adopted.term.plus.to_bits()
    };
    [models(), reference_models()]
        .into_iter()
        .filter_map(Result::ok)
        .flat_map(BTreeMap::values)
        .flatten()
        .find(matches)
}

/// Whether a stored term is one of this build's row models.
pub(super) fn is_current(term: &ErrorTerm) -> bool {
    find(term).is_some()
}

/// Record on a contract term which row's model it is and how the class was
/// decided. Only this module's terms are touched. A pooled model given to a
/// job with no row class is restricted to `out_of_domain`; no status is ever
/// raised here.
pub(super) fn record(class: JobClass, term: &mut ErrorTerm) {
    let Some(adopted) = find(term) else {
        return;
    };
    let Some(info) = term.calibration.as_mut() else {
        return;
    };
    let decided = match class.row {
        Some(Row::FirstRow) => {
            "every element of the job is hydrogen to neon, read from the specification before \
             anything ran"
        }
        Some(Row::SecondRow) => {
            "the job's heaviest element is sodium to argon, read from the specification before \
             anything ran"
        }
        Some(Row::Pooled) | None => NO_ROW,
    };
    info.reasons.push(format!(
        "{MARKER} ({}, {}): {decided}; the held-out {} model of {} is applied. The label is \
         the elements and nothing else: every molecule with a second-row element takes the \
         width {}, and the label does not establish single-reference character, that this \
         molecule is exchangeable with the benchmark's members of the class, or any coverage",
        adopted.level.rule,
        adopted.level.file,
        adopted.used.label(),
        adopted.level.what,
        adopted.level.worst,
    ));
    if class.row.is_none() {
        info.status = CalibrationStatus::OutOfDomain;
    }
}

/// What the capabilities document says about these models: read from the
/// replayed bundle, so the advertised figures are the ones a contract uses.
#[must_use]
pub fn capabilities() -> serde_json::Value {
    let kcal = |hartree: f64| Energy::hartree(hartree).as_kcal_per_mol();
    let population = |row: Row| -> serde_json::Value {
        let class = JobClass {
            spin: Some(SpinClass::ClosedShell),
            row: (row != Row::Pooled).then_some(row),
        };
        match composite(class) {
            Ok(adopted) => serde_json::json!({
                "members": adopted.evidence.members,
                "training": adopted.evidence.training,
                "calibration": adopted.evidence.calibration,
                "calibration_formula_groups": adopted.evidence.calibration_groups,
                "validation": adopted.evidence.validation,
                "validation_inside": adopted.evidence.covered,
                "minus_kcal_mol": kcal(adopted.term.minus),
                "plus_kcal_mol": kcal(adopted.term.plus),
            }),
            Err(refusal) => serde_json::json!({"model": null, "refused": refusal.to_string()}),
        }
    };
    let rung = super::COMPOSITE;
    serde_json::json!({
        "level": rung.described(),
        "job": {
            "method.method": rung.method,
            "method.basis": rung.basis,
            "method.focal_point.basis": rung.focal_point,
            "method.frozen_core": super::COMPOSITE_FROZEN_CORE,
            "engine.fock": "df",
        },
        "artifact": FILE,
        "artifact_schema": qemicore_uq::calibration::row::SCHEMA,
        "residuals": COMPOSITE.residuals,
        "rule": COMPOSITE.rule,
        "partition": PARTITION,
        "quantity": HYDROGENATION,
        "population": "the closed-shell species of W4-11 (substrate multiplicity 1), each run as the job above",
        "class_decided_from": "the job's elements alone, before the level is chosen: first-row when every element is hydrogen to neon, second-row when the heaviest is sodium to argon",
        "first_row": population(Row::FirstRow),
        "second_row": population(Row::SecondRow),
        "pooled": population(Row::Pooled),
        "no_row_class": "an element past argon, or an unreadable molecule: the pooled model, out_of_domain with the reason",
        "open_shell": super::COMPOSITE_CLOSED_SHELL_ONLY,
        "no_job_in_hand": "no model: the class is not known to be closed-shell",
        "eligible_when": "mol.mult = 1; engine.fock absent or df; method.frozen_core absent or conventional; no engine.grid; the fitted coupled-cluster methods admit the size; within task.budget when one is set",
        "measured_against_the_reference_rung": false,
        "composed_with_another_term": false,
        "widest_residuals": "second-row hypervalent molecules (SO3, SiF4, SO2, AlF3) in a basis without tight d functions; they set the second-row width, which every molecule with a second-row element takes",
        "key_chosen_after_the_residuals_were_seen": true,
        "focal_point_additivity": "inside the measured interval: the residuals are of the composite as it runs",
        "chemical_classifier": false,
        "job_coverage_certified": false
    })
}

/// What the capabilities document says about the reference rung's row
/// models, read from the replayed bundle.
#[must_use]
pub fn reference_capabilities() -> serde_json::Value {
    let kcal = |hartree: f64| Energy::hartree(hartree).as_kcal_per_mol();
    let population = |row: Row| -> serde_json::Value {
        match reference_models().map(|models| models.get(&row)) {
            Ok(Some(Ok(adopted))) => serde_json::json!({
                "members": adopted.evidence.members,
                "training": adopted.evidence.training,
                "calibration": adopted.evidence.calibration,
                "calibration_formula_groups": adopted.evidence.calibration_groups,
                "validation": adopted.evidence.validation,
                "validation_inside": adopted.evidence.covered,
                "minus_kcal_mol": kcal(adopted.term.minus),
                "plus_kcal_mol": kcal(adopted.term.plus),
            }),
            Ok(Some(Err(refusal))) => serde_json::json!({"model": null, "refused": refusal}),
            Ok(None) => serde_json::json!({"model": null}),
            Err(refusal) => serde_json::json!({"model": null, "refused": refusal.to_string()}),
        }
    };
    serde_json::json!({
        "level": REFERENCE.what,
        "artifact": REFERENCE.file,
        "artifact_schema": qemicore_uq::calibration::closed_row::SCHEMA,
        "residuals": REFERENCE.residuals,
        "rule": REFERENCE.rule,
        "partition": PARTITION,
        "quantity": HYDROGENATION,
        "population": "the closed-shell substrates of W4-11 (multiplicity 1); the open-shell ones are recorded with no label and fit nothing here",
        "class_decided_from": "the job's multiplicity and elements alone: closed-shell and first-row when every element is hydrogen to neon, closed-shell and second-row when the heaviest is sodium to argon",
        "first_row": population(Row::FirstRow),
        "second_row": population(Row::SecondRow),
        "pooled_not_used": population(Row::Pooled),
        "no_row_class": "a closed-shell job with an element past argon keeps the closed-shell spin-class model, which is the pooled population's",
        "open_shell": "the open-shell spin-class model, in either row: the level's error on open shells is set by spin contamination, and the second-row open shells are too few to fit",
        "no_job_in_hand": "the spin-class model",
        "composed_into": "every rung below the reference, whose claim is its band against the reference plus this term",
        "widest_residuals": "P4 (+20.8 kcal/mol), SO3, CCl2 and S4; they set the second-row width, which every closed-shell molecule with a second-row element takes",
        "key_chosen_after_the_residuals_were_seen": true,
        "chemical_classifier": false,
        "job_coverage_certified": false
    })
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "contract.row_class".into(),
        message,
    }
}
