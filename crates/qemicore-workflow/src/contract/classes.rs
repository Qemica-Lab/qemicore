//! The reference rung's own error, held out and keyed by the job's spin class.
//!
//! # What changed, and what did not
//!
//! The reference rung's distance from W4-11 used to be one figure: a
//! same-sample band over all 126 hydrogenation energies, whatever the job.
//! It is now one of three held-out models from
//! `data/benchmarks/w4-11-spin-classes.json`
//! ([`qemicore_uq::calibration::classed`]): closed-shell, open-shell, or
//! pooled when no class is in hand. Held out means what it says there: the
//! bias is fitted on one part of a class, the half-width on a second, and a
//! third is only assessed.
//!
//! The rungs below the reference are unchanged: each is still a same-sample
//! band against the reference rung over 21 closed-shell reactions, and the
//! rationale says so. A rung's error against the truth is still its band
//! **plus** the reference's own error, now the class's, so no rung claims to
//! beat the level it was measured against in any class.
//!
//! # The class is the specification's
//!
//! [`SpinClass::of`] reads `mol.mult` and nothing else: closed-shell exactly
//! when it is one. It is decided before the level is chosen, so nothing a run
//! produces can move a job to the class with the narrower figure. It is a
//! label, not a diagnostic: a singlet whose reference is not dominant is
//! closed-shell here, and the recorded reason says the label establishes
//! nothing about that.
//!
//! # A class without a model
//!
//! When a class has too few calibration groups for the coverage the bundle
//! records it as unsupported, and the pooled model is used with that reason
//! on the term. When the pooled population has none either there is no
//! figure: the error is infinite, no level is selected, and the selection is
//! a refusal. Nothing is tightened to fill the gap.
//!
//! # The rungs below the reference, for an open-shell job
//!
//! Their bands were measured on closed-shell reactions only, so the
//! open-shell class has no member in them at all. There is nothing narrower
//! or wider to substitute: the closed-shell band is transferred with its
//! width unchanged, the term is restricted to `out_of_domain`, and the reason
//! says why. A closed-shell job's band stays `unverified`.
//!
//! # What this reader holds the bundle to
//!
//! The replay ([`ClassBundle::from_json`]) rebuilds every model from the
//! vendored residuals and refuses a changed residual, a moved observation, a
//! missing class and a label that is not its recorded multiplicity's. Two
//! more things are refused here: a bundle derived from another `w4-11.json`
//! than the one the geometry envelope was derived from, by the BLAKE3 hash
//! both record, and a bundle at another nominal coverage than the ladder
//! bands it is added to.
//!
//! The recorded multiplicities and formulas themselves are **not** held to
//! the set here. That needs `w4-11.json`, and the set's geometries are not
//! compiled into the engine ([`super::envelope`] makes the same choice). A
//! bundle whose multiplicities, labels, partitions and summaries were all
//! rewritten consistently would therefore replay. It is caught where the set
//! is in hand: `calibrate --set w4-11-classes --check`, the tool's
//! byte-equality test, and `tests/tests/contract_spin_class.rs`, which
//! recomputes every label from the set.
//!
//! # What is still not claimed
//!
//! Every emitted term is transferred as a heuristic with status `unverified`
//! or `out_of_domain`; the validation counts are measurements on W4-11; a job
//! is one molecule and the statistic is a reaction energy; and
//! `coverage_verified` stays false.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::LazyLock;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{
    CalibrationStatus, ErrorTerm, SplitArtifactInfo, TermKind,
};
use qemicore_common::schema::job::JobSpec;
use qemicore_common::units::Energy;
use qemicore_common::{QError, Result};
use qemicore_uq::Calibration;
use qemicore_uq::calibration::classed::{Adoption, Class, ClassBundle, Evidence, PARTITION, RULE};

#[cfg(test)]
mod tests;

/// The vendored class models, relative to the workspace root.
pub const FILE: &str = "data/benchmarks/w4-11-spin-classes.json";
/// The quantity the contract composes into a relative-energy claim.
pub const HYDROGENATION: &str = "hydrogenation energy";
/// The other quantity, reported beside it and never composed. It is the
/// wider of the two for the closed-shell and pooled populations and the
/// narrower for the open-shell one, so it is not a worst case.
pub const ATOMIZATION: &str = "total atomization energy";
/// The calibration files the bundle is replayed from.
const HYDROGENATION_FILE: &str = "data/benchmarks/w4-11-hydrogenation-calibration.json";
const ATOMIZATION_FILE: &str = "data/benchmarks/w4-11-calibration.json";
/// How every reason this module records begins.
const MARKER: &str = "spin-class model";
/// The calibrations of the rungs below the reference. Every reaction in them
/// is between closed-shell species: an open-shell class has no member there.
const CLOSED_SHELL_LADDERS: [&str; 2] = [
    "data/benchmarks/ladder-reactions.json",
    "data/benchmarks/dft-ladder-reactions.json",
];
/// What is recorded on such a band for an open-shell job. No open-shell band
/// exists to fall back from, so the closed-shell one is transferred with its
/// width unchanged and the term is restricted to `out_of_domain`.
const OPEN_SHELL_LADDER: &str = "the job is open-shell: mol.mult is above 1, read from the \
     specification before anything ran; this band against the reference rung was measured on \
     closed-shell reactions only and no open-shell one exists, so it is transferred with its \
     width unchanged and is out of domain for the job";

/// A job's spin class, decided from its specification alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpinClass {
    /// Multiplicity one.
    ClosedShell,
    /// Any higher multiplicity.
    OpenShell,
}

impl SpinClass {
    /// The class of a multiplicity under `substrate-multiplicity/1`. `None`
    /// for zero, which is not a multiplicity and which the resolver refuses.
    #[must_use]
    pub const fn of_multiplicity(multiplicity: u32) -> Option<Self> {
        match Class::of_multiplicity(multiplicity) {
            Some(Class::ClosedShell) => Some(Self::ClosedShell),
            Some(Class::OpenShell) => Some(Self::OpenShell),
            Some(Class::Pooled) | None => None,
        }
    }

    /// The class of a job: its `mol.mult`, read before anything is resolved
    /// or run. The method, the reference flavour and the result play no part.
    #[must_use]
    pub const fn of(spec: &JobSpec) -> Option<Self> {
        Self::of_multiplicity(spec.mol.mult)
    }

    /// The class in a sentence.
    #[must_use]
    pub const fn label(self) -> &'static str {
        self.class().label()
    }

    const fn class(self) -> Class {
        match self {
            Self::ClosedShell => Class::ClosedShell,
            Self::OpenShell => Class::OpenShell,
        }
    }
}

/// The population a selection asks for: the job's class, or the pooled one
/// when no job is in hand.
const fn requested(class: Option<SpinClass>) -> Class {
    match class {
        Some(class) => class.class(),
        None => Class::Pooled,
    }
}

/// One population's replayed model as the contract uses it.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Adopted {
    /// The benchmark statistic as a term: calibrated basis, nominal coverage,
    /// estimator and split-artifact records. A job never receives it as is;
    /// [`super::unverified_contract_term`] demotes it first.
    pub term: ErrorTerm,
    /// The population asked for.
    pub requested: Class,
    /// The population whose model the term is.
    pub used: Class,
    /// Why `used` is not `requested`, when it is not.
    pub fallback: Option<String>,
    /// The model's counts.
    pub evidence: Evidence,
}

impl Adopted {
    /// The larger of the two deviations, Hartree: the figure selection uses.
    pub(super) fn width(&self) -> f64 {
        self.term.minus.max(self.term.plus)
    }
}

/// Every population of both quantities, replayed once: the model, or why
/// there is none.
#[derive(Debug)]
pub(super) struct Models {
    /// The bundle's file, for the reasons recorded on its terms.
    file: &'static str,
    adopted: BTreeMap<(&'static str, Class), std::result::Result<Adopted, String>>,
}

/// The benchmark set a bundle's labels must have been derived from: its file
/// and the BLAKE3 hash of that file's bytes.
#[derive(Debug, Clone, Copy)]
pub(super) struct SetIdentity<'a> {
    /// The set's file, relative to the workspace root.
    pub file: &'a str,
    /// BLAKE3 of its bytes, lower-case hexadecimal.
    pub blake3: &'a str,
}

/// The W4-11 set as this build identifies it without holding it: the file and
/// hash the vendored geometry envelope was derived from.
pub(super) fn vendored_set() -> Result<SetIdentity<'static>> {
    let population = super::envelope::population(super::envelope::W4_11).ok_or_else(|| {
        invalid(format!(
            "{} does not validate or holds no {} population, so the set {FILE} must have been \
             derived from cannot be identified",
            super::envelope::FILE,
            super::envelope::W4_11
        ))
    })?;
    Ok(SetIdentity {
        file: &population.source_file,
        blake3: &population.source_blake3,
    })
}

/// The vendored bundle, replayed from the vendored residuals on first use.
/// The replay runs under its own unlimited context, outside any job's budget:
/// what is kept is six small terms, and the artifacts are dropped.
static MODELS: LazyLock<std::result::Result<Models, String>> = LazyLock::new(|| {
    vendored_set()
        .and_then(|set| {
            load(
                include_str!("../../../../data/benchmarks/w4-11-spin-classes.json"),
                set,
                &super::W4,
                &super::W4_HYDROGENATION,
            )
        })
        .map_err(|error| error.to_string())
});

/// Replay a bundle from the two calibrations it names and keep one term per
/// population. Recorded estimates are kept, not the artifacts: an artifact
/// answers one query at a time out of a shared region and can refuse a second
/// caller, which a static shared by every job must never do.
///
/// `set` is the benchmark set the labels must have been derived from. Its
/// species are not at hand here, so the recorded multiplicities are held to
/// it by the hash of its bytes and no further; see the module documentation.
///
/// # Errors
/// Anything the replay refuses; a bundle derived from another set than `set`;
/// one at another nominal coverage than the ladder bands it is composed with;
/// and one whose model is not the reference rung's or whose engine is not
/// this build's.
pub(super) fn load(
    json: &str,
    set: SetIdentity<'_>,
    atomization: &Calibration,
    hydrogenation: &Calibration,
) -> Result<Models> {
    load_bundle(
        json,
        set,
        &Source {
            file: FILE,
            calibrations: &[
                (ATOMIZATION_FILE, atomization),
                (HYDROGENATION_FILE, hydrogenation),
            ],
            quantities: &[HYDROGENATION, ATOMIZATION],
            rung: super::reference_rung(),
            whose: "the reference rung",
            dataset: None,
        },
    )
}

/// What a bundle is replayed from and held to: its file, the calibrations it
/// names, the quantities it must hold and the rung it must measure.
pub(super) struct Source<'a> {
    /// The bundle's file, relative to the workspace root.
    pub file: &'static str,
    /// The calibration files it names, with their contents.
    pub calibrations: &'a [(&'a str, &'a Calibration)],
    /// The quantities it must hold a model of.
    pub quantities: &'a [&'static str],
    /// The rung whose residuals it must be.
    pub rung: &'a super::Rung,
    /// That rung in a refusal's words.
    pub whose: &'a str,
    /// The calibration file recorded on every term as its dataset, when the
    /// bundle's terms name one of their own. `None` leaves the record to
    /// [`super::unverified_contract_term`], as the reference rung's always
    /// was.
    pub dataset: Option<&'static str>,
}

/// [`load`] for any rung's bundle: replayed from `source.calibrations`, held
/// to `set`, to the ladder's coverage and to `source.rung`.
///
/// # Errors
/// As [`load`].
pub(super) fn load_bundle(json: &str, set: SetIdentity<'_>, source: &Source<'_>) -> Result<Models> {
    let ctx = Ctx::new();
    let file = source.file;
    let bundle = ClassBundle::from_json(&ctx, json, source.calibrations)?;
    derived_from(&bundle, set, file)?;
    composable(bundle.coverage(), file)?;
    let level = Calibration::key(source.rung.method, source.rung.basis);
    let mut adopted = BTreeMap::new();
    for &quantity in source.quantities {
        let record = bundle
            .quantities()
            .get(quantity)
            .ok_or_else(|| invalid(format!("{file} holds no {quantity} model")))?;
        if record.model != level {
            return Err(invalid(format!(
                "{file} measures {} and {} is {level}",
                record.model, source.whose
            )));
        }
        for class in Class::ALL {
            let outcome = match bundle.adopt(quantity, class) {
                Ok(adoption) => Ok(adopt(&adoption, file, source.dataset)?),
                // No model for the class and none pooled: kept as the reason.
                Err(refusal @ QError::InvalidInput { .. }) => Err(refusal.to_string()),
                Err(other) => return Err(other),
            };
            adopted.insert((quantity, class), outcome);
        }
    }
    if bundle.engine() != env!("CARGO_PKG_VERSION") {
        return Err(invalid(format!(
            "{file} was derived from residuals of engine {}, not this build's",
            bundle.engine()
        )));
    }
    Ok(Models { file, adopted })
}

/// Refuse a bundle whose labels were derived from another set than `set`:
/// another file, or other bytes under the same name.
fn derived_from(bundle: &ClassBundle, set: SetIdentity<'_>, file: &str) -> Result<()> {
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
    Ok(())
}

/// Refuse a nominal coverage that is not, bit for bit, the coverage of every
/// band the reference figure is added to. A sum of a 90% band and an 80%
/// figure is a claim at neither level.
pub(super) fn composable(coverage: f64, file: &str) -> Result<()> {
    let reference = super::reference_rung();
    for rung in super::LADDER.iter().filter(|rung| *rung != reference) {
        let Some(band) = super::calibration_for(rung).model(rung.model_method(), rung.basis) else {
            continue;
        };
        if band.coverage.to_bits() != coverage.to_bits() {
            return Err(invalid(format!(
                "{file} holds models at nominal coverage {coverage}, and the band of {}/{} \
                 they would be added to is at {}; the two are composed and must be at one level",
                rung.model_method(),
                rung.basis,
                band.coverage
            )));
        }
    }
    Ok(())
}

/// A replayed adoption as a benchmark term, with the artifact's counts and a
/// source that says which population it is and how it was fitted.
fn adopt(adoption: &Adoption, file: &str, dataset: Option<&str>) -> Result<Adopted> {
    let mut term = adoption.estimate.energy_term(TermKind::Method, None)?;
    let evidence = &adoption.evidence;
    let fitted = adoption.estimate.prediction();
    let info = term.calibration.as_mut().ok_or_else(|| QError::Internal {
        location: "contract::classes".into(),
        message: "a recorded estimate produced a term without provenance".into(),
    })?;
    if let Some(dataset) = dataset {
        info.dataset = Some(dataset.to_owned());
    }
    info.split_artifact = Some(SplitArtifactInfo {
        source_plan_hash: evidence.source_plan_hash.clone(),
        training_count: evidence.training,
        calibration_count: evidence.calibration,
        validation_count: evidence.validation,
        covered_count: evidence.covered,
    });
    term.source = Some(format!(
        "held-out {} model of {} residuals against {} ({file}; class by {RULE}, partition \
         {PARTITION}): {} observations, of which {} fit the bias, {} in {} formula groups set the \
         half-width and {} were left untouched, {} of them inside. {} The reference is a \
         published coupled-cluster benchmark, not experiment.",
        adoption.used.label(),
        fitted.request.quantity,
        fitted.reference,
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
        requested: adoption.requested,
        used: adoption.used,
        fallback: adoption.fallback.clone(),
        evidence: evidence.clone(),
    })
}

impl Models {
    /// The model for a population of a quantity.
    ///
    /// # Errors
    /// The recorded reason when neither the class nor the pooled population
    /// supports the coverage.
    pub(super) fn get(&self, quantity: &'static str, class: Class) -> Result<&Adopted> {
        match self.adopted.get(&(quantity, class)) {
            Some(Ok(adopted)) => Ok(adopted),
            Some(Err(reason)) => Err(invalid(reason.clone())),
            None => Err(invalid(format!("{} holds no {quantity} model", self.file))),
        }
    }

    /// The model `term` is, when it is one of these bit for bit, with its
    /// estimator and artifact records. A fallback is found under the
    /// population that asked for it.
    fn find(&self, term: &ErrorTerm, requested: Class) -> Option<&Adopted> {
        let matches = |adopted: &&Adopted| {
            let (Some(expected), Some(info)) = (&adopted.term.calibration, &term.calibration)
            else {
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
        let all = || self.adopted.values().flatten();
        all()
            .filter(|adopted| adopted.requested == requested)
            .find(matches)
            .or_else(|| all().find(matches))
    }
}

fn models() -> Result<&'static Models> {
    MODELS.as_ref().map_err(|reason| QError::Internal {
        location: "contract::classes".into(),
        message: format!("the vendored class models do not replay: {reason}"),
    })
}

/// The reference rung's held-out hydrogenation model for a job's class: the
/// class's own, or the pooled one with the reason when the class has none.
///
/// # Errors
/// A vendored bundle that does not replay, or no model for the class and
/// none pooled.
pub(super) fn reference(class: Option<SpinClass>) -> Result<&'static Adopted> {
    models()?.get(HYDROGENATION, requested(class))
}

/// The same population's atomization model, reported beside the
/// hydrogenation figure: the wider of the two for the closed-shell and pooled
/// populations, the narrower for the open-shell one. `None` when there is
/// none to report.
pub(super) fn atomization(class: Option<SpinClass>) -> Option<&'static Adopted> {
    models().ok()?.get(ATOMIZATION, requested(class)).ok()
}

/// Whether a stored term is one of this build's class models.
pub(super) fn is_current(term: &ErrorTerm) -> bool {
    models().is_ok_and(|models| models.find(term, Class::Pooled).is_some())
}

/// How the reference rung's own error is known, for the rationale.
pub(super) fn describe(class: Option<SpinClass>) -> String {
    let kcal = |hartree: f64| Energy::hartree(hartree).as_kcal_per_mol();
    let Ok(adopted) = reference(class) else {
        return "no held-out model".to_owned();
    };
    let Some(info) = adopted.term.calibration.as_ref() else {
        return "no held-out model".to_owned();
    };
    let whose = |used: Class| match used {
        Class::Pooled => "of every multiplicity".to_owned(),
        own => format!("of {} species", own.label()),
    };
    let evidence = &adopted.evidence;
    let mut text = format!(
        "held-out {} model -{:.1}/+{:.1} kcal/mol at nominal {:.0}% against {} on {} \
         hydrogenation energies {} ({} fit the bias, {} in {} formula groups set the width, \
         {}/{} untouched ones inside)",
        adopted.used.label(),
        kcal(adopted.term.minus),
        kcal(adopted.term.plus),
        100.0 * info.nominal_coverage,
        info.reference,
        evidence.members,
        whose(adopted.used),
        evidence.training,
        evidence.calibration,
        evidence.calibration_groups,
        evidence.covered,
        evidence.validation,
    );
    if let Some(beside) = atomization(class) {
        let _ = write!(
            text,
            ", and -{:.1}/+{:.1} on its {} atomization energies",
            kcal(beside.term.minus),
            kcal(beside.term.plus),
            beside.evidence.members
        );
    }
    text.push_str(match class {
        Some(_) => "; the class is the job's multiplicity and nothing else",
        None => "; no job was in hand, so no spin class was decided",
    });
    if let Some(fallback) = &adopted.fallback {
        text.push_str("; ");
        text.push_str(fallback);
    }
    text
}

/// Record on a contract term which population's model it is and how the
/// class was decided. Only this module's terms are touched: one that
/// [`is_current`] recognises.
///
/// A band against the reference rung is touched in one case: the job is
/// open-shell and the band's reactions are all closed-shell
/// ([`on_closed_shells_only`]). It is then restricted to `out_of_domain` with
/// the reason; its width is not moved, and no status is ever raised here.
pub(super) fn record(class: Option<SpinClass>, term: &mut ErrorTerm) {
    let own = models()
        .ok()
        .and_then(|models| {
            models
                .find(term, requested(class))
                .map(|adopted| (models, adopted))
        })
        .map(|(models, adopted)| reason(adopted, class, models.file));
    let outside =
        own.is_none() && class == Some(SpinClass::OpenShell) && on_closed_shells_only(term);
    let Some(info) = term.calibration.as_mut() else {
        return;
    };
    if let Some(reason) = own {
        info.reasons.push(reason);
    } else if outside {
        info.status = CalibrationStatus::OutOfDomain;
        info.reasons
            .push(format!("{MARKER} ({RULE}): {OPEN_SHELL_LADDER}"));
    }
}

/// Whether a term is a band of a rung below the reference, whose population
/// holds closed-shell reactions only.
pub(super) fn on_closed_shells_only(term: &ErrorTerm) -> bool {
    term.calibration
        .as_ref()
        .and_then(|info| info.dataset.as_deref())
        .is_some_and(|dataset| CLOSED_SHELL_LADDERS.contains(&dataset))
}

/// The sentence recorded on a term: how the class was decided, whose model
/// was applied and why when it is not the class's own, and what the label
/// does not establish.
fn reason(adopted: &Adopted, class: Option<SpinClass>, file: &str) -> String {
    let decided = match class {
        Some(SpinClass::ClosedShell) => {
            "the job is closed-shell: mol.mult is 1, read from the specification before \
             anything ran"
        }
        Some(SpinClass::OpenShell) => {
            "the job is open-shell: mol.mult is above 1, read from the specification before \
             anything ran"
        }
        None => "no job specification was in hand, so no spin class was decided",
    };
    let mut reason = format!(
        "{MARKER} ({RULE}, {file}): {decided}; the held-out {} model is applied",
        adopted.used.label()
    );
    if let Some(fallback) = &adopted.fallback {
        reason.push_str(" because ");
        reason.push_str(fallback);
    }
    reason.push_str(
        ". The label is the multiplicity and nothing else: it does not establish \
         single-reference character, that this molecule is exchangeable with the benchmark's \
         members of the class, or any coverage",
    );
    reason
}

/// What the capabilities document says about these models: read from the
/// replayed bundle, so the advertised figures are the ones a contract uses.
#[must_use]
pub fn capabilities() -> serde_json::Value {
    let kcal = |hartree: f64| Energy::hartree(hartree).as_kcal_per_mol();
    let population = |quantity: &'static str, class: Class| -> serde_json::Value {
        match models().and_then(|models| models.get(quantity, class)) {
            Ok(adopted) => serde_json::json!({
                "model": adopted.used.label(),
                "fallback": adopted.fallback,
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
    let quantity = |quantity: &'static str| -> serde_json::Value {
        serde_json::json!({
            "closed_shell": population(quantity, Class::ClosedShell),
            "open_shell": population(quantity, Class::OpenShell),
            "pooled": population(quantity, Class::Pooled),
        })
    };
    serde_json::json!({
        "artifact": FILE,
        "artifact_schema": qemicore_uq::calibration::classed::SCHEMA,
        "rule": RULE,
        "partition": PARTITION,
        "estimator": qemicore_uq::estimator::group::IMPLEMENTATION,
        "class_decided_from": "mol.mult alone, before the level is chosen: closed-shell exactly when it is 1",
        "applies_to": "the reference rung's own term of a task.target job; a pinned job carries no contract term and is unchanged",
        "lower_rungs": "same-sample bands against the reference rung over closed-shell reactions, widths unchanged; out_of_domain for an open-shell job, with the reason",
        "no_job_in_hand": "pooled model",
        "unsupported_class": "the pooled model with the reason on the term; a refusal when the pooled population has no model either",
        "composite": super::rows::capabilities(),
        "reference_rows": super::rows::reference_capabilities(),
        "composed_quantity": {HYDROGENATION: quantity(HYDROGENATION)},
        "also_reported_quantity": {ATOMIZATION: quantity(ATOMIZATION)},
        "also_reported_quantity_is": "never composed into a claim; the wider of the two for closed-shell and pooled substrates, the narrower for open-shell ones, so not a worst case",
        "labels_held_to_the_set_by": "the BLAKE3 hash of w4-11.json recorded in the bundle, compared with the geometry envelope's; the recorded multiplicities are compared with the set by `calibrate --set w4-11-classes --check` and the test suite, not by this reader",
        "held_out": "bias from training observations, half-width from calibration formula groups, validation observations untouched",
        "validation_counts_are": "measurements on W4-11, not coverage of a job",
        "chemical_classifier": false,
        "single_reference_diagnostic": false,
        "raises_status": false,
        "job_coverage_certified": false
    })
}

fn invalid(message: String) -> QError {
    QError::InvalidInput {
        field: "contract.spin_class".into(),
        message,
    }
}
