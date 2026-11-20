//! The learned residual correction of an SMD hydration free energy
//! (`method.continuum.correction`).
//!
//! # What it is
//!
//! A Gaussian process trained on FreeSolv against SMD's own error
//! (`qemicore_uq::learned::residual`), on 25 features of the job's SMD
//! calculation taken apart (`qemicore_solv::residual_features`), with a
//! split-conformal interval calibrated on held-out functional-group families.
//! The vendored model and its validity are described in
//! `data/solvation/delta-gp/README.md`.
//!
//! # Why the job must be the stamp
//!
//! The trained numbers are a property of SMD at one level, one set of
//! settings and one engine version: features computed anywhere else are
//! inputs the process never saw, and its interval would be about another
//! model. The library refuses any stamp but its own, and so does the job:
//! `admit` checks every part of the request a user can change — the
//! property, the level, the charge and multiplicity, the radii, the surface
//! solver — by name, then compares the stamp built from the resolved settings
//! with the model's, so the plan refuses exactly what the run would. The Fock
//! build is settled later than the environment: a job with the correction
//! defaults to the dense build at every size (the training reference), and
//! `admit_fock` refuses a density-fitted one asked for by name.
//!
//! # What it costs
//!
//! No further field: the gas-phase density the features need is the one an
//! SMD job converges anyway for its solvation free energy. The features add
//! two reaction-field evaluations (on the solvated and the gas-phase density)
//! and one conductor response on the Coulomb cavity; the model is rebuilt
//! from its stored training records once per process and checked bit for bit
//! against its stored figures.
//!
//! # What is reported
//!
//! `solvation.corrected`: inside the domain the corrected value and its
//! calibrated interval; outside it (an element the model never saw, a
//! feature out of range, a query outside the calibration envelope) SMD's own
//! value with the base model's interval and an out-of-domain status, as the
//! library returns it. The error term is about the corrected solvation free
//! energy and stays in that block: the job's budget is about the energy,
//! which the correction does not touch.

use std::sync::OnceLock;

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::{JobSpec, SolvationCorrectionSpec};
use qemicore_common::schema::result::{SolvationCorrectedInfo, SolvationCorrectionDomain};
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_scf::fock::Density;
use qemicore_solv::ief;
use qemicore_solv::krylov::KrylovSettings;
use qemicore_solv::radii::ElementPolicy;
use qemicore_solv::residual_features::{self, Input};
use qemicore_solv::smd::{self, Smd};
use qemicore_uq::learned::residual::{Model, Query, Stamp};
use serde::Deserialize;

use crate::environment::{SmdModel, SolverChoice};

/// The one model this build vendors, by the identifier a job names it with.
pub const MODEL_ID: &str = "freesolv-smd-rhf-631gs-water/1";

/// The quantity the model corrects, as its stamp writes it.
pub const QUANTITY: &str = "hydration free energy, 1 M ideal gas to 1 M aqueous solution, Hartree";

/// The level the model was trained at, as its stamp writes it.
pub const LEVEL: &str = "RHF/6-31G*";

/// The field every refusal names.
const FIELD: &str = "method.continuum.correction";

/// The stored model.
const MODEL_JSON: &str =
    include_str!("../../../data/solvation/delta-gp/smd-hf-631gs-water-model.json");

/// The stamp the stored model records, read once.
fn stored_stamp() -> Result<&'static Stamp> {
    #[derive(Deserialize)]
    struct Head {
        stamp: Stamp,
    }
    static STAMP: OnceLock<Stamp> = OnceLock::new();
    if let Some(stamp) = STAMP.get() {
        return Ok(stamp);
    }
    let head: Head = serde_json::from_str(MODEL_JSON).map_err(|error| QError::Internal {
        location: "solvation_correction::stored_stamp".into(),
        message: format!("the vendored residual model does not parse: {error}"),
    })?;
    Ok(STAMP.get_or_init(|| head.stamp))
}

/// The stored model, rebuilt and replayed once per process.
fn model(ctx: &Ctx) -> Result<&'static Model> {
    static MODEL: OnceLock<Model> = OnceLock::new();
    if let Some(model) = MODEL.get() {
        return Ok(model);
    }
    let loaded = Model::from_json(ctx, MODEL_JSON, stored_stamp()?)?;
    Ok(MODEL.get_or_init(|| loaded))
}

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

/// The model a correction block names, validated: [`MODEL_ID`] by default.
///
/// # Errors
/// [`QError::InvalidInput`] naming `method.continuum.correction.model` for
/// another identifier.
pub(crate) fn resolve_model(given: &SolvationCorrectionSpec) -> Result<&'static str> {
    match given.model.as_deref().map(str::trim) {
        None => Ok(MODEL_ID),
        Some(name) if name == MODEL_ID => Ok(MODEL_ID),
        Some(other) => Err(QError::InvalidInput {
            field: format!("{FIELD}.model"),
            message: format!(
                "unknown residual model {other:?}; this build vendors {MODEL_ID:?} (FreeSolv \
                 hydration free energies against SMD water at RHF/6-31G*)"
            ),
        }),
    }
}

/// Whether a job asks for the correction (valid or not).
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.method
        .continuum
        .as_ref()
        .is_some_and(|c| c.correction.is_some())
}

/// The canonical correction block: the model spelled out.
pub(crate) fn canonical() -> SolvationCorrectionSpec {
    SolvationCorrectionSpec {
        model: Some(MODEL_ID.to_owned()),
    }
}

/// The level label of a job's electronic structure as a stamp writes it:
/// `RHF/<basis display name>`, or the request's own words where the basis
/// does not resolve (the stamp comparison then refuses it).
fn level(spec: &JobSpec) -> String {
    let basis = qemicore_basis::library::canonical_name(spec.method.basis.trim())
        .map_or_else(|_| spec.method.basis.trim().to_owned(), str::to_owned);
    format!("RHF/{basis}")
}

/// The stamp of a job's SMD calculation: the settings string the features
/// library writes for the resolved model and IEF-PCM options, the level, this
/// engine's version and the feature list.
#[must_use]
pub(crate) fn stamp(model: &SmdModel, level: &str) -> Stamp {
    let options = ief::Options {
        solver: model.controls.solver.solver(),
        diagonal: model.controls.diagonal,
    };
    Stamp {
        quantity: QUANTITY.to_owned(),
        model: residual_features::stamp_settings(&model.settings, &options),
        level: level.to_owned(),
        engine: format!("qemicore {}", env!("CARGO_PKG_VERSION")),
        feature_schema: residual_features::SCHEMA.to_owned(),
        feature_names: residual_features::NAMES
            .iter()
            .map(|name| (*name).to_owned())
            .collect(),
    }
}

/// Every part of the request the stamp depends on, refused by name where it
/// differs from the model's; then the stamp of the resolved settings against
/// the model's (module documentation).
///
/// # Errors
/// [`QError::Unsupported`] naming the field that takes the job off the stamp.
pub(crate) fn admit(spec: &JobSpec, model: &SmdModel) -> Result<()> {
    const STAMP_HINT: &str = "the vendored model was trained on SMD water features of neutral \
        closed-shell RHF/6-31G* energies at one set of settings, and its numbers are valid \
        there only (data/solvation/delta-gp/README.md); drop method.continuum.correction for \
        SMD's own value";
    let prop = spec.task.prop.as_str();
    if prop != "energy" {
        return Err(refuse(
            format!("{FIELD} with task.prop = {prop:?}"),
            "the correction is of the solvation free energy at one geometry, which an \
             energy job computes; ask for task.prop = \"energy\"",
        ));
    }
    let method = spec.method.method.trim().to_ascii_uppercase();
    if !matches!(method.as_str(), "HF" | "RHF")
        || !spec.method.functional.trim().is_empty()
        || spec.method.xc.is_some()
        || spec.method.range_separated.is_some()
    {
        let functional = spec.method.functional.trim();
        let label = if functional.is_empty() {
            method
        } else {
            format!("{method}/{functional}")
        };
        return Err(refuse(
            format!("{FIELD} at method.method = {label:?}"),
            STAMP_HINT,
        ));
    }
    if spec.mol.mult != 1 {
        return Err(refuse(
            format!("{FIELD} at mol.mult = {}", spec.mol.mult),
            STAMP_HINT,
        ));
    }
    if spec.mol.charge != 0 {
        return Err(refuse(
            format!(
                "{FIELD} on a charged solute (mol.charge = {})",
                spec.mol.charge
            ),
            "the model's training population is neutral, so an ion would be outside its \
             domain by construction; drop method.continuum.correction for SMD's own value",
        ));
    }
    let job_level = level(spec);
    if job_level != LEVEL {
        return Err(refuse(
            format!("{FIELD} with method.basis = {:?}", spec.method.basis),
            STAMP_HINT,
        ));
    }
    if let Some(dispersion) = spec.method.dispersion.as_deref() {
        return Err(refuse(
            format!("{FIELD} with method.dispersion = {dispersion:?}"),
            STAMP_HINT,
        ));
    }
    if model.table != smd::RadiusTable::Smd2009 {
        return Err(refuse(
            format!("{FIELD} with method.smd_radii = {:?}", model.table.name()),
            STAMP_HINT,
        ));
    }
    if model.controls.elements == ElementPolicy::Fallback {
        return Err(refuse(
            format!("{FIELD} with method.continuum.elements = \"fallback\""),
            "the model never saw a fallback radius, and an element outside SMD's table is \
             outside its domain; drop one",
        ));
    }
    let default_solver = SolverChoice::Automatic(KrylovSettings::default());
    if model.controls.solver != default_solver || model.controls.diagonal != ief::Diagonal::RowSum {
        return Err(refuse(
            format!(
                "{FIELD} without method.continuum.solver = \"automatic\" (default iterative \
                 settings, row-sum diagonal)"
            ),
            "the model's features were computed with the automatic surface solver at its \
             default settings and the row-sum IEF-PCM diagonal, which are part of its stamp; \
             set method.continuum.solver = \"automatic\" and drop krylov and ief_diagonal",
        ));
    }
    refuse_off_stamp(&stamp(model, &job_level))
}

/// The stamp of a job's resolved settings against the stored model's, each
/// differing field named with both values.
///
/// # Errors
/// [`QError::Unsupported`] naming the differing fields.
fn refuse_off_stamp(found: &Stamp) -> Result<()> {
    let wanted = stored_stamp()?;
    let differing = wanted.mismatches(found);
    if !differing.is_empty() {
        let detail = differing
            .iter()
            .map(|field| {
                let (job, trained) = match *field {
                    "quantity" => (&found.quantity, &wanted.quantity),
                    "model" => (&found.model, &wanted.model),
                    "level" => (&found.level, &wanted.level),
                    "engine" => (&found.engine, &wanted.engine),
                    "feature_schema" => (&found.feature_schema, &wanted.feature_schema),
                    _ => return format!("{field} differs"),
                };
                format!("{field}: the job's {job:?}, the model's {trained:?}")
            })
            .collect::<Vec<_>>()
            .join("; ");
        return Err(refuse(
            format!("{FIELD} off the model's stamp ({detail})"),
            "every SMD setting the features depend on (solvent and its dielectric constant, \
             electrostatics, cavity frequency, area slices, surface solver) must be the one \
             the model was trained at; drop method.dielectric and method.cavity, or drop \
             method.continuum.correction",
        ));
    }
    Ok(())
}

/// The part of the stamp settled after the environment: a dense or direct
/// Fock build (a fitted one is another reference) and no external field.
///
/// # Errors
/// [`QError::Unsupported`] naming `engine.fock` or the field.
pub(crate) fn admit_fock(
    environment: Option<&crate::environment::Environment>,
    scf: &qemicore_scf::ScfSettings,
) -> Result<()> {
    let Some(crate::environment::Environment::Smd(model)) = environment else {
        return Ok(());
    };
    if !model.controls.correction {
        return Ok(());
    }
    if let qemicore_scf::driver::FockBuild::DensityFitted { auxiliary } = scf.fock {
        return Err(refuse(
            format!("{FIELD} with a density-fitted reference (auxiliary {auxiliary})"),
            "the model's features are of the exact RHF/6-31G* reference (a job with the \
             correction defaults to the dense Fock build at every size); set engine.fock = \
             \"dense\" or \"direct\", or drop it",
        ));
    }
    if scf.electric_field.iter().any(|component| *component != 0.0) {
        return Err(refuse(
            format!("{FIELD} with an external electric field"),
            "the model's features are of the field-free solute; drop the field",
        ));
    }
    Ok(())
}

/// The two converged closed-shell fields the correction reads.
pub(crate) struct Fields<'a> {
    /// The gas-phase density.
    pub(crate) gas_density: &'a qemicore_tensor::dense::Matrix<f64>,
    /// The gas-phase total energy, Hartree.
    pub(crate) gas_total: f64,
    /// The solvated density.
    pub(crate) solvated_density: &'a qemicore_tensor::dense::Matrix<f64>,
    /// The solvated total energy, Hartree.
    pub(crate) solvated_total: f64,
}

/// The corrected solvation free energy of one admitted job: the features of
/// its SMD calculation, the model applied at the job's stamp, and its error
/// term.
///
/// # Errors
/// The refusals of [`residual_features::run`], [`Model::from_json`] and
/// [`Model::apply`] (which refuses a stamp the door let through as an
/// internal inconsistency would deserve); [`QError::Cancelled`].
pub(crate) fn correct(
    ctx: &Ctx,
    spec: &JobSpec,
    mol: &Molecule,
    basis: &BasisSet,
    smd_term: &Smd,
    model_settings: &SmdModel,
    fields: &Fields<'_>,
) -> Result<SolvationCorrectedInfo> {
    let ctx = ctx.child("solvation-correction");
    let features = residual_features::run(
        &ctx,
        &Input {
            molecule: mol,
            basis,
            smd: smd_term,
            gas_density: Density::Restricted(fields.gas_density),
            gas_total: fields.gas_total,
            solvated_density: Density::Restricted(fields.solvated_density),
            solvated_total: fields.solvated_total,
        },
        &residual_features::Settings::default(),
    )?;
    let model = model(&ctx)?;
    let answer = model.apply(
        &stamp(model_settings, &level(spec)),
        &Query {
            features: &features.values,
            elements: &features.elements,
            base: features.base,
        },
    )?;
    let error_term = model.error_term(&answer);
    let domain = SolvationCorrectionDomain {
        in_domain: answer.domain.in_domain(),
        unseen_elements: answer.domain.unseen_elements.clone(),
        out_of_range: answer.domain.out_of_range.clone(),
        variance_fraction: answer.domain.variance_fraction,
        threshold: answer.domain.threshold,
        reasons: answer.domain.reasons(),
    };
    Ok(SolvationCorrectedInfo {
        model: MODEL_ID.to_owned(),
        model_hash: model.hash().to_owned(),
        base: answer.base,
        value: answer.value,
        lower: answer.lower,
        upper: answer.upper,
        coverage: answer.coverage,
        applied: answer.applied,
        correction: answer.correction,
        gp_sigma: answer.gp_sigma,
        domain,
        error_term,
        features: features.values,
    })
}

/// What the correction adds to an SMD job's cost, for the plan's text.
pub(crate) const COST_TEXT: &str = " The residual correction converges no further field (it \
    reads the gas-phase one the job converges anyway) and adds two reaction-field evaluations \
    and one conductor response on the Coulomb cavity.";
