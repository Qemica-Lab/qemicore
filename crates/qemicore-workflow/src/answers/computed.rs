//! Species of a `pka`, `redox` or `equilibrium` answer given as structures:
//! their gas-phase thermochemistry and, for a `pka` or `redox` job, their
//! solvation free energy computed by ordinary jobs, then evaluated exactly as
//! a supplied record would be.
//!
//! # The three jobs
//!
//! For each entry of `answer.computed`, in this order and each through
//! `crate::execute`, so each has the run id the same job written by hand
//! has (an `equilibrium` job's species are gas-phase and run the first two
//! only):
//!
//! 1. `task.prop = "optimize"` at the entry's structure and level;
//! 2. `task.prop = "frequencies"` at the optimised structure, written as XYZ
//!    text by [`crate::graph::geometry_text`], with `engine.thermo` at the
//!    entry's temperature and pressure — the gas-phase record, as
//!    [`super::species_from_result`] reads it;
//! 3. `task.prop = "energy"` at the same structure in the job's continuum
//!    (`answer.solvation_model` as `method.solvent`, `method.dielectric`,
//!    `method.cavity`), which converges the field in the continuum and in the
//!    gas phase and reports their difference: the electrostatic solvation
//!    free energy, a transfer at **fixed concentration**.
//!
//! The record is the frequencies job's, with that difference as its
//! `solvation` under the `fixed_concentration` convention; the cycle then
//! brings every species from its gas-phase pressure to one mole per litre
//! ([`qemicore_opt::answers::solution`]), which at one atmosphere and
//! 298.15 K is `RT ln 24.46`. Nothing else is added and nothing estimated:
//! the answer equals the same relation over the same three jobs' numbers,
//! assembled by hand, to the bit.
//!
//! # What the record does not know
//!
//! Carried as named omissions, never as zeros, so an answer computed this
//! way has no interval until someone estimates them:
//!
//! - the continuum model's own error against experiment: C-PCM and COSMO
//!   come with no calibrated error term in this build;
//! - the non-electrostatic solvation terms (cavitation, dispersion,
//!   repulsion), which the models exclude ([`crate::environment`]);
//! - the method error of the level on each species, when the frequencies
//!   job's budget carries no method term — which it does not at a pinned SCF
//!   level.
//!
//! The single point's own budget (its numerical terms and the cavity
//! discretisation it leaves unestimated) travels with the solvation free
//! energy.
//!
//! # What is refused
//!
//! An entry without a role of the relation (on a `pka` or `redox` job) or
//! without a non-zero `coefficient` (on an `equilibrium` job), with a label
//! another species has, with an environment of its own (`method.solvent`,
//! `dielectric`, `cavity`) or with `engine.thermo` — the continuum is the
//! job's and the conditions are the entry's — `computed` without
//! `solvation_model` on a `pka` or `redox` job or with one on an
//! `equilibrium` job, `computed` on a rate job, whose saddle would need a
//! saddle search this route does not run, and SMD as the solvation model:
//! the path takes a model and a dielectric constant, not an SMD solvent, and
//! reads the electrostatic term alone. What the jobs refuse, they refuse in
//! their own words.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::TermKind;
use qemicore_common::schema::job::{
    AnswerComputedSpeciesSpec, AnswerSolvationModelSpec, AnswerSolvationSpec, AnswerSpec,
    AnswerSpeciesSpec, AnswerTermSpec, JobSpec, MoleculeSpec, ThermoSpec,
};
use qemicore_common::schema::result::{AnswerComputedRecord, CalcResult, Status};
use qemicore_common::{QError, Result};
use qemicore_opt::answers::ATMOSPHERE_PASCAL;

use super::{Kind, invalid};

/// The temperature of a computed species' thermochemistry when the entry
/// states none, Kelvin.
pub const DEFAULT_TEMPERATURE: f64 = 298.15;

/// The pressure of its gas-phase standard state when the entry states none:
/// one atmosphere, the gas standard state of the solvation literature, so
/// that the conversion to one mole per litre is the `RT ln 24.46` of that
/// literature.
pub const DEFAULT_PRESSURE: f64 = ATMOSPHERE_PASCAL;

/// The omission every computed solvation free energy carries for the model.
pub const MODEL_OMISSION: &str = "continuum-model error of the solvation free energy against \
    experiment: C-PCM and COSMO carry no calibrated error term in this build";

/// The omission every computed solvation free energy carries for the terms
/// the models exclude.
pub const NON_ELECTROSTATIC_OMISSION: &str = "non-electrostatic solvation (cavitation, \
    dispersion, repulsion): excluded by C-PCM and COSMO, not estimated";

/// The convention a computed solvation free energy is stated in.
const FIXED_CONCENTRATION: &str = "fixed_concentration";

/// The structural checks on `computed` and `solvation_model`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] naming the member.
pub(crate) fn admit(block: &AnswerSpec, kind: Kind) -> Result<()> {
    let name = kind.label();
    let solvated = matches!(kind, Kind::Pka | Kind::Redox);
    if block.computed.is_empty() {
        if block.solvation_model.is_some() {
            return Err(invalid(
                "answer.solvation_model",
                "the solvation model is that of the species in `answer.computed`, and there \
                 are none; drop it"
                    .into(),
            ));
        }
        return Ok(());
    }
    if kind == Kind::Rate {
        return Err(invalid(
            "answer.computed",
            format!(
                "species given as structures belong to a pka, redox or equilibrium job; this \
                 is a {name} job, whose saddle would need a saddle search this route does not \
                 run. Compute the species with their own jobs and supply the records, or run \
                 a [network] whose species are generated"
            ),
        ));
    }
    if solvated {
        let model = block.solvation_model.as_ref().ok_or_else(|| {
            invalid(
                "answer.solvation_model",
                "species given as structures need the continuum their solvation free energy \
                 comes from: answer.solvation_model with `solvent` (cpcm or cosmo) and \
                 `dielectric`; there is no default solvent"
                    .into(),
            )
        })?;
        if model.solvent.trim().eq_ignore_ascii_case("smd") {
            return Err(QError::Unsupported {
                what: "SMD in answer.solvation_model".into(),
                hint: Some(
                    "the computed-species path takes a continuum model and a dielectric \
                     constant (cpcm or cosmo), not an SMD solvent or its descriptors, and its \
                     cycle reads the electrostatic solvation free energy alone, not SMD's \
                     G_CDS. Run each species' SMD single point as its own job and supply the \
                     records"
                        .into(),
                ),
            });
        }
        if !(model.dielectric.is_finite() && model.dielectric >= 1.0) {
            return Err(invalid(
                "answer.solvation_model.dielectric",
                format!(
                    "expected a finite dielectric constant of at least one; got {}",
                    model.dielectric
                ),
            ));
        }
    } else if block.solvation_model.is_some() {
        return Err(invalid(
            "answer.solvation_model",
            format!(
                "the computed species of a {name} job are gas-phase: a continuum belongs to a \
                 pka or redox job. Drop answer.solvation_model"
            ),
        ));
    }
    let mut labels: Vec<&str> = block
        .species
        .iter()
        .map(|species| species.label.as_str())
        .collect();
    for entry in &block.computed {
        let field = format!("answer.computed.{}", entry.label);
        if entry.label.trim().is_empty() {
            return Err(invalid(
                "answer.computed",
                "every computed species needs a non-empty label, unique within the job".into(),
            ));
        }
        if labels.contains(&entry.label.as_str()) {
            return Err(invalid(
                &field,
                "the label is used by another species of the job; labels are unique across \
                 `species` and `computed`"
                    .into(),
            ));
        }
        labels.push(&entry.label);
        admit_entry(entry, kind, &field)?;
    }
    if block.climb && block.computed.iter().any(|e| e.explicit_shell.is_some()) {
        return Err(invalid(
            "answer.climb",
            "a climb re-runs each species' gas-phase energy with an accuracy target, and a \
             species with an explicit shell has no gas-phase single point to re-run (its \
             geometry and thermal terms are the continuum's); drop answer.climb or the shell"
                .into(),
        ));
    }
    Ok(())
}

/// One computed entry's own checks: its role, structure, environment and
/// conditions.
fn admit_entry(entry: &AnswerComputedSpeciesSpec, kind: Kind, field: &str) -> Result<()> {
    let name = kind.label();
    if kind == Kind::Equilibrium {
        if !entry.role.is_empty() || entry.coefficient.is_none_or(|c| c == 0) {
            return Err(invalid(
                field,
                "a species of an equilibrium carries a non-zero stoichiometric `coefficient` \
                 (negative for a reactant, positive for a product) and no `role`"
                    .into(),
            ));
        }
    } else if !kind.roles().contains(&entry.role.as_str()) || entry.coefficient.is_some() {
        return Err(invalid(
            field,
            format!(
                "a species of a {name} job has a role, one of {}, and no `coefficient`; got \
                 role {:?}",
                kind.roles().join(", "),
                entry.role
            ),
        ));
    }
    if entry.mol.geom.trim().is_empty() {
        return Err(invalid(field, "the entry carries no structure".into()));
    }
    if !entry.method.solvent.is_empty()
        || entry.method.dielectric.is_some()
        || entry.method.cavity.is_some()
        || entry.method.solvent_name.is_some()
        || entry.method.continuum.is_some()
    {
        return Err(invalid(
            field,
            "the continuum is the job's (answer.solvation_model), shared by every computed \
             species; drop method.solvent, method.dielectric and method.cavity here"
                .into(),
        ));
    }
    if let Some(shell) = entry.explicit_shell.as_ref() {
        if kind == Kind::Equilibrium {
            return Err(invalid(
                &format!("{field}.explicit_shell"),
                "an explicit solvation shell belongs to a solvated species of a pka or redox \
                 job; the species of an equilibrium are gas-phase"
                    .into(),
            ));
        }
        super::cluster::resolve(&format!("{field}.explicit_shell"), shell)?;
    }
    if entry.engine.thermo.is_some() {
        return Err(invalid(
            field,
            "the conditions of the thermochemistry are the entry's own `temperature` and \
             `pressure`; drop engine.thermo"
                .into(),
        ));
    }
    for (member, value) in [
        ("temperature", entry.temperature),
        ("pressure", entry.pressure),
    ] {
        if let Some(value) = value
            && !(value.is_finite() && value > 0.0)
        {
            return Err(invalid(
                &format!("{field}.{member}"),
                format!("expected a positive finite number; got {value}"),
            ));
        }
    }
    Ok(())
}

/// The block's computed entries with their conditions resolved, so a default
/// spelled out and a default left out are one job, and the model's name
/// lowercased.
pub(crate) fn canonicalise(block: &mut AnswerSpec) {
    for entry in &mut block.computed {
        entry.temperature = Some(entry.temperature.unwrap_or(DEFAULT_TEMPERATURE));
        entry.pressure = Some(entry.pressure.unwrap_or(DEFAULT_PRESSURE));
        // Admitted already; a block that does not resolve stays as given
        // and is refused where it is read.
        if let Some(shell) = entry.explicit_shell.as_ref()
            && let Ok(resolved) = super::cluster::resolve("answer.computed", shell)
        {
            entry.explicit_shell = Some(super::cluster::canonical(&resolved));
        }
    }
    if let Some(model) = block.solvation_model.as_mut() {
        model.solvent = model.solvent.trim().to_ascii_lowercase();
        model.continuum = model.continuum.as_ref().and_then(|given| {
            crate::environment::canonical_continuum(&model.solvent, model.dielectric, given)
        });
    }
}

/// An ordinary job at `mol` for `prop`, at the entry's level.
fn job(entry: &AnswerComputedSpeciesSpec, mol: MoleculeSpec, prop: &str) -> Result<JobSpec> {
    let mut job = JobSpec::from_json(r#"{"mol":{"geom":""}}"#)?;
    job.mol = mol;
    job.method = entry.method.clone();
    job.engine = entry.engine.clone();
    prop.clone_into(&mut job.task.prop);
    Ok(job)
}

/// The optimisation that starts an entry.
///
/// # Errors
/// [`QError::Internal`] if the empty document fails to parse.
pub(crate) fn optimize_job(entry: &AnswerComputedSpeciesSpec) -> Result<JobSpec> {
    job(entry, entry.mol.clone(), "optimize")
}

/// The frequencies job at `mol`, with the entry's conditions.
///
/// # Errors
/// As [`optimize_job`].
pub(crate) fn frequencies_job(
    entry: &AnswerComputedSpeciesSpec,
    mol: MoleculeSpec,
) -> Result<JobSpec> {
    let mut frequencies = job(entry, mol, "frequencies")?;
    frequencies.engine.thermo = Some(ThermoSpec {
        temperature: Some(entry.temperature.unwrap_or(DEFAULT_TEMPERATURE)),
        pressure: Some(entry.pressure.unwrap_or(DEFAULT_PRESSURE)),
        ..ThermoSpec::default()
    });
    Ok(frequencies)
}

/// The continuum single point at `mol`.
///
/// # Errors
/// As [`optimize_job`].
pub(crate) fn solvation_job(
    entry: &AnswerComputedSpeciesSpec,
    model: &AnswerSolvationModelSpec,
    mol: MoleculeSpec,
) -> Result<JobSpec> {
    let mut single_point = job(entry, mol, "energy")?;
    single_point.method.solvent.clone_from(&model.solvent);
    single_point.method.dielectric = Some(model.dielectric);
    single_point.method.cavity.clone_from(&model.cavity);
    single_point.method.continuum.clone_from(&model.continuum);
    Ok(single_point)
}

/// The jobs an entry would run, at its starting structure: what a plan can
/// check before anything has run. A gas-phase entry (`model` absent) runs
/// no continuum single point.
///
/// # Errors
/// As [`optimize_job`].
pub(crate) fn stand_ins(
    entry: &AnswerComputedSpeciesSpec,
    model: Option<&AnswerSolvationModelSpec>,
) -> Result<Vec<JobSpec>> {
    if let (Some(_), Some(model)) = (entry.explicit_shell.as_ref(), model) {
        let mut jobs = super::cluster::stand_ins(entry, model)?;
        jobs.push(solvation_job(entry, model, entry.mol.clone())?);
        return Ok(jobs);
    }
    let mut jobs = vec![
        optimize_job(entry)?,
        frequencies_job(entry, entry.mol.clone())?,
    ];
    if let Some(model) = model {
        jobs.push(solvation_job(entry, model, entry.mol.clone())?);
    }
    Ok(jobs)
}

/// One job, run; a failed calculation is a refusal naming it.
fn ran(
    ctx: &Ctx,
    entry: &AnswerComputedSpeciesSpec,
    what: &str,
    job: &JobSpec,
) -> Result<CalcResult> {
    ctx.check_cancelled()?;
    let result = crate::execute(ctx, job)?;
    if result.status == Status::Fail || result.error.is_some() {
        return Err(invalid(
            &format!("answer.computed.{}", entry.label),
            format!(
                "the {what} job (run {}) failed: {}",
                result.run.id,
                result
                    .error
                    .as_ref()
                    .map_or_else(|| "no error recorded".to_owned(), ToString::to_string)
            ),
        ));
    }
    Ok(result)
}

/// A computed species: the record its jobs give and where it came from.
#[derive(Debug, Clone)]
pub(crate) struct Computed {
    /// The record the relation is evaluated from.
    pub(crate) record: AnswerSpeciesSpec,
    /// The jobs and the numbers.
    pub(crate) provenance: AnswerComputedRecord,
    /// The frequencies job, whose structure a climb re-runs the species at.
    pub(crate) frequencies_job: JobSpec,
    /// Its result.
    pub(crate) frequencies: CalcResult,
}

/// Run an entry's jobs and assemble its record: the optimisation and the
/// frequencies, and with a continuum `model` the solvated single point.
///
/// # Errors
/// Cancellation; a job's own refusal; [`QError::InvalidInput`] naming the
/// entry for a job that failed, an optimisation that did not converge, a
/// structure that is not a minimum, or a single point with no solvation
/// block.
#[allow(
    clippy::too_many_lines,
    reason = "the three jobs and the record each fills, in the order they run"
)]
pub(crate) fn compute(
    ctx: &Ctx,
    entry: &AnswerComputedSpeciesSpec,
    model: Option<&AnswerSolvationModelSpec>,
) -> Result<Computed> {
    let field = format!("answer.computed.{}", entry.label);
    let optimized = ran(ctx, entry, "optimisation", &optimize_job(entry)?)?;
    let block = optimized
        .opt
        .as_ref()
        .filter(|block| block.converged)
        .ok_or_else(|| {
            invalid(
                &field,
                format!(
                    "the optimisation (run {}) did not converge to a structure",
                    optimized.run.id
                ),
            )
        })?;
    let mol = MoleculeSpec {
        geom: crate::graph::geometry_text(&block.symbols, &block.geometry),
        charge: entry.mol.charge,
        mult: entry.mol.mult,
        format: Some("xyz".into()),
    };
    let frequencies_job = frequencies_job(entry, mol.clone())?;
    let frequencies = ran(ctx, entry, "frequencies", &frequencies_job)?;
    let role = (!entry.role.is_empty()).then_some(entry.role.as_str());
    let mut record =
        super::species_from_result(&frequencies, &entry.label, role, entry.coefficient).map_err(
            |error| match error {
                QError::InvalidInput { message, .. } => invalid(&field, message),
                other => other,
            },
        )?;
    if !record
        .terms
        .iter()
        .any(|entry| entry.term.kind == TermKind::Method)
    {
        record.omitted.push(format!(
            "method error of {} on the gas-phase free energy of {}: the frequencies job's \
             budget carries no method term",
            frequencies.plan.level, entry.label
        ));
    }
    let Some(model) = model else {
        return Ok(Computed {
            record,
            provenance: AnswerComputedRecord {
                optimize_run: optimized.run.id.clone(),
                frequencies_run: frequencies.run.id.clone(),
                solvation_run: None,
                level: frequencies.plan.level.clone(),
                gas_energy: None,
                solvated_energy: None,
                solvation_free_energy: None,
                certificate_sigma: None,
                cluster_continuum: None,
            },
            frequencies_job,
            frequencies,
        });
    };
    let solvated = ran(ctx, entry, "solvation", &solvation_job(entry, model, mol)?)?;
    let solvation = solvated
        .solvation
        .as_ref()
        .ok_or_else(|| QError::Internal {
            location: "answers::computed".into(),
            message: format!(
                "the continuum single point of {:?} (run {}) carries no solvation block",
                entry.label, solvated.run.id
            ),
        })?;
    record.run_id = Some(format!("{}+{}", frequencies.run.id, solvated.run.id));
    let mut omitted = solvated.unc.omitted.clone();
    omitted.push(MODEL_OMISSION.to_owned());
    omitted.push(NON_ELECTROSTATIC_OMISSION.to_owned());
    // With a certificate, its radius parameters replace its one summed
    // term: each a signed source under the parameter's own id, which
    // species computed with the same model share, so a radius common to
    // acid and base cancels through the relation as far as their
    // sensitivities agree.
    let mut terms: Vec<AnswerTermSpec> = solvated
        .unc
        .terms
        .iter()
        .filter(|term| {
            solvation.certificate.is_none()
                || term.source.as_deref() != Some(crate::environment::CERTIFICATE_TERM_SOURCE)
        })
        .map(|term| AnswerTermSpec {
            id: None,
            term: term.clone(),
            effect: None,
        })
        .collect();
    if let Some(certificate) = solvation.certificate.as_ref() {
        terms.extend(certificate_terms(certificate));
    }
    record.solvation = Some(AnswerSolvationSpec {
        free_energy: solvation.free_energy_electrostatic,
        convention: FIXED_CONCENTRATION.to_owned(),
        pressure: None,
        molarity: None,
        terms,
        omitted,
    });
    Ok(Computed {
        record,
        provenance: AnswerComputedRecord {
            optimize_run: optimized.run.id.clone(),
            frequencies_run: frequencies.run.id.clone(),
            solvation_run: Some(solvated.run.id.clone()),
            level: solvated.plan.level.clone(),
            gas_energy: Some(solvation.energy_gas),
            solvated_energy: Some(solvation.energy_solvated),
            solvation_free_energy: Some(solvation.free_energy_electrostatic),
            certificate_sigma: solvation.certificate.as_ref().map(|c| c.sigma),
            cluster_continuum: None,
        },
        frequencies_job,
        frequencies,
    })
}

/// A solvation certificate's parameters as signed, identified error terms
/// of a solvation free energy: `qemicore_solv::sensitivity::Certificate::sources`
/// in the record's form, one term per parameter with `effect` its signed
/// deviation. Distinct ids are independent; combine them in quadrature
/// (`answer.combination = "quadrature"`).
#[must_use]
pub(crate) fn certificate_terms(
    certificate: &qemicore_common::schema::result::SolvationCertificateInfo,
) -> Vec<AnswerTermSpec> {
    certificate
        .parameters
        .iter()
        .map(|parameter| AnswerTermSpec {
            id: Some(parameter.id.clone()),
            term: qemicore_common::schema::error_term::ErrorTerm {
                kind: TermKind::Method,
                minus: parameter.effect.abs(),
                plus: parameter.effect.abs(),
                basis: qemicore_common::schema::error_term::ConfidenceBasis::Heuristic,
                coverage: None,
                source: Some(format!(
                    "{}: {} (solvation certificate, first order)",
                    crate::environment::CERTIFICATE_TERM_SOURCE,
                    parameter.description
                )),
                calibration: None,
            },
            effect: Some(parameter.effect),
        })
        .collect()
}

/// The job with every computed entry replaced by the record its jobs give,
/// appended after the supplied species in the entries' order, and each
/// computed species by label.
///
/// # Errors
/// As [`compute`].
pub(crate) fn materialise(
    ctx: &Ctx,
    canonical: &JobSpec,
) -> Result<(JobSpec, Vec<(String, Computed)>)> {
    let mut materialised = canonical.clone();
    let Some(block) = materialised.answer.as_mut() else {
        return Ok((materialised, Vec::new()));
    };
    let model = block.solvation_model.take();
    // The materialised block is records only: there is nothing in it left to
    // climb, and the climb is the caller's.
    block.climb = false;
    let mut computed = Vec::with_capacity(block.computed.len());
    let mut cache = super::cluster::Cache::default();
    for entry in std::mem::take(&mut block.computed) {
        let species = match (entry.explicit_shell.as_ref(), model.as_ref()) {
            (Some(shell), Some(model)) => {
                let resolved = super::cluster::resolve(
                    &format!("answer.computed.{}.explicit_shell", entry.label),
                    shell,
                )?;
                super::cluster::compute(ctx, &entry, model, &resolved, &mut cache)?
            }
            _ => compute(ctx, &entry, model.as_ref())?,
        };
        block.species.push(species.record.clone());
        computed.push((entry.label, species));
    }
    Ok((materialised, computed))
}

/// A computed species' record with its electronic energy, error terms and
/// omissions taken from a single point at the same structure, as a graph's
/// `energy_from` takes them ([`crate::graph`]): the thermal corrections stay
/// the frequencies job's, and the record names both runs.
#[must_use]
pub(crate) fn with_energy(
    record: &AnswerSpeciesSpec,
    frequencies_run: &str,
    energy: &CalcResult,
) -> AnswerSpeciesSpec {
    let mut record = record.clone();
    record.electronic_energy = energy.energy.total;
    record.run_id = Some(format!("{frequencies_run}+{}", energy.run.id));
    record.terms = energy
        .unc
        .terms
        .iter()
        .map(|term| AnswerTermSpec {
            id: None,
            term: term.clone(),
            effect: None,
        })
        .collect();
    record.omitted.clone_from(&energy.unc.omitted);
    record
}
