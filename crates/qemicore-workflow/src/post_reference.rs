//! Jobs that are an ordinary molecular job plus one more step on its
//! converged reference, each run by its own module after that job's doors:
//! MP2-F12 ([`crate::f12`], research track), molecular G₀W₀ and BSE
//! ([`crate::gw`], research track) and Born–Oppenheimer molecular dynamics
//! ([`crate::md`]).
//!
//! The shape is the spectroscopy module's: the request names a method or a
//! property the ordinary route does not know; the module builds the
//! ordinary job underneath it (`method.method = "RHF"`, `task.prop =
//! "energy"` or `"gradient"`), runs it unchanged through
//! [`crate::execute::execute_with_exports`], and adds its own block. The run
//! id is the content hash of the canonical request: the ordinary job's
//! canonical document with the method or property and its resolved block
//! written back. Nothing here touches a document that names none of them,
//! so every other run id and result is what it was.
//!
//! This module is the dispatch every entry point calls (`execute`, `plan`,
//! `settings::canonical_spec`, the remediation table) and the doors the
//! three share.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::plan::PlanDocument;
use qemicore_common::schema::remediation::Remediation;
use qemicore_common::schema::result::CalcResult;
use qemicore_common::{QError, Result};

use crate::execute::Exports;

/// Which of the three a job is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Route {
    /// `method.method = "MP2-F12"`.
    F12,
    /// A molecular `task.prop = "gw"`.
    Gw,
    /// `task.prop = "md"`.
    Md,
    /// `method.method = "RPA"`.
    Rpa,
    /// `method.basis_correction` on a correlated energy job.
    BasisCorrection,
}

/// The route a job takes, if it is one of these.
pub(crate) fn route(spec: &JobSpec) -> Option<Route> {
    if crate::f12::requested(spec) {
        Some(Route::F12)
    } else if crate::gw::requested(spec) {
        Some(Route::Gw)
    } else if crate::md::requested(spec) {
        Some(Route::Md)
    } else if crate::rpa::requested(spec) {
        Some(Route::Rpa)
    } else if crate::basis_correction::requested(spec) {
        Some(Route::BasisCorrection)
    } else {
        None
    }
}

/// The three doors: each refuses its own blocks on a job that does not ask
/// for it, and everything its request cannot be combined with.
///
/// # Errors
/// The first door's refusal.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    crate::f12::validate_request(spec)?;
    crate::gw::validate_request(spec)?;
    crate::md::validate_request(spec)?;
    crate::rpa::validate_request(spec)?;
    crate::basis_correction::validate_request(spec)
}

fn routed_nowhere() -> QError {
    QError::Internal {
        location: "post_reference".into(),
        message: "a job without an MP2-F12, G0W0, MD, RPA or basis-correction request was \
                  routed here"
            .into(),
    }
}

/// The identity-bearing document.
///
/// # Errors
/// As the route's own resolution.
pub(crate) fn canonical(spec: &JobSpec) -> Result<JobSpec> {
    match route(spec) {
        Some(Route::F12) => crate::f12::canonical(spec),
        Some(Route::Gw) => crate::gw::canonical(spec),
        Some(Route::Md) => crate::md::canonical(spec),
        Some(Route::Rpa) => crate::rpa::canonical(spec),
        Some(Route::BasisCorrection) => crate::basis_correction::canonical(spec),
        None => Err(routed_nowhere()),
    }
}

/// The plan: the ordinary job's, under this job's identity.
///
/// # Errors
/// As the route's own planning.
pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    match route(spec) {
        Some(Route::F12) => crate::f12::plan(ctx, spec),
        Some(Route::Gw) => crate::gw::plan(ctx, spec),
        Some(Route::Md) => crate::md::plan(ctx, spec),
        Some(Route::Rpa) => crate::rpa::plan(ctx, spec),
        Some(Route::BasisCorrection) => crate::basis_correction::plan(ctx, spec),
        None => Err(routed_nowhere()),
    }
}

/// The run.
///
/// # Errors
/// As the route's own run.
pub(crate) fn execute_with_exports(ctx: &Ctx, spec: &JobSpec) -> Result<(CalcResult, Exports)> {
    match route(spec) {
        Some(Route::F12) => crate::f12::execute_with_exports(ctx, spec),
        Some(Route::Gw) => crate::gw::execute_with_exports(ctx, spec),
        Some(Route::Md) => crate::md::execute_with_exports(ctx, spec),
        Some(Route::Rpa) => crate::rpa::execute_with_exports(ctx, spec),
        Some(Route::BasisCorrection) => crate::basis_correction::execute_with_exports(ctx, spec),
        None => Err(routed_nowhere()),
    }
}

/// The ways through the three doors' refusals.
pub(crate) fn remediation(error: &QError, spec: &JobSpec) -> Option<Vec<Remediation>> {
    match route(spec)? {
        Route::F12 => crate::f12::remediation(error, spec),
        Route::Gw => crate::gw::remediation(error, spec),
        Route::Md => crate::md::remediation(error, spec),
        Route::Rpa | Route::BasisCorrection => None,
    }
}

pub(crate) fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

pub(crate) fn refuse(what: impl Into<String>, hint: &str) -> QError {
    QError::Unsupported {
        what: what.into(),
        hint: Some(hint.to_owned()),
    }
}

/// Everything but an isolated all-electron, non-relativistic molecule in
/// the gas phase on exact (dense or direct) integrals, refused by name with
/// the route's own hint.
///
/// # Errors
/// [`QError::Unsupported`] naming the subject and the member.
pub(crate) fn refuse_other_hamiltonians(spec: &JobSpec, subject: &str, hint: &str) -> Result<()> {
    let engine = &spec.engine;
    let other = if spec.cell.is_some() {
        Some("a periodic cell")
    } else if crate::x2c::requested(spec) || spec.method.nuclei.is_some() {
        Some("an X2C Hamiltonian or a nuclear model")
    } else if crate::ecp::requested(spec) || spec.method.ecp.is_some() {
        Some("an effective core potential")
    } else if !spec.method.solvent.is_empty()
        || spec.method.dielectric.is_some()
        || spec.method.cavity.is_some()
        || spec.method.smd_solvent.is_some()
        || spec.method.smd.is_some()
    {
        Some("a solvent model")
    } else if spec.embedding.is_some() {
        Some("external point charges (embedding)")
    } else if spec.fragmentation.is_some() {
        Some("a fragmentation block")
    } else if engine.interaction.is_some() {
        Some("a retained interaction (engine.interaction)")
    } else if engine.exchange.is_some() || engine.screening.is_some() {
        Some("a supplied two-electron route (engine.exchange or engine.screening)")
    } else if engine.fock.as_deref() == Some("df") {
        Some("density fitting of the reference (engine.fock = \"df\")")
    } else if engine.cholesky_threshold.is_some() {
        Some("a Cholesky-factorized Hamiltonian (engine.cholesky_threshold)")
    } else if !engine.workers.is_empty() {
        Some("distributed Fock builds (engine.workers)")
    } else if spec.task.target.is_some()
        || spec.task.budget.is_some()
        || spec.task.learned.is_some()
    {
        Some(
            "the accuracy contract (task.target, budget or learned), which has no error model here",
        )
    } else if spec.method.basis.contains('[') {
        Some("a basis-set ladder")
    } else if spec.task.excitations.is_some() {
        Some("task.excitations")
    } else if spec.task.counterpoise.is_some() {
        Some("task.counterpoise")
    } else if spec.product.is_some() {
        Some("a product structure")
    } else {
        None
    };
    match other {
        Some(other) => Err(refuse(format!("{subject} with {other}"), hint)),
        None => Ok(()),
    }
}

/// The method of a job built on a Hartree–Fock or Kohn–Sham determinant:
/// `HF`, `RHF`, `UHF` or `ROHF` (with `method.functional` for Kohn–Sham).
///
/// # Errors
/// [`QError::Unsupported`] naming the method.
pub(crate) fn refuse_correlated_methods(spec: &JobSpec, subject: &str, hint: &str) -> Result<()> {
    let method = spec.method.method.to_ascii_uppercase();
    if matches!(method.as_str(), "HF" | "RHF" | "UHF" | "ROHF") {
        return Ok(());
    }
    Err(refuse(
        format!("{subject} with method.method = {:?}", spec.method.method),
        hint,
    ))
}

/// The members of `method` a determinant job reads beside the method, the
/// functional and the basis: every correlated method's controls refused by
/// name.
///
/// # Errors
/// [`QError::InvalidInput`] naming the member.
pub(crate) fn refuse_correlation_controls(spec: &JobSpec, subject: &str) -> Result<()> {
    let m = &spec.method;
    for (member, present) in [
        ("method.frozen_core", m.frozen_core.is_some()),
        ("method.fno_threshold", m.fno_threshold.is_some()),
        ("method.multireference", m.multireference.is_some()),
        ("method.pno", m.pno.is_some()),
    ] {
        if present {
            return Err(invalid(
                member,
                format!(
                    "{subject} does not read it; a control accepted and discarded is not offered. Remove it"
                ),
            ));
        }
    }
    Ok(())
}

/// Finish a result the way every route does: the remediations of its
/// error, the wall time and the provenance members of the request.
pub(crate) fn finish(result: &mut CalcResult, spec: &JobSpec, started: std::time::Instant) {
    result.remediation = crate::remediation::suggest(result, spec);
    result.run.wall_seconds = started.elapsed().as_secs_f64();
    result.run.intent.clone_from(&spec.task.intent);
    result.run.experiment.clone_from(&spec.task.experiment);
}
