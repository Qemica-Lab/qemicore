//! Certify mode through the job layer (`engine.certify`).
//!
//! [`qemicore_scf::certify::unrestricted`] replaces the ordinary UHF/UKS
//! solve of a plain molecular single point: it analyses the converged
//! state's real orbital Hessian, follows a saddle downhill, and restarts from
//! seeded random rotations of every orbital when the softest mode is soft (or
//! always), keeping the lowest solution. The job reports what it found as
//! `diag.mean_field.certify` and adds the linearized SCF error to the budget.
//!
//! # Where it applies
//!
//! Only on the job it was built for, and refused by name everywhere else (a
//! setting accepted and discarded is worse than one rejected): `task.prop =
//! "energy"`, an unrestricted reference (`UHF`, or `HF` on an open shell,
//! with or without a functional), and nothing but SCF controls besides. The
//! admission is a positive list: a member of `task`, `method` or `engine`
//! that this route does not read, set to anything but its default, is
//! refused, so a field added later is refused here until someone wires it.
//! Certify mode is itself the stability analysis and its follow, on the
//! real rotations: it reads `engine.stability`'s threshold, Davidson limits
//! and follow controls (their defaults are its own), and supersedes its mode
//! and classes.
//!
//! Absent, nothing here runs and the job keeps its identity; present, the
//! controls are written back in full.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::schema::job::{CertifySpec, EngineSpec, JobSpec, MethodSpec};
use qemicore_common::schema::result::{CertifiedSolution, CertifyInfo};
use qemicore_common::{QError, Result};
use qemicore_dft::contribution::XcContribution;
use qemicore_ints::IntegralEngine;
use qemicore_mol::Molecule;
use qemicore_scf::ScfSettings;
use qemicore_scf::certify::{Certified, CertifySettings, MultiStart};
use qemicore_scf::fock::FockContribution;
use qemicore_scf::uhf::UhfResult;
use serde_json::Value;

/// The spellings of [`MultiStart`].
const MULTI_STARTS: [(&str, MultiStart); 3] = [
    ("never", MultiStart::Never),
    ("when-soft", MultiStart::WhenSoft),
    ("always", MultiStart::Always),
];

/// Members of `engine` the certified route reads: the SCF controls, the
/// stability controls it shares, and the quadrature of a functional.
const ENGINE: [&str; 12] = [
    "certify",
    "stability",
    "convergence",
    "max_iterations",
    "linear_dependency_threshold",
    "diis_space",
    "guess",
    "level_shift",
    "fock",
    "auxiliary",
    "second_order",
    "grid",
];

/// Members of `method` it reads.
const METHOD: [&str; 5] = ["method", "functional", "basis", "xc", "dispersion"];

/// Most restarts accepted.
const MAX_STARTS: u32 = 64;

/// Source text of the linearized-error budget term.
pub const LINEARIZED_TERM_SOURCE: &str = "self-consistency: certify mode's linearized SCF error ½ gᵀH⁻¹g at the reported state (soft modes exact, orbital-energy-difference diagonal elsewhere); heuristic, a linearization rather than a bound";

fn unsupported(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.into()),
    }
}

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("engine.certify.{field}"),
        message: message.into(),
    }
}

const HINT: &str = "certify mode runs on a plain molecular UHF/UKS energy (task.prop = \"energy\", method UHF, or HF on an open shell) with SCF controls only; drop engine.certify or the named member";

/// Every member of `section` set to something other than its default and
/// not in `allowed`.
fn foreign(actual: &Value, default: &Value, allowed: &[&str]) -> Vec<String> {
    let empty = serde_json::Map::new();
    let defaults = default.as_object().unwrap_or(&empty);
    actual
        .as_object()
        .unwrap_or(&empty)
        .iter()
        .filter(|(key, value)| {
            !allowed.contains(&key.as_str()) && defaults.get(key.as_str()) != Some(value)
        })
        .map(|(key, _)| key.clone())
        .collect()
}

fn admit(spec: &JobSpec) -> Result<()> {
    let refuse = |member: String| {
        Err(unsupported(
            format!("engine.certify on a job with {member}"),
            HINT,
        ))
    };
    let value = |v: Result<Value, serde_json::Error>| {
        v.map_err(|e| QError::Internal {
            location: "certify::admit".into(),
            message: e.to_string(),
        })
    };
    let document = value(serde_json::to_value(spec))?;
    let method_default = value(serde_json::to_value(MethodSpec::default()))?;
    let engine_default = value(serde_json::to_value(EngineSpec::default()))?;
    // Optional members of the document and of `task` serialize only when
    // set, so against an empty default every one present is set.
    // The seed is always written and the SCF draws nothing from it.
    let sections = ["schema", "mol", "task", "method", "engine", "rng_seed"];
    if let Some(member) = foreign(&document, &Value::Null, &sections)
        .into_iter()
        .next()
    {
        return refuse(member);
    }
    if spec.task.prop != "energy" {
        return refuse(format!("task.prop = {:?}", spec.task.prop));
    }
    if let Some(member) = foreign(&document["task"], &Value::Null, &["prop"])
        .into_iter()
        .next()
    {
        return refuse(format!("task.{member}"));
    }
    if let Some(member) = foreign(&document["method"], &method_default, &METHOD)
        .into_iter()
        .next()
    {
        return refuse(format!("method.{member}"));
    }
    if let Some(member) = foreign(&document["engine"], &engine_default, &ENGINE)
        .into_iter()
        .next()
    {
        return refuse(format!("engine.{member}"));
    }
    let method = spec.method.method.to_ascii_uppercase();
    let unrestricted = method == "UHF" || (method == "HF" && spec.mol.mult > 1);
    if !unrestricted {
        return refuse(format!(
            "method {:?} at multiplicity {} (not an unrestricted reference)",
            spec.method.method, spec.mol.mult
        ));
    }
    if let Some((name, functional)) = crate::execute::select_functional(spec, &mut Vec::new())?
        && (functional.needs_kinetic()
            || functional.range_separation().is_some()
            || functional.nonlocal_correlation().is_some())
    {
        // The Kohn-Sham response the certificate needs carries no `τ`,
        // range-separated or nonlocal terms.
        return refuse(format!(
            "functional {name} (a meta-GGA, range-separated or nonlocal functional has no density kernel here)"
        ));
    }
    if crate::mean_field::controls(spec)?.is_some() {
        return refuse("a supplied two-electron interaction (a range-separated route)".into());
    }
    Ok(())
}

/// The resolved controls of `engine.certify`, or `None` when it is absent.
///
/// # Errors
/// [`QError::Unsupported`] on a job it does not apply to;
/// [`QError::InvalidInput`] naming an out-of-range or misspelled control.
pub(crate) fn resolve(spec: &JobSpec) -> Result<Option<CertifySettings>> {
    let Some(request) = spec.engine.certify.as_ref() else {
        return Ok(None);
    };
    admit(spec)?;
    let mut settings = CertifySettings::default();
    if let Some(name) = request.multi_start.as_deref() {
        settings.multi_start = MULTI_STARTS
            .iter()
            .find(|(spelling, _)| *spelling == name)
            .map(|(_, mode)| *mode)
            .ok_or_else(|| {
                invalid(
                    "multi_start",
                    format!("expected one of never, when-soft, always; got {name:?}"),
                )
            })?;
    }
    if let Some(starts) = request.starts {
        if !(1..=MAX_STARTS).contains(&starts) {
            return Err(invalid(
                "starts",
                format!("expected 1 to {MAX_STARTS}; got {starts}"),
            ));
        }
        settings.starts = starts;
    }
    if let Some(perturbation) = request.perturbation {
        if !(perturbation > 0.0 && perturbation <= 1.0) {
            return Err(invalid(
                "perturbation",
                format!("expected a value in (0, 1] radians; got {perturbation}"),
            ));
        }
        settings.perturbation = perturbation;
    }
    if let Some(seed) = request.seed {
        settings.seed = seed;
    }
    if let Some(threshold) = request.soft_threshold {
        if !(threshold.is_finite() && threshold > 0.0) {
            return Err(invalid(
                "soft_threshold",
                format!("expected a positive value; got {threshold}"),
            ));
        }
        settings.soft_threshold = threshold;
    }
    Ok(Some(settings))
}

/// `settings` with the controls it shares with the ordinary stability
/// analysis taken from `stability` (`engine.stability`, resolved).
pub(crate) fn with_stability(
    settings: CertifySettings,
    stability: &qemicore_scf::stability::StabilitySettings,
) -> CertifySettings {
    CertifySettings {
        threshold: stability.threshold,
        max_iterations: stability.max_iterations,
        tolerance: stability.tolerance,
        max_follows: stability.max_follows,
        follow_step: stability.follow_step,
        ..settings
    }
}

/// `engine.certify` written back with every control the run used.
pub(crate) fn canonical(settings: &CertifySettings) -> CertifySpec {
    let multi_start = MULTI_STARTS
        .iter()
        .find(|(_, mode)| *mode == settings.multi_start)
        .map(|(name, _)| (*name).to_owned());
    CertifySpec {
        multi_start,
        starts: Some(settings.starts),
        perturbation: Some(settings.perturbation),
        seed: Some(settings.seed),
        soft_threshold: Some(settings.soft_threshold),
    }
}

/// The result block of a certified run.
pub(crate) fn info<T>(certified: &Certified<T>) -> CertifyInfo {
    let certificate = &certified.certificate;
    CertifyInfo {
        eigenvalues: certificate.eigenvalues.clone(),
        converged: certificate.converged,
        minimum: certificate.minimum,
        gradient_norm: certificate.gradient_norm,
        linearized_error: certificate.linearized_error,
        solutions: certified
            .solutions
            .iter()
            .map(|s| CertifiedSolution {
                energy: s.energy,
                s_squared: s.s_squared,
                iterations: s.iterations,
                start: s.start,
            })
            .collect(),
        distinct: certified.distinct,
        follows: certified.follows,
        multi_start: certified.multi_start,
        failed_starts: certified.failed_starts,
    }
}

/// The linearized SCF error as a heuristic numeric budget term, when the
/// state is not a saddle.
pub(crate) fn linearized_term<T>(certified: &Certified<T>) -> Option<ErrorTerm> {
    certified.certificate.linearized_error.map(|error| {
        let mut term = ErrorTerm::symmetric(TermKind::Numeric, error, ConfidenceBasis::Heuristic);
        term.source = Some(LINEARIZED_TERM_SOURCE.into());
        term
    })
}

/// The certified unrestricted solve of a job: UHF, or UKS on the job's
/// functional with its kernel exposed
/// ([`XcContribution::with_kernel`]).
///
/// # Errors
/// As [`qemicore_scf::certify::unrestricted`].
pub(crate) fn solve(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    settings: ScfSettings,
    xc: Option<&XcContribution>,
    certify: CertifySettings,
) -> Result<Certified<UhfResult>> {
    let kernel = xc.map(XcContribution::with_kernel);
    let term = kernel.as_ref().map(|k| k as &dyn FockContribution);
    qemicore_scf::certify::unrestricted(ctx, mol, basis, engine, settings, term, certify)
}
