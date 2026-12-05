//! The opt-in nuclear-Hessian controls through the job layer (`engine.hessian`).
//!
//! The library work behind these lives in `qemicore_opt::hessian`
//! (carried symmetry, Richardson columns, O1NumHess, Jacobi–Davidson lowest
//! modes), `qemicore_opt::vibrations` (soft-mode grid recheck, per-mode error
//! bars), `qemicore_scf::cphf::block` with each reference's `hessian_block`
//! (the block response solve and its residual error), the atomic polar
//! tensors of `qemicore_scf::cphf::directional::molecular::apt`, and
//! `qemicore_scf::guess::guided::ReferenceOrbitals`. This module decides
//! which of them a job may ask for and writes the request back; the
//! executors are `crate::execute::hessian` and `crate::frequency_response`.
//!
//! # Where it applies
//!
//! Three routes, each reading its own members:
//!
//! - a molecular **finite-difference frequency** job: `method`, `symmetry`,
//!   `richardson`, `grid_recheck`, `seeded`, `uncertainty`;
//! - a molecular **analytic frequency** job (`hessian_response = "analytic"`):
//!   `solver`, `polar_tensor`, `uncertainty`;
//! - the **verification** of a converged `optimize` or `saddle` job
//!   (`engine.opt.verify = true`): `method`, `symmetry`, `seeded`, or
//!   `lowest_modes` with `seeded`.
//!
//! A finite-difference frequency job **in an environment** (C-PCM, COSMO,
//! external charges) reads `seeded` alone: its displaced fields start from
//! the orbitals of the field converged in the environment at the reference
//! geometry (`crate::environment::gradient_from`).
//!
//! The block itself is refused by name on every other job and route (ECP,
//! X2C, periodic, interaction, anharmonic, IRC, NEB, and every other job in
//! an environment), and each member on a route that does not read it, at
//! the plan and at the run alike. Absent, nothing here runs and the job keeps its identity; present,
//! every member the route reads is written back, so an empty block and its
//! defaults spelled out hash alike (and differ from absence, because the
//! block's presence adds the diagnostics report to the result).

use qemicore_common::schema::job::{
    HessianGridRecheckSpec, HessianRichardsonSpec, HessianSolverSpec, HessianSpec, JobSpec,
    LowestModesSpec,
};
use qemicore_common::{QError, Result};
use qemicore_opt::hessian::{davidson, richardson};
use qemicore_scf::cphf::block::{BlockSettings, FrequencyTarget, Stopping};

/// Source of the thermochemical terms from the finite-difference noise model.
pub const FINITE_DIFFERENCE_SIGMA_SOURCE: &str = "harmonic frequencies: finite-difference Hessian asymmetry |H_ij - H_ji|/2 as independent element standard deviations, first-order perturbation of each mode, propagated through d(ZPE, U, H, S, G)/d(nu) in quadrature; heuristic, one sample per element, NOT calibrated";
/// Source of the thermochemical terms from element bounds (Richardson pair
/// truncation and rotated-grid shifts).
pub const FINITE_DIFFERENCE_BOUND_SOURCE: &str = "harmonic frequencies: element bounds on the finite-difference Hessian (unrefined Richardson truncation 4/3|H(h)-H(h/2)|, rotated-grid shift of soft modes) mapped to per-mode half-widths and summed linearly over modes; heuristic, first order and asymptotic, NOT calibrated";
/// Source of the thermochemical terms from the block response residual.
pub const RESPONSE_BOUND_SOURCE: &str = "harmonic frequencies: analytic Hessian error from the block response residuals, |first-order estimate| plus the second-order remainder with the subspace's smallest Ritz value standing in for the lowest orbital-Hessian eigenvalue, mapped to per-mode half-widths and summed linearly over modes; heuristic, the Ritz value is an upper bound on that eigenvalue so the remainder is an estimate, NOT a bound";

/// The O1NumHess route's name.
const O1NUMHESS: &str = "o1numhess";
/// The central-difference route's name.
const CENTRAL: &str = "central";

/// Which Hessian the block steers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Route {
    /// A finite-difference frequency job.
    FiniteDifference,
    /// An analytic frequency job.
    Analytic,
    /// The verification of a converged optimization or saddle search.
    Verification,
}

/// The finite-difference route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Method {
    /// `6N` central-difference gradients.
    Central,
    /// The O1NumHess seminumerical reconstruction.
    O1NumHess,
}

/// How analytic IR is formed from atomic polar tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PolarTensor {
    /// From the block solve's retained nuclear density derivatives.
    Density,
    /// From three field responses (RHF).
    Field,
}

/// `engine.hessian`, resolved.
#[derive(Debug, Clone, PartialEq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent switches, each a member of the request or the route it was asked on"
)]
pub(crate) struct Controls {
    pub route: Route,
    pub method: Method,
    pub symmetry: bool,
    pub richardson: Option<richardson::Selection>,
    pub grid_recheck: Option<f64>,
    pub seeded: bool,
    pub lowest_modes: Option<davidson::Settings>,
    pub solver: Option<BlockSettings>,
    pub polar_tensor: Option<PolarTensor>,
    pub uncertainty: bool,
    /// A frequency job in an environment, which reads `seeded` alone.
    pub environment: bool,
}

fn unsupported(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.into()),
    }
}

fn invalid(member: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("engine.hessian.{member}"),
        message: message.into(),
    }
}

const HINT: &str = "engine.hessian steers the molecular Hessian of a frequency job (finite-difference or engine.hessian_response = \"analytic\") and the verification of an optimize/saddle job with engine.opt.verify = true; drop the block";

/// The route a job's Hessian takes, or the refusal of the block on it.
fn route(spec: &JobSpec) -> Result<Route> {
    let refuse = |what: &str| Err(unsupported(format!("engine.hessian on {what}"), HINT));
    if crate::periodic::requested(spec) {
        return refuse("a periodic job");
    }
    if crate::ecp::requested(spec) {
        return refuse("an effective-core-potential job");
    }
    if crate::x2c::requested(spec) {
        return refuse("an X2C job");
    }
    if crate::interaction::requested(spec) {
        return refuse("an interaction job");
    }
    if crate::environment::requested(spec) && !environment_frequencies(spec) {
        return refuse("a job in an environment");
    }
    if spec.engine.isotope_spectrum.is_some() {
        return refuse("an isotope-spectrum job");
    }
    match spec.task.prop.as_str() {
        "frequencies" if crate::frequency_response::requested(spec) => Ok(Route::Analytic),
        "frequencies" => Ok(Route::FiniteDifference),
        "optimize" | "saddle" => {
            if spec.engine.opt.as_ref().and_then(|o| o.verify) == Some(true) {
                Ok(Route::Verification)
            } else {
                refuse(&format!(
                    "task.prop = {:?} without engine.opt.verify = true (the block steers \
                     the verification Hessian only)",
                    spec.task.prop
                ))
            }
        }
        prop => refuse(&format!("task.prop = {prop:?}")),
    }
}

/// A finite-difference frequency job in an environment: the one job in an
/// environment the block applies to, and of its members `seeded` alone
/// ([`ENVIRONMENT_READS`]).
fn environment_frequencies(spec: &JobSpec) -> bool {
    crate::environment::requested(spec)
        && spec.task.prop == "frequencies"
        && !crate::frequency_response::requested(spec)
}

/// What a frequency job in an environment reads of the block. The displaced
/// fields start from the reference's orbitals as they do in the gas phase;
/// the other members are refused there: the surface does not have the
/// molecule's point group (`symmetry`), and the refinements, the
/// reconstruction, the recheck and the error model were validated on the
/// gas-phase gradient alone.
const ENVIRONMENT_READS: &[&str] = &["seeded"];

/// Whether the job's displaced gradients are analytic closed-shell or
/// unrestricted SCF gradients that a carried reference can seed.
fn seedable(spec: &JobSpec) -> bool {
    if !crate::settings::uses_analytic_gradient(spec) || spec.task.providers.is_some() {
        return false;
    }
    match spec.method.method.to_ascii_uppercase().as_str() {
        "HF" | "UHF" => true,
        "RHF" => spec.mol.mult == 1,
        _ => false,
    }
}

/// Members set on a route that does not read them, in declaration order.
fn foreign(request: &HessianSpec, route: Route, environment: bool) -> Option<&'static str> {
    let set = [
        ("method", request.method.is_some()),
        ("symmetry", request.symmetry.is_some()),
        ("richardson", request.richardson.is_some()),
        ("grid_recheck", request.grid_recheck.is_some()),
        ("seeded", request.seeded.is_some()),
        ("lowest_modes", request.lowest_modes.is_some()),
        ("solver", request.solver.is_some()),
        ("polar_tensor", request.polar_tensor.is_some()),
        ("uncertainty", request.uncertainty.is_some()),
    ];
    let reads: &[&str] = match route {
        Route::FiniteDifference if environment => ENVIRONMENT_READS,
        Route::FiniteDifference => &[
            "method",
            "symmetry",
            "richardson",
            "grid_recheck",
            "seeded",
            "uncertainty",
        ],
        Route::Analytic => &["solver", "polar_tensor", "uncertainty"],
        Route::Verification => &["method", "symmetry", "seeded", "lowest_modes"],
    };
    set.iter()
        .find(|(name, present)| *present && !reads.contains(name))
        .map(|(name, _)| *name)
}

fn route_name(route: Route) -> &'static str {
    match route {
        Route::FiniteDifference => "a finite-difference frequency job",
        Route::Analytic => "an analytic frequency job",
        Route::Verification => "an optimizer's verification",
    }
}

/// The resolved controls of `engine.hessian`, or `None` when it is absent.
///
/// # Errors
/// [`QError::Unsupported`] on a job the block does not apply to;
/// [`QError::InvalidInput`] naming a member set on a route that does not read
/// it, an out-of-range value or a misspelling.
#[allow(
    clippy::too_many_lines,
    reason = "one check per member and combination, in declaration order"
)]
pub(crate) fn resolve(spec: &JobSpec) -> Result<Option<Controls>> {
    let Some(request) = spec.engine.hessian.as_deref() else {
        return Ok(None);
    };
    let route = route(spec)?;
    let environment = environment_frequencies(spec);
    if let Some(member) = foreign(request, route, environment) {
        let reader = if environment {
            "a frequency job in an environment, which reads seeded alone"
        } else {
            route_name(route)
        };
        return Err(invalid(member, format!("not read by {reader}")));
    }
    let method = match request.method.as_deref() {
        None | Some(CENTRAL) => Method::Central,
        Some(O1NUMHESS) => Method::O1NumHess,
        Some(other) => {
            return Err(invalid(
                "method",
                format!("expected one of central, o1numhess; got {other:?}"),
            ));
        }
    };
    let lowest_modes = request
        .lowest_modes
        .as_ref()
        .map(resolve_lowest_modes)
        .transpose()?;
    if lowest_modes.is_some() && (request.method.is_some() || request.symmetry.is_some()) {
        let member = if request.method.is_some() {
            "method"
        } else {
            "symmetry"
        };
        return Err(invalid(
            member,
            "the lowest-modes verification forms no Hessian; drop this member or lowest_modes",
        ));
    }
    let symmetry = request.symmetry.unwrap_or(false);
    if method == Method::O1NumHess {
        for (member, present) in [
            ("symmetry", request.symmetry.is_some()),
            ("richardson", request.richardson.is_some()),
            ("grid_recheck", request.grid_recheck.is_some()),
            ("uncertainty", request.uncertainty.is_some()),
        ] {
            if present {
                return Err(invalid(
                    member,
                    "applies to the central-difference route; the O1NumHess reconstruction \
                     has no stencil to refine, carry symmetry over or take an error model from",
                ));
            }
        }
    }
    let richardson = request
        .richardson
        .as_ref()
        .map(resolve_richardson)
        .transpose()?;
    let grid_recheck = request
        .grid_recheck
        .as_ref()
        .map(|g| resolve_grid_recheck(spec, g))
        .transpose()?;
    let seeded = request.seeded.unwrap_or(false);
    if seeded && !seedable(spec) {
        return Err(invalid(
            "seeded",
            "carried reference orbitals seed only analytic-gradient RHF/UHF/RKS/UKS SCFs \
             without a provider block; this job's displaced gradients are not those",
        ));
    }
    let solver = request
        .solver
        .as_ref()
        .map(|s| resolve_solver(spec, s))
        .transpose()?;
    let polar_tensor = request
        .polar_tensor
        .as_deref()
        .map(|p| resolve_polar_tensor(spec, p, solver.is_some()))
        .transpose()?;
    let uncertainty = request.uncertainty.unwrap_or(false);
    if uncertainty && route == Route::Analytic && solver.is_none() {
        return Err(invalid(
            "uncertainty",
            "the analytic error bars come from the block solve's residuals; add \
             engine.hessian.solver (an empty object takes its defaults)",
        ));
    }
    let mut solver = solver;
    if let (Some(settings), Some(PolarTensor::Density)) = (solver.as_mut(), polar_tensor) {
        settings.retain_densities = true;
    }
    Ok(Some(Controls {
        route,
        method,
        symmetry,
        richardson,
        grid_recheck,
        seeded,
        lowest_modes,
        solver,
        polar_tensor,
        uncertainty,
        environment,
    }))
}

/// The block's door, at the plan and at the run alike.
///
/// # Errors
/// As [`resolve`].
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    resolve(spec).map(|_| ())
}

fn resolve_lowest_modes(request: &LowestModesSpec) -> Result<davidson::Settings> {
    let mut settings = davidson::Settings::default();
    if let Some(roots) = request.roots {
        if roots == 0 {
            return Err(invalid("lowest_modes.roots", "expected at least 1; got 0"));
        }
        settings.roots = roots as usize;
    }
    if let Some(tolerance) = request.residual_tolerance {
        if !(tolerance.is_finite() && tolerance > 0.0) {
            return Err(invalid(
                "lowest_modes.residual_tolerance",
                format!("expected a positive value in cm^-2; got {tolerance}"),
            ));
        }
        settings.residual_tolerance = tolerance;
    }
    if let Some(products) = request.max_products {
        if products == 0 {
            return Err(invalid(
                "lowest_modes.max_products",
                "expected at least 1; got 0",
            ));
        }
        settings.max_products = products as usize;
    }
    Ok(settings)
}

fn resolve_richardson(request: &HessianRichardsonSpec) -> Result<richardson::Selection> {
    let mut selection = richardson::Selection::default();
    if let Some(soft_below) = request.soft_below {
        if !(soft_below.is_finite() && soft_below > 0.0) {
            return Err(invalid(
                "richardson.soft_below",
                format!("expected a positive wavenumber in cm^-1; got {soft_below}"),
            ));
        }
        selection.soft_below = soft_below;
    }
    if let Some(capture) = request.capture {
        if !(capture > 0.0 && capture <= 1.0) {
            return Err(invalid(
                "richardson.capture",
                format!("expected a value in (0, 1]; got {capture}"),
            ));
        }
        selection.capture = capture;
    }
    if let Some(columns) = request.max_columns {
        if columns == 0 {
            return Err(invalid(
                "richardson.max_columns",
                "expected at least 1; got 0",
            ));
        }
        selection.max_columns = columns as usize;
    }
    Ok(selection)
}

fn resolve_grid_recheck(spec: &JobSpec, request: &HessianGridRecheckSpec) -> Result<f64> {
    if crate::execute::select_functional(spec, &mut Vec::new())?.is_none() {
        return Err(invalid(
            "grid_recheck",
            "a rotated-grid recheck needs a functional: Hartree-Fock has no integration grid",
        ));
    }
    let threshold = request
        .threshold
        .unwrap_or(qemicore_opt::vibrations::soft_modes::DEFAULT_THRESHOLD);
    if !(threshold.is_finite() && threshold > 0.0) {
        return Err(invalid(
            "grid_recheck.threshold",
            format!("expected a positive wavenumber in cm^-1; got {threshold}"),
        ));
    }
    Ok(threshold)
}

fn resolve_solver(spec: &JobSpec, request: &HessianSolverSpec) -> Result<BlockSettings> {
    let mut settings = BlockSettings::default();
    if let Some(tolerance) = request.tolerance {
        if !(tolerance.is_finite() && tolerance > 0.0 && tolerance < 1.0) {
            return Err(invalid(
                "solver.tolerance",
                format!("expected a relative residual in (0, 1); got {tolerance}"),
            ));
        }
        settings.tolerance = tolerance;
    }
    if let Some(rounds) = request.max_rounds {
        if rounds == 0 {
            return Err(invalid("solver.max_rounds", "expected at least 1; got 0"));
        }
        settings.max_rounds = rounds as usize;
    }
    match request.stopping.as_deref() {
        None | Some("residual") => {
            if request.frequency_tolerance.is_some() {
                return Err(invalid(
                    "solver.frequency_tolerance",
                    "read only by stopping = \"frequency\"",
                ));
            }
        }
        Some("frequency") => {
            let mut target = FrequencyTarget {
                masses_u: spec.engine.thermo.as_ref().and_then(|t| t.masses_u.clone()),
                ..FrequencyTarget::default()
            };
            if let Some(tolerance) = request.frequency_tolerance {
                if !(tolerance.is_finite() && tolerance > 0.0) {
                    return Err(invalid(
                        "solver.frequency_tolerance",
                        format!("expected a positive wavenumber in cm^-1; got {tolerance}"),
                    ));
                }
                target.tolerance_cm = tolerance;
            }
            settings.stopping = Stopping::Frequency(target);
        }
        Some(other) => {
            return Err(invalid(
                "solver.stopping",
                format!("expected one of residual, frequency; got {other:?}"),
            ));
        }
    }
    settings.correct = request.correct.unwrap_or(false);
    Ok(settings)
}

fn resolve_polar_tensor(spec: &JobSpec, name: &str, block: bool) -> Result<PolarTensor> {
    if spec.engine.ir_response.as_deref() != Some("analytic") {
        return Err(invalid(
            "polar_tensor",
            "replaces the per-mode dipole responses of analytic IR; set \
             engine.ir_response = \"analytic\"",
        ));
    }
    match name {
        "density" if block => Ok(PolarTensor::Density),
        "density" => Err(invalid(
            "polar_tensor",
            "the density route contracts the block solve's retained density derivatives; \
             add engine.hessian.solver",
        )),
        "field" if crate::frequency_response::reference_label(spec) == "RHF" => {
            Ok(PolarTensor::Field)
        }
        "field" => Err(invalid(
            "polar_tensor",
            "the field route is built for the RHF reference only; use \"density\" with \
             engine.hessian.solver",
        )),
        other => Err(invalid(
            "polar_tensor",
            format!("expected one of density, field; got {other:?}"),
        )),
    }
}

/// `engine.hessian` written back with every member its route reads.
pub(crate) fn canonical(controls: &Controls) -> HessianSpec {
    let method_name = match controls.method {
        Method::Central => CENTRAL,
        Method::O1NumHess => O1NUMHESS,
    };
    let central = controls.method == Method::Central;
    let richardson = controls.richardson.map(|s| HessianRichardsonSpec {
        soft_below: Some(s.soft_below),
        capture: Some(s.capture),
        max_columns: (s.max_columns != usize::MAX)
            .then(|| u32::try_from(s.max_columns).unwrap_or(u32::MAX)),
    });
    let grid_recheck = controls
        .grid_recheck
        .map(|threshold| HessianGridRecheckSpec {
            threshold: Some(threshold),
        });
    let lowest_modes = controls.lowest_modes.map(|s| LowestModesSpec {
        roots: u32::try_from(s.roots).ok(),
        residual_tolerance: Some(s.residual_tolerance),
        max_products: u32::try_from(s.max_products).ok(),
    });
    let solver = controls.solver.as_ref().map(|s| {
        let (stopping, frequency_tolerance) = match &s.stopping {
            Stopping::Residual => ("residual", None),
            Stopping::Frequency(target) => ("frequency", Some(target.tolerance_cm)),
        };
        HessianSolverSpec {
            tolerance: Some(s.tolerance),
            max_rounds: u32::try_from(s.max_rounds).ok(),
            stopping: Some(stopping.into()),
            frequency_tolerance,
            correct: Some(s.correct),
        }
    });
    let polar_tensor = controls.polar_tensor.map(|p| {
        match p {
            PolarTensor::Density => "density",
            PolarTensor::Field => "field",
        }
        .to_owned()
    });
    match controls.route {
        // In an environment the route reads `seeded` alone, and a member it
        // does not read would be refused when the request is resolved again.
        Route::FiniteDifference if controls.environment => HessianSpec {
            seeded: Some(controls.seeded),
            ..HessianSpec::default()
        },
        Route::FiniteDifference => HessianSpec {
            method: Some(method_name.into()),
            symmetry: central.then_some(controls.symmetry),
            richardson,
            grid_recheck,
            seeded: Some(controls.seeded),
            uncertainty: central.then_some(controls.uncertainty),
            ..HessianSpec::default()
        },
        Route::Analytic => HessianSpec {
            solver,
            polar_tensor,
            uncertainty: Some(controls.uncertainty),
            ..HessianSpec::default()
        },
        Route::Verification if lowest_modes.is_some() => HessianSpec {
            seeded: Some(controls.seeded),
            lowest_modes,
            ..HessianSpec::default()
        },
        Route::Verification => HessianSpec {
            method: Some(method_name.into()),
            symmetry: central.then_some(controls.symmetry),
            seeded: Some(controls.seeded),
            ..HessianSpec::default()
        },
    }
}

/// What `engine.hessian` offers, for the capabilities document.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "request": "engine.hessian",
        "routes": {
            "finite_difference_frequencies": ["method", "symmetry", "richardson", "grid_recheck", "seeded", "uncertainty"],
            "analytic_frequencies": ["solver", "polar_tensor", "uncertainty"],
            "verification": ["method", "symmetry", "seeded", "lowest_modes"],
            "finite_difference_frequencies_in_an_environment": ENVIRONMENT_READS
        },
        "methods": [CENTRAL, O1NUMHESS],
        "carried_symmetry_tolerance_bohr": qemicore_opt::hessian::carried_symmetry::DEFAULT_MAX_DEVIATION,
        "polar_tensor": {"density": "block solve's retained density derivatives, 0 solves", "field": "three field responses, RHF only"},
        "results": ["freq.hessian", "freq_analytic.hessian", "opt.verification.lowest_modes", "thermo.uncertainty"],
        "uncertainty_basis": "heuristic: finite-difference asymmetry, Richardson pair, rotated-grid shift, or block-residual first-order error with a Ritz-estimated remainder",
        "absent_identity_unchanged": true,
        "refused": "every other job and route: energies, gradients, IRC, NEB, anharmonic, ECP, X2C, periodic, interaction, isotope spectra, and in an environment everything but a finite-difference frequency job's seeded"
    })
}
