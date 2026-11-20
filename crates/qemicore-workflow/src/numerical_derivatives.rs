//! Numerical nuclear derivatives of a correlated total energy: the
//! conventional route (ORCA `NumGrad`/`NumFreq`, Gaussian `Freq=Numer`,
//! Psi4 `findif`) for the single-reference correlated methods that have no
//! analytic gradient in this build.
//!
//! # What runs
//!
//! `method.method = "MP2"`, `"CCSD"` or `"CCSD(T)"` (restricted closed
//! shell, or unrestricted on a UHF determinant for an open shell), or
//! `"CASSCF"`, `"NEVPT2"` or `"CASPT2"` on one state (RHF or ROHF orbitals,
//! the active space re-selected by the job's rule at every geometry, since
//! 2026-11-07), with `task.prop` one of [`PROPERTIES`]. The gradient is a central difference of
//! the method's **total** energy — SCF and correlation, each re-run from
//! scratch at every displaced geometry, the basis rebuilt on the moved
//! nuclei — so an optimisation, a saddle search and a reaction path move on
//! the correlated surface and not on the reference's. Frequencies are central
//! differences of that numerical gradient (finite differences of finite
//! differences, as `NumFreq` on `NumGrad`): `6N(6N + 1)` energies for the
//! Hessian, which the plan and a warning state.
//!
//! The executor's [`crate::execute`] energy at a displaced geometry is where
//! the correlated energy is formed; the finite-difference driver itself
//! (`qemicore_scf::grad::numerical`) is method-agnostic. Before this module
//! the driver differenced the reference energy only, so the combination was
//! refused rather than answered with an RHF gradient under an MP2 label; the
//! test that MP2 and RHF gradients differ by the correlation gradient guards
//! that it stays fixed.
//!
//! # What is refused, and why
//!
//! - The pair-natural-orbital levels and frozen natural orbitals: their
//!   truncation is chosen by occupation thresholds at each geometry, so the
//!   number of retained orbitals can change between two displacements and
//!   the surface is not differentiable.
//! - Coupled cluster on a factorised route (`engine.fock = "df"`,
//!   `engine.cholesky_threshold`): only the dense route is wired here. MP2
//!   with `engine.fock = "df"` (RI-MP2) differentiates smoothly and runs.
//! - An analytic IR response (`engine.ir_response`), `engine.raman_field`,
//!   Raman intensities and analytic Hessian routes. The IR intensities
//!   (`engine.ir_step`) and Raman activities (`engine.raman_step`) of the
//!   numerical frequencies are the method's field dipoles and polarizabilities
//!   along each mode (since 2026-11-07, [`crate::field_dipole`]).
//! - An accuracy target choosing the level: the contract's error model is
//!   one of energies.
//! - Anharmonic analyses and molecular dynamics stay refused by their own
//!   doors (a quartic force field from finite differences of finite
//!   differences; a trajectory of `6N + 1` correlated energies per step), and
//!   an elastic band (`neb`) on a correlated surface is refused as a cost:
//!   every image of every iteration would cost `6N + 1` correlated energies.
//!
//! # Semi-numerical Hessians
//!
//! The same module states the route for the two levels that have an
//! analytic gradient but no analytic Hessian and gained frequencies, saddle
//! searches and reaction paths with it — the SCAN functional and
//! Hartree–Fock in an environment ([`HESSIAN_PROPERTIES`]): the Hessian is
//! central differences of analytic gradients (`engine.hessian_step`), as for
//! every other frequency job without an analytic Hessian, and the result's
//! `SEMI_NUMERICAL_HESSIAN` warning says so and which intensities are absent.

use qemicore_common::error::{Severity, Warning};
use qemicore_common::schema::job::{FrozenCoreSpec, JobSpec};
use qemicore_common::schema::plan::CostEstimate;
use qemicore_common::{QError, Result};

/// The properties a correlated job may ask for on the numerical route.
pub(crate) const PROPERTIES: [&str; 5] = ["gradient", "optimize", "saddle", "irc", "frequencies"];

/// The correlated level a job differentiates numerically.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Level {
    /// Second-order Møller–Plesset perturbation theory.
    Mp2,
    /// Canonical CCSD or CCSD(T), dense route.
    CoupledCluster(crate::coupled_cluster::Level),
    /// CASSCF, NEVPT2 or CASPT2 on one state, dense route (selected CI is
    /// recognised so the door can refuse it by name).
    Multireference(crate::multireference::Method),
}

impl Level {
    /// The method's label, as the result's level spells it.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Mp2 => "MP2",
            Self::CoupledCluster(level) => level.label(),
            Self::Multireference(method) => method.label(),
        }
    }

    /// Whether the level is a multireference method.
    pub(crate) const fn is_multireference(self) -> bool {
        matches!(self, Self::Multireference(_))
    }
}

/// The correlated level a job's method names, PNO levels and selected CI
/// included; `None` for a mean-field method.
pub(crate) fn correlated(spec: &JobSpec) -> Option<Level> {
    if spec.method.method.eq_ignore_ascii_case("MP2") {
        return Some(Level::Mp2);
    }
    crate::coupled_cluster::requested(spec)
        .map(Level::CoupledCluster)
        .or_else(|| crate::multireference::requested(spec).map(Level::Multireference))
}

/// Does `prop` take a nuclear derivative at all?
pub(crate) fn differentiates(prop: &str) -> bool {
    PROPERTIES.contains(&prop)
        || prop == "neb"
        || prop == crate::anharmonic::PROPERTY
        || prop == crate::md::PROPERTY
}

/// Is this job a correlated energy differentiated on this route? The
/// executor asks it before forming a correlated energy at a displaced
/// geometry, and refuses a correlated derivative job for which it is false.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    correlated(spec).is_some() && PROPERTIES.contains(&spec.task.prop.as_str())
}

/// The routes with their own derivative doors: nothing here applies to
/// them.
fn routed_elsewhere(spec: &JobSpec) -> bool {
    crate::periodic::requested(spec)
        || crate::interaction::requested(spec)
        || crate::ecp::requested(spec)
        || spec.method.ecp.is_some()
        || crate::x2c::requested(spec)
        || spec.method.nuclei.is_some()
}

fn refuse(what: String, hint: &str) -> QError {
    QError::Unsupported {
        what,
        hint: Some(hint.to_owned()),
    }
}

/// The door: every correlated derivative request this route does not run is
/// refused here, by name, before anything is computed; the plan asks the
/// same function.
///
/// # Errors
/// [`QError::Unsupported`] naming the combination.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    let Some(level) = correlated(spec) else {
        return Ok(());
    };
    let prop = spec.task.prop.as_str();
    if !differentiates(prop) || routed_elsewhere(spec) {
        return Ok(());
    }
    let name = level.label();
    let subject = format!("a numerical {name} derivative (task.prop = {prop:?})");
    // Refused by their own doors, in their own words: an anharmonic analysis
    // (no analytic gradient: finite differences of finite differences of
    // energies) and molecular dynamics (correlated methods by name).
    if prop == crate::anharmonic::PROPERTY || prop == crate::md::PROPERTY {
        return Ok(());
    }
    if prop == "neb" {
        return Err(refuse(
            format!("an elastic band (task.prop = \"neb\") on a numerical {name} gradient"),
            "every image of every band iteration would cost 6N + 1 correlated energies. Run \
             the band at the Hartree-Fock or Kohn-Sham level and refine the highest image \
             with task.prop = \"saddle\" at this level",
        ));
    }
    if let Level::Multireference(method) = level {
        validate_multireference(spec, method, &subject)?;
    }
    if let Level::CoupledCluster(cc) = level {
        if cc.is_pno() {
            return Err(refuse(
                format!("{subject} on a pair-natural-orbital level"),
                "the pair-natural-orbital truncation keeps the pairs and orbitals above \
                 occupation thresholds at each geometry, so the retained space can change \
                 between two displacements and the energy surface is not differentiable. \
                 Name canonical CCSD or CCSD(T) for the numerical gradient",
            ));
        }
        if !matches!(
            crate::coupled_cluster::route(spec),
            crate::coupled_cluster::Route::Dense
        ) {
            return Err(refuse(
                format!("{subject} on a factorised coupled-cluster route"),
                "the numerical coupled-cluster gradient is wired on the dense route only. \
                 Drop engine.fock = \"df\" and engine.cholesky_threshold",
            ));
        }
    }
    if spec.method.fno_threshold.is_some() {
        return Err(refuse(
            format!("{subject} with frozen natural orbitals (method.fno_threshold)"),
            "the natural orbitals kept are those above an occupation threshold at each \
             geometry, so their number can change between two displacements and the \
             truncated energy is not differentiable. Drop method.fno_threshold",
        ));
    }
    if spec.task.target.is_some() || spec.task.budget.is_some() {
        return Err(refuse(
            format!("{subject} chosen by the accuracy contract (task.target or task.budget)"),
            "the contract's ladder and error model are for energies. Name method.method and \
             method.basis for a numerical correlated gradient",
        ));
    }
    // A basis-set ladder is refused for every method's gradient by the
    // executor ("a gradient of an extrapolated energy"), with the largest
    // rung as the way through.
    let engine = &spec.engine;
    // IR intensities and Raman activities are field properties of the
    // correlated energy at mode-displaced geometries (`crate::field_dipole`):
    // `engine.ir_step` and `engine.raman_step` on a frequency job, the field
    // `engine.field`. The analytic and response-specific controls are not.
    if engine.ir_response.is_some() {
        return Err(refuse(
            format!("an IR response route (engine.ir_response) with {subject}"),
            "the correlated IR intensity is the derivative of the method's field dipole along \
             each mode: name engine.ir_step (the mode step, bohr) without engine.ir_response; \
             no analytic correlated dipole derivative exists",
        ));
    }
    if (engine.ir_step.is_some() || engine.raman_step.is_some()) && prop != "frequencies" {
        return Err(refuse(
            format!("IR or Raman controls with {subject}"),
            "intensities belong to a frequency job (task.prop = \"frequencies\")",
        ));
    }
    if engine.raman_field.is_some() || engine.raman_intensity.is_some() {
        return Err(refuse(
            format!("engine.raman_field or engine.raman_intensity with {subject}"),
            "a correlated Raman activity differences the method's energy in the field \
             engine.field (default 2e-3 au) at each mode displacement; name engine.field \
             instead of engine.raman_field. Excitation-wavelength Raman intensities are not \
             implemented for correlated methods",
        ));
    }
    if engine.hessian_response.as_deref() == Some("analytic") {
        return Err(refuse(
            format!("an analytic Hessian with {subject}"),
            "no analytic correlated Hessian exists in this build; the numerical one is \
             central differences of the numerical gradient. Drop engine.hessian_response",
        ));
    }
    Ok(())
}

/// What the multireference levels add to the door: one state, a smooth
/// active space and the dense route.
fn validate_multireference(
    spec: &JobSpec,
    method: crate::multireference::Method,
    subject: &str,
) -> Result<()> {
    use crate::multireference::{Method, Route};
    if method == Method::Sci {
        return Err(refuse(
            format!("{subject} on selected configuration interaction"),
            "selected CI keeps the determinants above its thresholds (method.multireference \
             epsilon1/epsilon2) at each geometry, so the retained space can change between \
             two displacements and the energy surface is not differentiable. Name CASSCF, \
             NEVPT2 or CASPT2 for a numerical multireference gradient",
        ));
    }
    let block = spec.method.multireference.as_ref();
    if block.is_some_and(|b| (b.states.is_some() || b.weights.is_some()) && b.target.is_none()) {
        return Err(refuse(
            format!("{subject} of a state average (method.multireference.states)"),
            "a state-averaged energy is the weighted mean of several surfaces, not the surface \
             of a state. Name the state to differentiate with method.multireference.target \
             (0 is the lowest): its energy in the averaged orbitals, re-optimised at every \
             displaced geometry, is the state-averaged CASSCF state's surface",
        ));
    }
    if crate::multireference::route(spec) != Route::Dense {
        return Err(refuse(
            format!("{subject} on a factorised route"),
            "the numerical multireference gradient is wired on the dense route only. Drop \
             engine.fock = \"df\" and engine.cholesky_threshold",
        ));
    }
    if let Some(selection) = spec
        .task
        .active_space
        .as_ref()
        .and_then(|a| a.selection.as_deref())
        .filter(|s| s.eq_ignore_ascii_case("avas") || s.eq_ignore_ascii_case("entropy"))
    {
        return Err(refuse(
            format!("{subject} with task.active_space.selection = {selection:?}"),
            "the AVAS and entropy rules choose the active orbitals by thresholds at each \
             geometry, so the space can change between two displacements and the energy \
             surface is not differentiable. Name a window (the default) or natural-orbital \
             selection of the same size",
        ));
    }
    if spec.task.fcidump || spec.task.operators.is_some() {
        return Err(refuse(
            format!("{subject} with an export (task.fcidump or task.operators)"),
            "an exported Hamiltonian or operator set is one geometry's; a derivative job \
             evaluates 6N of them. Export from an energy job at the geometry wanted",
        ));
    }
    Ok(())
}

/// How many correlated energies `prop` costs on `atoms` atoms, beyond the
/// reported single point; `None` when that depends on a cycle count.
pub(crate) fn evaluations(prop: &str, atoms: usize) -> Option<usize> {
    let gradient = 6 * atoms;
    match prop {
        "gradient" => Some(gradient),
        // The gradient at rest, then 6N displaced gradients each with its
        // energy.
        "frequencies" => Some(gradient + gradient * (gradient + 1)),
        _ => None,
    }
}

/// The plan's cost of a numerical correlated derivative: the single-point
/// cost `cost` times the energies the stencil evaluates, or the statement of
/// why it cannot be totalled. Every other job's cost passes unchanged.
pub(crate) fn price(spec: &JobSpec, atoms: usize, cost: CostEstimate) -> CostEstimate {
    if !requested(spec) {
        return cost;
    }
    let name = correlated(spec).map_or("correlated", Level::label);
    let prop = spec.task.prop.as_str();
    let per_cycle = 6 * atoms + 1;
    let counted = evaluations(prop, atoms);
    let unknown = match prop {
        "optimize" => format!(
            "each cycle of the optimisation costs 6N + 1 = {per_cycle} {name} energies (a \
             numerical gradient and the energy at the centre), and the cycle count is known \
             only when the forces converge"
        ),
        "saddle" => format!(
            "the saddle search first forms a Hessian of 6N = {} numerical gradients ({} {name} \
             energies), then costs 6N + 1 = {per_cycle} {name} energies per cycle (and the \
             Hessian again at each recompute), for a cycle count known only when the search \
             converges",
            6 * atoms,
            6 * atoms * per_cycle
        ),
        "irc" => format!(
            "the reaction path first forms a Hessian of 6N = {} numerical gradients ({} {name} \
             energies), then costs 6N + 1 = {per_cycle} {name} energies per point, for a path \
             length known only when it reaches its ends",
            6 * atoms,
            6 * atoms * per_cycle
        ),
        _ => String::new(),
    };
    match (cost, counted) {
        (
            CostEstimate::Predicted {
                seconds,
                model,
                confidence,
            },
            Some(n),
        ) => CostEstimate::Predicted {
            seconds: seconds * (n + 1) as f64,
            model: format!(
                "{model}; times {} {name} energies — the reported single point and the {n} \
                 displaced energies of the numerical {}",
                n + 1,
                if prop == "frequencies" {
                    "gradient at rest and Hessian (central differences of numerical gradients)"
                } else {
                    "gradient (central differences)"
                }
            ),
            confidence,
        },
        (CostEstimate::Predicted { seconds, .. }, None) => CostEstimate::NotYet {
            not_yet: format!(
                "{unknown}; the single-point model prices one {name} energy at about \
                 {seconds:.3e} s (heuristic, a factor of about three)"
            ),
        },
        (CostEstimate::NotYet { not_yet }, Some(n)) => CostEstimate::NotYet {
            not_yet: format!(
                "{not_yet}. The numerical derivative repeats that energy {n} more times \
                 (central differences, 6N per gradient)"
            ),
        },
        (CostEstimate::NotYet { not_yet }, None) => CostEstimate::NotYet {
            not_yet: format!("{not_yet}. The numerical derivative repeats that energy: {unknown}"),
        },
    }
}

/// The frozen core of the canonical document, as a count.
pub(crate) fn frozen_core(spec: &JobSpec) -> usize {
    match spec.method.frozen_core.as_ref() {
        Some(FrozenCoreSpec::Count(n)) => *n as usize,
        _ => 0,
    }
}

/// The statement a result carries for this route: what was differentiated,
/// how, at what step and cost, and what it is worth.
pub(crate) fn statement(
    spec: &JobSpec,
    atoms: usize,
    step: f64,
    hessian_step: Option<f64>,
) -> Warning {
    let level = correlated(spec);
    let name = level.map_or("correlated", Level::label);
    let per_gradient = 6 * atoms;
    let (rerun, validation) = if level.is_some_and(Level::is_multireference) {
        (
            "the reference SCF, the active orbitals by the job's selection rule and the \
             multireference method re-run at each displaced geometry",
            "validated against PySCF's analytic CASSCF gradients and its central differences \
             of SC-NEVPT2 to 1e-6 Ha/bohr",
        )
    } else {
        (
            "SCF and correlation re-run at each displaced geometry",
            "validated against PySCF's analytic MP2 gradient to 2e-6 Ha/bohr on water/cc-pVDZ",
        )
    };
    let intensities = match (spec.engine.ir_step, spec.engine.raman_step) {
        (None, None) => {
            " No IR or Raman intensities are computed (engine.ir_step and \
                         engine.raman_step ask for them)."
        }
        _ => {
            " IR intensities and Raman activities, where asked for, are the method's field \
               dipoles and polarizabilities differenced along each mode."
        }
    };
    let hessian = match (spec.task.prop.as_str(), hessian_step) {
        ("frequencies" | "saddle" | "irc", Some(outer)) => format!(
            " The Hessian is central differences of that numerical gradient at {outer:e} bohr \
             (6N = {per_gradient} displaced gradients, each {} energies with its own): \
             finite differences of finite differences, whose noise is about the gradient's \
             divided by {:.0e} bohr — read the reported asymmetry and translational residual as \
             its measure.{intensities}",
            per_gradient + 1,
            2.0 * outer
        ),
        _ => String::new(),
    };
    Warning {
        code: "NUMERICAL_GRADIENT".into(),
        severity: Severity::Info,
        stage: "gradient".into(),
        message: format!(
            "the {name} gradient is numerical: central differences of the {name} total energy \
             ({rerun}), step {step:e} bohr, 6N = {per_gradient} energies per gradient. \
             Truncation is O(h^2) and the SCF, orbital and amplitude convergence enter as \
             noise divided by 2h; {validation}.{hessian}"
        ),
    }
}

/// The properties whose Hessian is formed by central differences of analytic
/// gradients on the two levels that gained the route with this module: the
/// SCAN functional and Hartree–Fock in an environment.
pub(crate) const HESSIAN_PROPERTIES: [&str; 3] = ["frequencies", "saddle", "irc"];

/// Which semi-numerical Hessian a job takes, as its statement names it:
/// `None` for every job outside the two new levels.
fn semi_numerical_level(spec: &JobSpec) -> Option<String> {
    if !HESSIAN_PROPERTIES.contains(&spec.task.prop.as_str()) {
        return None;
    }
    if crate::environment::requested(spec) {
        return Some(format!(
            "{} in an environment ({})",
            spec.method.method,
            if spec.embedding.is_some() {
                "external charges".to_owned()
            } else {
                spec.method.solvent.clone()
            }
        ));
    }
    // SCAN, or a member of the r²SCAN family: a meta-GGA with analytic
    // gradients and no response kernel.
    crate::mean_field::named(spec)
        .filter(|functional| functional.is_meta_gga())
        .map(|functional| functional.label().to_owned())
}

/// The statement a semi-numerical Hessian's result carries: the Hessian is
/// central differences of analytic gradients, at what step and cost, and
/// which intensities are absent.
pub(crate) fn semi_numerical_statement(
    spec: &JobSpec,
    atoms: usize,
    hessian_step: Option<f64>,
) -> Option<Warning> {
    let level = semi_numerical_level(spec)?;
    let step = hessian_step.unwrap_or(qemicore_opt::hessian::DEFAULT_STEP);
    let gradients = 6 * atoms;
    let intensities = if crate::environment::requested(spec) {
        "No IR or Raman intensities are computed: the dipole of a displaced reference would be \
         converged without the environment term"
    } else if spec.engine.ir_step.is_some() {
        "IR intensities are finite differences of the SCAN dipole along each normal mode \
         (engine.ir_step); Raman is not computed (no response kernel)"
    } else {
        "No IR or Raman intensities are computed (SCAN has no response kernel); \
         engine.ir_response = \"finite-difference\" with engine.ir_step differences the dipole \
         along each mode"
    };
    Some(Warning {
        code: "SEMI_NUMERICAL_HESSIAN".into(),
        severity: Severity::Info,
        stage: "frequencies".into(),
        message: format!(
            "{level}: no analytic Hessian exists, so the Hessian is central differences of \
             analytic gradients at {step:e} bohr (6N = {gradients} displaced gradients), \
             symmetrised after its asymmetry is measured. Truncation is O(h^2) and the SCF \
             {grid}noise enters divided by 2h; the reported asymmetry and translational \
             residual measure both. {intensities}",
            grid = if crate::environment::requested(spec) {
                "and cavity "
            } else {
                "and grid "
            }
        ),
    })
}

/// What the capabilities document says of the numerical routes.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "correlated": {
            "methods": ["MP2", "CCSD", "CCSD(T)"],
            "references": "RHF for a closed shell, UHF for an open shell; MP2 exact or RI (engine.fock = df), coupled cluster on the dense route",
            "properties": PROPERTIES,
            "gradient": {
                "method": "finite-difference: central differences of the method's total energy, SCF and correlation re-run at every displaced geometry",
                "step": "task.step, default 1e-3 bohr (qemicore_scf::grad::numerical::DEFAULT_STEP)",
                "evaluations": "6N energies per gradient; an optimisation or saddle cycle also evaluates the energy at the centre (6N + 1)",
                "reported": "gradient.method = finite-difference, gradient.step; warning NUMERICAL_GRADIENT (Info) names the method, step and count",
                "frozen_core": "the job's resolved method.frozen_core in every displaced energy"
            },
            "hessian": {
                "method": "central differences of the numerical gradient (finite differences of finite differences, as ORCA NumFreq on NumGrad)",
                "step": "engine.hessian_step, default 5e-3 bohr",
                "evaluations": "6N(6N + 1) energies, plus 6N for the gradient at rest",
                "intensities": "engine.ir_step: IR intensities from the method's field dipole (engine.field) at +-ir_step along each mode; engine.raman_step: Raman activities from its field polarizability (19 field energies) at +-raman_step along each mode"
            },
            "plan": "Predicted seconds for gradient and frequencies = the single-point model times the energies evaluated; optimize, saddle and irc state the per-cycle count as an explicit unknown; coupled cluster's unknown names the multiplier",
            "refused": [
                "PNO-CCSD, PNO-CCSD(T) and method.fno_threshold: threshold truncations make the surface non-differentiable",
                "coupled cluster on engine.fock = df or engine.cholesky_threshold",
                "task.prop = neb (cost), anharmonic (finite differences of finite differences), md",
                "engine.ir_response, engine.raman_field, engine.raman_intensity, engine.hessian_response = analytic",
                "task.target, task.budget, basis-set ladders",
                "an environment (solvent or charges) with a correlated method"
            ]
        },
        "multireference": {
            "methods": ["CASSCF", "NEVPT2", "CASPT2"],
            "references": "RHF for a closed shell, ROHF for an open shell, as the energy job; the dense route",
            "properties": PROPERTIES,
            "state": "one state: the lowest of the active sector, or method.multireference.target of a state average (its energy in the averaged orbitals, re-optimised at every geometry)",
            "active_space": "re-selected at every displaced geometry by the job's rule: a window (default) or natural orbitals of the same size",
            "gradient": "central differences of the method's total energy at task.step (default 1e-3 bohr), 6N energies; the Hessian as for the correlated levels",
            "refused": [
                "SCI: its determinant thresholds make the surface non-differentiable",
                "method.multireference.states without target: an average is not a state's surface",
                "engine.fock = df and engine.cholesky_threshold",
                "task.active_space.selection = avas or entropy: thresholds can change the space between displacements",
                "task.fcidump, task.operators",
                "intensities, analytic Hessians, neb, anharmonic, md, task.target and task.budget, as for the correlated levels"
            ]
        },
        "semi_numerical_hessian": {
            "levels": ["SCAN (method.functional) on a restricted closed shell", "HF/RHF/UHF in C-PCM, COSMO or external charges"],
            "properties": HESSIAN_PROPERTIES,
            "method": "central differences of analytic gradients at engine.hessian_step (default 5e-3 bohr), 6N gradients, symmetrised after the asymmetry is measured",
            "reported": "frequencies.step, asymmetry, translational_residual; warning SEMI_NUMERICAL_HESSIAN (Info)",
            "intensities": "SCAN: IR only by finite differences of the dipole along each mode (engine.ir_response = finite-difference with engine.ir_step), no Raman; environment: none",
            "refused": "anharmonic analyses, engine.hessian_response = analytic, analytic IR, Raman; in an environment also any IR, a functional, task.step and engine.fock = df"
        },
        "external_runtime_required": false,
        "certified_error_bound": false
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(json: &str) -> JobSpec {
        JobSpec::from_json(json).expect("spec")
    }

    #[test]
    fn the_levels_and_properties_are_recognised() {
        let s = spec(
            r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"mp2"},"task":{"prop":"gradient"}}"#,
        );
        assert_eq!(correlated(&s), Some(Level::Mp2));
        assert!(requested(&s));
        let s = spec(
            r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"CCSD(T)"},"task":{"prop":"frequencies"}}"#,
        );
        assert!(requested(&s));
        let s = spec(
            r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"RHF"},"task":{"prop":"gradient"}}"#,
        );
        assert!(!requested(&s));
        assert_eq!(evaluations("gradient", 3), Some(18));
        assert_eq!(evaluations("frequencies", 3), Some(18 + 18 * 19));
        assert_eq!(evaluations("optimize", 3), None);
    }

    #[test]
    fn what_this_route_does_not_run_is_refused_by_name() {
        for (body, needle) in [
            (
                r#""method":{"method":"PNO-CCSD"},"task":{"prop":"gradient"}"#,
                "pair-natural-orbital",
            ),
            (
                r#""method":{"method":"CCSD"},"task":{"prop":"gradient"},"engine":{"fock":"df"}"#,
                "factorised",
            ),
            (
                r#""method":{"method":"MP2","fno_threshold":1e-4},"task":{"prop":"gradient"}"#,
                "frozen natural",
            ),
            (
                r#""method":{"method":"MP2"},"task":{"prop":"neb"}"#,
                "elastic band",
            ),
            (
                r#""method":{"method":"MP2"},"task":{"prop":"frequencies"},"engine":{"ir_response":"analytic"}"#,
                "IR response route",
            ),
            (
                r#""method":{"method":"MP2"},"task":{"prop":"frequencies"},"engine":{"raman_step":0.01,"raman_field":0.002}"#,
                "engine.raman_field",
            ),
        ] {
            let s = spec(&format!(
                r#"{{"mol":{{"geom":"H 0 0 0\nH 0 0 0.74"}},{body}}}"#
            ));
            let error = validate_request(&s).expect_err(body);
            assert!(error.to_string().contains(needle), "{body}: {error}");
        }
        let s = spec(
            r#"{"mol":{"geom":"H 0 0 0\nH 0 0 0.74"},"method":{"method":"MP2"},"task":{"prop":"optimize"}}"#,
        );
        validate_request(&s).expect("an MP2 optimisation is admitted");
    }

    #[test]
    fn the_multireference_levels_are_differentiated_on_one_state_in_a_smooth_space() {
        let geom = r#""mol":{"geom":"H 0 0 0\nH 0 0 0.74"}"#;
        let space = r#""active_space":{"electrons":2,"orbitals":2}"#;
        let s = spec(&format!(
            r#"{{{geom},"method":{{"method":"NEVPT2"}},"task":{{"prop":"frequencies",{space}}}}}"#
        ));
        assert_eq!(
            correlated(&s),
            Some(Level::Multireference(crate::multireference::Method::Nevpt2))
        );
        assert!(requested(&s));
        validate_request(&s).expect("a NEVPT2 Hessian is admitted");
        for (method, extra, task, needle) in [
            ("SCI", "", "", "selected configuration interaction"),
            (
                "CASSCF",
                r#","multireference":{"states":2}"#,
                "",
                "state average",
            ),
            (
                "CASPT2",
                "",
                r#","selection":"avas","atomic_orbitals":["H 1s"]"#,
                "avas",
            ),
        ] {
            let s = spec(&format!(
                r#"{{{geom},"method":{{"method":"{method}"{extra}}},"task":{{"prop":"gradient","active_space":{{"electrons":2,"orbitals":2{task}}}}}}}"#
            ));
            let error = validate_request(&s).expect_err(method);
            assert!(error.to_string().contains(needle), "{method}: {error}");
        }
    }
}
