//! Numerical nuclear derivatives of the correlated and multireference ECP
//! energies: `ECP-MP2`, `ECP-CCSD`, `ECP-CCSD(T)` ([`super::correlation`])
//! and `ECP-CASCI`, `ECP-CASSCF`, `ECP-NEVPT2`, `ECP-CASPT2`
//! ([`super::multireference`]), on the def2 and LANL2DZ pairs, closed and
//! open shell.
//!
//! # What runs
//!
//! - `task.prop = "gradient"`: central differences of the method's total
//!   energy (`qemicore_scf::grad::numerical`, `task.step`, default 1e-3
//!   bohr). At each of the `6N` displaced geometries the pair is rebuilt on
//!   the moved nuclei, the ECP reference re-converged from the core guess,
//!   the space re-selected by the job's rule and the method re-run with the
//!   job's frozen core and controls — the all-electron route's numerical
//!   derivative ([`crate::numerical_derivatives`]) on the ECP model. The
//!   undisplaced energy is reported in its usual blocks beside the gradient
//!   (`gradient.method = "finite-difference"`, `gradient.step`) and a
//!   `NUMERICAL_GRADIENT` warning.
//! - `task.prop = "optimize"`: the ECP routes' own Cartesian search
//!   ([`super::optimization`]: its controls, constraints, journal and replay
//!   checks), every trial a complete single point at the trial geometry —
//!   the reference recorded, the method published — with its numerical
//!   gradient; `6N + 1` energies per trial. The harmonic verification
//!   (`engine.opt.verify`) is refused: run a frequency job at the result.
//! - `task.prop = "frequencies"`: the Hessian is central differences of that
//!   numerical gradient (`engine.hessian_step`, default 5e-3 bohr; finite
//!   differences of finite differences, as ORCA's `NumFreq` on `NumGrad`),
//!   `6N(6N + 1)` energies plus `6N` for the gradient at rest, symmetrised
//!   after its asymmetry is measured; the projected harmonic analysis on the
//!   physical atomic masses (`engine.thermo.masses_u` may give them) is the
//!   all-electron route's, published in its `freq` block.
//!
//! - `task.prop = "dipole"` and `"polarizability"` (since 2026-11-07): the
//!   method's own dipole and polarizability by finite field
//!   ([`crate::field_dipole`]), `engine.field` (default 2e-3 au). The field
//!   enters the model reference itself — `F·r` from the coordinate origin in
//!   the model attraction and the effective ions' `−Z_eff F·R` in the ion
//!   repulsion (`qemicore_scf::model::{general, extended}::run_*_in_field`) —
//!   so the correlated stage built from the reference's attraction sees it.
//!   On a frequency job, `engine.ir_step` and `engine.raman_step` give IR
//!   intensities and Raman activities from these field dipoles and
//!   polarizabilities at the mode-displaced geometries.
//!
//! # What is refused, and why
//!
//! - An analytic IR response, `engine.raman_field`, Raman intensities and an
//!   analytic Hessian: no correlated response equations exist.
//! - Hindered rotors and isotope mixtures in the thermochemistry. The
//!   rigid-rotor/harmonic-oscillator correction itself runs when the job
//!   names a condition (`engine.thermo.temperature`, `pressure`, the scales
//!   or the entropy model; since 2026-11-07), on these modes and masses, in
//!   the ordinary `thermo` block.
//! - An untargeted state average or a threshold selection (AVAS, entropy) of
//!   the active space, as on the all-electron route: an average is not a
//!   state's surface (`method.multireference.target` names one), and a
//!   threshold can change the space between displacements.
//! - Saddle searches and reaction paths: the ECP routes have no such search.

use super::{correlation, invalid, multireference, optimization};
use qemicore_basis::ecp_library::{self, PairedBasis};
use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    error::{Severity, Warning},
    schema::{
        ecp::EcpPlan,
        job::{JobSpec, ThermoSpec},
        result::{CalcResult, FrequencyBlock, GradientBlock},
    },
};
use qemicore_mol::Molecule;

/// The properties this route differentiates.
pub(crate) const PROPERTIES: [&str; 3] = ["gradient", "optimize", "frequencies"];
/// Trajectory convention of a numerical correlated search.
pub(super) const OPTIMIZATION_CONVENTION: &str =
    "ecp-numerical-correlated-cartesian-optimization/1";
/// Appended to the plan rationale.
pub(super) const RATIONALE: &str = "; nuclear derivatives by central differences of the method's total energy (task.step, default 1e-3 bohr; 6N energies per gradient, the ECP reference re-converged and the method re-run at every displaced geometry), a Hessian by central differences of that gradient (engine.hessian_step, default 5e-3 bohr); RRHO thermochemistry when a condition is named; no intensities or error bound";
/// What the thermochemistry of a numerical correlated ECP frequency job does
/// not account for.
const THERMO_OMISSION: &str = "The thermochemistry is the ordinary rigid-rotor/harmonic-oscillator ideal-gas correction on the numerical correlated harmonic modes of the frozen-core valence model and physical masses; the electronic partition function is the multiplicity alone (no low-lying or spin-orbit-split level), and anharmonicity, hindered rotors and conformers are absent. The finite-difference noise of the Hessian carries into it unbounded.";
/// What a correlated ECP field property does not account for.
const FIELD_OMISSION: &str = "The correlated ECP dipole and polarizability are finite-field derivatives of the method's energy on the frozen-core valence model: the field acts on the explicit valence electrons and on the effective ions as point charges (the potentials are field independent, the replaced core is not polarized); the potential is measured from the coordinate origin, which a charged molecule's dipole depends on. Truncation is O(F^2) and the energies' convergence enters divided by 2F (dipole) or F^2 (polarizability); nothing is bounded.";
/// What a numerical correlated derivative does not account for.
pub(super) const OMISSION: &str = "The numerical ECP derivatives are central differences of the method's total energy on the frozen-core valence model: truncation is O(h^2), and the SCF, orbital and amplitude convergence enter as noise divided by 2h (for a Hessian, the gradient's noise divided by the Hessian step). They are not bounded; core relaxation and spin-orbit coupling are absent, as in the energy.";

fn level_requested(spec: &JobSpec) -> bool {
    correlation::requested(spec) || multireference::requested(spec)
}

fn is(spec: &JobSpec, prop: &str) -> bool {
    spec.task.prop.eq_ignore_ascii_case(prop)
}

/// The field properties this route takes: the method's own dipole and
/// polarizability by finite field ([`crate::field_dipole`]).
pub(crate) const FIELD_PROPERTIES: [&str; 2] = ["dipole", "polarizability"];

/// Whether a job is a correlated or multireference ECP derivative or field
/// property this route takes.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    level_requested(spec)
        && PROPERTIES
            .iter()
            .chain(&FIELD_PROPERTIES)
            .any(|p| is(spec, p))
}

/// Whether a job is a correlated ECP dipole or polarizability.
pub(crate) fn field_requested(spec: &JobSpec) -> bool {
    level_requested(spec) && FIELD_PROPERTIES.iter().any(|p| is(spec, p))
}

/// Whether a numerical correlated ECP frequency job asks for IR intensities
/// or Raman activities.
fn spectroscopy_requested(spec: &JobSpec) -> bool {
    frequencies_requested(spec)
        && (spec.engine.ir_step.is_some() || spec.engine.raman_step.is_some())
}

/// Whether the job differences energies in a field, so reads `engine.field`.
pub(super) fn field_needed(spec: &JobSpec) -> bool {
    field_requested(spec) || spectroscopy_requested(spec)
}

/// The canonical field of a job that differences in one.
pub(super) fn field(spec: &JobSpec) -> Option<f64> {
    field_needed(spec).then(|| spec.engine.field.unwrap_or(qemicore_props::DEFAULT_FIELD))
}

/// Whether a job is a numerical correlated ECP frequency job.
pub(super) fn frequencies_requested(spec: &JobSpec) -> bool {
    level_requested(spec) && is(spec, "frequencies")
}

/// The gradient's central-difference step, bohr.
fn step(spec: &JobSpec) -> f64 {
    spec.task
        .step
        .unwrap_or(qemicore_scf::grad::numerical::DEFAULT_STEP)
}

/// The canonical Hessian step of a numerical frequency job; `None`
/// otherwise.
pub(super) fn hessian_step(spec: &JobSpec) -> Option<f64> {
    frequencies_requested(spec).then(|| {
        spec.engine
            .hessian_step
            .unwrap_or(qemicore_opt::hessian::DEFAULT_STEP)
    })
}

/// The canonical `engine.thermo` of a numerical frequency job, as given:
/// explicit masses and the thermochemical conditions.
pub(super) fn thermo_controls(spec: &JobSpec) -> Option<ThermoSpec> {
    frequencies_requested(spec)
        .then(|| spec.engine.thermo.clone())
        .flatten()
}

/// Whether a numerical frequency job named a thermochemical condition (not
/// masses alone), which publishes the `thermo` block.
fn thermochemistry_requested(spec: &JobSpec) -> bool {
    spec.engine.thermo.as_ref().is_some_and(|t| {
        t.temperature.is_some()
            || t.pressure.is_some()
            || t.frequency_scale.is_some()
            || t.zpe_scale.is_some()
            || t.thermal_scale.is_some()
            || t.entropy_scale.is_some()
            || t.entropy.is_some()
    })
}

/// Refuse, by name, every part of a correlated or multireference request
/// this route does not differentiate; called from both methods' doors.
pub(super) fn validate(spec: &JobSpec) -> Result<()> {
    if !level_requested(spec) {
        return Ok(());
    }
    if !is(spec, "energy") && !requested(spec) {
        return Err(invalid(
            "task.prop",
            "ECP-MP2, ECP-CCSD, ECP-CCSD(T), ECP-CASCI, ECP-CASSCF, ECP-NEVPT2 and ECP-CASPT2 compute energies, numerical derivatives (task.prop = \"gradient\", \"optimize\" or \"frequencies\": central differences of the total energy, and of that gradient for the Hessian) and finite-field properties (\"dipole\", \"polarizability\"); higher moments and hyperpolarizabilities of a correlated state on the ECP reference are not implemented",
        ));
    }
    if let Some(step) = spec
        .task
        .step
        .filter(|step| requested(spec) && !(step.is_finite() && *step > 0.0))
    {
        return Err(invalid(
            "task.step",
            &format!(
                "the finite-difference step of a numerical correlated gradient must be positive and finite, in bohr (default 1e-3); got {step}"
            ),
        ));
    }
    if frequencies_requested(spec) {
        validate_frequencies(spec)?;
    }
    let e = &spec.engine;
    if let Some(f) = e
        .field
        .filter(|f| field_needed(spec) && !(f.is_finite() && *f > 0.0 && *f <= 0.05))
    {
        return Err(invalid(
            "engine.field",
            &format!(
                "the finite field of a correlated ECP property must be positive and at most 0.05 au (default 2e-3); got {f}"
            ),
        ));
    }
    if is(spec, "polarizability") && e.response.is_some() {
        return Err(invalid(
            "engine.response",
            "a correlated ECP polarizability is finite-field: second differences of the method's energy in a uniform field (engine.field); no correlated response equations exist. Drop engine.response",
        ));
    }
    if is(spec, "optimize") && e.opt.as_ref().is_some_and(|o| o.verify == Some(true)) {
        return Err(invalid(
            "engine.opt.verify",
            "the harmonic verification of a correlated ECP search would cost 6N(6N + 1) correlated energies inside the optimization; run task.prop = \"frequencies\" at the geometry it reports",
        ));
    }
    if requested(spec) && multireference::requested(spec) {
        if spec
            .method
            .multireference
            .as_ref()
            .is_some_and(|b| (b.states.is_some() || b.weights.is_some()) && b.target.is_none())
        {
            return Err(invalid(
                "method.multireference.states",
                "a state-averaged energy is the weighted mean of several surfaces, not the surface of a state; name the state to differentiate with method.multireference.target (0 is the lowest): its energy in the averaged orbitals, re-optimised at every displaced geometry, is the state-averaged CASSCF state's surface",
            ));
        }
        if let Some(selection) = spec
            .task
            .active_space
            .as_ref()
            .and_then(|a| a.selection.as_deref())
            .filter(|s| s.eq_ignore_ascii_case("avas") || s.eq_ignore_ascii_case("entropy"))
        {
            return Err(invalid(
                "task.active_space.selection",
                &format!(
                    "the {selection} rule chooses the active orbitals by thresholds at each geometry, so the space can change between two displacements and the energy surface is not differentiable; name a window (the default) or natural-orbital selection of the same size"
                ),
            ));
        }
    }
    Ok(())
}

/// The Hessian controls of a numerical frequency job: no intensities, no
/// analytic Hessian, an admitted step and explicit masses only.
fn validate_frequencies(spec: &JobSpec) -> Result<()> {
    let e = &spec.engine;
    if e.ir_response.is_some() || e.raman_field.is_some() || e.raman_intensity.is_some() {
        return Err(invalid(
            "engine.ir_response",
            "the IR intensities and Raman activities of a correlated ECP state are the method's field dipole and polarizability along each mode: name engine.ir_step and engine.raman_step (and engine.field) without engine.ir_response, engine.raman_field or engine.raman_intensity",
        ));
    }
    if let Some(step) = e.ir_step {
        qemicore_opt::vibrations::validate_ir_step(step)?;
    }
    if let Some(step) = e.raman_step {
        qemicore_opt::vibrations::validate_raman_step(step)?;
    }
    if e.hessian_response.is_some() {
        return Err(invalid(
            "engine.hessian_response",
            "no analytic correlated Hessian exists on the ECP routes; the numerical one is central differences of the numerical gradient. Drop engine.hessian_response",
        ));
    }
    if let Some(h) = e.hessian_step.filter(|h| {
        !(super::frequencies::differenced::MIN_STEP..=super::frequencies::differenced::MAX_STEP)
            .contains(h)
    }) {
        return Err(invalid(
            "engine.hessian_step",
            &format!(
                "the Hessian's central-difference step must lie in [{:e}, {:e}] bohr (default 5e-3); got {h}",
                super::frequencies::differenced::MIN_STEP,
                super::frequencies::differenced::MAX_STEP
            ),
        ));
    }
    if let Some(thermo) = &e.thermo {
        if thermo.rotors.as_ref().is_some_and(|r| !r.is_empty())
            || thermo.rotor_scans.as_ref().is_some_and(|r| !r.is_empty())
            || thermo.rotor_counting.is_some()
            || thermo.rotor_matching.is_some()
            || thermo.isotopes.is_some()
        {
            return Err(invalid(
                "engine.thermo",
                "hindered rotors and isotope mixtures are not wired on the numerical correlated ECP frequencies; the rigid-rotor/harmonic-oscillator conditions (temperature, pressure, scales, entropy model) and explicit masses are",
            ));
        }
        crate::settings::thermo_conditions(Some(thermo))?;
        if thermo.masses_u.as_ref().is_some_and(|m| {
            m.is_empty()
                || m.len() > 512
                || m.iter()
                    .any(|x| !x.is_finite() || !(1e-6..=1e6).contains(x))
        }) {
            return Err(invalid(
                "engine.thermo.masses_u",
                "requires one finite 1e-6..=1e6 u mass per atom, at most 512",
            ));
        }
    }
    Ok(())
}

/// The single point at `pair`'s geometry, recorded and published into
/// `result` as the energy job records it.
fn single_point(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    plan: &EcpPlan,
    reference: correlation::Reference,
    result: &mut CalcResult,
) -> Result<()> {
    if correlation::requested(spec) {
        correlation::run(ctx, spec, pair, plan, reference, result)
    } else {
        multireference::run(ctx, spec, pair, plan, reference, result)
    }
}

/// The method's total energy at `mol`, the pair rebuilt on its nuclei and
/// nothing recorded.
fn energy(
    ctx: &Ctx,
    spec: &JobSpec,
    plan: &EcpPlan,
    reference: correlation::Reference,
    mol: &Molecule,
) -> Result<f64> {
    let pair = ecp_library::build(ctx, &spec.method.basis, mol)?;
    if correlation::requested(spec) {
        correlation::energy_at(ctx, spec, &pair, plan, reference)
    } else {
        multireference::energy_at(ctx, spec, &pair, plan, reference)
    }
}

/// The method's total energy at `mol` in the uniform field `field`, the pair
/// rebuilt on its nuclei and nothing recorded.
fn field_energy(
    ctx: &Ctx,
    spec: &JobSpec,
    plan: &EcpPlan,
    reference: correlation::Reference,
    mol: &Molecule,
    field: [f64; 3],
) -> Result<f64> {
    let pair = ecp_library::build(ctx, &spec.method.basis, mol)?;
    if correlation::requested(spec) {
        correlation::energy_in_field(ctx, spec, &pair, plan, reference, field)
    } else {
        multireference::energy_in_field(ctx, spec, &pair, plan, reference, field)
    }
}

/// The name the field statements give the energy: the multireference
/// block's reported line, or the method.
fn reported(spec: &JobSpec, result: &CalcResult) -> String {
    result
        .multireference
        .as_ref()
        .map_or_else(|| spec.method.method.clone(), |m| m.reported.clone())
}

/// The numerical gradient at `mol`.
fn gradient(
    ctx: &Ctx,
    spec: &JobSpec,
    plan: &EcpPlan,
    reference: correlation::Reference,
    mol: &Molecule,
) -> Result<qemicore_scf::grad::numerical::Gradient> {
    qemicore_scf::grad::numerical::numerical_gradient(ctx, mol, step(spec), &|ctx, displaced| {
        energy(ctx, spec, plan, reference, displaced)
    })
}

fn gradient_block(gradient: qemicore_scf::grad::numerical::Gradient) -> GradientBlock {
    GradientBlock {
        retained: None,
        max_component: gradient.max_component(),
        net: gradient.net_gradient(),
        step: Some(gradient.step),
        components: gradient.components,
        method: "finite-difference".into(),
        charges: None,
        learned: None,
    }
}

/// The statement every numerical result carries: what was differenced, at
/// what steps and cost.
fn statement(spec: &JobSpec, atoms: usize) -> Warning {
    let name = spec.method.method.as_str();
    let per_gradient = 6 * atoms;
    let rerun = if multireference::requested(spec) {
        "the ECP reference, the active orbitals by the job's selection rule and the multireference method re-run at each displaced geometry"
    } else {
        "the ECP reference and its correlation re-run at each displaced geometry"
    };
    let hessian = hessian_step(spec).map_or(String::new(), |outer| {
        format!(
            " The Hessian is central differences of that numerical gradient at {outer:e} bohr \
             (6N = {per_gradient} displaced gradients, each {} energies with its own): finite \
             differences of finite differences, whose noise is about the gradient's divided by \
             {:.0e} bohr — read the reported asymmetry and translational residual as its \
             measure. No IR or Raman intensities are computed.",
            per_gradient + 1,
            2.0 * outer
        )
    });
    Warning {
        code: "NUMERICAL_GRADIENT".into(),
        severity: Severity::Info,
        stage: "gradient".into(),
        message: format!(
            "the {name} gradient is numerical: central differences of the {name} total energy \
             ({rerun}), step {:e} bohr, 6N = {per_gradient} energies per gradient. Truncation \
             is O(h^2) and the SCF, orbital and amplitude convergence enter as noise divided by \
             2h.{hessian}",
            step(spec)
        ),
    }
}

/// Run a numerical derivative job: the single point, then its gradient, its
/// search or its Hessian.
pub(super) fn run(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    plan: &EcpPlan,
    reference: correlation::Reference,
    result: &mut CalcResult,
) -> Result<()> {
    let mol = pair.molecule();
    if is(spec, "gradient") {
        single_point(ctx, spec, pair, plan, reference, result)?;
        let found = gradient(ctx, spec, plan, reference, mol)?;
        result.gradient = Some(gradient_block(found));
    } else if is(spec, "optimize") {
        optimize(ctx, spec, pair, plan, reference, result)?;
    } else if is(spec, "frequencies") {
        frequencies(ctx, spec, pair, plan, reference, result)?;
    } else if field_requested(spec) {
        let strength = field(spec).ok_or_else(|| QError::Internal {
            location: "ecp::numerical".into(),
            message: "a field property without its field".into(),
        })?;
        single_point(ctx, spec, pair, plan, reference, result)?;
        let name = reported(spec, result);
        let at = |f: [f64; 3]| field_energy(ctx, spec, plan, reference, mol, f);
        if is(spec, "dipole") {
            result.field_dipole = Some(crate::field_dipole::evaluate(name.clone(), strength, at)?);
            result
                .warnings
                .push(crate::field_dipole::statement(&name, strength));
        } else {
            let alpha = crate::field_dipole::polarizability(strength, at)?;
            result.polarizability = Some(qemicore_common::schema::result::PolarizabilityBlock {
                method: "finite-field-energy".into(),
                iterations: None,
                kohn_sham: None,
                au: alpha.tensor_au,
                isotropic_au: alpha.isotropic(),
                anisotropy_au: alpha.anisotropy(),
                field_au: alpha.field,
                asymmetry: alpha.asymmetry,
            });
            result
                .warnings
                .push(crate::field_dipole::polarizability_statement(
                    &name, strength,
                ));
        }
        result.unc.omitted.push(FIELD_OMISSION.into());
        return ctx.check_cancelled();
    } else {
        return Err(QError::Internal {
            location: "ecp::numerical".into(),
            message: format!(
                "task.prop = {:?} reached the numerical correlated route",
                spec.task.prop
            ),
        });
    }
    result.warnings.push(statement(spec, mol.len()));
    result.unc.omitted.push(OMISSION.into());
    ctx.check_cancelled()
}

/// The ECP search with every trial a full single point and its numerical
/// gradient at the trial geometry.
fn optimize(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    plan: &EcpPlan,
    reference: correlation::Reference,
    result: &mut CalcResult,
) -> Result<()> {
    let basis = spec.method.basis.as_str();
    optimization::search(
        ctx,
        spec,
        pair.molecule(),
        OPTIMIZATION_CONVENTION,
        || {
            Ok(
                move |trial: &Ctx, mol: &Molecule, state: &mut CalcResult| -> Result<()> {
                    let moved = ecp_library::build(trial, basis, mol)?;
                    let mut at = plan.clone();
                    at.basis_hash = super::basis_hash(moved.basis(), mol)?;
                    single_point(trial, spec, &moved, &at, reference, state)?;
                    state.gradient =
                        Some(gradient_block(gradient(trial, spec, plan, reference, mol)?));
                    Ok(())
                },
            )
        },
        |_, _| {
            Err(QError::Internal {
                location: "ecp::numerical".into(),
                message: "a numerical correlated search asked for harmonic verification, which its door refuses".into(),
            })
        },
        result,
    )
}

/// The numerical Hessian at `pair`'s geometry and its harmonic analysis.
fn frequencies(
    ctx: &Ctx,
    spec: &JobSpec,
    pair: &PairedBasis,
    plan: &EcpPlan,
    reference: correlation::Reference,
    result: &mut CalcResult,
) -> Result<()> {
    let mol = pair.molecule();
    let outer = hessian_step(spec).ok_or_else(|| QError::Internal {
        location: "ecp::numerical".into(),
        message: "a numerical frequency job without its Hessian step".into(),
    })?;
    let mut published = result.clone();
    single_point(ctx, spec, pair, plan, reference, &mut published)?;
    let at_rest = gradient(ctx, spec, plan, reference, mol)?;
    let hessian = qemicore_opt::hessian::build(ctx, mol, outer, |c, moved| {
        let centre = energy(c, spec, plan, reference, moved)?;
        Ok((
            centre,
            gradient(c, spec, plan, reference, moved)?.components,
        ))
    })?;
    let masses = qemicore_mol::molecule::masses_u(
        mol,
        spec.engine
            .thermo
            .as_ref()
            .and_then(|t| t.masses_u.as_deref()),
    )?;
    let modes = qemicore_opt::vibrations::run_with_masses(ctx, mol, &hessian.matrix, &masses)?;
    // The ordinary RRHO correction on these modes and masses, when the job
    // named a condition; the electronic term is the multiplicity's alone.
    if thermochemistry_requested(spec) {
        let conditions = crate::settings::thermo_conditions(spec.engine.thermo.as_ref())?;
        let thermo = qemicore_opt::thermo::run_with_masses(
            ctx,
            mol,
            &modes.wavenumbers,
            spec.mol.mult,
            conditions,
            &masses,
        )?;
        published.thermo = Some(crate::execute::thermo_block(
            thermo,
            Some(masses.clone()),
            &mut published.warnings,
        ));
        published.unc.omitted.push(THERMO_OMISSION.into());
    }
    let (infrared, raman) = intensities(ctx, spec, plan, reference, mol, &modes)?;
    published.freq = Some(FrequencyBlock {
        hessian: None,
        retained: None,
        raman,
        infrared,
        infrared_analytic: None,
        wavenumbers: modes.wavenumbers,
        normal_modes: Some(crate::execute::normal_mode_block_with_masses(
            mol,
            modes.normal_modes,
            masses,
        )?),
        imaginary: modes.imaginary,
        zero_point_energy: modes.zero_point_energy,
        step: hessian.step,
        asymmetry: hessian.asymmetry,
        translational_residual: hessian.translational_residual,
        rigid: modes.rigid,
    });
    crate::execute::frequency_stationarity_warning(
        at_rest.max_component(),
        &mut published.warnings,
    );
    ctx.check_cancelled()?;
    *result = published;
    Ok(())
}

/// IR intensities and Raman activities of a numerical correlated frequency
/// job: the method's field dipole and polarizability at the mode-displaced
/// geometries, the pair rebuilt on the moved nuclei; `None` for what the job
/// did not ask for.
fn intensities(
    ctx: &Ctx,
    spec: &JobSpec,
    plan: &EcpPlan,
    reference: correlation::Reference,
    mol: &Molecule,
    modes: &qemicore_opt::vibrations::Vibrations,
) -> Result<(
    Option<qemicore_common::schema::result::InfraredBlock>,
    Option<qemicore_common::schema::result::RamanBlock>,
)> {
    let strength = field(spec).unwrap_or(qemicore_props::DEFAULT_FIELD);
    let infrared = spec
        .engine
        .ir_step
        .map(|step| {
            qemicore_opt::vibrations::infrared(ctx, mol, modes, step, |c, displaced| {
                crate::field_dipole::evaluate(String::new(), strength, |f| {
                    field_energy(c, spec, plan, reference, displaced, f)
                })
                .map(|block| block.au)
            })
            .map(|ir| qemicore_common::schema::result::InfraredBlock {
                step_bohr: step,
                dipole_evaluations: ir.evaluations,
                origin_bohr: [0.0; 3],
                dipole_derivatives_au: ir.dipole_derivatives,
                intensities_km_mol: ir.intensities,
            })
        })
        .transpose()?;
    let raman = spec
        .engine
        .raman_step
        .map(|step| {
            qemicore_opt::vibrations::raman(ctx, mol, modes, step, |c, displaced| {
                crate::field_dipole::polarizability(strength, |f| {
                    field_energy(c, spec, plan, reference, displaced, f)
                })
                .map(|alpha| alpha.tensor_au)
            })
            .map(|data| qemicore_common::schema::result::RamanBlock {
                intensity: None,
                response: "static-finite-field-energy".into(),
                field_au: Some(strength),
                scf_evaluations: Some(
                    data.evaluations * crate::field_dipole::POLARIZABILITY_EVALUATIONS,
                ),
                kohn_sham: None,
                hartree_fock: None,
                step_bohr: step,
                polarizability_evaluations: data.evaluations,
                max_response_asymmetry_au: 0.0,
                polarizability_derivatives_au: data.polarizability_derivatives,
                activities_angstrom4_u: data.activities,
                depolarization_ratios: data.depolarization_ratios,
            })
        })
        .transpose()?;
    Ok((infrared, raman))
}

/// What `capabilities` publishes for the routes' numerical derivatives.
pub(crate) fn capabilities() -> serde_json::Value {
    serde_json::json!({
        "methods": ["ECP-MP2", "ECP-CCSD", "ECP-CCSD(T)", "ECP-CASCI", "ECP-CASSCF", "ECP-NEVPT2", "ECP-CASPT2"],
        "properties": PROPERTIES.iter().chain(&FIELD_PROPERTIES).collect::<Vec<_>>(),
        "references": "def2-SVP/TZVP and LANL2DZ(+6-31G): ECP-RHF on a closed shell; ECP-UHF (MP2, CC) or ECP-ROHF (multireference) on an open one",
        "gradient": "central differences of the total energy at task.step (default 1e-3 bohr), 6N energies; the pair rebuilt and the reference re-converged at every displaced geometry",
        "optimize": "the ECP Cartesian search and journal, each trial a full single point and its numerical gradient (6N + 1 energies)",
        "frequencies": "central differences of the numerical gradient at engine.hessian_step (default 5e-3 bohr), 6N(6N + 1) energies plus 6N; projected harmonic analysis on physical masses (engine.thermo.masses_u accepted), published in freq",
        "reported": "gradient.method = finite-difference, gradient.step; freq.step, asymmetry, translational_residual; warning NUMERICAL_GRADIENT (Info)",
        "field_properties": "task.prop = dipole and polarizability: finite field of the method's energy (engine.field, default 2e-3 au), the field in the model attraction and the effective ions; engine.ir_step and engine.raman_step on frequencies: IR intensities and Raman activities from them",
        "refused": [
            "engine.ir_response, engine.raman_field, engine.raman_intensity, engine.hessian_response",
            "hindered rotors and isotope mixtures in the thermochemistry (the RRHO correction runs when a condition is named, in thermo)",
            "engine.opt.verify",
            "an untargeted state average (method.multireference.target names the state) and AVAS or entropy selections on the multireference methods",
            "saddle searches and reaction paths (no ECP search for them)"
        ],
        "certified_error_bound": false
    })
}
