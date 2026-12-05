//! Born–Oppenheimer molecular dynamics jobs: `task.prop = "md"` with the
//! optional `task.md` block, a sampling tool and not a product (see
//! [`qemicore_opt::md`], which has its own card).
//!
//! # How a job runs
//!
//! An MD job is its gradient job plus the trajectory: the same document with
//! `task.prop = "gradient"` and `task.md` dropped runs through the ordinary
//! route unchanged, so the energy, gradient, budget and populations of the
//! result are those of the starting structure. The trajectory then runs
//! from that structure with a gradient source that is the gradient job's
//! own surface — the same reference, functional, grid, dispersion
//! correction and analytic or finite-difference driver — rebuilt at every
//! geometry. The force error each evaluation claims is the SCF convergence
//! threshold (the commutator norm the SCF stopped at), which the integrator
//! turns into a bound on the energy unconverged forces may inject and
//! refuses the run when the bound is too large.
//!
//! The seed of the velocity and thermostat stream is `task.md.seed`, or
//! the job's `rng_seed`; it is written back, so the run id names the
//! trajectory bit for bit.
//!
//! # What is refused, and where
//!
//! In `validate_request`, by name: a cell (plane-wave MD is not wired:
//! one plane-wave ground state per step is the cost the module was built
//! not to hide), correlated methods (their gradients are not analytic
//! here), solvent, embedding, X2C, ECPs, fragmentation, retained
//! interactions, Cholesky factorisation of the reference, distributed
//! builds, the accuracy contract, basis ladders, and
//! `task.md` on any other job.

use std::sync::Mutex;
use std::time::Instant;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::md::{
    MdBandGap, MdDiagnostics, MdFinalState, MdFrame, MdInfrared, MdInfraredSpec, MdPeak,
    MdReferenceBand, MdResult, MdSamples, MdScf, MdSpec,
};
use qemicore_common::schema::plan::PlanDocument;
use qemicore_common::schema::remediation::{PatchOp, Remediation};
use qemicore_common::schema::result::{CalcResult, Status};
use qemicore_common::{QError, Result};
use qemicore_ints::MdEngine;
use qemicore_opt::md::infrared;
use qemicore_opt::md::{self, Evaluation, Invariance, Thermostat};
use qemicore_scf::guess::guided::ReferenceOrbitals;

use crate::execute::{Exports, flavour_for};
use crate::post_reference::{
    finish, invalid, refuse, refuse_correlated_methods, refuse_correlation_controls,
    refuse_other_hamiltonians,
};

/// The property.
pub const PROPERTY: &str = "md";

/// How each step's SCF starts, as `task.md.scf_start` spells it: the job's
/// configured guess (the default), or the orbitals of the step before.
pub const SCF_STARTS: [&str; 2] = ["guess", "previous"];

/// Where the decorrelated sample starts, as `task.md.equilibration` spells
/// it: after a fixed fraction of the frames (the default), or where the rest
/// is worth the most independent samples.
pub const EQUILIBRATIONS: [&str; 2] = ["fraction", "auto"];

/// What `task.md.constraints` may hold fixed: nothing (the default), or
/// every bond between a hydrogen and a heavier atom.
pub const CONSTRAINTS: [&str; 2] = ["none", "h-bonds"];

/// The thermostats, as `task.md.thermostat` spells them.
pub const THERMOSTATS: [&str; 3] = ["nve", "langevin", "bussi"];

/// Most steps a job may ask for: every step is a full SCF and gradient.
pub const MAX_STEPS: usize = 100_000;

const SUBJECT: &str = "Born-Oppenheimer molecular dynamics (task.prop = \"md\")";

const HINT: &str = "molecular dynamics here samples the analytic or finite-difference gradient \
    surface of a Hartree-Fock or Kohn-Sham reference of an isolated all-electron molecule in \
    the gas phase on exact or density-fitted integrals; drop the member";

/// Whether the job asks for molecular dynamics.
pub(crate) fn requested(spec: &JobSpec) -> bool {
    spec.task.prop == PROPERTY
}

/// Default distance at which an MD peak is matched to a reference band, cm⁻¹.
pub const DEFAULT_MATCH_TOLERANCE: f64 = 100.0;

/// The spellings of [`infrared::Window`].
const WINDOWS: [(&str, infrared::Window); 2] = [
    ("hann", infrared::Window::Hann),
    ("rectangular", infrared::Window::Rectangular),
];

/// The spellings of [`infrared::QuantumCorrection`].
const CORRECTIONS: [(&str, infrared::QuantumCorrection); 2] = [
    ("none", infrared::QuantumCorrection::None),
    ("harmonic", infrared::QuantumCorrection::Harmonic),
];

/// A request resolved against its defaults.
#[derive(Debug, Clone)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "four independent opt-in members of task.md, each read where it applies"
)]
struct Controls {
    settings: md::Settings,
    written: MdSpec,
    /// Whether every step records its dipole.
    dipoles: bool,
    /// Whether each step's SCF starts from the orbitals of the step before.
    carry: bool,
    /// Whether the decorrelated sample chooses its own start.
    automatic: bool,
    /// Velocities to start from, when the job gives them.
    velocities: Option<Vec<[f64; 3]>>,
    /// Whether the result reports the state the trajectory ended in.
    final_state: bool,
    /// The spectrum, when asked: its settings, the reference bands and the
    /// matching tolerance.
    infrared: Option<Infrared>,
}

/// A resolved `task.md.ir`.
#[derive(Debug, Clone)]
struct Infrared {
    settings: infrared::Settings,
    reference: Vec<infrared::Band>,
    tolerance: f64,
}

fn pick<T: Copy>(member: &str, given: Option<&str>, table: &[(&str, T)], default: T) -> Result<T> {
    let Some(given) = given else {
        return Ok(default);
    };
    table
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(given.trim()))
        .map(|(_, value)| *value)
        .ok_or_else(|| {
            invalid(
                member,
                format!(
                    "expected one of {}; got {given:?}",
                    table.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", ")
                ),
            )
        })
}

#[allow(
    clippy::too_many_lines,
    reason = "one paragraph per member of the block, then the block written back"
)]
fn ir_controls(block: &MdInfraredSpec) -> Result<(Infrared, MdInfraredSpec)> {
    let defaults = infrared::Settings::default();
    let window = pick(
        "task.md.ir.window",
        block.window.as_deref(),
        &WINDOWS,
        defaults.window,
    )?;
    let correction = pick(
        "task.md.ir.quantum_correction",
        block.quantum_correction.as_deref(),
        &CORRECTIONS,
        defaults.quantum_correction,
    )?;
    let settings = infrared::Settings {
        window,
        max_lag_fraction: block.max_lag_fraction.unwrap_or(defaults.max_lag_fraction),
        padding: block.padding.unwrap_or(defaults.padding),
        quantum_correction: correction,
        max_wavenumber: block.max_wavenumber.unwrap_or(defaults.max_wavenumber),
        min_wavenumber: block.min_wavenumber.unwrap_or(defaults.min_wavenumber),
        peak_threshold: block.peak_threshold.unwrap_or(defaults.peak_threshold),
        blocks: block.blocks.unwrap_or(defaults.blocks),
    };
    for (member, ok) in [
        (
            "task.md.ir.max_lag_fraction",
            settings.max_lag_fraction.is_finite()
                && settings.max_lag_fraction > 0.0
                && settings.max_lag_fraction < 1.0,
        ),
        ("task.md.ir.padding", (1..=64).contains(&settings.padding)),
        (
            "task.md.ir.max_wavenumber",
            settings.max_wavenumber.is_finite() && settings.max_wavenumber > 0.0,
        ),
        (
            "task.md.ir.min_wavenumber",
            settings.min_wavenumber.is_finite()
                && settings.min_wavenumber >= 0.0
                && settings.min_wavenumber < settings.max_wavenumber,
        ),
        (
            "task.md.ir.peak_threshold",
            settings.peak_threshold.is_finite()
                && settings.peak_threshold > 0.0
                && settings.peak_threshold < 1.0,
        ),
        ("task.md.ir.blocks", (1..=64).contains(&settings.blocks)),
    ] {
        if !ok {
            return Err(invalid(
                member,
                "out of range: max_lag_fraction in (0, 1), padding and blocks 1 to 64, \
                 0 <= min_wavenumber < max_wavenumber, peak_threshold in (0, 1)"
                    .to_owned(),
            ));
        }
    }
    if block.match_tolerance.is_some() && block.reference.is_none() {
        return Err(invalid(
            "task.md.ir.match_tolerance",
            "matches peaks to task.md.ir.reference, which is absent; remove it".to_owned(),
        ));
    }
    let tolerance = block.match_tolerance.unwrap_or(DEFAULT_MATCH_TOLERANCE);
    if !(tolerance.is_finite() && tolerance > 0.0) {
        return Err(invalid(
            "task.md.ir.match_tolerance",
            format!("expected a positive distance in cm^-1; got {tolerance:e}"),
        ));
    }
    let reference: Vec<infrared::Band> = block
        .reference
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|band| {
            if band.wavenumber.is_finite() && band.wavenumber > 0.0 {
                Ok(infrared::Band {
                    label: band.label.clone(),
                    wavenumber: band.wavenumber,
                })
            } else {
                Err(invalid(
                    "task.md.ir.reference",
                    format!(
                        "band {:?}: expected a positive finite wavenumber; got {:e}",
                        band.label, band.wavenumber
                    ),
                ))
            }
        })
        .collect::<Result<_>>()?;
    if block.reference.as_ref().is_some_and(Vec::is_empty) {
        return Err(invalid(
            "task.md.ir.reference",
            "an empty list compares nothing; remove it".to_owned(),
        ));
    }
    let written = MdInfraredSpec {
        window: WINDOWS
            .iter()
            .find(|(_, w)| *w == settings.window)
            .map(|(n, _)| (*n).to_owned()),
        max_lag_fraction: Some(settings.max_lag_fraction),
        padding: Some(settings.padding),
        quantum_correction: CORRECTIONS
            .iter()
            .find(|(_, c)| *c == settings.quantum_correction)
            .map(|(n, _)| (*n).to_owned()),
        blocks: Some(settings.blocks),
        max_wavenumber: Some(settings.max_wavenumber),
        min_wavenumber: Some(settings.min_wavenumber),
        peak_threshold: Some(settings.peak_threshold),
        reference: block.reference.as_ref().map(|bands| {
            bands
                .iter()
                .map(|b| MdReferenceBand {
                    label: b.label.clone(),
                    wavenumber: b.wavenumber,
                })
                .collect()
        }),
        match_tolerance: block.reference.as_ref().map(|_| tolerance),
    };
    Ok((
        Infrared {
            settings,
            reference,
            tolerance,
        },
        written,
    ))
}

#[allow(
    clippy::too_many_lines,
    reason = "one paragraph per member of the block"
)]
fn controls(spec: &JobSpec) -> Result<Controls> {
    let block = spec.task.md.as_deref().cloned().unwrap_or_default();
    let defaults = md::Settings::default();
    let steps = block.steps.unwrap_or(defaults.steps);
    if steps == 0 || steps > MAX_STEPS {
        return Err(invalid(
            "task.md.steps",
            format!("1 to {MAX_STEPS} steps; got {steps}"),
        ));
    }
    let name = block
        .thermostat
        .as_deref()
        .unwrap_or("nve")
        .to_ascii_lowercase();
    let thermostat = match name.as_str() {
        "nve" => {
            for (field, present) in [
                ("task.md.friction_per_fs", block.friction_per_fs.is_some()),
                ("task.md.time_constant_fs", block.time_constant_fs.is_some()),
            ] {
                if present {
                    return Err(invalid(
                        field,
                        "read by a thermostat and not by NVE; remove it".to_owned(),
                    ));
                }
            }
            Thermostat::Nve
        }
        "langevin" => {
            if block.time_constant_fs.is_some() {
                return Err(invalid(
                    "task.md.time_constant_fs",
                    "read by thermostat = \"bussi\" and not by Langevin; remove it".to_owned(),
                ));
            }
            Thermostat::Langevin {
                friction_per_fs: block.friction_per_fs.unwrap_or(md::FRICTION_PER_FS),
            }
        }
        "bussi" => {
            if block.friction_per_fs.is_some() {
                return Err(invalid(
                    "task.md.friction_per_fs",
                    "read by thermostat = \"langevin\" and not by Bussi; remove it".to_owned(),
                ));
            }
            Thermostat::Bussi {
                time_constant_fs: block.time_constant_fs.unwrap_or(md::BUSSI_TIME_CONSTANT_FS),
            }
        }
        other => {
            return Err(invalid(
                "task.md.thermostat",
                format!("expected one of {}; got {other:?}", THERMOSTATS.join(", ")),
            ));
        }
    };
    let held = match block.constraints.as_deref().map(str::trim) {
        None => Vec::new(),
        Some(rule) if rule.eq_ignore_ascii_case(CONSTRAINTS[0]) => Vec::new(),
        Some(rule) if rule.eq_ignore_ascii_case(CONSTRAINTS[1]) => {
            let bonds = md::constraints::hydrogen_bonds(&crate::settings::molecule_of(spec)?)?;
            if bonds.is_empty() {
                return Err(invalid(
                    "task.md.constraints",
                    "the structure has no bond between a hydrogen and a heavier atom to hold; \
                     remove the member"
                        .to_owned(),
                ));
            }
            bonds
        }
        Some(other) => {
            return Err(invalid(
                "task.md.constraints",
                format!("expected one of {}; got {other:?}", CONSTRAINTS.join(", ")),
            ));
        }
    };
    let constrained = !held.is_empty();
    let settings = md::Settings {
        constraints: held,
        steps,
        dt_fs: block.dt_fs.unwrap_or(defaults.dt_fs),
        thermostat,
        temperature_k: block.temperature_k.unwrap_or(defaults.temperature_k),
        seed: Some(block.seed.unwrap_or(spec.rng_seed)),
        stride: block.stride.unwrap_or(defaults.stride),
        invariance: Some(Invariance::Isolated),
        masses_u: None,
        ..defaults
    };
    settings.validate().map_err(|error| match error {
        QError::InvalidInput { field, message } => QError::InvalidInput {
            field: format!("task.{}", field.replace("thermostat.", "")),
            message,
        },
        other => other,
    })?;
    if block.dipoles == Some(false) && block.ir.is_some() {
        return Err(invalid(
            "task.md.dipoles",
            "false, but task.md.ir needs the dipole series; remove one".to_owned(),
        ));
    }
    let infrared = block.ir.as_ref().map(ir_controls).transpose()?;
    let dipoles = block.dipoles == Some(true) || infrared.is_some();
    if infrared.is_some() && settings.steps + 1 < infrared::MIN_SAMPLES {
        return Err(invalid(
            "task.md.steps",
            format!(
                "an infrared spectrum needs at least {} dipoles (steps + 1); got {}",
                infrared::MIN_SAMPLES,
                settings.steps + 1
            ),
        ));
    }
    // Each block of the peak-position error is a spectrum of its own: refuse
    // here what the spectrum would refuse only after the whole trajectory.
    if let Some((ir, _)) = infrared.as_ref()
        && ir.settings.blocks >= 2
        && (settings.steps + 1) / ir.settings.blocks < infrared::MIN_SAMPLES
    {
        return Err(invalid(
            "task.md.ir.blocks",
            format!(
                "{} blocks of {} dipoles (steps + 1) leave fewer than the {} dipoles each block's \
                 spectrum needs; lower blocks or raise task.md.steps",
                ir.settings.blocks,
                settings.steps + 1,
                infrared::MIN_SAMPLES
            ),
        ));
    }
    let carry = match block.scf_start.as_deref().map(str::trim) {
        None => false,
        Some(start) if start.eq_ignore_ascii_case(SCF_STARTS[0]) => false,
        Some(start) if start.eq_ignore_ascii_case(SCF_STARTS[1]) => true,
        Some(other) => {
            return Err(invalid(
                "task.md.scf_start",
                format!("expected one of {}; got {other:?}", SCF_STARTS.join(", ")),
            ));
        }
    };
    let automatic = match block.equilibration.as_deref().map(str::trim) {
        None => false,
        Some(rule) if rule.eq_ignore_ascii_case(EQUILIBRATIONS[0]) => false,
        Some(rule) if rule.eq_ignore_ascii_case(EQUILIBRATIONS[1]) => true,
        Some(other) => {
            return Err(invalid(
                "task.md.equilibration",
                format!(
                    "expected one of {}; got {other:?}",
                    EQUILIBRATIONS.join(", ")
                ),
            ));
        }
    };
    if let Some(given) = block.velocities.as_ref()
        && !given.iter().flatten().all(|c| c.is_finite())
    {
        return Err(invalid(
            "task.md.velocities",
            "every component must be finite, in bohr per atomic unit of time".to_owned(),
        ));
    }
    let final_state = block.final_state == Some(true);
    let written = MdSpec {
        velocities: block.velocities.clone(),
        final_state: final_state.then_some(true),
        scf_start: carry.then(|| SCF_STARTS[1].to_owned()),
        equilibration: automatic.then(|| EQUILIBRATIONS[1].to_owned()),
        constraints: constrained.then(|| CONSTRAINTS[1].to_owned()),
        dipoles: dipoles.then_some(true),
        ir: infrared.as_ref().map(|(_, written)| written.clone()),
        steps: Some(settings.steps),
        dt_fs: Some(settings.dt_fs),
        thermostat: Some(name),
        temperature_k: Some(settings.temperature_k),
        seed: settings.seed,
        stride: Some(settings.stride),
        friction_per_fs: match thermostat {
            Thermostat::Langevin { friction_per_fs } => Some(friction_per_fs),
            _ => None,
        },
        time_constant_fs: match thermostat {
            Thermostat::Bussi { time_constant_fs } => Some(time_constant_fs),
            _ => None,
        },
    };
    Ok(Controls {
        settings,
        written,
        dipoles,
        carry,
        automatic,
        velocities: block.velocities,
        final_state,
        infrared: infrared.map(|(resolved, _)| resolved),
    })
}

/// The door.
///
/// # Errors
/// [`QError::InvalidInput`] for an orphaned block and a member out of range;
/// [`QError::Unsupported`] naming what MD cannot be combined with.
pub(crate) fn validate_request(spec: &JobSpec) -> Result<()> {
    if spec.task.md.is_some() && !requested(spec) {
        return Err(invalid(
            "task.md",
            format!(
                "read by task.prop = {PROPERTY:?} and by no other; task.prop is {:?}, and a block \
                 accepted and discarded is not offered. Remove it, or ask for {PROPERTY:?}",
                spec.task.prop
            ),
        ));
    }
    if !requested(spec) {
        return Ok(());
    }
    if spec.cell.is_some() {
        return Err(refuse(
            format!("{SUBJECT} of a periodic cell"),
            "molecular dynamics of a cell is not wired: every step would be a full plane-wave \
             ground state, forces and stress, and no barostat or cell motion exists; sample a \
             molecule, or relax the cell with task.prop = \"optimize\"",
        ));
    }
    // A density-fitted reference has its own analytic gradient
    // (`qemicore_ints::df_gradient`), so `engine.fock = "df"` is admitted
    // here; the shared door refuses it for the routes that read exact
    // integrals, and is asked about everything else.
    let mut beyond_fitting = spec.clone();
    if beyond_fitting.engine.fock.as_deref() == Some("df") {
        beyond_fitting.engine.fock = None;
    }
    refuse_other_hamiltonians(&beyond_fitting, SUBJECT, HINT)?;
    refuse_correlated_methods(
        spec,
        SUBJECT,
        "the trajectory is driven by the gradient of a Hartree-Fock or Kohn-Sham determinant: \
         method.method = \"HF\", \"RHF\", \"UHF\" or \"ROHF\", with method.functional for \
         Kohn-Sham. Correlated gradients are not analytic here",
    )?;
    refuse_correlation_controls(spec, SUBJECT)?;
    if spec.task.step.is_some() {
        return Err(invalid(
            "task.step",
            "a finite-difference step is chosen by the gradient job underneath; an MD job does \
             not read it. Remove it"
                .to_owned(),
        ));
    }
    let controls = controls(spec)?;
    if let Some(given) = controls.velocities.as_ref() {
        let atoms = crate::settings::molecule_of(spec)?.atoms.len();
        if given.len() != atoms {
            return Err(invalid(
                "task.md.velocities",
                format!(
                    "one velocity per atom: {} given for {atoms} atoms",
                    given.len()
                ),
            ));
        }
    }
    if controls.carry {
        // The carried start is the guided RHF/UHF driver's, behind the
        // analytic gradient; nothing else has one.
        let gradient = gradient_spec(spec);
        if !crate::settings::uses_analytic_gradient(&gradient)
            || spec.method.method.trim().eq_ignore_ascii_case("ROHF")
        {
            return Err(invalid(
                "task.md.scf_start",
                "\"previous\" starts each SCF from the orbitals of the step before, which the \
                 analytic RHF and UHF gradients offer; this job's gradient is by finite \
                 differences or on a restricted open-shell determinant. Remove it"
                    .to_owned(),
            ));
        }
    }
    Ok(())
}

fn gradient_spec(spec: &JobSpec) -> JobSpec {
    let mut gradient = spec.clone();
    gradient.task.prop = "gradient".into();
    gradient.task.md = None;
    gradient
}

struct Resolved {
    gradient: JobSpec,
    canonical: JobSpec,
    controls: Controls,
}

fn resolve(spec: &JobSpec) -> Result<Resolved> {
    validate_request(spec)?;
    let controls = controls(spec)?;
    let gradient = gradient_spec(spec);
    let mut canonical = crate::settings::canonical_spec(&gradient)?;
    canonical.task.prop = PROPERTY.into();
    canonical.task.md = Some(Box::new(controls.written.clone()));
    Ok(Resolved {
        gradient,
        canonical,
        controls,
    })
}

/// The identity-bearing document of an MD job.
///
/// # Errors
/// As [`validate_request`], and every refusal of the gradient job.
pub(crate) fn canonical(spec: &JobSpec) -> Result<JobSpec> {
    resolve(spec).map(|r| r.canonical)
}

fn describe(resolved: &Resolved) -> String {
    let s = &resolved.controls.settings;
    format!(
        "; then {} step(s) of Born-Oppenheimer MD ({}, {} fs, {} K, seed {}), one gradient per \
         step",
        s.steps,
        resolved
            .controls
            .written
            .thermostat
            .as_deref()
            .unwrap_or("nve"),
        s.dt_fs,
        s.temperature_k,
        s.seed.unwrap_or_default()
    )
}

/// Plan an MD job: the gradient job's plan under this job's identity, its
/// cost the gradient's times the steps.
///
/// # Errors
/// As [`canonical`], and the gradient job's planning refusals.
pub(crate) fn plan(ctx: &Ctx, spec: &JobSpec) -> Result<PlanDocument> {
    let resolved = resolve(spec)?;
    let mut document = crate::plan::plan_with_ctx(ctx, &resolved.gradient)?;
    document.run_id = resolved.canonical.content_hash()?.short();
    document.plan.rationale.push_str(&describe(&resolved));
    document.spec = resolved.canonical;
    Ok(document)
}

/// Run an MD job: its gradient job, then the trajectory. A trajectory that
/// fails after the first gradient converged is a failed result that keeps
/// that gradient.
///
/// # Errors
/// As [`canonical`], and cancellation.
pub(crate) fn execute_with_exports(ctx: &Ctx, spec: &JobSpec) -> Result<(CalcResult, Exports)> {
    let started = Instant::now();
    let resolved = resolve(spec)?;
    let id = resolved.canonical.content_hash()?.short();
    let (mut result, exports) = crate::execute::execute_with_exports(ctx, &resolved.gradient)?;
    result.run.id.clone_from(&id);
    result.plan.rationale.push_str(&describe(&resolved));
    if result.status != Status::Fail && result.error.is_none() {
        let stage = ctx.stage("md");
        match compute(stage.ctx(), &resolved) {
            Ok(block) => {
                for message in &block.warnings {
                    result.warnings.push(qemicore_common::error::Warning {
                        code: "MD_WARNING".into(),
                        severity: qemicore_common::error::Severity::Warning,
                        stage: "md".into(),
                        message: message.clone(),
                    });
                }
                if !block.warnings.is_empty() && result.status == Status::Ok {
                    result.status = Status::Warn;
                }
                result.md = Some(Box::new(block));
            }
            Err(error @ QError::Cancelled { .. }) => return Err(error),
            Err(error) => {
                result.status = Status::Fail;
                result.error = Some(error);
            }
        }
    }
    finish(&mut result, spec, started);
    Ok((result, exports))
}

#[allow(
    clippy::too_many_lines,
    reason = "the trajectory, its optional dipoles and the block copied back field by field"
)]
fn compute(ctx: &Ctx, resolved: &Resolved) -> Result<MdResult> {
    let settled = crate::settings::resolve(&resolved.gradient)?;
    let spec = &settled.spec;
    let mol = crate::settings::molecule_of(spec)?;
    let flavour = flavour_for(
        &spec.method.method.to_ascii_uppercase(),
        spec.mol.mult,
        &mol.occupation()?,
    )?;
    let _rohf_storage = crate::rohf_gradient::admit(ctx, spec, &mol)?;
    let engine = MdEngine::new();
    // A stability analysis that only reports is not repeated at every step:
    // nothing in a trajectory reads it, the forces are the same without it,
    // and on a fitted reference it costs several times the SCF it follows.
    // The job's own single point still analyses the starting structure, and
    // `follow`, which changes the solution, runs at every step as asked.
    let mut scf = settled.scf;
    if scf.stability.mode == qemicore_scf::stability::StabilityMode::Check {
        scf.stability.mode = qemicore_scf::stability::StabilityMode::Off;
    }
    let grid = settled.grid;
    let step = settled.step;
    let gradient_error = scf.convergence;
    let source = |ctx: &Ctx, structure: &qemicore_mol::Molecule| -> Result<Evaluation> {
        let (energy, gradient) =
            crate::execute::surface_at(ctx, spec, structure, scf, grid, flavour, step, engine)?;
        Ok(Evaluation {
            energy,
            gradient,
            gradient_error,
        })
    };
    if resolved.controls.carry {
        return carried(
            ctx,
            resolved,
            spec,
            &mol,
            flavour,
            scf,
            grid,
            gradient_error,
        );
    }
    // With dipoles, the same surface from the same SCF, the dipole recorded
    // beside each evaluation; the integrator is the same.
    let (trajectory, series) = if resolved.controls.dipoles {
        let recording =
            |ctx: &Ctx, structure: &qemicore_mol::Molecule| -> Result<(Evaluation, [f64; 3])> {
                let (energy, gradient, dipole) = crate::execute::surface_and_dipole_at(
                    ctx, spec, structure, scf, grid, flavour, step, engine,
                )?;
                Ok((
                    Evaluation {
                        energy,
                        gradient,
                        gradient_error,
                    },
                    dipole,
                ))
            };
        let (trajectory, series) = infrared::run_with_dipoles(
            ctx,
            &mol,
            resolved.controls.velocities.as_deref(),
            None,
            &resolved.controls.settings,
            &recording,
        )?;
        (trajectory, Some(series))
    } else {
        (
            md::run_from(
                ctx,
                &mol,
                resolved.controls.velocities.as_deref(),
                None,
                &resolved.controls.settings,
                &source,
            )?,
            None,
        )
    };
    report(ctx, resolved, &trajectory, series, gradient_error, None)
}

/// The trajectory with each step's SCF started from the orbitals of the
/// step before (`task.md.scf_start = "previous"`): the same surface, the
/// same integrator, and the iterations the SCFs took.
///
/// The orbitals pass from one evaluation to the next through a lock: the
/// integrator calls its source once per step, in order, so the trajectory
/// is as deterministic as the plain one.
#[allow(clippy::too_many_arguments)] // The resolved job, unpacked as `compute` holds it.
fn carried(
    ctx: &Ctx,
    resolved: &Resolved,
    spec: &JobSpec,
    mol: &qemicore_mol::Molecule,
    flavour: crate::execute::Flavour,
    scf: qemicore_scf::ScfSettings,
    grid: Option<qemicore_dft::grid::GridSettings>,
    gradient_error: f64,
) -> Result<MdResult> {
    let engine = MdEngine::new();
    let dipoles = resolved.controls.dipoles;
    let state: Mutex<(Option<ReferenceOrbitals>, Vec<u32>)> = Mutex::new((None, Vec::new()));
    let evaluate = |ctx: &Ctx, structure: &qemicore_mol::Molecule| {
        let previous = state.lock().map_err(|_| poisoned())?.0.take();
        let found = crate::execute::carried_surface_at(
            ctx,
            spec,
            structure,
            scf,
            grid,
            flavour,
            engine,
            previous.as_ref(),
            dipoles,
        )?;
        let mut held = state.lock().map_err(|_| poisoned())?;
        held.0 = Some(found.orbitals);
        held.1.push(found.iterations);
        Ok((
            Evaluation {
                energy: found.energy,
                gradient: found.gradient,
                gradient_error,
            },
            found.dipole,
        ))
    };
    let (trajectory, series) = if dipoles {
        let recording =
            |ctx: &Ctx, structure: &qemicore_mol::Molecule| -> Result<(Evaluation, [f64; 3])> {
                let (evaluation, dipole) = evaluate(ctx, structure)?;
                Ok((evaluation, dipole.unwrap_or_default()))
            };
        let (trajectory, series) = infrared::run_with_dipoles(
            ctx,
            mol,
            resolved.controls.velocities.as_deref(),
            None,
            &resolved.controls.settings,
            &recording,
        )?;
        (trajectory, Some(series))
    } else {
        let source = |ctx: &Ctx, structure: &qemicore_mol::Molecule| -> Result<Evaluation> {
            evaluate(ctx, structure).map(|(evaluation, _)| evaluation)
        };
        (
            md::run_from(
                ctx,
                mol,
                resolved.controls.velocities.as_deref(),
                None,
                &resolved.controls.settings,
                &source,
            )?,
            None,
        )
    };
    let iterations = state.into_inner().map_err(|_| poisoned())?.1;
    let scf = iterations.split_first().map(|(first, later)| MdScf {
        start: SCF_STARTS[1].to_owned(),
        first_iterations: *first,
        later_iterations: later.iter().map(|&n| u64::from(n)).sum(),
        later_evaluations: later.len(),
    });
    report(ctx, resolved, &trajectory, series, gradient_error, scf)
}

fn poisoned() -> QError {
    QError::Internal {
        location: "md::carried".into(),
        message: "the carried-orbital lock was poisoned by a panicking evaluation".into(),
    }
}

/// The result block of a finished trajectory.
fn report(
    ctx: &Ctx,
    resolved: &Resolved,
    trajectory: &md::Trajectory,
    series: Option<infrared::DipoleSeries>,
    gradient_error: f64,
    scf: Option<MdScf>,
) -> Result<MdResult> {
    let spectrum = match (resolved.controls.infrared.as_ref(), series.as_ref()) {
        (Some(ir), Some(series)) => Some(spectrum(ctx, ir, series, &resolved.controls)?),
        _ => None,
    };
    let mut warnings = trajectory.warnings.clone();
    let automatic = resolved.controls.automatic;
    let rule = md::SampleSettings {
        automatic,
        ..md::SampleSettings::default()
    };
    let samples = match md::samples(trajectory, &rule) {
        Ok(s) => Some(MdSamples {
            discarded: automatic.then_some(s.discarded),
            steps: s.frames.iter().map(|f| f.step).collect(),
            interval: s.interval,
            correlation_time_fs: s.correlation_time_fs,
            mean_potential: s.potential.mean,
            standard_error: s.potential.standard_error,
        }),
        Err(QError::InvalidInput { message, .. }) => {
            warnings.push(format!("no decorrelated sample was drawn: {message}"));
            None
        }
        Err(error) => return Err(error),
    };
    let d = &trajectory.diagnostics;
    Ok(MdResult {
        thermostat: resolved
            .controls
            .written
            .thermostat
            .clone()
            .unwrap_or_default(),
        thermostat_parameter: match trajectory.thermostat {
            Thermostat::Nve => None,
            Thermostat::Langevin { friction_per_fs } => Some(friction_per_fs),
            Thermostat::Bussi { time_constant_fs } => Some(time_constant_fs),
        },
        temperature_k: trajectory.temperature_k,
        dt_fs: trajectory.dt_fs,
        steps: resolved.controls.settings.steps,
        stride: trajectory.stride,
        seed: trajectory.seed,
        invariance: match trajectory.invariance {
            Invariance::Isolated => "isolated",
            Invariance::Periodic => "periodic",
            Invariance::External => "external",
        }
        .into(),
        degrees_of_freedom: trajectory.degrees_of_freedom,
        masses_u: trajectory.masses_u.clone(),
        constraints: Some(resolved.controls.settings.constraints.clone())
            .filter(|held| !held.is_empty()),
        evaluations: trajectory.evaluations,
        gradient_error,
        frames: trajectory
            .frames
            .iter()
            .map(|f| MdFrame {
                step: f.step,
                time_fs: f.time_fs,
                positions: f.positions.clone(),
                gradient: f.gradient.clone(),
                potential: f.potential,
                kinetic: f.kinetic,
                temperature_k: f.temperature_k,
                conserved: f.conserved,
            })
            .collect(),
        samples,
        diagnostics: MdDiagnostics {
            drift_per_ps: d.drift_per_ps,
            max_deviation: d.max_deviation,
            rms_fluctuation: d.rms_fluctuation,
            mean_temperature_k: d.mean_temperature_k,
            temperature_std_k: d.temperature_std_k,
            canonical_temperature_std_k: d.canonical_temperature_std_k,
            force_work_bound: d.force_work_bound,
            max_gradient_error: d.max_gradient_error,
            terms: d.terms.clone(),
        },
        warnings,
        dipoles: series.map(|s| s.dipoles),
        infrared: spectrum.map(Box::new),
        scf,
        final_state: resolved.controls.final_state.then(|| MdFinalState {
            positions: trajectory.final_positions.clone(),
            velocities: trajectory.final_velocities.clone(),
            time_fs: trajectory.dt_fs * resolved.controls.settings.steps as f64,
        }),
    })
}

/// The spectrum of a dipole series and its comparison with the reference
/// bands, when the job gave any.
fn spectrum(
    ctx: &Ctx,
    ir: &Infrared,
    series: &infrared::DipoleSeries,
    controls: &Controls,
) -> Result<MdInfrared> {
    let found = infrared::run(ctx, series, ir.settings)?;
    let gaps = if ir.reference.is_empty() {
        Vec::new()
    } else {
        infrared::compare(&found, &ir.reference, ir.tolerance)?
    };
    Ok(MdInfrared {
        settings: controls.written.ir.clone().unwrap_or_default(),
        wavenumbers: found.wavenumbers.clone(),
        intensity: found.intensity.clone(),
        peaks: found
            .peaks
            .iter()
            .map(|p| MdPeak {
                wavenumber: p.wavenumber,
                height: p.height,
                fwhm: p.fwhm,
                sigma: p.sigma,
                blocks_found: p.blocks_found,
            })
            .collect(),
        resolution: found.resolution,
        nyquist: found.nyquist,
        samples: found.samples,
        max_lag: found.max_lag,
        terms: gaps.iter().filter_map(infrared::BandGap::term).collect(),
        comparison: gaps
            .into_iter()
            .map(|g| MdBandGap {
                label: g.label,
                reference: g.reference,
                md: g.md,
                gap: g.gap,
                sigma: g.sigma,
                resolution: g.resolution,
            })
            .collect(),
    })
}

fn trajectory_of(result: &CalcResult) -> Result<&MdResult> {
    result.md.as_deref().ok_or_else(|| {
        invalid(
            "result",
            "the result holds no trajectory: it is not of a task.prop = \"md\" job".to_owned(),
        )
    })
}

/// The stored frames of an MD result as extended XYZ: one block per frame
/// with the species, positions in ångström and forces in eV/Å, and the
/// potential energy in eV, the step and the time in fs on the comment line
/// — the layout atomistic machine-learning tools read. `spec` is the job
/// the result is of; it supplies the elements.
///
/// The frames are those the job stored (`task.md.stride`); the forces are
/// minus the stored gradients.
///
/// # Errors
/// [`QError::InvalidInput`] for a result without a trajectory or one whose
/// frames do not have the job's atom count.
pub fn extxyz(spec: &JobSpec, result: &CalcResult) -> Result<String> {
    use qemicore_common::units::{BOHR_PER_ANGSTROM, HARTREE_PER_EV};
    use std::fmt::Write as _;
    let md = trajectory_of(result)?;
    let mol = crate::settings::molecule_of(spec)?;
    let symbols: Vec<&str> = mol
        .atoms
        .iter()
        .map(qemicore_mol::Atom::symbol)
        .collect::<Result<_>>()?;
    let mut text = String::new();
    for frame in &md.frames {
        if frame.positions.len() != symbols.len() || frame.gradient.len() != symbols.len() {
            return Err(invalid(
                "result",
                format!(
                    "frame {} has {} atoms and the job {}: the result is of another job",
                    frame.step,
                    frame.positions.len(),
                    symbols.len()
                ),
            ));
        }
        // Infallible: writing to a String.
        let _ = writeln!(text, "{}", symbols.len());
        let _ = writeln!(
            text,
            "Properties=species:S:1:pos:R:3:forces:R:3 energy={:.12} step={} time={:.6} \
             pbc=\"F F F\"",
            frame.potential / HARTREE_PER_EV,
            frame.step,
            frame.time_fs
        );
        for ((symbol, position), gradient) in
            symbols.iter().zip(&frame.positions).zip(&frame.gradient)
        {
            let [x, y, z] = position.map(|c| c / BOHR_PER_ANGSTROM);
            let [fx, fy, fz] = gradient.map(|g| -g / HARTREE_PER_EV * BOHR_PER_ANGSTROM);
            let _ = writeln!(
                text,
                "{symbol:<2} {x:18.10} {y:18.10} {z:18.10} {fx:18.10} {fy:18.10} {fz:18.10}"
            );
        }
    }
    Ok(text)
}

/// The job that continues an MD job from where its result ended: the same
/// document with the geometry and `task.md.velocities` of
/// `md.final_state`, `steps` further steps (the job's own count when
/// absent), and the seed moved on by one so a thermostat does not replay
/// the noise of the run it continues.
///
/// The continued run is the dynamics carried on, not the uninterrupted
/// run to the bit: the geometry passes through ångström text, the
/// thermostat's stream starts anew, and the conserved quantity and the
/// sampling statistics are those of the new job alone.
///
/// # Errors
/// [`QError::InvalidInput`] for a result without a trajectory or without
/// `md.final_state` (the job must ask with `task.md.final_state = true`),
/// and for a state that is not of this job's atoms.
pub fn continuation(spec: &JobSpec, result: &CalcResult, steps: Option<usize>) -> Result<JobSpec> {
    use qemicore_common::units::BOHR_PER_ANGSTROM;
    use std::fmt::Write as _;
    let md = trajectory_of(result)?;
    let state = md.final_state.as_ref().ok_or_else(|| {
        invalid(
            "result",
            "the result does not report where the trajectory ended; run the job with \
             task.md.final_state = true"
                .to_owned(),
        )
    })?;
    let mol = crate::settings::molecule_of(spec)?;
    if state.positions.len() != mol.atoms.len() || state.velocities.len() != mol.atoms.len() {
        return Err(invalid(
            "result",
            format!(
                "the final state has {} atoms and the job {}: the result is of another job",
                state.positions.len(),
                mol.atoms.len()
            ),
        ));
    }
    let mut geom = String::new();
    for (atom, position) in mol.atoms.iter().zip(&state.positions) {
        let [x, y, z] = position.map(|c| c / BOHR_PER_ANGSTROM);
        // Seventeen significant digits: the text reads back to the same
        // doubles, so only the unit conversion rounds.
        let _ = writeln!(geom, "{} {x:.17e} {y:.17e} {z:.17e}", atom.symbol()?);
    }
    let mut next = spec.clone();
    next.mol.geom = geom;
    // The new geometry is plain `symbol x y z` lines whatever the job gave.
    next.mol.format = None;
    let mut block = next.task.md.as_deref().cloned().unwrap_or_default();
    block.velocities = Some(state.velocities.clone());
    block.final_state = Some(true);
    block.seed = Some(md.seed.wrapping_add(1));
    if let Some(steps) = steps {
        block.steps = Some(steps);
    }
    next.task.md = Some(Box::new(block));
    validate_request(&next)?;
    Ok(next)
}

/// The ways through this module's refusals.
pub(crate) fn remediation(error: &QError, spec: &JobSpec) -> Option<Vec<Remediation>> {
    if !requested(spec) {
        return None;
    }
    let QError::Unsupported { what, .. } = error else {
        return None;
    };
    Some(if what.contains("periodic cell") {
        vec![Remediation::patch(
            "UNSUPPORTED",
            vec![PatchOp::replace("/task/prop", "optimize")],
            "the relaxed cell and its atoms instead of a trajectory",
        )]
    } else if what.contains("method.method") {
        vec![Remediation::patch(
            "UNSUPPORTED",
            vec![PatchOp::replace("/method/method", "RHF")],
            "a trajectory on the Hartree-Fock surface of the same molecule",
        )]
    } else {
        return None;
    })
}

/// The capabilities entry.
pub(crate) fn capabilities() -> serde_json::Value {
    let defaults = md::Settings::default();
    serde_json::json!({
        "property": PROPERTY,
        "request": "task.prop = \"md\" with optional task.md = {steps, dt_fs, thermostat = \"nve\" | \"langevin\" | \"bussi\", temperature_k, seed, stride, friction_per_fs (langevin), time_constant_fs (bussi)}",
        "defaults": {
            "steps": defaults.steps, "dt_fs": defaults.dt_fs, "thermostat": "nve",
            "temperature_k": defaults.temperature_k, "seed": "the job's rng_seed",
            "stride": defaults.stride, "friction_per_fs": md::FRICTION_PER_FS,
            "time_constant_fs": md::BUSSI_TIME_CONSTANT_FS
        },
        "max_steps": MAX_STEPS,
        "constraints": "task.md.constraints = \"none\" (the default) | \"h-bonds\" (every bond between a hydrogen and a heavier atom is held at its starting length by RATTLE, one degree of freedom removed each; md.constraints lists the pairs; nve and bussi only); measured on water and methanol, a 1.5 fs step with them conserves energy as a 0.5 fs step does without",
        "equilibration": "task.md.equilibration = \"fraction\" (the default: md.samples starts after the first fifth of the stored frames) | \"auto\" (it starts where the rest of the potential-energy series is worth the most independent samples, never fewer than the default's; md.samples.discarded reports the start); the trajectory is the same either way",
        "dipoles": "task.md.dipoles = true records the SCF dipole (nuclear term, coordinate origin) of every step from the same SCF as its gradient; md.dipoles",
        "ir": {
            "request": "task.md.ir = {window = hann | rectangular, max_lag_fraction, padding, quantum_correction = none | harmonic, blocks, max_wavenumber, min_wavenumber, peak_threshold, reference = [{label, wavenumber}], match_tolerance}",
            "defaults": {"window": "hann", "max_lag_fraction": infrared::Settings::default().max_lag_fraction, "padding": infrared::Settings::default().padding, "quantum_correction": "none", "blocks": infrared::Settings::default().blocks, "max_wavenumber": infrared::Settings::default().max_wavenumber, "match_tolerance_cm1": DEFAULT_MATCH_TOLERANCE},
            "min_samples": infrared::MIN_SAMPLES,
            "result": "md.infrared: spectrum, peaks with block standard errors, resolution, Nyquist limit; with reference bands, the gaps and one heuristic Method error term per matched band (classical MD has no zero-point energy)",
            "reference": "supplied bands (an MD job computes no frequencies of its own)"
        },
        "scf_start": "task.md.scf_start = \"guess\" (the default: the job's configured guess at every step) | \"previous\" (the occupied orbitals of the step before, re-orthonormalized in the new geometry's metric; analytic RHF and UHF gradients only); md.scf reports the iterations",
        "max_dt_fs": md::MAX_DT_FS,
        "max_temperature_k": md::MAX_TEMPERATURE_K,
        "method": "qemicore_opt::md: velocity Verlet (NVE), BAOAB Langevin, Bussi stochastic rescaling; one gradient of the job's own surface per step; centre-of-mass and rigid rotation removed",
        "gradient_error": "the SCF convergence threshold, as the source's estimate of its force error; the run is refused when the bound on the energy it can inject exceeds the per-atom limit",
        "result": "md.{thermostat, temperature_k, dt_fs, steps, stride, seed, invariance, degrees_of_freedom, masses_u, evaluations, gradient_error, frames[{step, time_fs, positions, gradient, potential, kinetic, temperature_k, conserved}], samples, diagnostics, warnings}; energy and gradient are the starting structure's",
        "identity": "the gradient job's canonical document with task.prop and the resolved task.md (seed included) written back",
        "references": ["RHF", "UHF", "ROHF", "RKS", "UKS"],
        "refused": "cells (plane-wave MD by name), correlated methods, solvent, embedding, X2C/ECP, fragmentation, retained interactions, Cholesky factorisation of the reference, distributed builds, the accuracy contract, basis ladders",
        "fitted": "engine.fock = \"df\" is admitted: the forces are the analytic gradient of the density-fitted energy",
        "continuation": "task.md.final_state = true reports md.final_state (positions, velocities, time); task.md.velocities starts from given velocities, unchanged; `qemicore trajectory --request --result --continue` writes the job that carries a finished trajectory on, and `--extxyz` its stored frames as extended XYZ with energies and forces",
        "not_here": "checkpoints during a run (a continuation starts from a finished job), barostats, constraints, path integrals, extended-Lagrangian propagation"
    })
}
