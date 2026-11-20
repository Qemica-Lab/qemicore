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
//! interactions, density fitting and Cholesky factorisation of the
//! reference, distributed builds, the accuracy contract, basis ladders, and
//! `task.md` on any other job.

use std::time::Instant;

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::job::JobSpec;
use qemicore_common::schema::md::{
    MdBandGap, MdDiagnostics, MdFrame, MdInfrared, MdInfraredSpec, MdPeak, MdReferenceBand,
    MdResult, MdSamples, MdSpec,
};
use qemicore_common::schema::plan::PlanDocument;
use qemicore_common::schema::remediation::{PatchOp, Remediation};
use qemicore_common::schema::result::{CalcResult, Status};
use qemicore_common::{QError, Result};
use qemicore_ints::MdEngine;
use qemicore_opt::md::infrared;
use qemicore_opt::md::{self, Evaluation, Invariance, Thermostat};

use crate::execute::{Exports, flavour_for};
use crate::post_reference::{
    finish, invalid, refuse, refuse_correlated_methods, refuse_correlation_controls,
    refuse_other_hamiltonians,
};

/// The property.
pub const PROPERTY: &str = "md";

/// The thermostats, as `task.md.thermostat` spells them.
pub const THERMOSTATS: [&str; 3] = ["nve", "langevin", "bussi"];

/// Most steps a job may ask for: every step is a full SCF and gradient.
pub const MAX_STEPS: usize = 100_000;

const SUBJECT: &str = "Born-Oppenheimer molecular dynamics (task.prop = \"md\")";

const HINT: &str = "molecular dynamics here samples the analytic or finite-difference gradient \
    surface of a Hartree-Fock or Kohn-Sham reference of an isolated all-electron molecule in \
    the gas phase on exact integrals; drop the member";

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
struct Controls {
    settings: md::Settings,
    written: MdSpec,
    /// Whether every step records its dipole.
    dipoles: bool,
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
    let settings = md::Settings {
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
    let written = MdSpec {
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
    refuse_other_hamiltonians(spec, SUBJECT, HINT)?;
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
    controls(spec)?;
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
    let scf = settled.scf;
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
            None,
            None,
            &resolved.controls.settings,
            &recording,
        )?;
        (trajectory, Some(series))
    } else {
        (
            md::run(ctx, &mol, None, &resolved.controls.settings, &source)?,
            None,
        )
    };
    let spectrum = match (resolved.controls.infrared.as_ref(), series.as_ref()) {
        (Some(ir), Some(series)) => Some(spectrum(ctx, ir, series, &resolved.controls)?),
        _ => None,
    };
    let mut warnings = trajectory.warnings.clone();
    let samples = match md::samples(&trajectory, &md::SampleSettings::default()) {
        Ok(s) => Some(MdSamples {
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
        "dipoles": "task.md.dipoles = true records the SCF dipole (nuclear term, coordinate origin) of every step from the same SCF as its gradient; md.dipoles",
        "ir": {
            "request": "task.md.ir = {window = hann | rectangular, max_lag_fraction, padding, quantum_correction = none | harmonic, blocks, max_wavenumber, min_wavenumber, peak_threshold, reference = [{label, wavenumber}], match_tolerance}",
            "defaults": {"window": "hann", "max_lag_fraction": infrared::Settings::default().max_lag_fraction, "padding": infrared::Settings::default().padding, "quantum_correction": "none", "blocks": infrared::Settings::default().blocks, "max_wavenumber": infrared::Settings::default().max_wavenumber, "match_tolerance_cm1": DEFAULT_MATCH_TOLERANCE},
            "min_samples": infrared::MIN_SAMPLES,
            "result": "md.infrared: spectrum, peaks with block standard errors, resolution, Nyquist limit; with reference bands, the gaps and one heuristic Method error term per matched band (classical MD has no zero-point energy)",
            "reference": "supplied bands (an MD job computes no frequencies of its own)"
        },
        "max_dt_fs": md::MAX_DT_FS,
        "max_temperature_k": md::MAX_TEMPERATURE_K,
        "method": "qemicore_opt::md: velocity Verlet (NVE), BAOAB Langevin, Bussi stochastic rescaling; one gradient of the job's own surface per step; centre-of-mass and rigid rotation removed",
        "gradient_error": "the SCF convergence threshold, as the source's estimate of its force error; the run is refused when the bound on the energy it can inject exceeds the per-atom limit",
        "result": "md.{thermostat, temperature_k, dt_fs, steps, stride, seed, invariance, degrees_of_freedom, masses_u, evaluations, gradient_error, frames[{step, time_fs, positions, gradient, potential, kinetic, temperature_k, conserved}], samples, diagnostics, warnings}; energy and gradient are the starting structure's",
        "identity": "the gradient job's canonical document with task.prop and the resolved task.md (seed included) written back",
        "references": ["RHF", "UHF", "ROHF", "RKS", "UKS"],
        "refused": "cells (plane-wave MD by name), correlated methods, solvent, embedding, X2C/ECP, fragmentation, retained interactions, density fitting or Cholesky factorisation of the reference, distributed builds, the accuracy contract, basis ladders",
        "not_here": "restart files, trajectory formats, barostats, constraints, path integrals, extended-Lagrangian propagation"
    })
}
