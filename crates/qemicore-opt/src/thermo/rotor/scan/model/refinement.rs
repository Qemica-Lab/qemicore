//! Joint fresh model-grid and intrinsic spectral/thermal refinement.
//! Finite observed agreement does not establish a continuous or global branch,
//! physical accuracy, ordinary-job adoption or a total-error enclosure.
//!
//! The standalone rigid and relaxed scan-grid refinement drivers were
//! superseded by this joint one and removed 2026-11-18.

use super::{Construction, Ctx, Energy, Model, Molecule, Result, Topology, finite, invalid};
use crate::{
    internal::optimizer::resolution,
    thermo::rotor::{refinement as thermal, scan, variable},
};
use qemicore_common::{QError, units::Length};

mod engine;
#[cfg(test)]
mod tests;

/// Maximum requested grids; at least three are needed for two comparisons.
pub const MAX_STEPS: usize = 16;

/// Result of the explicit finite schedule, not a physical error certificate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Two consecutive intervals pass every requested check.
    ObservedConvergence,
    /// The requested grids ended before two consecutive passing intervals.
    GridExhausted,
}

/// Two overlapping full relaxed scans/audits, models, initial geometry and all
/// 16 histories of at most 16 cutoff records/spectra fit within this owner.
const OWNED_BYTES: u64 = 32 << 20;

/// Fixed native controls and an explicit model-grid schedule.
#[derive(Debug, Clone, Copy)]
pub struct Settings<'a> {
    /// Three to sixteen strictly increasing odd native grid sizes.
    pub grids: &'a [usize],
    /// Fixed independent inertia fit controls, validated on every grid.
    pub inertia: super::Settings,
    /// Complete cutoff schedule repeated independently for each accepted model.
    /// Its six observable limits also govern comparisons between model grids.
    pub spectral: variable::refinement::Settings<'a>,
    /// Positive potential-envelope and first-reference energy-drift limit.
    pub potential_tolerance: Energy,
    /// Positive inertia-difference envelope / first available reference I, <=1.
    pub inertia_tolerance: f64,
}

/// Fixed relaxed-source controls; no implicit numerical recovery is selected.
#[derive(Debug, Clone, Copy)]
pub struct RelaxedSettings {
    /// Native baseline scan, whose point count must equal the first grid.
    pub relaxation: scan::relaxed::Settings,
    /// Explicit optional bounded numerical recovery, fixed across grids.
    pub resolution: Option<resolution::Settings>,
    /// Fresh energy/gradient/Hessian and path-metric audit on every grid.
    pub audit: scan::relaxed::audit::Settings,
    /// Positive aligned shared-point and first-reference RMSD limit.
    pub geometry_tolerance: Length,
}

/// Fresh source diagnostics retained at each executed grid.
#[derive(Debug, Clone, Copy)]
pub enum Sampling {
    /// Native rigid sample agreement and inertia range.
    Rigid(scan::Diagnostics),
    /// Fresh relaxed sampling, curvature and resolved-metric evidence.
    Relaxed(scan::relaxed::audit::Diagnostics),
}

/// Reference scale chosen once, never replaced by a fitted/averaged inertia.
#[derive(Debug, Clone, Copy)]
pub struct InertiaReference {
    /// Grid that first supplied a complete model's sampled zero-angle inertia.
    pub points: usize,
    /// Positive electron-mass Bohr squared.
    pub inertia_au: f64,
}

/// Independent changes of two fitted models; not outward-rounded bounds.
#[derive(Debug, Clone, Copy)]
pub struct Changes {
    /// Triangle envelope including the relative-potential constant, Hartree.
    pub potential_envelope: Energy,
    /// Inertia triangle envelope divided by the retained reference scale.
    pub relative_inertia_envelope: f64,
}

/// Finite relaxed-geometry checks, not continuous branch coverage.
#[derive(Debug, Clone, Copy)]
pub struct Geometry {
    /// Aligned drift from the first relaxed zero-displacement geometry.
    pub reference_rmsd: Length,
    /// Shared training/midpoint/closure comparisons; absent at baseline.
    pub changes: Option<scan::relaxed::refinement::Changes>,
}

/// Complete executed-grid evidence, including failed gates and skipped spectra.
#[derive(Debug)]
pub struct Step {
    /// Training count, also used for the separate midpoint grid.
    pub points: usize,
    /// Fresh native source diagnostics, not caller-supplied flags.
    pub sampling: Sampling,
    /// Combined source, inertia-fit and positivity gate.
    pub model_status: super::Status,
    /// None when unresolved relaxed metrics prevented construction.
    pub inertia: Option<super::Diagnostics>,
    /// Absolute electronic-reference drift from the first grid, Hartree.
    pub reference_energy_drift: Energy,
    /// Absent at baseline or if either endpoint lacks a fitted model.
    pub changes: Option<Changes>,
    /// Absent for rigid scans; complete finite geometry evidence for relaxed ones.
    pub geometry: Option<Geometry>,
    /// Complete cutoff and quadrature evidence. Absent for a rejected model.
    pub spectral: Option<variable::refinement::Refinement>,
    /// Maxima over all requested temperatures; absent without both spectra.
    /// Includes adjacent electronic-reference differences in a common frame;
    /// no huge absolute electronic reference is added to either spectrum.
    pub thermal_changes: Option<thermal::Changes>,
    /// Consecutive intervals passing every gate; zero after any failed gate.
    pub stable_intervals: usize,
}

/// Joint finite schedule result; returned storage becomes caller-owned.
#[derive(Debug)]
pub struct Refinement<S> {
    /// Observed convergence or explicit model-grid exhaustion.
    pub status: Status,
    /// Full requested grid schedule, including unexecuted entries.
    pub requested_grids: Vec<usize>,
    /// Fixed inertia fit controls.
    pub inertia_settings: super::Settings,
    /// Full requested cutoff schedule, even when all models are rejected.
    pub requested_cutoffs: Vec<u32>,
    /// Requested temperatures in Kelvin, also retained when spectra are absent.
    pub temperatures: Vec<f64>,
    /// Baseline intrinsic quadrature settings, fixed except for native cutoffs.
    pub quantization: variable::Settings,
    /// Inner and cross-grid thermal limits; tail applies within each inner solve.
    pub thermal_tolerances: thermal::Tolerances,
    /// Requested energy-envelope and reference-drift tolerance.
    pub potential_tolerance: Energy,
    /// Requested relative inertia-envelope tolerance.
    pub inertia_tolerance: f64,
    /// Absent for rigid scans.
    pub geometry_tolerance: Option<Length>,
    /// First grid's freshly evaluated electronic reference, not a minimum.
    pub initial_reference_energy: Energy,
    /// First relaxed reference geometry, absent for rigid scans.
    pub initial_reference_molecule: Option<Molecule>,
    /// First available complete model's sampled reference, not an average.
    pub inertia_reference: Option<InertiaReference>,
    /// Every executed grid, including all rejected models and cutoff exhaustion.
    pub history: Vec<Step>,
    /// Final full construction, accepted or not.
    pub construction: Construction<S>,
    /// Final independently seeded scan for relaxed work; absent for rigid work.
    pub relaxation: Option<scan::relaxed::Scan>,
}

impl<S: std::fmt::Debug> Refinement<S> {
    /// Require both consecutive joint intervals without accepting exhaustion.
    ///
    /// # Errors
    /// Returns `TARGET_UNREACHABLE` for grid exhaustion.
    pub fn into_converged(self) -> Result<Self> {
        if self.status == Status::ObservedConvergence {
            Ok(self)
        } else {
            Err(QError::TargetUnreachable {
                target: "two joint rotor model-grid/spectrum intervals".into(),
                achieved: format!("{:?}", self.history.last()),
            })
        }
    }
}

fn validate(scan: scan::Settings, settings: Settings<'_>) -> Result<u64> {
    let spectral = variable::refinement::workspace_bytes(settings.spectral)?;
    if !(3..=MAX_STEPS).contains(&settings.grids.len())
        || settings.grids.windows(2).any(|p| p[0] >= p[1])
        || settings.grids.first().copied() != Some(scan.points)
        || scan.symmetry != settings.spectral.quantization.symmetry
        || scan.harmonics.max(settings.inertia.harmonics) > settings.spectral.cutoffs[0] as usize
        || !settings.potential_tolerance.as_hartree().is_finite()
        || settings.potential_tolerance.as_hartree() <= 0.
        || !settings.inertia_tolerance.is_finite()
        || settings.inertia_tolerance <= 0.
        || settings.inertia_tolerance > 1.
    {
        return Err(invalid(
            "invalid joint grid schedule, baseline, symmetry, harmonic admission or tolerances",
        ));
    }
    for &points in settings.grids {
        super::workspace_bytes(scan::Settings { points, ..scan }, settings.inertia)?;
    }
    Ok(spectral)
}

/// Entire rigid joint peak, validated before any callback or allocation.
///
/// # Errors
/// Malformed native/fit/spectral controls, inconsistent schedule or overflow.
pub fn workspace_bytes(scan: scan::Settings, settings: Settings<'_>) -> Result<u64> {
    let mut peak = validate(scan, settings)?;
    for &points in settings.grids {
        peak = peak.max(super::workspace_bytes(
            scan::Settings { points, ..scan },
            settings.inertia,
        )?);
    }
    peak.checked_add(OWNED_BYTES)
        .ok_or_else(|| invalid("joint rotor workspace overflow"))
}

/// Entire relaxed joint peak, including independent scans and fresh audits.
///
/// # Errors
/// Invalid controls/policy, schedule inconsistency or overflowing accounting.
pub fn relaxed_workspace_bytes(source: RelaxedSettings, settings: Settings<'_>) -> Result<u64> {
    let mut peak = validate(source.relaxation.scan, settings)?;
    if !source.geometry_tolerance.as_bohr().is_finite() || source.geometry_tolerance.as_bohr() <= 0.
    {
        return Err(invalid(
            "joint relaxed geometry tolerance must be finite and positive",
        ));
    }
    if let Some(policy) = source.resolution {
        policy.validate(source.relaxation.optimization.max_cycles)?;
    }
    for &points in settings.grids {
        let scan = relaxed_at(source.relaxation, points);
        peak = peak.max(scan::relaxed::workspace_bytes(scan)?);
        peak = peak.max(super::relaxed_workspace_bytes(
            scan,
            source.audit,
            settings.inertia,
        )?);
    }
    peak.checked_add(OWNED_BYTES)
        .ok_or_else(|| invalid("joint relaxed rotor workspace overflow"))
}

fn relaxed_at(source: scan::relaxed::Settings, points: usize) -> scan::relaxed::Settings {
    scan::relaxed::Settings {
        scan: scan::Settings {
            points,
            ..source.scan
        },
        ..source
    }
}

/// Jointly refine fresh rigid models and their independent cutoff/thermal solves.
/// Failed model or spectral gates reset stability; exhaustion retains evidence.
///
/// # Errors
/// Invalid controls, callback/native/numerical errors, memory and cancellation
/// return no partial result. The callback retains the native scanner contract.
pub fn run<F>(
    ctx: &Ctx,
    molecule: &Molecule,
    topology: &Topology,
    axis: [usize; 2],
    masses_u: &[f64],
    scan: scan::Settings,
    settings: Settings<'_>,
    energy: F,
) -> Result<Refinement<scan::Scan>>
where
    F: Fn(&Ctx, &Molecule) -> Result<Energy>,
{
    ctx.check_cancelled()?;
    let peak = workspace_bytes(scan, settings)?;
    engine::run(ctx, settings, peak, None, |child, points| {
        let construction = super::run(
            child,
            molecule,
            topology,
            axis,
            masses_u,
            scan::Settings { points, ..scan },
            settings.inertia,
            &energy,
        )?;
        Ok(engine::Fresh {
            reference: construction.source.reference_energy,
            sampling: Sampling::Rigid(construction.source.diagnostics),
            construction,
            relaxation: None,
        })
    })
}

/// Jointly refine independently seeded relaxed scans, fresh audits and spectra.
/// Both energy-gradient and derivative callbacks must use the same surface.
/// No source summary replaces the fresh audit and no missing metric is invented.
///
/// # Errors
/// Domain/native/callback/arithmetic/memory/cancellation failures return no partial
/// result; finite model/cutoff mismatches instead remain explicit in the history.
pub fn run_relaxed<F, D>(
    ctx: &Ctx,
    molecule: &Molecule,
    topology: &Topology,
    torsion: [usize; 4],
    masses_u: &[f64],
    source: RelaxedSettings,
    settings: Settings<'_>,
    energy_gradient: F,
    derivatives: D,
) -> Result<Refinement<scan::relaxed::audit::Audit>>
where
    F: Fn(&Ctx, &Molecule) -> Result<(Energy, Vec<[f64; 3]>)>,
    D: Fn(&Ctx, &Molecule) -> Result<scan::relaxed::audit::Derivatives>,
{
    ctx.check_cancelled()?;
    let peak = relaxed_workspace_bytes(source, settings)?;
    engine::run(
        ctx,
        settings,
        peak,
        Some(source.geometry_tolerance),
        |child, points| {
            let relaxation = relaxed_at(source.relaxation, points);
            let scan = if let Some(resolution) = source.resolution {
                scan::relaxed::run_with_resolution(
                    child,
                    molecule,
                    topology,
                    torsion,
                    masses_u,
                    scan::relaxed::ResolvedSettings {
                        relaxation,
                        resolution,
                    },
                    &energy_gradient,
                )?
            } else {
                scan::relaxed::run(
                    child,
                    molecule,
                    topology,
                    torsion,
                    masses_u,
                    relaxation,
                    &energy_gradient,
                )?
            };
            let construction = super::run_relaxed(
                child,
                &scan,
                masses_u,
                source.audit,
                settings.inertia,
                &derivatives,
            )?;
            Ok(engine::Fresh {
                reference: construction.source.reference_energy,
                sampling: Sampling::Relaxed(construction.source.diagnostics),
                construction,
                relaxation: Some(scan),
            })
        },
    )
}
