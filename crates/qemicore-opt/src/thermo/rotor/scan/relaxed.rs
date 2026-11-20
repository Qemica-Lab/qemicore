//! Independently seeded, constrained native relaxed torsional scans.
//!
//! Every point is optimized with a held dihedral, then independently audited.
//! First-order convergence does not certify a local minimum or a global basin.
//! No rigid-seed inertia is presented as a relaxed-path kinetic metric.

use super::{Angle, Energy, Potential, fit, geometry};
use crate::{align, internal, rfo};
use qemicore_common::{QError, Result, ctx::Ctx, units::Length};
use qemicore_mol::{Molecule, topology::Topology};
use qemicore_tensor::workspace::Reservation;

pub mod audit;
mod point;
pub mod refinement;
use internal::optimizer::resolution;
use point::Sampler;

/// Final geometries/gradients, records, coordinates and simultaneous seed copies.
/// 1027 points * 32 atoms * (32-byte atom + 24-byte gradient), plus records and
/// transient graph/coordinate copies, fit below four MiB. Optimizer storage is
/// separately funded; full optimization trajectories are not retained here.
const OWNED_BYTES: u64 = 4 << 20;

/// Explicit finite-grid, relaxation and closure controls.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    /// Existing grid/harmonic/symmetry/energy-tolerance/callback-quota controls.
    pub scan: super::Settings,
    /// Native constrained internal RFO thresholds and at most 10000 cycles.
    pub optimization: rfo::Settings,
    /// Positive maximum atom-order-preserving aligned closure RMSD, Bohr.
    pub closure_rmsd_tolerance: Length,
}

/// Explicit opt-in relaxation controls; legacy [`run`] stays strictly downhill.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedSettings {
    /// Unchanged grid, optimizer convergence and closure controls.
    pub relaxation: Settings,
    /// Bounded numerical-resolution policy, independently counted at each point.
    pub resolution: resolution::Settings,
}

/// Per-point optimization and fresh final-callback evidence.
#[derive(Debug, Clone, Copy)]
pub struct Optimization {
    /// Accepted optimization cycles; zero is possible at an already stationary seed.
    pub cycles: usize,
    /// Energy/gradient callbacks, including rejected trials and one final audit.
    pub evaluations: usize,
    /// Energy at the initial feasible seed, before relaxation, Hartree.
    pub initial_energy: Energy,
    /// Absolute fresh-audit versus optimizer energy difference, Hartree.
    pub audit_energy_difference: Energy,
    /// Largest freshly audited rigid/held-projected force, Hartree/Bohr.
    pub max_force: f64,
    /// RMS freshly audited rigid/held-projected force, Hartree/Bohr.
    pub rms_force: f64,
    /// Largest displacement in the last accepted cycle, or zero at the seed.
    pub max_displacement: f64,
    /// RMS displacement in the last accepted cycle, or zero at the seed.
    pub rms_displacement: f64,
    /// Absolute final wrapped held-coordinate residual, radians.
    pub constraint_error: Angle,
    /// Numerical recovery evidence, absent on the legacy strict path.
    pub resolution: Option<resolution::Evidence>,
}

/// A converged constrained point with independently re-evaluated energy/gradient.
#[derive(Debug, Clone)]
pub struct Point {
    /// Right-handed seed displacement from the original reference, radians.
    pub displacement: Angle,
    /// Actual held absolute dihedral, in (-pi,pi], from the rigid seed.
    pub target: Angle,
    /// Final optimized geometry, preserving input atom order.
    pub molecule: Molecule,
    /// Fresh raw Cartesian energy gradient, Hartree/Bohr; not a projected force.
    pub gradient: Vec<[f64; 3]>,
    /// Fresh absolute electronic energy, Hartree.
    pub energy: Energy,
    /// Energy relative to the relaxed zero-displacement point, Hartree.
    pub relative_energy: Energy,
    /// Convergence, target and independent-callback diagnostics.
    pub optimization: Optimization,
}

/// Independent finite-grid and periodic-closure checks.
#[derive(Debug, Clone, Copy)]
pub struct Diagnostics {
    /// Maximum training energy residual from the fitted Fourier potential.
    pub training_error: Energy,
    /// Maximum independently relaxed midpoint energy residual.
    pub midpoint_error: Energy,
    /// Absolute difference of relaxed zero and freshly relaxed full-turn energies.
    pub closure_energy_error: Energy,
    /// Closure RMSD after proper rigid rotation/translation, without atom swaps.
    pub closure_rmsd: Length,
}

/// Finite sampled agreement, never minimum/basin/physical validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Training, midpoint and energy/geometry closure checks all pass.
    ObservedAgreement,
    /// At least one finite fit or closure discrepancy exceeds its tolerance.
    SamplingMismatch,
}

/// Retained relaxed scan. Output storage becomes caller-owned after the call.
#[derive(Debug, Clone)]
pub struct Scan {
    /// Exact requested controls.
    pub settings: Settings,
    /// Explicit opt-in policy. This is not a callback-error certificate.
    pub resolution: Option<resolution::Settings>,
    /// Supplied four-atom bonded torsion, zero-based indices.
    pub torsion: [usize; 4],
    /// Sampled agreement or explicit mismatch.
    pub status: Status,
    /// Relaxed zero-displacement energy, not an inferred global minimum.
    pub reference_energy: Energy,
    /// Independently seeded and relaxed training points in increasing angle.
    pub training: Vec<Point>,
    /// Independently seeded and relaxed midpoint points in increasing angle.
    pub midpoints: Vec<Point>,
    /// Fresh full-turn optimization and audit, excluded from fitting.
    pub closure: Point,
    /// Fourier potential relative to `reference_energy`, even on mismatch.
    pub potential: Potential,
    /// Finite-grid fit and periodic-closure diagnostics.
    pub diagnostics: Diagnostics,
}

impl Scan {
    /// Require observed sampled agreement without implying physical accuracy.
    ///
    /// # Errors
    /// A rejected fit or closure returns `TARGET_UNREACHABLE`.
    pub fn into_accepted(self) -> Result<Self> {
        if self.status == Status::ObservedAgreement {
            Ok(self)
        } else {
            Err(QError::TargetUnreachable {
                target: "relaxed torsional fit and energy/geometry closure".into(),
                achieved: format!("{:?}", self.diagnostics),
            })
        }
    }
}

/// Complete parent-funded peak: records plus optimizer and capped callback.
///
/// # Errors
/// Invalid native scan/optimization/closure controls or overflowing arithmetic.
pub fn workspace_bytes(settings: Settings) -> Result<u64> {
    super::workspace_bytes(settings.scan)?;
    settings.optimization.validate()?;
    if settings.optimization.max_cycles > internal::optimizer::MAX_CYCLES
        || !settings.closure_rmsd_tolerance.as_bohr().is_finite()
        || settings.closure_rmsd_tolerance.as_bohr() <= 0.
    {
        return Err(invalid(
            "expected at most 10000 cycles and positive finite closure RMSD tolerance",
        ));
    }
    OWNED_BYTES
        .checked_add(optimizer_bytes(settings)?)
        .ok_or_else(|| invalid("relaxed scan workspace overflow"))
}

fn optimizer_bytes(settings: Settings) -> Result<u64> {
    internal::optimizer::WORKSPACE_BYTES
        .checked_add(settings.scan.callback_workspace_bytes)
        .ok_or_else(|| invalid("optimizer/callback workspace overflow"))
}

/// Relax native rigid seeds at a fixed dihedral, audit and fit relative energies.
/// The callback must rebuild every geometry-dependent electronic object and
/// return converged finite Hartree energy and raw Hartree/Bohr Cartesian gradient.
/// No electronic state tracking, minimum-curvature or basin certificate is given.
///
/// # Errors
/// Refuses invalid domains, native chart failures, unconverged points, failed
/// final energy/force audits, callback errors, nonfinite arithmetic, memory or
/// cancellation without partial output. Finite fit/closure mismatch is a status.
pub fn run<F>(
    ctx: &Ctx,
    molecule: &Molecule,
    topology: &Topology,
    torsion: [usize; 4],
    masses_u: &[f64],
    settings: Settings,
    energy_gradient: F,
) -> Result<Scan>
where
    F: Fn(&Ctx, &Molecule) -> Result<(Energy, Vec<[f64; 3]>)>,
{
    run_impl(
        ctx,
        molecule,
        topology,
        torsion,
        masses_u,
        settings,
        None,
        energy_gradient,
    )
}

/// Relax with explicit bounded numerical-energy recovery at every point.
/// Independent final force/energy audits and all convergence gates are unchanged.
/// Observed optimization energies need not be monotone; per-point evidence is
/// retained. This does not certify electronic accuracy or continuous branches.
///
/// # Errors
/// As [`run`], plus invalid resolution controls. No partial scan is returned.
pub fn run_with_resolution<F>(
    ctx: &Ctx,
    molecule: &Molecule,
    topology: &Topology,
    torsion: [usize; 4],
    masses_u: &[f64],
    settings: ResolvedSettings,
    energy_gradient: F,
) -> Result<Scan>
where
    F: Fn(&Ctx, &Molecule) -> Result<(Energy, Vec<[f64; 3]>)>,
{
    run_impl(
        ctx,
        molecule,
        topology,
        torsion,
        masses_u,
        settings.relaxation,
        Some(settings.resolution),
        energy_gradient,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_impl<F>(
    ctx: &Ctx,
    molecule: &Molecule,
    topology: &Topology,
    torsion: [usize; 4],
    masses_u: &[f64],
    settings: Settings,
    resolution: Option<resolution::Settings>,
    energy_gradient: F,
) -> Result<Scan>
where
    F: Fn(&Ctx, &Molecule) -> Result<(Energy, Vec<[f64; 3]>)>,
{
    ctx.check_cancelled()?;
    if let Some(policy) = resolution {
        policy.validate(settings.optimization.max_cycles)?;
    }
    let workspace = ctx.reserve_memory(workspace_bytes(settings)?)?;
    let _owner = Reservation::new(&workspace, OWNED_BYTES)?;
    point::validate(molecule, topology, torsion)?;
    let sampler = Sampler {
        ctx: &workspace,
        molecule,
        topology,
        torsion,
        masses_u,
        settings,
        resolution,
        energy_gradient,
    };
    let n = settings.scan.points;
    let mut training = Vec::with_capacity(n);
    let mut midpoints = Vec::with_capacity(n);
    let first = sampler.at(Angle::radians(0.), None)?;
    let reference_energy = first.energy;
    training.push(first);
    for i in 1..n {
        training.push(sampler.at(
            Angle::radians(std::f64::consts::TAU * i as f64 / n as f64),
            Some(reference_energy),
        )?);
    }
    for i in 0..n {
        midpoints.push(sampler.at(
            Angle::radians(std::f64::consts::TAU * (i as f64 + 0.5) / n as f64),
            Some(reference_energy),
        )?);
    }
    let closure = sampler.at(
        Angle::radians(std::f64::consts::TAU),
        Some(reference_energy),
    )?;
    let potential = fit::project_with(n, settings.scan, |i| {
        (training[i].displacement, training[i].relative_energy)
    })?;
    let aligned = align::superpose(&workspace, &training[0].molecule, &closure.molecule)?;
    let diagnostics = Diagnostics {
        training_error: residual(&training, &potential)?,
        midpoint_error: residual(&midpoints, &potential)?,
        closure_energy_error: Energy::hartree(closure.relative_energy.as_hartree().abs()),
        closure_rmsd: Length::bohr(finite(align::rmsd(&training[0].molecule, &aligned))?),
    };
    let status = if [
        diagnostics.training_error,
        diagnostics.midpoint_error,
        diagnostics.closure_energy_error,
    ]
    .iter()
    .all(|e| e.as_hartree() <= settings.scan.tolerance.as_hartree())
        && diagnostics.closure_rmsd.as_bohr() <= settings.closure_rmsd_tolerance.as_bohr()
    {
        Status::ObservedAgreement
    } else {
        Status::SamplingMismatch
    };
    workspace.check_cancelled()?;
    Ok(Scan {
        settings,
        resolution,
        torsion,
        status,
        reference_energy,
        training,
        midpoints,
        closure,
        potential,
        diagnostics,
    })
}

fn residual(points: &[Point], potential: &Potential) -> Result<Energy> {
    let mut largest: f64 = 0.;
    for point in points {
        largest = largest.max(
            finite(
                potential.evaluate(point.displacement)?.as_hartree()
                    - point.relative_energy.as_hartree(),
            )?
            .abs(),
        );
    }
    Ok(Energy::hartree(largest))
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "thermo.rotor.scan.relaxed".into(),
        message: message.into(),
    }
}

fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(QError::Numeric {
            operation: "thermo.rotor.scan.relaxed".into(),
            message: "nonfinite relaxed scan arithmetic".into(),
        })
    }
}

#[cfg(test)]
mod tests;
