//! RFO/BFGS minimization in a fixed delocalized internal-coordinate chart.
//!
//! Independent combinations of redundant primitives are fixed at the starting
//! geometry; their derivatives and pseudoinverse are rebuilt at every geometry.
//! BFGS therefore compares gradients in the same coordinates, including their
//! nonlinear geometry dependence, without an unaccounted moving-basis update.
//! Chart or primitive rank loss is refused, not hidden by a Cartesian fallback.
//! The separate opt-in [`reset`] driver explicitly replaces valid charts and
//! transports a scalar energy-Hessian model; the fixed-chart APIs are unchanged.
//! See the adjacent method card for equations, validation and limitations.

use super::{
    Coordinates, OUTPUT_BYTES,
    chart::{Chart, Frame},
    frame, invalid, numeric,
};
use crate::{project::RigidModes, rfo};
use qemicore_common::ctx::{Ctx, Detail};
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::{dense::Matrix, linalg::eigh, workspace::Reservation};

mod held;
use held::{Held, Tangent};
mod admission;
pub use admission::{FeasibleStart, constrained_modes, feasible_start};
pub mod reset;
pub mod resolution;

/// Peak optimizer-only reservation; the energy/gradient callback needs its own
/// allowance in addition to the 5 MiB retained while it runs.
pub const WORKSPACE_BYTES: u64 = 8 * 1024 * 1024;
/// Trajectory ceiling covered by the returned 1 MiB reservation.
pub const MAX_CYCLES: usize = 10_000;
const WORK_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum trial geometries per accepted RFO cycle.
pub const MAX_BACKTRACKS: usize = 20;
/// Maximum nonlinear corrections per trial geometry.
pub const MAX_FIT_CORRECTIONS: usize = super::chart::FIT_ITERATIONS;

/// Physical and explicit rotational-gauge dimensions of a frame-aware run.
/// The physical/gauge split can change at linearity. Raw rank is fixed between
/// any explicit replacements made by the separate reset-enabled driver.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameDimensions {
    /// Initial non-rigid Cartesian dimension.
    pub initial_non_rigid: usize,
    /// Final non-rigid Cartesian dimension.
    pub final_non_rigid: usize,
    /// Initial extra orientation-coordinate dimensions.
    pub initial_rotational_gauge: usize,
    /// Final extra orientation-coordinate dimensions.
    pub final_rotational_gauge: usize,
}

/// Internal-coordinate optimization result. Energy and raw Cartesian gradient
/// belong to the returned geometry, including when the cycle limit is reached.
#[derive(Debug)]
pub struct Optimized<'a> {
    /// Existing Cartesian convergence measures, geometry and accepted history.
    pub result: rfo::Optimized,
    /// Final independent raw chart rank, constant in the fixed-chart APIs.
    /// The reset driver's history records replacements. Frame-aware coordinates
    /// can include extra orientation degrees; this is not a mode count.
    pub coordinate_rank: usize,
    /// Actual callback evaluations, including rejected energy trials.
    pub evaluations: usize,
    /// Back-transformation corrections in accepted steps only.
    pub accepted_corrections: usize,
    /// Present only for frame-aware coordinates; never count orientation rows
    /// as physical vibrations. The energy surface must remain rigid invariant.
    pub frame_dimensions: Option<FrameDimensions>,
    /// Independent held scalar coordinates; zero on the unconstrained path.
    pub constraint_rank: usize,
    /// Feasibility corrections before the first energy/gradient callback.
    pub initial_constraint_corrections: usize,
    /// Explicit energy-resolution policy and observed uphill acceptances.
    /// Absent for all strict entry points, including the reset driver.
    pub resolution: Option<resolution::Evidence>,
    _storage: Reservation<'a>,
}

/// Minimize a smooth, rigid-body-invariant energy surface in internal
/// coordinates. Uses existing RFO settings and all four Cartesian convergence
/// criteria; only the initial point can converge without a displacement test.
///
/// `coordinates` must span every non-rigid degree at the start and throughout
/// the path. No bond perception, chart reset, constraint handling, external
/// engine, or job dispatch is implicit. The callback must rebuild all
/// geometry-dependent data and return energy in Hartree and gradients in
/// Hartree/Bohr. A cycle limit returns a nonconverged, restartable result.
///
/// # Errors
/// Invalid settings/coordinates, memory admission, cancellation, nonfinite or
/// malformed callback results, rank loss, stalled steps and callback failures.
pub fn run<'a, F>(
    ctx: &'a Ctx,
    start: &Molecule,
    coordinates: &Coordinates,
    settings: rfo::Settings,
    energy_gradient: F,
) -> Result<Optimized<'a>>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    run_impl(
        ctx,
        start,
        coordinates,
        settings,
        None,
        None,
        energy_gradient,
    )
}

/// Minimize with scalar bonds, angles or dihedrals held at their targets.
/// Constraints need not be members of the supplied primitive graph. Their
/// analytic Wilson rows must be independent throughout the path. Free-chart
/// displacements and held targets are solved together; a post-step Cartesian
/// correction is not substituted for the requested free displacement.
///
/// The start is made feasible before the first callback; its energy need not
/// decrease during that correction. Subsequent accepted steps are downhill on
/// the constraint surface. Convergence removes rigid and held-coordinate forces,
/// while the returned gradient is raw. Empty constraints reproduce [`run`].
///
/// # Errors
/// As [`run`], plus invalid/dependent/singular held coordinates, incompatible
/// targets, or failure of the coupled nonlinear back-transformation.
pub fn run_constrained<'a, F>(
    ctx: &'a Ctx,
    start: &Molecule,
    coordinates: &Coordinates,
    settings: rfo::Settings,
    constraints: &crate::Constraints,
    energy_gradient: F,
) -> Result<Optimized<'a>>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    run_impl(
        ctx,
        start,
        coordinates,
        settings,
        (!constraints.is_empty()).then_some(constraints),
        None,
        energy_gradient,
    )
}

fn run_impl<'a, F>(
    ctx: &'a Ctx,
    start: &Molecule,
    coordinates: &Coordinates,
    settings: rfo::Settings,
    constraints: Option<&crate::Constraints>,
    resolution: Option<resolution::Settings>,
    energy_gradient: F,
) -> Result<Optimized<'a>>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    ctx.check_cancelled()?;
    settings.validate()?;
    if let Some(policy) = resolution {
        policy.validate(settings.max_cycles)?;
    }
    if settings.max_cycles > MAX_CYCLES {
        return Err(invalid(
            "internal optimization supports at most 10000 cycles",
        ));
    }
    ctx.memory().check(WORKSPACE_BYTES)?;
    let storage = Reservation::new(ctx, OUTPUT_BYTES)?;
    let _work = Reservation::new(ctx, WORK_BYTES)?;
    let stage = ctx.stage("optimize_internal");
    let ctx = &*stage;
    let chart = Chart::new(ctx, coordinates, start)?;
    let current = chart.frame(ctx, coordinates, start)?;
    let initial_non_rigid = current.non_rigid;
    let initial_rotational_gauge = current.rotational_gauge;
    let held = constraints.map(|c| Held::new(c, start)).transpose()?;
    let (molecule, current, initial_constraint_corrections) = if let Some(held) = &held {
        held.enforce(ctx, &chart, coordinates, start)?
    } else {
        (start.clone(), current, 0)
    };
    let hessian = chart.initial_hessian(coordinates);
    let (energy, gradient) = evaluate(ctx, &molecule, &energy_gradient)?;
    let mut walk = Walk {
        molecule,
        current,
        hessian,
        energy,
        gradient,
        evaluations: 1,
        corrections: 0,
        trust: settings.trust_radius,
        energy_model: false,
        resolution: resolution.map(resolution::Evidence::new),
    };
    let (cycles, converged) = walk.iterate(
        ctx,
        coordinates,
        &chart,
        &settings,
        held.as_ref(),
        &energy_gradient,
    )?;
    let internal = frame::multiply(&walk.current.inverse, &rfo::flatten(&walk.gradient), true)?;
    let tangent = held
        .as_ref()
        .map(|h| h.tangent(ctx, &walk.molecule, &walk.current))
        .transpose()?;
    let residual = if converged {
        if let Some(t) = &tangent {
            t.residue(ctx, &walk.hessian, &internal)?
        } else {
            residue(ctx, &walk.hessian, &internal)?
        }
    } else {
        f64::NAN
    };
    let force = projected(&walk.molecule, &walk.gradient, tangent.as_ref());
    Ok(Optimized {
        result: rfo::Optimized {
            molecule: walk.molecule,
            energy: walk.energy,
            gradient: walk.gradient,
            converged,
            max_force: rfo::max_abs(&force),
            rms_force: rfo::rms(&force),
            residual_energy: residual,
            cycles,
            // The internal driver bounds its retained output; the
            // Cartesian path is not part of it.
            path: Vec::new(),
        },
        coordinate_rank: chart.rank(),
        evaluations: walk.evaluations,
        accepted_corrections: walk.corrections,
        constraint_rank: held.as_ref().map_or(0, Held::len),
        initial_constraint_corrections,
        resolution: walk.resolution,
        frame_dimensions: coordinates.is_frame_aware().then_some(FrameDimensions {
            initial_non_rigid,
            initial_rotational_gauge,
            final_non_rigid: walk.current.non_rigid,
            final_rotational_gauge: walk.current.rotational_gauge,
        }),
        _storage: storage,
    })
}

struct Walk {
    molecule: Molecule,
    current: Frame,
    hessian: Matrix<f64>,
    energy: f64,
    gradient: Vec<[f64; 3]>,
    evaluations: usize,
    corrections: usize,
    trust: f64,
    // Reset-enabled runs learn a scalar energy Hessian, not projected gradients.
    energy_model: bool,
    resolution: Option<resolution::Evidence>,
}

impl Walk {
    fn iterate<F>(
        &mut self,
        ctx: &Ctx,
        coordinates: &Coordinates,
        chart: &Chart,
        settings: &rfo::Settings,
        held: Option<&Held>,
        callback: &F,
    ) -> Result<(Vec<rfo::Cycle>, bool)>
    where
        F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
    {
        let mut cycles = Vec::with_capacity(settings.max_cycles);
        let tangent = held
            .map(|h| h.tangent(ctx, &self.molecule, &self.current))
            .transpose()?;
        let force = projected(&self.molecule, &self.gradient, tangent.as_ref());
        let initial =
            rfo::max_abs(&force) <= settings.max_force && rfo::rms(&force) <= settings.rms_force;
        let mut converged = initial;
        if !initial {
            for cycle in 0..settings.max_cycles {
                ctx.check_cancelled()?;
                let record = self.advance(ctx, coordinates, chart, settings, held, callback)?;
                converged = record.is_converged(settings);
                cycles.push(record);
                ctx.partial(
                    Some(u64::try_from(cycle + 1).unwrap_or(u64::MAX)),
                    Some(self.energy),
                    None,
                    Detail::OptCycle {
                        energy: self.energy,
                        max_force: record.max_force,
                        max_displacement: record.max_displacement,
                    },
                );
                if converged {
                    break;
                }
            }
        }
        Ok((cycles, converged))
    }

    fn advance<F>(
        &mut self,
        ctx: &Ctx,
        coordinates: &Coordinates,
        chart: &Chart,
        settings: &rfo::Settings,
        held: Option<&Held>,
        callback: &F,
    ) -> Result<rfo::Cycle>
    where
        F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
    {
        let mut internal =
            frame::multiply(&self.current.inverse, &rfo::flatten(&self.gradient), true)?;
        let energy_internal = self.energy_model.then(|| internal.clone());
        let tangent = held
            .map(|h| h.tangent(ctx, &self.molecule, &self.current))
            .transpose()?;
        let lagrangian = if self.energy_model {
            held.map(|h| reset::lagrangian(ctx, coordinates, chart, self, h))
                .transpose()?
        } else {
            None
        };
        let model = lagrangian.as_ref().unwrap_or(&self.hessian);
        let direction = if let Some(t) = &tangent {
            internal = t.project(&internal)?;
            t.direction(ctx, model, &internal)?
        } else {
            rfo::rfo_step(ctx, model, &internal)?
        };
        let force = projected(&self.molecule, &self.gradient, tangent.as_ref());
        let proposed = frame::multiply(&self.current.inverse, &direction, false)?;
        // A stationary point can finish with a freshly evaluated zero move
        // only when its requested correction also meets both displacement
        // limits. Otherwise a sub-fit-tolerance request must be realized.
        let stationary = rfo::max_abs(&force) <= settings.max_force
            && rfo::rms(&force) <= settings.rms_force
            && rfo::max_abs(&proposed) <= settings.max_displacement
            && rfo::rms(&proposed) <= settings.rms_displacement;
        let accepted = backtrack(
            ctx,
            coordinates,
            chart,
            &self.molecule,
            &self.current,
            self.energy,
            &direction,
            self.trust,
            held,
            TrialPolicy {
                stationary,
                resolution: self.resolution,
                force: &force,
                internal: &internal,
                model,
            },
            callback,
        )?;
        self.evaluations += accepted.evaluations;
        self.corrections += accepted.corrections;
        let step = displacement(&self.molecule, &accepted.molecule);
        let dq = chart.difference(coordinates, &accepted.frame.values, &self.current.values)?;
        let predicted = rfo::dot(&internal, &dq) + 0.5 * rfo::quadratic(model, &dq);
        let change = accepted.energy - self.energy;
        if change > 0.
            && let Some(evidence) = &mut self.resolution
        {
            evidence.record(change)?;
        }
        self.update_trust(settings, &accepted, predicted, change, &step);
        let mut next_internal = frame::multiply(
            &accepted.frame.inverse,
            &rfo::flatten(&accepted.gradient),
            true,
        )?;
        let next_tangent = held
            .map(|h| h.tangent(ctx, &accepted.molecule, &accepted.frame))
            .transpose()?;
        if !self.energy_model
            && let Some(t) = &next_tangent
        {
            next_internal = t.project(&next_internal)?;
        }
        let difference: Vec<_> = next_internal
            .iter()
            .zip(energy_internal.as_ref().unwrap_or(&internal))
            .map(|(a, b)| a - b)
            .collect();
        let updated = rfo::bfgs(&mut self.hessian, &dq, &difference);
        if !self.hessian.all_finite() {
            return Err(numeric("nonfinite internal BFGS Hessian"));
        }
        let modes = modes(&accepted.molecule, next_tangent.as_ref());
        let record = rfo::measure(
            &modes,
            &rfo::flatten(&accepted.gradient),
            &step,
            accepted.energy,
            change,
            self.trust,
            accepted.rejected,
            accepted.evaluations,
            updated,
        );
        self.molecule = accepted.molecule;
        self.energy = accepted.energy;
        self.gradient = accepted.gradient;
        self.current = accepted.frame;
        Ok(record)
    }

    fn update_trust(
        &mut self,
        settings: &rfo::Settings,
        accepted: &Accepted,
        predicted: f64,
        change: f64,
        step: &[f64],
    ) {
        let ratio = if predicted < -1e-12 {
            change / predicted
        } else {
            1.
        };
        if ratio < 0.25 || accepted.evaluations > 1 {
            self.trust *= 0.5;
        } else if ratio > 0.75 && rfo::norm(step) > 0.8 * self.trust {
            self.trust = (2. * self.trust).min(settings.max_trust);
        }
    }
}

struct Accepted {
    molecule: Molecule,
    frame: Frame,
    energy: f64,
    gradient: Vec<[f64; 3]>,
    rejected: usize,
    evaluations: usize,
    corrections: usize,
}

#[derive(Clone, Copy)]
struct TrialPolicy<'a> {
    stationary: bool,
    resolution: Option<resolution::Evidence>,
    force: &'a [f64],
    internal: &'a [f64],
    model: &'a Matrix<f64>,
}

impl TrialPolicy<'_> {
    #[allow(clippy::too_many_arguments)]
    fn admits(
        &self,
        ctx: &Ctx,
        coordinates: &Coordinates,
        chart: &Chart,
        current: &Frame,
        held: Option<&Held>,
        trial: &Accepted,
        change: f64,
    ) -> Result<bool> {
        let Some(evidence) = self.resolution else {
            return Ok(false);
        };
        if !evidence.accepts_energy(change) {
            return Ok(false);
        }
        let dq = chart.difference(coordinates, &trial.frame.values, &current.values)?;
        let predicted = rfo::dot(self.internal, &dq) + 0.5 * rfo::quadratic(self.model, &dq);
        let tangent = held
            .map(|h| h.tangent(ctx, &trial.molecule, &trial.frame))
            .transpose()?;
        let force = projected(&trial.molecule, &trial.gradient, tangent.as_ref());
        Ok(evidence.admits(change, predicted, self.force, &force))
    }
}

#[allow(clippy::too_many_arguments)]
fn backtrack<F>(
    ctx: &Ctx,
    coordinates: &Coordinates,
    chart: &Chart,
    start: &Molecule,
    current: &Frame,
    energy: f64,
    direction: &[f64],
    trust: f64,
    held: Option<&Held>,
    policy: TrialPolicy<'_>,
    callback: &F,
) -> Result<Accepted>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    let cartesian = frame::multiply(&current.inverse, direction, false)?;
    let length = rfo::norm(&cartesian);
    if !length.is_finite() {
        return Err(numeric("nonfinite RFO direction"));
    }
    let mut scale = if length > trust { trust / length } else { 1. };
    let mut evaluations = 0;
    for _ in 0..MAX_BACKTRACKS {
        ctx.check_cancelled()?;
        let mut target: Vec<_> = direction.iter().map(|v| v * scale).collect();
        if policy.stationary
            && target
                .iter()
                .all(|v| v.abs() <= super::chart::FIT_TOLERANCE)
        {
            target.fill(0.);
        }
        let trial = if let Some(h) = held {
            h.retract(ctx, chart, coordinates, start, current, &target)
        } else {
            chart.retract(ctx, coordinates, start, current, &target)
        };
        let (molecule, frame, corrections) = match trial {
            Ok(trial) => trial,
            Err(QError::Numeric { .. } | QError::InvalidInput { .. }) => {
                scale *= 0.5;
                continue;
            }
            Err(error) => return Err(error),
        };
        let actual = rfo::norm(&displacement(start, &molecule));
        if actual > trust * (1. + 1e-8) {
            scale *= (0.9 * trust / actual).max(0.1);
            continue;
        }
        let (trial_energy, gradient) = evaluate(ctx, &molecule, callback)?;
        evaluations += 1;
        let trial = Accepted {
            molecule,
            frame,
            energy: trial_energy,
            gradient,
            rejected: evaluations - 1,
            evaluations,
            corrections,
        };
        if trial_energy <= energy
            || policy.admits(
                ctx,
                coordinates,
                chart,
                current,
                held,
                &trial,
                trial_energy - energy,
            )?
        {
            return Ok(trial);
        }
        scale *= 0.5;
    }
    Err(numeric(
        "internal RFO backtracking exhausted without an admissible step",
    ))
}

fn evaluate<F>(ctx: &Ctx, molecule: &Molecule, callback: &F) -> Result<(f64, Vec<[f64; 3]>)>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    ctx.check_cancelled()?;
    let (energy, gradient) = callback(ctx, molecule)?;
    ctx.check_cancelled()?;
    rfo::check_length(&gradient, molecule.atoms.len())?;
    if !energy.is_finite() || !gradient.iter().flatten().all(|v| v.is_finite()) {
        return Err(numeric(
            "nonfinite internal-optimization energy or gradient",
        ));
    }
    Ok((energy, gradient))
}

fn modes(molecule: &Molecule, tangent: Option<&Tangent>) -> RigidModes {
    let modes = RigidModes::of(molecule);
    if let Some(t) = tangent {
        modes.with_rows(&t.rows)
    } else {
        modes
    }
}

fn projected(molecule: &Molecule, gradient: &[[f64; 3]], tangent: Option<&Tangent>) -> Vec<f64> {
    let mut force = rfo::flatten(gradient);
    modes(molecule, tangent).purge(&mut force);
    force
}

fn displacement(before: &Molecule, after: &Molecule) -> Vec<f64> {
    before
        .atoms
        .iter()
        .zip(&after.atoms)
        .flat_map(|(a, b)| {
            [
                b.position.x - a.position.x,
                b.position.y - a.position.y,
                b.position.z - a.position.z,
            ]
        })
        .collect()
}

fn residue(ctx: &Ctx, hessian: &Matrix<f64>, gradient: &[f64]) -> Result<f64> {
    let (values, vectors) = eigh(ctx, hessian)?;
    let mut out = 0.;
    for (k, &v) in values.iter().enumerate() {
        if v > 0. {
            let component = rfo::dot(vectors.column(k), gradient);
            out += 0.5 * component * component / v;
        }
    }
    if out.is_finite() {
        Ok(out)
    } else {
        Err(numeric("nonfinite internal optimization energy residue"))
    }
}

#[cfg(test)]
mod tests;
