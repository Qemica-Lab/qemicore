//! Explicit periodic chart resets with scalar energy-Hessian history.
//!
//! BFGS learns raw energy-gradient secants in each fixed chart. A reset uses
//! the nonlinear Hessian chain rule at the current geometry. For constraints,
//! each step reconstructs H(L) = H(E) - sum lambda_i H(c_i), with fresh chart
//! least-squares multipliers. Projected-gradient history is never transported
//! as though it were the Hessian of a scalar with unchanged multipliers.

use super::{
    Chart, Coordinates, Ctx, Detail, Frame, FrameDimensions, Held, MAX_CYCLES, Matrix, Molecule,
    OUTPUT_BYTES, Optimized, Reservation, Result, Walk, evaluate, frame, invalid, numeric,
    projected, residue, rfo,
};
use crate::internal::second_order;

/// Peak native allowance, including two retained 1 MiB result reservations.
/// Both caller callbacks have 15 MiB reserved, plus their own workspace.
pub const WORKSPACE_BYTES: u64 = 26 * 1024 * 1024;
const WORK_BYTES: u64 = 13 * 1024 * 1024;

/// An explicit coordinate replacement at an accepted, evaluated geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reset {
    /// Completed accepted cycles before this replacement.
    pub after_cycle: usize,
    /// Raw chart ranks, including orientation gauge.
    pub from_rank: usize,
    /// New raw chart rank.
    pub to_rank: usize,
    /// Source primitive row count.
    pub from_primitives: usize,
    /// Target primitive row count.
    pub to_primitives: usize,
}

/// Evaluated optimization result and explicit reset history.
#[derive(Debug)]
pub struct Recharted<'a> {
    /// Ordinary optimizer result; `coordinate_rank` is the FINAL chart rank.
    pub optimized: Optimized<'a>,
    /// Replacements in accepted-cycle order; no unevaluated trial resets.
    pub resets: Vec<Reset>,
    /// Final primitive definitions, including explicit reference frames.
    pub coordinates: Coordinates,
    _storage: Reservation<'a>,
}

/// Minimize with an explicit periodic chart-selection callback.
///
/// After every `interval` accepted cycles, unless converged or at the cycle
/// limit, `select` receives the evaluated geometry and previous coordinates.
/// Returning their clone re-delocalizes that same primitive set; returning a
/// rebuilt graph can replace frames or redundancy. Both charts must be valid
/// at the reset geometry. Selection does not evaluate energy, change geometry,
/// perceive bonds implicitly, or rescue an already singular source chart.
/// Select early enough to avoid source singularities. The caller owns selection
/// policy/provenance; deterministic callbacks are required for repeatable runs.
///
/// Constraints are enforced before the first callback and throughout the run.
/// Empty constraints take the unconstrained path. This opt-in algorithm learns
/// energy-Hessian secants and assembles analytic Lagrangian curvature per step;
/// it is intentionally distinct from legacy fixed-chart projected BFGS.
/// No JobSpec/CLI dispatch is implied by this native API.
///
/// # Errors
/// As [`super::run_constrained`], plus zero/oversized reset intervals, invalid
/// replacement charts, Hessian transport failure and selection callback errors.
#[allow(clippy::too_many_arguments)]
pub fn run<'a, F, R>(
    ctx: &'a Ctx,
    start: &Molecule,
    coordinates: &Coordinates,
    settings: rfo::Settings,
    constraints: &crate::Constraints,
    interval: usize,
    select: R,
    energy_gradient: F,
) -> Result<Recharted<'a>>
where
    F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
    R: Fn(&Ctx, &Molecule, &Coordinates) -> Result<Coordinates>,
{
    ctx.check_cancelled()?;
    settings.validate()?;
    if settings.max_cycles > MAX_CYCLES || interval == 0 || interval > MAX_CYCLES {
        return Err(invalid(
            "reset interval and cycle ceiling must be within 1..=10000",
        ));
    }
    ctx.memory().check(WORKSPACE_BYTES)?;
    let storage = Reservation::new(ctx, OUTPUT_BYTES)?;
    let history = Reservation::new(ctx, OUTPUT_BYTES)?;
    let _work = Reservation::new(ctx, WORK_BYTES)?;
    let stage = ctx.stage("optimize_internal_reset");
    let ctx = &*stage;
    let coordinates = coordinates.clone();
    let chart = Chart::new(ctx, &coordinates, start)?;
    let initial = chart.frame(ctx, &coordinates, start)?;
    let initial_non_rigid = initial.non_rigid;
    let initial_rotational_gauge = initial.rotational_gauge;
    let framed = coordinates.is_frame_aware();
    let held = (!constraints.is_empty())
        .then(|| Held::new(constraints, start))
        .transpose()?;
    let (molecule, current, initial_constraint_corrections) = if let Some(h) = &held {
        h.enforce(ctx, &chart, &coordinates, start)?
    } else {
        (start.clone(), initial, 0)
    };
    let (energy, gradient) = evaluate(ctx, &molecule, &energy_gradient)?;
    let mut walk = Walk {
        molecule,
        current,
        energy,
        gradient,
        hessian: chart.initial_hessian(&coordinates),
        evaluations: 1,
        corrections: 0,
        trust: settings.trust_radius,
        energy_model: true,
        resolution: None,
    };
    let mut engine = Resetting {
        coordinates,
        chart,
        framed,
        interval,
        resets: Vec::with_capacity(settings.max_cycles / interval),
    };
    let (cycles, converged) = engine.iterate(
        ctx,
        &mut walk,
        &settings,
        held.as_ref(),
        &select,
        &energy_gradient,
    )?;
    let Resetting {
        coordinates,
        chart,
        framed,
        resets,
        ..
    } = engine;
    let residual = final_residue(ctx, &coordinates, &chart, &walk, held.as_ref(), converged)?;
    let tangent = held
        .as_ref()
        .map(|h| h.tangent(ctx, &walk.molecule, &walk.current))
        .transpose()?;
    let force = projected(&walk.molecule, &walk.gradient, tangent.as_ref());
    let frame_dimensions = framed.then_some(FrameDimensions {
        initial_non_rigid,
        initial_rotational_gauge,
        final_non_rigid: walk.current.non_rigid,
        final_rotational_gauge: walk.current.rotational_gauge,
    });
    Ok(Recharted {
        optimized: Optimized {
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
            frame_dimensions,
            constraint_rank: held.as_ref().map_or(0, Held::len),
            initial_constraint_corrections,
            resolution: None,
            _storage: storage,
        },
        resets,
        coordinates,
        _storage: history,
    })
}

fn final_residue(
    ctx: &Ctx,
    coordinates: &Coordinates,
    chart: &Chart,
    walk: &Walk,
    held: Option<&Held>,
    converged: bool,
) -> Result<f64> {
    let internal = frame::multiply(&walk.current.inverse, &rfo::flatten(&walk.gradient), true)?;
    let tangent = held
        .map(|h| h.tangent(ctx, &walk.molecule, &walk.current))
        .transpose()?;
    let model = held
        .as_ref()
        .map(|h| lagrangian(ctx, coordinates, chart, walk, h))
        .transpose()?;
    let hessian = model.as_ref().unwrap_or(&walk.hessian);
    let residual = if !converged {
        f64::NAN
    } else if let Some(t) = &tangent {
        t.residue(ctx, hessian, &internal)?
    } else {
        residue(ctx, hessian, &internal)?
    };
    Ok(residual)
}

struct Resetting {
    coordinates: Coordinates,
    chart: Chart,
    framed: bool,
    interval: usize,
    resets: Vec<Reset>,
}

impl Resetting {
    fn iterate<F, R>(
        &mut self,
        ctx: &Ctx,
        walk: &mut Walk,
        settings: &rfo::Settings,
        held: Option<&Held>,
        select: &R,
        energy_gradient: &F,
    ) -> Result<(Vec<rfo::Cycle>, bool)>
    where
        F: Fn(&Ctx, &Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
        R: Fn(&Ctx, &Molecule, &Coordinates) -> Result<Coordinates>,
    {
        let tangent = held
            .map(|h| h.tangent(ctx, &walk.molecule, &walk.current))
            .transpose()?;
        let force = projected(&walk.molecule, &walk.gradient, tangent.as_ref());
        let mut converged =
            rfo::max_abs(&force) <= settings.max_force && rfo::rms(&force) <= settings.rms_force;
        let mut cycles = Vec::with_capacity(settings.max_cycles);
        if !converged {
            for cycle in 1..=settings.max_cycles {
                ctx.check_cancelled()?;
                let record = walk.advance(
                    ctx,
                    &self.coordinates,
                    &self.chart,
                    settings,
                    held,
                    energy_gradient,
                )?;
                converged = record.is_converged(settings);
                cycles.push(record);
                ctx.partial(
                    Some(cycle as u64),
                    Some(walk.energy),
                    None,
                    Detail::OptCycle {
                        energy: walk.energy,
                        max_force: record.max_force,
                        max_displacement: record.max_displacement,
                    },
                );
                if converged || cycle == settings.max_cycles {
                    break;
                }
                if cycle % self.interval == 0 {
                    let reset_stage = ctx.stage("chart_reset");
                    reset_stage.check_cancelled()?;
                    let target = select(&reset_stage, &walk.molecule, &self.coordinates)?;
                    reset_stage.check_cancelled()?;
                    let (next_chart, next_frame, next_hessian) =
                        replace(&reset_stage, &self.coordinates, &self.chart, walk, &target)?;
                    if let Some(h) = held {
                        h.tangent(&reset_stage, &walk.molecule, &next_frame)?;
                    }
                    self.resets.push(Reset {
                        after_cycle: cycle,
                        from_rank: self.chart.rank(),
                        to_rank: next_chart.rank(),
                        from_primitives: self.coordinates.primitives().len(),
                        to_primitives: target.primitives().len(),
                    });
                    self.framed |= target.is_frame_aware();
                    self.coordinates = target;
                    self.chart = next_chart;
                    walk.current = next_frame;
                    walk.hessian = next_hessian;
                }
            }
        }

        Ok((cycles, converged))
    }
}

fn replace(
    ctx: &Ctx,
    source: &Coordinates,
    chart: &Chart,
    walk: &Walk,
    target: &Coordinates,
) -> Result<(Chart, Frame, Matrix<f64>)> {
    let gradient = frame::multiply(&walk.current.inverse, &rfo::flatten(&walk.gradient), true)?;
    let cartesian = second_order::to_cartesian(
        ctx,
        source,
        &walk.molecule,
        &chart.lift_gradient(&gradient)?,
        &chart.lift_hessian(&walk.hessian)?,
    )?;
    let next = Chart::new(ctx, target, &walk.molecule)?;
    let current = next.frame(ctx, target, &walk.molecule)?;
    let transformed = second_order::to_internal(
        ctx,
        target,
        &walk.molecule,
        &cartesian.gradient,
        &cartesian.hessian,
    )?;
    let hessian = next.lower_hessian(&transformed.hessian)?;
    if !hessian.all_finite() {
        return Err(numeric("nonfinite reset Hessian"));
    }
    Ok((next, current, hessian))
}

// Analytic pullback of weighted held curvature to the CURRENT fixed chart.
// The subtraction of primitive curvature is required even without a reset.
pub(super) fn lagrangian(
    ctx: &Ctx,
    coordinates: &Coordinates,
    chart: &Chart,
    walk: &Walk,
    held: &Held,
) -> Result<Matrix<f64>> {
    let rows = held.rows(ctx, &walk.molecule)?;
    let a = rows.matmul(&walk.current.inverse)?;
    let (inverse, rank) = frame::pseudoinverse(ctx, &a)?;
    if rank != held.len() {
        return Err(invalid("dependent held rows in reset chart"));
    }
    let gradient = frame::multiply(&walk.current.inverse, &rfo::flatten(&walk.gradient), true)?;
    let lambda = frame::multiply(&inverse, &gradient, true)?;
    let held_gradient = frame::multiply(&a, &lambda, true)?;
    let primitives = Coordinates::new(ctx, &walk.molecule, held.primitives.clone())?;
    let held_curvature = second_order::curvature(ctx, &primitives, &walk.molecule, &lambda)?;
    let primitive_curvature = second_order::curvature(
        ctx,
        coordinates,
        &walk.molecule,
        &chart.lift_gradient(&held_gradient)?,
    )?;
    let mut corrected = held_curvature.matrix.clone();
    for i in 0..corrected.rows() {
        ctx.check_cancelled()?;
        for j in 0..corrected.cols() {
            corrected.set(
                i,
                j,
                corrected.get(i, j) - primitive_curvature.matrix.get(i, j),
            );
        }
    }
    let inverse = &walk.current.inverse;
    let curvature = inverse.transpose().matmul(&corrected)?.matmul(inverse)?;
    let mut model = walk.hessian.clone();
    for i in 0..model.rows() {
        for j in 0..model.cols() {
            model.set(i, j, model.get(i, j) - curvature.get(i, j));
        }
    }
    if !model.all_finite() {
        return Err(numeric("nonfinite reset Lagrangian model"));
    }
    Ok(model)
}

#[cfg(test)]
mod tests;
