//! Callback-free admission and cache checks using the optimizer's equations.
use super::{
    Chart, Coordinates, Ctx, Held, Molecule, OUTPUT_BYTES, Reservation, Result, RigidModes,
    WORK_BYTES, WORKSPACE_BYTES, invalid, rfo,
};
use crate::Constraints;

/// Initial feasible geometry, before any energy evaluation. This small output
/// is bounded by the coordinate module's 32-atom limit.
#[derive(Debug)]
pub struct FeasibleStart {
    /// Corrected geometry; the fixed chart still originates at the input start.
    pub molecule: Molecule,
    /// Independent held-coordinate count, not the remaining free dimension.
    pub rank: usize,
    /// Nonlinear feasibility corrections, separate from accepted RFO steps.
    pub corrections: usize,
}

/// Reproduce the initial feasibility stage of [`super::run_constrained`]
/// without invoking an electronic callback. Coordinate/frame selection must
/// use `start`, not the returned geometry. No energy decrease is implied.
///
/// # Errors
/// Cancellation, insufficient optimizer workspace, incomplete/singular charts,
/// dependent or invalid held coordinates, and infeasible target fits.
pub fn feasible_start(
    ctx: &Ctx,
    start: &Molecule,
    coordinates: &Coordinates,
    constraints: &Constraints,
) -> Result<FeasibleStart> {
    ctx.check_cancelled()?;
    ctx.memory().check(WORKSPACE_BYTES)?;
    let _work = Reservation::new(ctx, WORK_BYTES + OUTPUT_BYTES)?;
    let chart = Chart::new(ctx, coordinates, start)?;
    chart.frame(ctx, coordinates, start)?;
    if constraints.is_empty() {
        return Ok(FeasibleStart {
            molecule: start.clone(),
            rank: 0,
            corrections: 0,
        });
    }
    let held = Held::new(constraints, start)?;
    let (molecule, _, corrections) = held.enforce(ctx, &chart, coordinates, start)?;
    Ok(FeasibleStart {
        molecule,
        rank: held.len(),
        corrections,
    })
}

/// Validate a feasible geometry in the original fixed chart and return the
/// optimizer's exact rigid-plus-analytic-held force projector. This does not
/// correct the supplied geometry or certify its electronic energy/gradient.
///
/// # Errors
/// As [`feasible_start`], plus target residuals outside the native fitting
/// tolerance or a final geometry that has lost the original chart's rank.
pub fn constrained_modes(
    ctx: &Ctx,
    start: &Molecule,
    coordinates: &Coordinates,
    constraints: &Constraints,
    molecule: &Molecule,
) -> Result<RigidModes> {
    ctx.check_cancelled()?;
    ctx.memory().check(WORKSPACE_BYTES)?;
    let _work = Reservation::new(ctx, WORK_BYTES + OUTPUT_BYTES)?;
    if start.len() != molecule.len() {
        return Err(invalid("constrained geometry atom count changed"));
    }
    let chart = Chart::new(ctx, coordinates, start)?;
    let current = chart.frame(ctx, coordinates, molecule)?;
    if constraints.is_empty() {
        return Ok(RigidModes::of(molecule));
    }
    let held = Held::new(constraints, start)?;
    let tangent = held.tangent(ctx, molecule, &current)?;
    if rfo::max_abs(&held.residual(ctx, molecule)?) > super::super::chart::FIT_TOLERANCE {
        return Err(invalid("held coordinates are not at their targets"));
    }
    Ok(RigidModes::of(molecule).with_rows(&tangent.rows))
}
