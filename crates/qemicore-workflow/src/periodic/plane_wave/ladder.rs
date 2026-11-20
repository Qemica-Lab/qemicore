//! The accuracy contract of a cell: a `(cutoff, k-mesh)` ladder
//! climbed by measurement until the change is inside the target.
//!
//! # The sequence
//!
//! The first rung is the job's own cutoff and mesh. The cutoff axis follows at
//! the first mesh, each rung `cutoff_factor` times the one before; then the
//! mesh axis at the cutoff that passed, each rung `mesh_step` more divisions
//! along every periodic axis. An axis stops at the first rung whose free
//! energy differs from the rung before by no more than half the target per
//! atom, so the two last steps together are inside the target; an axis that
//! reaches its rung limit first fails the job with `TARGET_UNREACHABLE` and
//! the sequence it ran.
//!
//! # Why the loop is here
//!
//! `qemicore_pw::ladder::run` takes a whole sequence and returns its
//! energies: it cannot stop when the target is met, and it does not return
//! the ground state of its last rung, which this job reports. The loop below
//! makes the calls that function makes, in its order — a cold
//! `scf::run` for the first rung and `scf::run_from` the rung before for every
//! other, with only the cutoff and the mesh divisions changed — so the rungs it
//! records are, bit for bit, those of `ladder::run` on the sequence it ended
//! up running. A test holds it to that.
//!
//! # What the terms are
//!
//! The last step of each axis, as an energy of the cell: a measured difference
//! of two runs. It is not a bound. The last rung's own distance from
//! convergence is unknown, the cutoff step is measured at the first mesh and
//! the mesh step at the last cutoff, and a ladder whose steps are not yet
//! monotone can pass by accident; the full sequence is recorded so that a
//! reader can see which.

use qemicore_common::{
    QError, Result,
    ctx::Ctx,
    schema::{
        cell::{PlaneWaveLadder, PlaneWaveLadderAxis, PlaneWaveRung},
        error_term::{ErrorTerm, TermKind},
    },
    units::Energy,
};
use qemicore_pbc::Crystal;
use qemicore_pw::{
    ladder::mev_per_hartree,
    scf::{self, Ground},
};

use super::{Resolved, measured_term, planned_rungs};

/// What a climb produced.
pub(super) struct Climb {
    /// The ground state of the last rung that was run.
    pub ground: Ground,
    /// Every rung, and whether the target was reached.
    pub record: PlaneWaveLadder,
    /// `TARGET_UNREACHABLE` when an axis reached its rung limit first.
    pub failure: Option<QError>,
}

fn rung(
    axis: PlaneWaveLadderAxis,
    ground: &Ground,
    warm: bool,
    step: Option<f64>,
) -> PlaneWaveRung {
    PlaneWaveRung {
        axis,
        cutoff_ha: ground.settings().cutoff.as_hartree(),
        divisions: ground.settings().kmesh.divisions,
        kpoints: ground.kpoints.len(),
        plane_waves: (0..ground.kpoints.len())
            .map(|k| ground.block(k).sphere().len())
            .max()
            .unwrap_or(0),
        total_ha: ground.energies.total,
        free_ha: ground.energies.free,
        cycles: ground.history.len(),
        warm,
        step_mev_per_atom: step,
    }
}

/// Climb the ladder of `resolved` towards `target` meV per atom.
///
/// # Errors
/// Everything `qemicore_pw::scf::run` refuses, and cancellation. A rung that
/// does not converge ends the climb with its state; a target that is not
/// reached is reported in [`Climb::failure`].
#[allow(clippy::cast_precision_loss)] // An atom count.
pub(super) fn climb(
    ctx: &Ctx,
    crystal: &Crystal,
    resolved: &Resolved,
    target: f64,
) -> Result<Climb> {
    let planned = planned_rungs(resolved);
    let functional = resolved.functional.as_ref();
    let atoms = crystal.sites().len();
    let scale = mev_per_hartree() / atoms as f64;
    let share = target / 2.0;
    let mut ground = scf::run(ctx, crystal, functional, &resolved.settings)?;
    let mut record = PlaneWaveLadder {
        target_mev_per_atom: target,
        axis_share_mev_per_atom: share,
        atoms,
        planned: planned.clone(),
        rungs: vec![rung(PlaneWaveLadderAxis::Base, &ground, false, None)],
        cutoff_step_mev_per_atom: None,
        kmesh_step_mev_per_atom: None,
        reached: false,
    };
    let mut failure = None;
    'axes: for axis in [PlaneWaveLadderAxis::Cutoff, PlaneWaveLadderAxis::Kmesh] {
        let mut passed = false;
        for next in planned.iter().filter(|r| r.axis == axis) {
            ctx.check_cancelled()?;
            if !ground.converged {
                break 'axes;
            }
            // Exactly what `ladder::run` changes between rungs.
            let mut settings = *ground.settings();
            match axis {
                PlaneWaveLadderAxis::Cutoff => settings.cutoff = Energy::hartree(next.cutoff_ha),
                _ => settings.kmesh.divisions = next.divisions,
            }
            let climbed = scf::run_from(ctx, crystal, functional, &settings, &ground)?;
            let step = (climbed.energies.free - ground.energies.free) * scale;
            ground = climbed;
            record.rungs.push(rung(axis, &ground, true, Some(step)));
            if !ground.converged {
                break 'axes;
            }
            match axis {
                PlaneWaveLadderAxis::Cutoff => record.cutoff_step_mev_per_atom = Some(step.abs()),
                _ => record.kmesh_step_mev_per_atom = Some(step.abs()),
            }
            if step.abs() <= share {
                passed = true;
                break;
            }
        }
        if !passed {
            let (name, last, limit) = match axis {
                PlaneWaveLadderAxis::Cutoff => (
                    "cutoff",
                    record.cutoff_step_mev_per_atom,
                    planned
                        .iter()
                        .filter(|r| r.axis != PlaneWaveLadderAxis::Kmesh)
                        .count(),
                ),
                _ => (
                    "k-mesh",
                    record.kmesh_step_mev_per_atom,
                    planned
                        .iter()
                        .filter(|r| r.axis != PlaneWaveLadderAxis::Cutoff)
                        .count(),
                ),
            };
            let sequence: Vec<String> = record
                .rungs
                .iter()
                .map(|r| {
                    format!(
                        "({} Ha, {}×{}×{}){}",
                        r.cutoff_ha,
                        r.divisions[0],
                        r.divisions[1],
                        r.divisions[2],
                        r.step_mev_per_atom
                            .map_or_else(String::new, |s| format!(" {s:+.4}"))
                    )
                })
                .collect();
            failure = Some(QError::TargetUnreachable {
                target: format!("{target} meV/atom on the plane-wave free energy"),
                achieved: format!(
                    "the {name} axis changed by {} meV/atom over its last step, above its share of {share} meV/atom, at its limit of {limit} rungs; rungs run, with steps in meV/atom: {}",
                    last.map_or_else(|| "an unmeasured amount".to_string(), |s| format!("{s:.4}")),
                    sequence.join(" → ")
                ),
            });
            break;
        }
    }
    record.reached = failure.is_none() && ground.converged;
    Ok(Climb {
        ground,
        record,
        failure,
    })
}

/// The measured terms of a ladder that reached its target, as energies of
/// the cell in Hartree.
#[allow(clippy::cast_precision_loss)] // An atom count.
pub(super) fn terms(record: &PlaneWaveLadder) -> Vec<ErrorTerm> {
    let hartree = |mev_per_atom: f64| mev_per_atom * record.atoms as f64 / mev_per_hartree();
    let last = |axis: PlaneWaveLadderAxis| {
        record
            .rungs
            .iter()
            .rposition(|r| r.axis == axis)
            .map(|index| (&record.rungs[index - 1], &record.rungs[index]))
    };
    let mut out = Vec::new();
    if let (Some(step), Some((from, to))) = (
        record.cutoff_step_mev_per_atom,
        last(PlaneWaveLadderAxis::Cutoff),
    ) {
        out.push(measured_term(
            TermKind::PlaneWaveCutoff,
            hartree(step),
            format!(
                "measured: the free energy changed by {step:.6} meV/atom between the cutoff rungs {} Ha and {} Ha at mesh {}×{}×{}; a difference of two runs, not a bound on the last rung's distance from convergence",
                from.cutoff_ha, to.cutoff_ha, to.divisions[0], to.divisions[1], to.divisions[2]
            ),
        ));
    }
    if let (Some(step), Some((from, to))) = (
        record.kmesh_step_mev_per_atom,
        last(PlaneWaveLadderAxis::Kmesh),
    ) {
        out.push(measured_term(
            TermKind::KPoint,
            hartree(step),
            format!(
                "measured: the free energy changed by {step:.6} meV/atom between the meshes {}×{}×{} and {}×{}×{} at {} Ha; a difference of two runs, not a bound on the last rung's distance from convergence",
                from.divisions[0],
                from.divisions[1],
                from.divisions[2],
                to.divisions[0],
                to.divisions[1],
                to.divisions[2],
                to.cutoff_ha
            ),
        ));
    }
    out
}
