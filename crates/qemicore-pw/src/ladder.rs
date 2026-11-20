//! The measured `(cutoff, k-mesh)` convergence ladder.
//!
//! A sequence of self-consistent runs on one structure, each at its own
//! kinetic cutoff and Monkhorst–Pack mesh, reported as energy differences in
//! meV per atom: between consecutive rungs, and of every rung from the last.
//! Nothing is extrapolated and no error is inferred beyond what was run — the
//! last rung's own distance from convergence is unknown, and a ladder that has
//! not stopped changing says so through its last step. The compared quantity
//! is the free energy (equal to the total energy for fixed occupations).
//! A rung that does not reach self-consistency is an error.
//!
//! Every rung after the first starts from the converged state of the rung
//! before it ([`scf::run_from`]): its density carried onto the new grid, and
//! its wavefunctions where the mesh is unchanged. That saves cycles and
//! changes each rung's energy only within the self-consistency tolerances of
//! `base` — which is therefore the resolution of the reported differences,
//! and the reason they are not bit-for-bit those of independent cold runs.

use qemicore_common::{
    Result,
    ctx::Ctx,
    units::{Energy, HARTREE_PER_EV},
};
use qemicore_dft::functional::Functional;
use qemicore_pbc::Crystal;

use crate::{
    basis::invalid,
    scf::{self, Settings},
};

/// One rung of the ladder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rung {
    /// Kinetic cutoff in Hartree.
    pub cutoff: f64,
    /// Monkhorst–Pack divisions.
    pub divisions: [u32; 3],
    /// Number of k points after the reduction `base` asks for.
    pub kpoints: usize,
    /// Largest plane-wave count over the k points.
    pub plane_waves: usize,
    /// Internal energy in Hartree.
    pub total: f64,
    /// Free energy in Hartree, the compared quantity.
    pub free: f64,
    /// Self-consistency cycles used.
    pub cycles: usize,
    /// Whether the rung started from the state of the rung before it.
    pub warm: bool,
}

/// The ladder and its differences.
#[derive(Debug, Clone, PartialEq)]
pub struct Ladder {
    /// Rungs in the order supplied.
    pub rungs: Vec<Rung>,
    /// `(F_i − F_{i−1})/N_atoms` in meV, one per rung after the first.
    pub steps_mev_per_atom: Vec<f64>,
    /// `(F_i − F_last)/N_atoms` in meV for every rung (zero for the last).
    pub from_last_mev_per_atom: Vec<f64>,
    /// Number of atoms in the cell.
    pub atoms: usize,
}

/// meV per Hartree.
#[must_use]
pub fn mev_per_hartree() -> f64 {
    1000.0 / HARTREE_PER_EV
}

/// Run every rung `(cutoff, divisions)` with the remaining settings of `base`.
///
/// # Errors
/// Refuses fewer than two rungs and a rung that does not converge; otherwise
/// as [`scf::run`].
pub fn run(
    ctx: &Ctx,
    crystal: &Crystal,
    functional: &dyn Functional,
    base: &Settings,
    rungs: &[(Energy, [u32; 3])],
) -> Result<Ladder> {
    if rungs.len() < 2 {
        return Err(invalid("pw.ladder", "a ladder needs at least two rungs"));
    }
    let atoms = crystal.sites().len();
    let mut out = Vec::with_capacity(rungs.len());
    let mut previous: Option<scf::Ground> = None;
    for &(cutoff, divisions) in rungs {
        ctx.check_cancelled()?;
        let mut settings = *base;
        settings.cutoff = cutoff;
        settings.kmesh.divisions = divisions;
        let ground = match &previous {
            Some(earlier) => scf::run_from(ctx, crystal, functional, &settings, earlier)?,
            None => scf::run(ctx, crystal, functional, &settings)?,
        };
        if !ground.converged {
            return Err(invalid(
                "pw.ladder",
                format!(
                    "the rung at {} Ha, mesh {divisions:?} did not reach self-consistency in {} cycles",
                    cutoff.as_hartree(),
                    ground.history.len()
                ),
            ));
        }
        out.push(Rung {
            cutoff: cutoff.as_hartree(),
            divisions,
            kpoints: ground.kpoints.len(),
            plane_waves: (0..ground.kpoints.len())
                .map(|k| ground.block(k).sphere().len())
                .max()
                .unwrap_or(0),
            total: ground.energies.total,
            free: ground.energies.free,
            cycles: ground.history.len(),
            warm: previous.is_some(),
        });
        previous = Some(ground);
    }
    let scale = mev_per_hartree() / atoms as f64;
    let last = out[out.len() - 1].free;
    Ok(Ladder {
        steps_mev_per_atom: out
            .windows(2)
            .map(|w| (w[1].free - w[0].free) * scale)
            .collect(),
        from_last_mev_per_atom: out.iter().map(|r| (r.free - last) * scale).collect(),
        rungs: out,
        atoms,
    })
}
