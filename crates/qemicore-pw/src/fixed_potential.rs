//! Ground states at a fixed electron chemical potential: the grand-canonical
//! outer loop of an electrode in a continuum electrolyte.
//!
//! # What is fixed
//!
//! The Fermi level measured from the electrostatic potential of the bulk
//! electrolyte, `μ = ε_F − V_solvent`, where `V_solvent` is the mean electron
//! potential energy over the grid points that are bulk solvent
//! ([`crate::solvation::Report::solvent_potential`]). With a linearised
//! Poisson–Boltzmann electrolyte that potential goes to zero away from the
//! solute and is a meaningful reference; in a plain dielectric it is not
//! (the constant of a periodic potential is a convention), which is why an
//! electrolyte is required.
//!
//! # The loop
//!
//! The electron count is not changed inside a self-consistent cycle — that is
//! what makes constant-potential cycles fragile — but between cycles, as in
//! the outer loop of Islam, Khezeli, Ringe and Plaisance (2023):
//!
//! `N_{i+1} = N_i − C (μ_i − μ_target)`,
//!
//! with `C` a capacitance in electrons per Hartree, started from
//! [`Target::capacitance`] and replaced by the secant `ΔN/Δμ` of the last two
//! cycles once `μ` has moved by more than [`Target::secant_threshold`]. The
//! paper's threshold is 0.1 eV, against the noise of a Fermi level updated
//! along a geometry relaxation; here every cycle is converged at a fixed
//! geometry and the default is 1 meV, because the capacitance of a small
//! solute in an electrolyte is far from the 1 e/eV start (a sphere of
//! radius `R` in a dielectric has about `ε₀R`, some 8 e/eV at 3 Bohr in
//! water) and a loop whose secant never engages converges only
//! geometrically. A step is capped at [`Target::max_step`] electrons. Each
//! cycle starts from the last one ([`scf::run_from`]), so later cycles are
//! short. The result is the ground state whose `μ` is within
//! [`Target::tolerance`] of the target, its net charge, and the grand
//! potential `Ω = F − N ε_F` (the free energy minus the electrons' share at
//! the Fermi level), the quantity to compare between states at the same
//! potential.
//!
//! # What the potential means
//!
//! The target is an electron chemical potential against the implicit
//! solvent's bulk potential. Turning an electrode potential `U` against the
//! standard hydrogen electrode into it, `μ = −e(U + U_SHE,abs)`, needs the
//! absolute potential of the SHE, and in an implicit solvent that absolute
//! value is a model quantity: the solvent–vacuum potential drop of a
//! continuum is not that of real water. Absolute potentials of zero charge
//! from such models are commonly aligned to one measured electrode, and only
//! relative trends between electrodes are a test of the model. This module
//! takes `μ` as given and makes no such conversion.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_dft::functional::Functional;
use qemicore_pbc::Crystal;

use crate::{
    basis::{invalid, unsupported},
    occupations::Occupations,
    scf::{self, Ground, Settings},
};

/// The target and controls of the outer loop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Target {
    /// Target `μ = ε_F − V_solvent`, in Hartree.
    pub electron_potential: f64,
    /// Largest accepted `|μ − μ_target|`, in Hartree.
    pub tolerance: f64,
    /// Largest number of self-consistent cycles.
    pub max_cycles: u32,
    /// Starting capacitance `dN/dμ`, in electrons per Hartree.
    pub capacitance: f64,
    /// Largest change of the electron count in one step, in electrons.
    pub max_step: f64,
    /// Smallest move of `μ` between two cycles, in Hartree, for which the
    /// secant replaces the capacitance.
    pub secant_threshold: f64,
}

impl Target {
    /// Controls for a target `μ` in Hartree: 1 meV tolerance, twelve
    /// cycles, a starting capacitance of one electron per eV, steps of at
    /// most half an electron, and the secant once `μ` moves by 1 meV.
    #[must_use]
    pub fn new(electron_potential: f64) -> Self {
        let ev = qemicore_common::units::HARTREE_PER_EV;
        Self {
            electron_potential,
            tolerance: 1e-3 * ev,
            max_cycles: 12,
            capacitance: 1.0 / ev,
            max_step: 0.5,
            secant_threshold: 1e-3 * ev,
        }
    }
}

/// One self-consistent cycle of the loop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cycle {
    /// Net cell charge of the solute (ions minus electrons), in elementary charges.
    pub charge: f64,
    /// Fermi level in Hartree, on the cell's own potential scale.
    pub fermi_level: f64,
    /// The bulk-solvent potential it is measured from, in Hartree.
    pub solvent_potential: f64,
    /// `μ = ε_F − V_solvent`, in Hartree.
    pub electron_potential: f64,
    /// Free energy `F` in Hartree.
    pub free_energy: f64,
    /// Grand potential `Ω = F − N ε_F` in Hartree.
    pub grand_potential: f64,
}

/// The ground state at the target potential.
#[derive(Debug, Clone)]
pub struct GrandCanonical {
    /// The last ground state.
    pub ground: Ground,
    /// Every cycle, in order.
    pub cycles: Vec<Cycle>,
    /// Whether the last cycle met the tolerance.
    pub converged: bool,
}

fn cycle(ground: &Ground, charge: f64) -> Result<Cycle> {
    let report = ground.solvation.as_ref().ok_or_else(|| {
        invalid(
            "pw.fixed_potential",
            "the ground state has no continuum solvent",
        )
    })?;
    let solvent_potential = report.solvent_potential.ok_or_else(|| {
        unsupported(
            "a fixed potential in a cell with no bulk solvent",
            "no grid point has a density below the solvent threshold; enlarge the solvent region of the cell",
        )
    })?;
    let fermi_level = ground.fermi_levels[0];
    let free_energy = ground.energies.free;
    Ok(Cycle {
        charge,
        fermi_level,
        solvent_potential,
        electron_potential: fermi_level - solvent_potential,
        free_energy,
        grand_potential: free_energy - ground.electrons * fermi_level,
    })
}

/// The ground state of `crystal` whose Fermi level, measured from the bulk
/// electrolyte, is `target.electron_potential`, starting from the net charge
/// in `settings`.
///
/// # Errors
/// Refuses settings without a continuum electrolyte, fixed occupations and a
/// spin-polarised run, a target or controls that are not finite and
/// positive, and a cell without bulk solvent; propagates the errors of
/// [`scf::run`]. A self-consistent cycle that does not converge stops the
/// loop with that error rather than steering on an unconverged Fermi level.
pub fn run(
    ctx: &Ctx,
    crystal: &Crystal,
    functional: &dyn Functional,
    settings: &Settings,
    target: &Target,
) -> Result<GrandCanonical> {
    let Some(model) = &settings.solvation else {
        return Err(invalid(
            "pw.fixed_potential",
            "a fixed potential needs a continuum solvent (settings.solvation)",
        ));
    };
    if model.electrolyte.is_none() {
        return Err(unsupported(
            "a fixed potential without an electrolyte",
            "the electrolyte supplies both the countercharge of the charged cell and the bulk potential the Fermi level is measured from; add one to the solvation model",
        ));
    }
    if matches!(settings.occupations, Occupations::Fixed) {
        return Err(unsupported(
            "a fixed potential with fixed occupations",
            "the electron count must vary continuously with the Fermi level; use a smearing",
        ));
    }
    if !matches!(settings.spin, scf::Spin::Unpolarised) {
        return Err(unsupported(
            "a fixed potential for a spin-polarised state",
            "one Fermi level is steered; run unpolarised",
        ));
    }
    let positive = |x: f64| x > 0.0 && x.is_finite();
    if !target.electron_potential.is_finite()
        || !positive(target.tolerance)
        || !positive(target.capacitance)
        || !positive(target.max_step)
        || target.secant_threshold.is_nan()
        || target.secant_threshold < 0.0
        || target.max_cycles == 0
    {
        return Err(invalid(
            "pw.fixed_potential",
            "need a finite target, positive tolerance, capacitance and step, a nonnegative secant threshold and at least one cycle",
        ));
    }
    let mut settings = *settings;
    let mut cycles: Vec<Cycle> = Vec::new();
    let mut capacitance = target.capacitance;
    let mut ground: Option<Ground> = None;
    loop {
        ctx.check_cancelled()?;
        let next = match &ground {
            Some(previous) => scf::run_from(ctx, crystal, functional, &settings, previous)?,
            None => scf::run(ctx, crystal, functional, &settings)?,
        };
        if !next.converged {
            return Err(qemicore_common::QError::ScfNoConvergence {
                iterations: u32::try_from(next.history.len()).unwrap_or(u32::MAX),
                residual: next.history.last().map_or(f64::NAN, |h| h.density_residual),
                threshold: settings.density_tolerance,
                stage: format!("pw/fixed_potential/cycle {}", cycles.len() + 1),
            });
        }
        let current = cycle(&next, settings.charge)?;
        cycles.push(current);
        let mismatch = current.electron_potential - target.electron_potential;
        let done = mismatch.abs() <= target.tolerance;
        if done || cycles.len() >= target.max_cycles as usize {
            return Ok(GrandCanonical {
                ground: next,
                cycles,
                converged: done,
            });
        }
        if let [.., before, last] = cycles.as_slice() {
            let moved = last.electron_potential - before.electron_potential;
            // N = Z − Q, so dN/dμ = −dQ/dμ.
            let secant = -(last.charge - before.charge) / moved;
            if moved.abs() > target.secant_threshold && secant > 0.0 && secant.is_finite() {
                capacitance = secant;
            }
        }
        // μ too high: remove electrons, i.e. raise the charge.
        let step = (capacitance * mismatch).clamp(-target.max_step, target.max_step);
        settings.charge += step;
        ground = Some(next);
    }
}
