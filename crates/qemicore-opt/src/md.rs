//! Born–Oppenheimer molecular dynamics, as a tool for sampling.
//!
//! Ab-initio molecular dynamics as a product is among the things Qemicore
//! does not build, and the reason is this: AIMD
//! is a force in a loop, run `10³`–`10⁶` times, and nothing about the loop is a
//! quantum target. What the platform does need is **configurations**: thermal
//! snapshots of a molecule or a cell to train a learned rung on, to seed
//! conformer and thermal averages, and to give the AI layer labelled
//! energies and forces that come from the engine's own surface. This module is
//! that tool and nothing more — an integrator, three ensembles, a trajectory at
//! a stride, and a decorrelated sample with diagnostics that say how far to
//! trust it.
//!
//! # It takes a gradient source, as the optimizers do
//!
//! [`run`] is given a [`GradientSource`] — any
//! `Fn(&Ctx, &Molecule) -> Result<Evaluation>` — and knows nothing about the
//! method behind it. The structure handed to the source carries the input's
//! atoms, charge and multiplicity at the current positions; everything that
//! depends on the geometry (basis, grid, the SCF itself) is the source's to
//! rebuild, exactly the contract of [`crate::rfo::run`]. The one thing an MD
//! source must return that an optimizer's does not is
//! [`Evaluation::gradient_error`]: an estimate of how wrong its forces are, see
//! *Unconverged forces* below.
//!
//! # Units
//!
//! Positions in bohr, energies in hartree, gradients in hartree per bohr,
//! masses in electron masses internally (supplied in unified atomic mass
//! units, converted by [`ELECTRON_MASSES_PER_U`]), velocities in bohr per
//! atomic unit of time. Time steps and reported times are in femtoseconds,
//! converted by [`FS_PER_ATOMIC_TIME`]; temperatures in kelvin with
//! [`BOLTZMANN_HARTREE_PER_KELVIN`].
//!
//! Masses are the most-abundant-isotope table of [`qemicore_mol::element`]
//! unless [`Settings::masses_u`] gives one per atom (for an isotopologue).
//! Hydrogen mass repartitioning is not offered: it changes the dynamics to buy
//! a longer step, and a sampler whose time step is the cost driver is the
//! wrong place to trade physical masses for it silently.
//!
//! # The integrator and the ensembles
//!
//! - [`Thermostat::Nve`]: velocity Verlet (Swope, Andersen, Berens and Wilson
//!   1982). Symplectic and time reversible, so the energy does not drift with
//!   exact forces; it fluctuates by `O(Δt²)`, which is what the tests measure.
//! - [`Thermostat::Langevin`]: the BAOAB splitting of Leimkuhler and Matthews
//!   (2013, Appendix): half kick, half drift, an exact Ornstein–Uhlenbeck
//!   solve `v ← c₁v + √(kT(1−c₁²)/m) R` with `c₁ = e^{−γΔt}`, half drift,
//!   force, half kick. One force per step, and the configurational sampling
//!   error is second order in `Δt` (effectively fourth at large friction).
//! - [`Thermostat::Bussi`]: the stochastic velocity rescaling of Bussi,
//!   Donadio and Parrinello (2007), applied once per step after the Verlet
//!   step with the exact finite-step factor of their Eq. (A7).
//!
//! For the two thermostats the energy they inject is accumulated, so
//! `U + K − (heat)` is a conserved quantity (Bussi's "effective energy") and
//! its drift is the integration diagnostic in every ensemble.
//!
//! # Degrees of freedom and rigid motion
//!
//! [`Invariance`] says which motions the surface is flat along. An isolated
//! molecule loses its centre-of-mass momentum and its angular momentum from
//! the initial velocities (rank discovered by [`crate::project::RigidModes`]:
//! six, five when linear), a periodic cell its centre-of-mass momentum only,
//! and a structure in an external field nothing. The temperature divides by
//! what is left. Langevin dynamics thermalizes every Cartesian direction
//! independently, so it neither projects nor subtracts: its temperature is
//! over `3N`. Initial velocities are Maxwell–Boltzmann at the target
//! temperature and are then rescaled so the first instantaneous temperature is
//! exactly the target.
//!
//! # Unconverged forces
//!
//! A force from an SCF that stopped short is not the gradient of the energy it
//! is reported with, and the work it does is not conserved: the error grows
//! linearly in simulated time, unlike the bounded `O(Δt²)` error of the
//! integrator. If a source's force components are wrong by up to `ε_F`, the
//! energy it can silently inject in one step is bounded by
//! `√3 ε_F Σ_a |v_a| Δt`. Before the first step that bound is evaluated over
//! the whole run at thermal speeds `√(3kT/m_a)` (or the given speeds at zero
//! temperature) and the run is **refused** when it exceeds
//! [`Settings::max_force_drift`] per atom; during the run it is accumulated
//! from the actual speeds and reported, with a warning when it crosses the
//! same line. The estimate `ε_F` is the source's own; a source that claims
//! zero for an iterative method is believed.
//!
//! # Periodic cells
//!
//! With a [`Lattice`], positions are wrapped into the cell after every drift,
//! so the source always sees them in `[0, 1)` fractional coordinates; the
//! integrator is otherwise cell agnostic. The cell is fixed — there is no
//! barostat — and [`Lattice::minimum_image`] is offered for sources and
//! analyses that need pair vectors.
//!
//! # Sampling
//!
//! [`samples()`] discards an equilibration prefix, estimates the statistical
//! inefficiency of the potential energy by blocking (Flyvbjerg and Petersen
//! 1989) and returns frames that far apart, with their energies and
//! gradients: decorrelated labelled configurations.
//!
//! # Determinism
//!
//! The integrator is serial and every random draw comes from one
//! [`qemicore_sim::rng::SplitMix64`] stream seeded by [`Settings::seed`] (or
//! the context's seed), drawn in a fixed atom/axis order through a Box–Muller
//! transform. A run is therefore bitwise identical for identical seeds at any
//! thread count, provided its gradient source is.
//!
//! # What is not here
//!
//! - **No product surface.** No restart files, no trajectory formats, no
//!   on-the-fly analysis beyond the diagnostics; the trajectory is data for a
//!   caller.
//! - **No barostat, no variable cell, no constraints** (SHAKE/RATTLE), no
//!   multiple time stepping, no hydrogen mass repartitioning.
//! - **No Nosé–Hoover chains.** Bussi rescaling covers the deterministic-like
//!   regime and is ergodic where a single Nosé–Hoover thermostat is not.
//! - **No path integrals or nuclear quantum effects**; nuclei are classical.
//!   The quantum treatment of nuclear motion lives in `qir::nuclear`.
//! - **No extended-Lagrangian or Car–Parrinello propagation of the electrons.**
//!   Every step is a full Born–Oppenheimer evaluation; an SCF guess carried
//!   from the previous step is the source's business.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::ErrorTerm;
use qemicore_common::units::{
    BOLTZMANN_HARTREE_PER_KELVIN, ELECTRON_MASSES_PER_U, FS_PER_ATOMIC_TIME,
};
use qemicore_common::{QError, Result};
use qemicore_mol::{Molecule, Point};
use qemicore_tensor::workspace::Reservation;

pub mod constraints;
mod diagnostics;
pub mod infrared;
mod lattice;
pub mod samples;
mod thermostat;
mod velocities;

#[cfg(test)]
mod tests;

pub use diagnostics::Diagnostics;
pub use lattice::Lattice;
pub use samples::{Blocking, SampleSettings, Samples, blocking, samples};

use thermostat::Normal;

/// Default time step, in femtoseconds.
///
/// Half a femtosecond resolves an X–H stretch (period near 9 fs) with about
/// eighteen steps per period, enough for velocity Verlet to conserve energy
/// well at hydrogen masses.
pub const DT_FS: f64 = 0.5;

/// Largest accepted time step, in femtoseconds. Past this even heavy-atom
/// vibrations are not resolved.
pub const MAX_DT_FS: f64 = 10.0;

/// Default number of steps between stored frames.
pub const STRIDE: usize = 10;

/// Step ceiling.
pub const MAX_STEPS: usize = 10_000_000;

/// Highest accepted temperature, in kelvin.
pub const MAX_TEMPERATURE_K: f64 = 1.0e5;

/// Default bound on the energy unconverged forces may inject over a run, in
/// hartree per atom.
pub const FORCE_DRIFT_PER_ATOM: f64 = 1e-4;

/// Default conserved-quantity excursion at which the run is stopped as
/// unstable, in hartree per atom.
pub const ENERGY_ERROR_PER_ATOM: f64 = 1e-2;

/// Default Langevin friction, in inverse femtoseconds.
pub const FRICTION_PER_FS: f64 = 0.01;

/// Default Bussi relaxation time, in femtoseconds.
pub const BUSSI_TIME_CONSTANT_FS: f64 = 100.0;

/// The ensemble a run samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Thermostat {
    /// Plain velocity Verlet: constant energy.
    Nve,
    /// BAOAB Langevin dynamics with friction `γ`, in inverse femtoseconds.
    Langevin {
        /// Friction coefficient `γ`, fs⁻¹.
        friction_per_fs: f64,
    },
    /// Bussi–Donadio–Parrinello stochastic velocity rescaling.
    Bussi {
        /// Relaxation time `τ`, fs.
        time_constant_fs: f64,
    },
}

impl Thermostat {
    /// Langevin at the default friction.
    #[must_use]
    pub fn langevin() -> Self {
        Self::Langevin {
            friction_per_fs: FRICTION_PER_FS,
        }
    }

    /// Bussi rescaling at the default relaxation time.
    #[must_use]
    pub fn bussi() -> Self {
        Self::Bussi {
            time_constant_fs: BUSSI_TIME_CONSTANT_FS,
        }
    }
}

/// Which rigid motions the surface is flat along.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Invariance {
    /// A free molecule: translations and rotations.
    Isolated,
    /// A periodic cell: translations only.
    Periodic,
    /// An external potential: nothing is removed.
    External,
}

/// Run controls.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Number of steps after the initial evaluation.
    pub steps: usize,
    /// Time step, fs.
    pub dt_fs: f64,
    /// Ensemble.
    pub thermostat: Thermostat,
    /// Initial Maxwell–Boltzmann and thermostat temperature, K. Zero starts
    /// from rest (NVE only).
    pub temperature_k: f64,
    /// Random stream seed; absent takes [`Ctx::seed`].
    pub seed: Option<u64>,
    /// Steps between stored frames. Frame 0 is always stored.
    pub stride: usize,
    /// Rigid motions to remove; absent is [`Invariance::Periodic`] with a cell
    /// and [`Invariance::Isolated`] without.
    pub invariance: Option<Invariance>,
    /// Explicit masses in u, one per atom; absent uses the isotope table.
    pub masses_u: Option<Vec<f64>>,
    /// Pairs of atoms (indices in input order) whose distance is held at its
    /// starting value ([`constraints`]); empty holds nothing. Not with the
    /// Langevin thermostat or a periodic cell. Given velocities are projected
    /// onto the constraints, and each pair removes one degree of freedom.
    pub constraints: Vec<[usize; 2]>,
    /// Bound on energy unconverged forces may inject, hartree per atom.
    pub max_force_drift: f64,
    /// Conserved-quantity excursion that stops the run, hartree per atom.
    pub max_energy_error: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            steps: 100,
            dt_fs: DT_FS,
            thermostat: Thermostat::Nve,
            temperature_k: 300.0,
            seed: None,
            stride: STRIDE,
            invariance: None,
            masses_u: None,
            constraints: Vec::new(),
            max_force_drift: FORCE_DRIFT_PER_ATOM,
            max_energy_error: ENERGY_ERROR_PER_ATOM,
        }
    }
}

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: format!("md.{field}"),
        message: message.into(),
    }
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

impl Settings {
    /// Reject settings that cannot describe a run.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] naming the field.
    pub fn validate(&self) -> Result<()> {
        if self.steps == 0 || self.steps > MAX_STEPS {
            return Err(invalid("steps", format!("must be in 1..={MAX_STEPS}")));
        }
        if !positive(self.dt_fs) || self.dt_fs > MAX_DT_FS {
            return Err(invalid(
                "dt_fs",
                format!("must be finite, positive and at most {MAX_DT_FS} fs"),
            ));
        }
        if self.stride == 0 {
            return Err(invalid("stride", "must be at least 1"));
        }
        if !self.temperature_k.is_finite()
            || !(0.0..=MAX_TEMPERATURE_K).contains(&self.temperature_k)
        {
            return Err(invalid(
                "temperature_k",
                format!("must be finite and in 0..={MAX_TEMPERATURE_K} K"),
            ));
        }
        match self.thermostat {
            Thermostat::Nve => {}
            Thermostat::Langevin { friction_per_fs } => {
                if !positive(friction_per_fs) {
                    return Err(invalid(
                        "thermostat.friction_per_fs",
                        "must be finite and positive",
                    ));
                }
            }
            Thermostat::Bussi { time_constant_fs } => {
                if !positive(time_constant_fs) {
                    return Err(invalid(
                        "thermostat.time_constant_fs",
                        "must be finite and positive",
                    ));
                }
            }
        }
        if self.thermostat != Thermostat::Nve && self.temperature_k <= 0.0 {
            return Err(invalid(
                "temperature_k",
                "a thermostat needs a positive target temperature",
            ));
        }
        if !self.constraints.is_empty() && matches!(self.thermostat, Thermostat::Langevin { .. }) {
            return Err(invalid(
                "constraints",
                "bond constraints are not offered with the Langevin thermostat, whose noise \
                 would have to be constrained too; use nve or bussi",
            ));
        }
        if !positive(self.max_force_drift) {
            return Err(invalid("max_force_drift", "must be finite and positive"));
        }
        if !positive(self.max_energy_error) {
            return Err(invalid("max_energy_error", "must be finite and positive"));
        }
        Ok(())
    }
}

/// What a gradient source returns for one structure.
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluation {
    /// Potential energy, hartree.
    pub energy: f64,
    /// `dE/dR` per atom in input order, hartree per bohr.
    pub gradient: Vec<[f64; 3]>,
    /// Estimated largest error of any gradient component, hartree per bohr.
    /// Zero for an analytic surface; for an SCF, of the order of its
    /// convergence threshold on the orbital gradient.
    pub gradient_error: f64,
}

impl Evaluation {
    /// An evaluation whose gradient is exact for its energy.
    #[must_use]
    pub fn exact(energy: f64, gradient: Vec<[f64; 3]>) -> Self {
        Self {
            energy,
            gradient,
            gradient_error: 0.0,
        }
    }
}

/// Positions in, energy and gradient out.
///
/// Implemented for every `Fn(&Ctx, &Molecule) -> Result<Evaluation>`.
pub trait GradientSource {
    /// Evaluate the surface at `structure`.
    ///
    /// # Errors
    /// Whatever the underlying method raises.
    fn evaluate(&self, ctx: &Ctx, structure: &Molecule) -> Result<Evaluation>;
}

impl<F> GradientSource for F
where
    F: Fn(&Ctx, &Molecule) -> Result<Evaluation>,
{
    fn evaluate(&self, ctx: &Ctx, structure: &Molecule) -> Result<Evaluation> {
        self(ctx, structure)
    }
}

/// One stored snapshot.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    /// Step index; 0 is the starting structure.
    pub step: usize,
    /// Simulated time, fs.
    pub time_fs: f64,
    /// Positions, bohr (wrapped into the cell when there is one).
    pub positions: Vec<[f64; 3]>,
    /// Gradient at these positions, hartree per bohr.
    pub gradient: Vec<[f64; 3]>,
    /// Potential energy, hartree.
    pub potential: f64,
    /// Kinetic energy, hartree.
    pub kinetic: f64,
    /// Instantaneous temperature, K.
    pub temperature_k: f64,
    /// `U + K − heat`, hartree.
    pub conserved: f64,
}

/// Per-step scalars, kept for every step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Record {
    /// Potential energy, hartree.
    pub potential: f64,
    /// Kinetic energy, hartree.
    pub kinetic: f64,
    /// `U + K − heat`, hartree.
    pub conserved: f64,
    /// Instantaneous temperature, K.
    pub temperature_k: f64,
}

/// A finished run.
#[derive(Debug, Clone)]
pub struct Trajectory {
    /// Frames at the stride, starting with step 0.
    pub frames: Vec<Frame>,
    /// One record per step, `steps + 1` in all.
    pub records: Vec<Record>,
    /// Positions after the last step, bohr.
    pub final_positions: Vec<[f64; 3]>,
    /// Velocities after the last step, bohr per atomic time unit; pass to
    /// [`run_from`] to continue.
    pub final_velocities: Vec<[f64; 3]>,
    /// Masses used, u.
    pub masses_u: Vec<f64>,
    /// Degrees of freedom the temperature divides by.
    pub degrees_of_freedom: usize,
    /// Rigid motions treated as invariant.
    pub invariance: Invariance,
    /// Seed of the random stream.
    pub seed: u64,
    /// Time step, fs.
    pub dt_fs: f64,
    /// Steps between frames.
    pub stride: usize,
    /// Ensemble.
    pub thermostat: Thermostat,
    /// Target temperature, K.
    pub temperature_k: f64,
    /// Gradient evaluations made, `steps + 1`.
    pub evaluations: usize,
    /// Integration and sampling diagnostics.
    pub diagnostics: Diagnostics,
    /// Conditions the caller should read before using the frames.
    pub warnings: Vec<String>,
}

impl Trajectory {
    /// The diagnostics as error terms on the mean potential energy.
    #[must_use]
    pub fn terms(&self) -> &[ErrorTerm] {
        &self.diagnostics.terms
    }
}

/// Run from Maxwell–Boltzmann velocities at the target temperature.
///
/// # Errors
/// [`QError::InvalidInput`] for invalid settings or masses, a structure with
/// no degrees of freedom left, rigid rotation removal in a cell, a gradient of
/// the wrong length, or a force error estimate too large for the run;
/// [`QError::Numeric`] for a non-finite energy, gradient or error estimate, or
/// a conserved quantity that leaves [`Settings::max_energy_error`];
/// [`QError::Cancelled`] between steps; the source's own failures.
pub fn run<S>(
    ctx: &Ctx,
    structure: &Molecule,
    cell: Option<&Lattice>,
    settings: &Settings,
    source: &S,
) -> Result<Trajectory>
where
    S: GradientSource + ?Sized,
{
    run_from(ctx, structure, None, cell, settings, source)
}

/// Run from given velocities (bohr per atomic time unit), or from
/// Maxwell–Boltzmann ones when `velocities` is absent.
///
/// Given velocities are used unchanged: a continuation must not be
/// re-projected or rescaled. With [`Settings::constraints`] they are
/// projected onto the constraints, which leaves the velocities of a
/// constrained run's own end unchanged.
///
/// # Errors
/// As [`run`], plus [`QError::InvalidInput`] for velocities of the wrong
/// length or non-finite components.
pub fn run_from<S>(
    ctx: &Ctx,
    structure: &Molecule,
    velocities: Option<&[[f64; 3]]>,
    cell: Option<&Lattice>,
    settings: &Settings,
    source: &S,
) -> Result<Trajectory>
where
    S: GradientSource + ?Sized,
{
    ctx.check_cancelled()?;
    settings.validate()?;
    structure.validate()?;
    let system = System::resolve(structure, cell, settings)?;
    let _workspace = Reservation::new(ctx, workspace_bytes(structure.atoms.len(), settings)?)?;
    let stage = ctx.stage("md");
    let ctx = &*stage;
    let mut dynamics = Dynamics::start(ctx, structure, velocities, cell, settings, system, source)?;
    for step in 1..=settings.steps {
        dynamics.advance(ctx, source, step)?;
    }
    Ok(dynamics.finish())
}

/// Masses, invariance and degrees of freedom of one run.
struct System {
    masses_u: Vec<f64>,
    /// Electron masses.
    masses: Vec<f64>,
    invariance: Invariance,
    dof: usize,
    bonds: Option<constraints::Bonds>,
}

impl System {
    fn resolve(structure: &Molecule, cell: Option<&Lattice>, settings: &Settings) -> Result<Self> {
        let atoms = structure.atoms.len();
        let masses_u = qemicore_mol::molecule::masses_u(structure, settings.masses_u.as_deref())?;
        let masses: Vec<f64> = masses_u.iter().map(|m| m * ELECTRON_MASSES_PER_U).collect();
        let invariance = settings.invariance.unwrap_or(if cell.is_some() {
            Invariance::Periodic
        } else {
            Invariance::Isolated
        });
        if cell.is_some() && invariance == Invariance::Isolated {
            return Err(invalid(
                "invariance",
                "a periodic cell is not rotationally invariant; use Periodic or External",
            ));
        }
        let removed = if matches!(settings.thermostat, Thermostat::Langevin { .. }) {
            0
        } else {
            velocities::removed_modes(invariance, structure, &masses)
        };
        let bonds = if settings.constraints.is_empty() {
            None
        } else {
            if cell.is_some() {
                return Err(invalid(
                    "constraints",
                    "bond constraints are not offered in a periodic cell",
                ));
            }
            Some(constraints::Bonds::new(structure, &settings.constraints)?)
        };
        let held = bonds.as_ref().map_or(0, constraints::Bonds::count);
        let dof = (3 * atoms).saturating_sub(removed + held);
        if dof == 0 {
            return Err(invalid(
                "invariance",
                "no degrees of freedom remain after removing rigid motion",
            ));
        }
        Ok(Self {
            masses_u,
            masses,
            invariance,
            dof,
            bonds,
        })
    }

    fn temperature(&self, kinetic: f64) -> f64 {
        2.0 * kinetic / (self.dof as f64 * BOLTZMANN_HARTREE_PER_KELVIN)
    }
}

/// The state carried from step to step.
struct Dynamics<'a> {
    settings: &'a Settings,
    cell: Option<&'a Lattice>,
    system: System,
    seed: u64,
    normal: Normal,
    /// Time step, atomic units.
    dt: f64,
    current: Molecule,
    v: Vec<[f64; 3]>,
    evaluation: Evaluation,
    ou: Option<thermostat::Ou>,
    bussi: Option<thermostat::Bussi>,
    /// Kinetic energy the thermostat has put in, hartree.
    heat: f64,
    force_work: f64,
    max_gradient_error: f64,
    /// Force-work bound, hartree.
    tolerance: f64,
    initial: f64,
    records: Vec<Record>,
    frames: Vec<Frame>,
    warnings: Vec<String>,
}

impl<'a> Dynamics<'a> {
    /// Velocities, the first evaluation and the force-error admission.
    fn start<S>(
        ctx: &Ctx,
        structure: &Molecule,
        velocities: Option<&[[f64; 3]]>,
        cell: Option<&'a Lattice>,
        settings: &'a Settings,
        system: System,
        source: &S,
    ) -> Result<Self>
    where
        S: GradientSource + ?Sized,
    {
        let atoms = structure.atoms.len();
        let seed = settings.seed.unwrap_or_else(|| ctx.seed());
        let mut normal = Normal::new(seed);
        let kt = BOLTZMANN_HARTREE_PER_KELVIN * settings.temperature_k;
        let dt = settings.dt_fs / FS_PER_ATOMIC_TIME;
        let mut current = structure.clone();
        if let Some(lattice) = cell {
            wrap(&mut current, lattice);
        }
        let v = initial_velocities(velocities, &current, settings, &system, &mut normal, dt)?;

        let evaluation = evaluate(ctx, source, &current, atoms, 0)?;
        let tolerance = settings.max_force_drift * atoms as f64;
        let predicted = predicted_force_work(
            settings,
            &system.masses,
            &v,
            kt,
            dt,
            evaluation.gradient_error,
        );
        if predicted > tolerance {
            return Err(invalid(
                "force_error",
                format!(
                    "forces uncertain by {:.3e} Eh/bohr could inject up to {predicted:.3e} Eh \
                     over {} steps of {} fs, above the allowed {tolerance:.3e} Eh; converge the \
                     SCF more tightly or shorten the run",
                    evaluation.gradient_error, settings.steps, settings.dt_fs
                ),
            ));
        }

        let ou = match settings.thermostat {
            Thermostat::Langevin { friction_per_fs } => Some(thermostat::Ou::new(
                (-friction_per_fs * settings.dt_fs).exp(),
                kt,
                &system.masses,
            )),
            _ => None,
        };
        let bussi = match settings.thermostat {
            Thermostat::Bussi { time_constant_fs } => Some(thermostat::Bussi::new(
                settings.dt_fs / time_constant_fs,
                kt,
                system.dof,
            )),
            _ => None,
        };

        let kinetic = velocities::kinetic(&system.masses, &v);
        let initial = evaluation.energy + kinetic;
        let record = Record {
            potential: evaluation.energy,
            kinetic,
            conserved: initial,
            temperature_k: system.temperature(kinetic),
        };
        let mut records = Vec::with_capacity(settings.steps + 1);
        let mut frames = Vec::with_capacity(settings.steps / settings.stride + 1);
        records.push(record);
        frames.push(frame(0, 0.0, &current, &evaluation, record));
        Ok(Self {
            settings,
            cell,
            seed,
            normal,
            dt,
            current,
            v,
            ou,
            bussi,
            heat: 0.0,
            force_work: 0.0,
            max_gradient_error: evaluation.gradient_error,
            evaluation,
            tolerance,
            initial,
            records,
            frames,
            warnings: Vec::new(),
            system,
        })
    }

    /// One step: B A (O A) force B, then the Bussi rescaling.
    fn advance<S>(&mut self, ctx: &Ctx, source: &S, step: usize) -> Result<()>
    where
        S: GradientSource + ?Sized,
    {
        ctx.check_cancelled()?;
        let masses = &self.system.masses;
        let dt = self.dt;
        kick(&mut self.v, &self.evaluation.gradient, masses, 0.5 * dt);
        if let Some(ou) = &self.ou {
            drift(&mut self.current, &self.v, 0.5 * dt);
            let before = velocities::kinetic(masses, &self.v);
            ou.apply(&mut self.v, &mut self.normal);
            self.heat += velocities::kinetic(masses, &self.v) - before;
            drift(&mut self.current, &self.v, 0.5 * dt);
        } else if let Some(bonds) = &self.system.bonds {
            let before = self.current.clone();
            drift(&mut self.current, &self.v, dt);
            bonds.positions(&mut self.current, &before, &mut self.v, masses, dt)?;
        } else {
            drift(&mut self.current, &self.v, dt);
        }
        if let Some(lattice) = self.cell {
            wrap(&mut self.current, lattice);
        }
        self.evaluation = evaluate(ctx, source, &self.current, masses.len(), step)?;
        self.max_gradient_error = self.max_gradient_error.max(self.evaluation.gradient_error);
        kick(&mut self.v, &self.evaluation.gradient, masses, 0.5 * dt);
        if let Some(bonds) = &self.system.bonds {
            bonds.velocities(&self.current, &mut self.v, masses, dt)?;
        }
        if let Some(bussi) = &self.bussi {
            let before = velocities::kinetic(masses, &self.v);
            if !bussi.apply(&mut self.v, before, &mut self.normal) {
                self.warnings.push(format!(
                    "step {step}: zero kinetic energy, the rescaling thermostat skipped a step"
                ));
            }
            self.heat += velocities::kinetic(masses, &self.v) - before;
        }

        let kinetic = velocities::kinetic(masses, &self.v);
        let conserved = self.evaluation.energy + kinetic - self.heat;
        let speeds: f64 = self.v.iter().map(|c| norm(*c)).sum();
        let previous = self.force_work;
        self.force_work += 3.0_f64.sqrt() * self.evaluation.gradient_error * speeds * dt;
        if previous <= self.tolerance && self.force_work > self.tolerance {
            self.warnings.push(format!(
                "step {step}: the force-error work bound {:.3e} Eh exceeds {:.3e} Eh; \
                 energies after this point carry the SCF residual",
                self.force_work, self.tolerance
            ));
        }
        let settings = self.settings;
        if (conserved - self.initial).abs() > settings.max_energy_error * masses.len() as f64 {
            return Err(QError::Numeric {
                operation: "md".into(),
                message: format!(
                    "the conserved energy moved by {:.3e} Eh at step {step}; the time step \
                     {} fs is too long for this surface",
                    conserved - self.initial,
                    settings.dt_fs
                ),
            });
        }
        let record = Record {
            potential: self.evaluation.energy,
            kinetic,
            conserved,
            temperature_k: self.system.temperature(kinetic),
        };
        self.records.push(record);
        if step.is_multiple_of(settings.stride) {
            let time = step as f64 * settings.dt_fs;
            self.frames
                .push(frame(step, time, &self.current, &self.evaluation, record));
            ctx.progress(
                Some(step as u64),
                Some(conserved),
                Some(step as f64 / settings.steps as f64),
            );
        }
        Ok(())
    }

    fn finish(mut self) -> Trajectory {
        let settings = self.settings;
        let diagnostics = diagnostics::summarize(
            &self.records,
            &self.frames,
            settings,
            self.system.dof,
            self.force_work,
            self.max_gradient_error,
            &mut self.warnings,
        );
        Trajectory {
            final_positions: positions(&self.current),
            frames: self.frames,
            records: self.records,
            final_velocities: self.v,
            masses_u: self.system.masses_u,
            degrees_of_freedom: self.system.dof,
            invariance: self.system.invariance,
            seed: self.seed,
            dt_fs: settings.dt_fs,
            stride: settings.stride,
            thermostat: settings.thermostat,
            temperature_k: settings.temperature_k,
            evaluations: settings.steps + 1,
            diagnostics,
            warnings: self.warnings,
        }
    }
}

/// The velocities a run starts from: the given ones, or Maxwell–Boltzmann
/// ones with the declared rigid motion removed, at the target temperature;
/// either way with no component along a held bond.
fn initial_velocities(
    velocities: Option<&[[f64; 3]]>,
    current: &Molecule,
    settings: &Settings,
    system: &System,
    normal: &mut Normal,
    dt: f64,
) -> Result<Vec<[f64; 3]>> {
    let atoms = current.atoms.len();
    let kt = BOLTZMANN_HARTREE_PER_KELVIN * settings.temperature_k;
    let mut v = if let Some(given) = velocities {
        if given.len() != atoms || given.iter().flatten().any(|c| !c.is_finite()) {
            return Err(invalid(
                "velocities",
                "provide one finite velocity per atom in input order",
            ));
        }
        given.to_vec()
    } else {
        let mut drawn = velocities::maxwell_boltzmann(normal, &system.masses, kt);
        if !matches!(settings.thermostat, Thermostat::Langevin { .. }) {
            velocities::project(system.invariance, current, &system.masses, &mut drawn);
        }
        velocities::rescale_to(&mut drawn, &system.masses, kt, system.dof);
        drawn
    };
    if let Some(bonds) = &system.bonds {
        // No velocity along a held bond; drawn velocities are brought
        // back to the target temperature afterwards.
        bonds.velocities(current, &mut v, &system.masses, dt)?;
        if velocities.is_none() {
            velocities::rescale_to(&mut v, &system.masses, kt, system.dof);
        }
    }
    Ok(v)
}

/// Bytes the trajectory will hold, admitted before the first evaluation.
fn workspace_bytes(atoms: usize, settings: &Settings) -> Result<u64> {
    let overflow = || invalid("steps", "the trajectory size overflows");
    let frames = settings.steps / settings.stride + 1;
    let per_frame = atoms
        .checked_mul(2 * 24)
        .and_then(|b| b.checked_add(std::mem::size_of::<Frame>()))
        .ok_or_else(overflow)?;
    let total = frames
        .checked_mul(per_frame)
        .and_then(|b| {
            b.checked_add((settings.steps + 1).checked_mul(std::mem::size_of::<Record>())?)
        })
        .and_then(|b| b.checked_add(atoms.checked_mul(8 * 24)?))
        .ok_or_else(overflow)?;
    u64::try_from(total).map_err(|_| overflow())
}

/// The whole-run force-error work bound before the first step.
fn predicted_force_work(
    settings: &Settings,
    masses: &[f64],
    v: &[[f64; 3]],
    kt: f64,
    dt: f64,
    gradient_error: f64,
) -> f64 {
    let speeds: f64 = if kt > 0.0 {
        masses.iter().map(|m| (3.0 * kt / m).sqrt()).sum()
    } else {
        v.iter().map(|c| norm(*c)).sum()
    };
    3.0_f64.sqrt() * gradient_error * speeds * dt * settings.steps as f64
}

fn evaluate<S>(
    ctx: &Ctx,
    source: &S,
    structure: &Molecule,
    atoms: usize,
    step: usize,
) -> Result<Evaluation>
where
    S: GradientSource + ?Sized,
{
    let evaluation = source.evaluate(ctx, structure)?;
    if evaluation.gradient.len() != atoms {
        return Err(invalid(
            "gradient",
            format!(
                "the source returned {} gradient rows for {atoms} atoms at step {step}",
                evaluation.gradient.len()
            ),
        ));
    }
    let finite = evaluation.energy.is_finite()
        && evaluation.gradient.iter().flatten().all(|g| g.is_finite());
    if !finite {
        return Err(QError::Numeric {
            operation: "md".into(),
            message: format!("the source returned a non-finite energy or gradient at step {step}"),
        });
    }
    if !evaluation.gradient_error.is_finite() || evaluation.gradient_error < 0.0 {
        return Err(QError::Numeric {
            operation: "md".into(),
            message: format!(
                "the source's gradient error estimate {} at step {step} is not a finite \
                 non-negative number",
                evaluation.gradient_error
            ),
        });
    }
    ctx.check_cancelled()?;
    Ok(evaluation)
}

fn kick(v: &mut [[f64; 3]], gradient: &[[f64; 3]], masses: &[f64], dt: f64) {
    for ((vel, g), m) in v.iter_mut().zip(gradient).zip(masses) {
        for axis in 0..3 {
            vel[axis] -= dt * g[axis] / m;
        }
    }
}

fn drift(structure: &mut Molecule, v: &[[f64; 3]], dt: f64) {
    for (atom, vel) in structure.atoms.iter_mut().zip(v) {
        atom.position.x += dt * vel[0];
        atom.position.y += dt * vel[1];
        atom.position.z += dt * vel[2];
    }
}

fn wrap(structure: &mut Molecule, lattice: &Lattice) {
    for atom in &mut structure.atoms {
        let p = atom.position;
        let [x, y, z] = lattice.wrap([p.x, p.y, p.z]);
        atom.position = Point { x, y, z };
    }
}

fn positions(structure: &Molecule) -> Vec<[f64; 3]> {
    structure
        .atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect()
}

fn frame(
    step: usize,
    time_fs: f64,
    structure: &Molecule,
    evaluation: &Evaluation,
    record: Record,
) -> Frame {
    Frame {
        step,
        time_fs,
        positions: positions(structure),
        gradient: evaluation.gradient.clone(),
        potential: record.potential,
        kinetic: record.kinetic,
        temperature_k: record.temperature_k,
        conserved: record.conserved,
    }
}

fn norm(c: [f64; 3]) -> f64 {
    (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt()
}
