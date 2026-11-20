//! Phonons by finite displacement in a supercell.
//!
//! A crystal's vibrations are the molecular problem of
//! [`crate::vibrations`] with one more quantum number: the Hessian of an
//! infinite lattice is block-diagonal in the wave vector `q`, and each block
//! is a `3 N_prim × 3 N_prim` Hermitian matrix. The blocks are assembled from
//! real-space force constants, and the force constants are differenced from
//! forces in a supercell — by [`crate::hessian::build`], the same routine that
//! differences a molecule's gradient. [`force_constants`] says exactly how it
//! is reused and what its two diagnostics mean for a crystal.
//!
//! # It takes a closure, as the cell driver does
//!
//! [`run`] is given `Fn(&Ctx, &Request) -> Result<Sample>` and knows nothing
//! about plane waves, k points or pseudopotentials. The lattice is a plain
//! `3 × 3` array whose **rows** are the vectors `a`, `b`, `c` in Bohr, the
//! positions are fractional, the primitive cell is a [`crate::cell::Crystal`],
//! and this crate depends on neither periodic crate. Forces are
//! `f = −∂E/∂r`, Cartesian, in Hartree per Bohr, as [`crate::cell`] takes them.
//!
//! # What is computed, in order
//!
//! 1. [`supercell`]: the supercell `A_s = M A` of an integer matrix `M`, its
//!    atoms cell by cell with the home cell first.
//! 2. [`force_constants`]: `Φ_αβ(0κ; lκ′)` from `6 N_prim` displaced
//!    supercells. The index symmetry is measured and enforced; the acoustic
//!    sum rule is measured, imposed by a stated projection, and the size of
//!    that correction returned.
//! 3. [`dynamical`]: `D(q)` by Fourier sum over the nearest images of each
//!    atom pair ([`images`]), and its eigenvalues and eigenvectors.
//! 4. [`mesh`], [`dos`], [`thermo`]: frequencies on a uniform mesh, a
//!    Gaussian-broadened density of states, and harmonic thermodynamic
//!    functions per primitive cell.
//! 5. [`dispersion`]: frequencies along a caller's path, and sound velocities.
//! 6. [`convergence`]: the change between two supercells as a measured term.
//!
//! Three additions, each its own method:
//!
//! - [`symmetric`]: with the crystal's space-group operations supplied in
//!   [`Settings::symmetry`], only the symmetry-inequivalent atoms are
//!   displaced, along as few Cartesian axes as their site groups allow, and
//!   the force constants of step 2 are rebuilt by applying the operations.
//! - [`non_analytic`]: with Born effective charges and the high-frequency
//!   dielectric tensor supplied, the modes at Γ approached along a
//!   direction, longitudinal and transverse optical modes split.
//! - [`reciprocal`]: the force constants from dynamical matrices on a
//!   commensurate wave-vector grid, as linear response computes them, with
//!   the dipole–dipole term of a polar crystal separated and restored.
//!
//! And a finite-temperature ladder on one fitting engine, each opt-in:
//!
//! - [`projector`] and [`regression`]: the space of force constants of
//!   orders one to four that the space group, exchange symmetry and the sum
//!   rule allow, built once per supercell, and force constants fitted in it
//!   by least squares to forces of any displacement set — systematic (which
//!   reproduces step 2), random with `±u` pairs, or molecular dynamics.
//! - [`qha`]: phonons at several volumes turned into `V(T)`, thermal
//!   expansion, `B_T` and `C_p`.
//! - [`tdep`]: effective force constants at a temperature, from sampled or
//!   simulated configurations, with the self-consistent sampling loop that
//!   stabilises modes imaginary at the harmonic level.
//! - [`conductivity`]: three-phonon linewidths and the relaxation-time
//!   thermal conductivity, with the Wigner coherence term optional.
//! - [`invariance`]: rotational invariance and equilibrium imposed on the
//!   second order ([`Settings::invariance`]), for two-dimensional crystals.
//! - [`convergence`] also measures the displacement amplitude as a rung.
//!
//! # Exact where commensurate, interpolated elsewhere
//!
//! A force constant of the supercell is the crystal's summed over all
//! periodic images. At a wave vector commensurate with the supercell every
//! image carries the same phase, so the dynamical matrix is the crystal's —
//! whatever the range of the interaction. There are `det M` such wave
//! vectors, [`Supercell::commensurate_points`]. Everywhere else the result is
//! a Fourier interpolation that assigns each force constant to the nearest
//! image of its pair, sharing it equally among images that are equally near.
//! That is exact when the true force constants vanish beyond the supercell's
//! inscribed radius and an approximation otherwise. Every result says which
//! of its wave vectors are exact, and
//! [`force_constants::Truncation`] reports what the supercell can measure
//! about its own adequacy.
//!
//! # Units and signs
//!
//! Frequencies are `ħω` in Hartree. [`WAVENUMBERS_PER_HARTREE`],
//! [`TERAHERTZ_PER_HARTREE`] and [`MILLIELECTRONVOLTS_PER_HARTREE`] convert
//! them; all three come from `qemicore_common::units`. An **imaginary
//! frequency is a negative number**, the convention of [`crate::vibrations`].
//! Masses are in unified atomic mass units. Wave vectors are reduced
//! coordinates of the primitive reciprocal lattice.
//!
//! # What is not here
//!
//! Stated on every result as its `omitted` list ([`OMITTED`]):
//!
//! - **The non-analytic term of polar crystals.** The long-range
//!   dipole–dipole part of the dynamical matrix needs Born effective charges
//!   and the dielectric tensor, which this engine does not compute. Given
//!   them, [`non_analytic::run`] adds the term at Γ along one direction; no
//!   result of [`run`] contains it, so the splitting of longitudinal and
//!   transverse optical modes is absent from them and the frequencies of a
//!   polar crystal near Γ are wrong by that much.
//! - **Anharmonicity.** Harmonic frequencies at the given volume: no
//!   phonon–phonon shifts, no lifetimes, no thermal expansion.
//! - **Density-functional perturbation theory.** Force constants come from
//!   finite displacements only.
//!
//! Also absent, and not a property of the method: without supplied
//! operations all `6 N_prim` displacements are made; no symmetry of the
//! crystal is detected here, and none is imposed on the force constants
//! beyond translation, index symmetry and the supplied operations; branches
//! are not connected through crossings.
//!
//! # Driving a plane-wave engine
//!
//! The closure a workflow builds around `qemicore_pw`, in outline; the
//! previous ground state lives in a `RefCell` beside it, and the k mesh of
//! the supercell is the primitive one divided by the supercell matrix:
//!
//! ```text
//! |ctx, request| {
//!     let crystal = Crystal::new(ctx, lattice(request.lattice), [true; 3], sites(request.fractional))?;
//!     let ground  = match previous.take() {
//!         Some(p) => scf::run_from(ctx, &crystal, functional, &settings, &p)?,
//!         None    => scf::run(ctx, &crystal, functional, &settings)?,
//!     };
//!     let sample = Sample {
//!         energy: ground.energies.free,   // what the forces differentiate
//!         forces: forces::run(ctx, &ground)?.total,
//!     };
//!     previous.replace(Some(ground));
//!     Ok(sample)
//! }
//! ```
//!
//! The symmetry of the displaced supercell is lower than the crystal's, so an
//! engine that reduces its k points by symmetry must do so for each displaced
//! structure, not once.

pub mod conductivity;
pub mod convergence;
pub mod dispersion;
pub mod dos;
pub mod dynamical;
pub mod force_constants;
pub mod images;
pub mod invariance;
mod lattice;
pub mod mesh;
pub mod non_analytic;
pub mod projector;
pub mod qha;
pub mod reciprocal;
pub mod regression;
pub mod supercell;
pub mod symmetric;
pub mod tdep;
pub mod thermo;

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_common::units::{FS_PER_ATOMIC_TIME, HARTREE_PER_EV};

pub use qemicore_common::units::WAVENUMBERS_PER_HARTREE;

pub use convergence::{Convergence, Probe};
pub use dispersion::{Dispersion, Path, SoundVelocities, Vertex};
pub use dos::DensityOfStates;
pub use dynamical::Modes;
pub use force_constants::{ForceConstants, Request, Sample, Truncation};
pub use images::{IMAGE_TOLERANCE, MAX_IMAGE_SEARCH};
pub use mesh::Mesh;
pub use supercell::Supercell;
pub use thermo::Thermodynamics;

use crate::cell::{Crystal, Operation};

/// Terahertz of ordinary frequency `ω/2π` per Hartree of `ħω`.
pub const TERAHERTZ_PER_HARTREE: f64 = 1.0 / (std::f64::consts::TAU * FS_PER_ATOMIC_TIME * 1e-3);
/// Millielectronvolts per Hartree.
pub const MILLIELECTRONVOLTS_PER_HARTREE: f64 = 1e3 / HARTREE_PER_EV;

/// What no result of this module contains.
pub const OMITTED: [&str; 3] = [
    "non-analytic term correction: the long-range dipole-dipole part of the dynamical matrix of a \
     polar crystal needs Born effective charges and the dielectric tensor, which are not \
     available; the LO-TO splitting at the zone centre is missing",
    "anharmonicity: harmonic frequencies at the given volume; no phonon-phonon shifts or \
     lifetimes and no thermal expansion",
    "density-functional perturbation theory: force constants come from finite displacements in a \
     supercell and are exact only at wave vectors commensurate with it",
];

/// [`OMITTED`] as the list every result carries.
#[must_use]
pub fn omitted() -> Vec<String> {
    OMITTED.iter().map(|entry| (*entry).to_string()).collect()
}

/// Everything [`run`] is asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// The supercell, the displacement and the sum-rule projection.
    pub displacement: force_constants::Settings,
    /// Divisions of the uniform mesh the density of states and the
    /// thermodynamics are taken on. No default.
    pub mesh: [usize; 3],
    /// Gaussian width of the density of states, Hartree. No default.
    pub broadening: f64,
    /// Temperatures of the thermodynamic functions, Kelvin.
    pub temperatures: Vec<f64>,
    /// Zero-mode threshold of the thermodynamics, cm⁻¹.
    pub zero_wavenumber: f64,
    /// Path for the dispersion; `None` computes none.
    pub path: Option<Path>,
    /// Cartesian directions sound velocities are wanted along.
    pub sound_directions: Vec<[f64; 3]>,
    /// The crystal's space-group operations, identity included. Empty, the
    /// default, makes all `6 N_prim` displacements; otherwise
    /// [`symmetric::run`] makes only the inequivalent ones.
    pub symmetry: Vec<Operation>,
    /// Rotational invariance and equilibrium imposed on the force constants
    /// by [`invariance::run`] before anything is evaluated from them; for a
    /// two-dimensional crystal at equilibrium. `None`, the default, imposes
    /// nothing beyond the sum rule.
    pub invariance: Option<invariance::Settings>,
}

impl Settings {
    /// Settings with the default displacement and zero-mode threshold, the
    /// thermodynamics at 0 K and 298.15 K, no path and no sound velocities.
    #[must_use]
    pub fn new(supercell: [[i32; 3]; 3], mesh: [usize; 3], broadening: f64) -> Self {
        Self {
            displacement: force_constants::Settings::new(supercell),
            mesh,
            broadening,
            temperatures: vec![0.0, qemicore_common::units::STANDARD_TEMPERATURE_KELVIN],
            zero_wavenumber: thermo::ZERO_WAVENUMBER,
            path: None,
            sound_directions: Vec::new(),
            symmetry: Vec::new(),
            invariance: None,
        }
    }
}

/// The phonons of a crystal, as one supercell resolves them.
#[derive(Debug, Clone, PartialEq)]
pub struct Phonons {
    /// The force constants and their diagnostics.
    pub force_constants: ForceConstants,
    /// What was displaced, when [`Settings::symmetry`] was given.
    pub symmetry: Option<symmetric::Plan>,
    /// What imposing the invariance conditions changed, when
    /// [`Settings::invariance`] asked for it; [`Phonons::force_constants`]
    /// are then the corrected ones.
    pub invariance: Option<invariance::Report>,
    /// The modes at the zone centre.
    pub gamma: Modes,
    /// Frequencies on the uniform mesh.
    pub mesh: Mesh,
    /// Density of states from that mesh.
    pub density_of_states: DensityOfStates,
    /// Harmonic thermodynamic functions from that mesh, per primitive cell.
    pub thermodynamics: Thermodynamics,
    /// Frequencies along the path, when one was given.
    pub dispersion: Option<Dispersion>,
    /// Sound velocities, one entry per requested direction.
    pub sound: Vec<SoundVelocities>,
    /// Things a reader must know before using the numbers: a supercell that
    /// does not contain the interaction, an unrelaxed structure, imaginary
    /// modes. Empty when none applies.
    pub warnings: Vec<String>,
    /// What these results do not contain.
    pub omitted: Vec<String>,
}

/// Phonons of a crystal by finite displacement in a supercell.
///
/// `masses` are those of the primitive-cell atoms in unified atomic mass
/// units. `forces` is called `6 N_prim` times, or as many times as
/// [`symmetric::Plan::evaluations`] when [`Settings::symmetry`] is given; see
/// [`force_constants::compute`] for its contract. Everything after the force
/// constants is evaluated from them and calls nothing.
///
/// A dynamically unstable crystal is not an error here: its imaginary modes
/// are reported as negative frequencies, counted, excluded from the
/// thermodynamic sums as [`thermo`] documents, and named in
/// [`Phonons::warnings`]. [`Thermodynamics::unstable`] is the error a caller
/// who needs a stable crystal fails with.
///
/// # Errors
/// Those of [`force_constants::compute`] or [`symmetric::run`],
/// [`mesh::sample`], [`dos::broaden`],
/// [`thermo::harmonic`], [`dispersion::along`] and [`dispersion::sound`]: the
/// last refuses a direction along which the crystal is elastically unstable.
pub fn run<F>(
    ctx: &Ctx,
    crystal: &Crystal,
    masses: &[f64],
    settings: &Settings,
    forces: F,
) -> Result<Phonons>
where
    F: Fn(&Ctx, &Request<'_>) -> Result<Sample>,
{
    let (force_constants, symmetry) = if settings.symmetry.is_empty() {
        let constants =
            force_constants::compute(ctx, crystal, masses, &settings.displacement, forces)?;
        (constants, None)
    } else {
        let reduced = symmetric::run(
            ctx,
            crystal,
            masses,
            &settings.displacement,
            &settings.symmetry,
            forces,
        )?;
        (reduced.force_constants, Some(reduced.plan))
    };
    evaluate(ctx, force_constants, symmetry, settings)
}

/// Everything [`run`] computes after the force constants, from force
/// constants obtained elsewhere — fitted by [`regression`], say: the
/// invariance conditions when [`Settings::invariance`] asks for them, the
/// zone centre, the mesh, the density of states, the thermodynamics, the
/// dispersion, the sound velocities and the warnings. [`run`] is the
/// finite-displacement force constants followed by this, so a caller that
/// fits its own gets the same results from the same constants.
/// [`Settings::displacement`] and [`Settings::symmetry`] are not read;
/// `symmetry` is the plan the constants were built with, if any.
///
/// # Errors
/// As [`run`], after the force constants.
pub fn evaluate(
    ctx: &Ctx,
    force_constants: ForceConstants,
    symmetry: Option<symmetric::Plan>,
    settings: &Settings,
) -> Result<Phonons> {
    let (force_constants, invariance) = match &settings.invariance {
        Some(conditions) => {
            let fixed = invariance::run(ctx, &force_constants, conditions)?;
            (fixed.force_constants, Some(fixed.report))
        }
        None => (force_constants, None),
    };
    let gamma = dynamical::solve(ctx, &force_constants, [0.0; 3])?;
    let mesh = mesh::sample(ctx, &force_constants, settings.mesh)?;
    let density_of_states = dos::broaden(ctx, &mesh, settings.broadening)?;
    let thermodynamics =
        thermo::harmonic(ctx, &mesh, &settings.temperatures, settings.zero_wavenumber)?;
    let dispersion = settings
        .path
        .as_ref()
        .map(|path| dispersion::along(ctx, &force_constants, path))
        .transpose()?;
    let sound = settings
        .sound_directions
        .iter()
        .map(|direction| dispersion::sound(ctx, &force_constants, *direction))
        .collect::<Result<Vec<_>>>()?;

    let mut warnings = Vec::new();
    warnings.extend(force_constants.truncation.warning());
    if force_constants.residual_force > crate::cell::MAX_FORCE {
        warnings.push(format!(
            "the displaced pairs imply a force of {:.3e} Hartree/Bohr at the undisplaced \
             structure, above the relaxation threshold of {:.1e}: the structure is not a \
             stationary point and its harmonic frequencies are not defined",
            force_constants.residual_force,
            crate::cell::MAX_FORCE
        ));
    }
    if let Some(error) = thermodynamics.unstable() {
        warnings.push(format!(
            "{error}; they are excluded from the thermodynamic functions, which are those of \
             the remaining modes"
        ));
    }
    Ok(Phonons {
        force_constants,
        symmetry,
        invariance,
        gamma,
        mesh,
        density_of_states,
        thermodynamics,
        dispersion,
        sound,
        warnings,
        omitted: omitted(),
    })
}
