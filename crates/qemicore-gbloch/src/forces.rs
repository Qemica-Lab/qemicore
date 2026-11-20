//! Nuclear forces by finite differences of converged energies.
//!
//! # Why finite differences
//!
//! An analytic force on this route needs the nuclear derivative of every
//! term the energy is built from: the lattice-summed overlap and kinetic
//! matrices (the Pulay terms), the range-separated fit — the derivatives of
//! the compensated three-centre integrals in real space, of their smooth
//! parts in reciprocal space and of the Coulomb metric, since the fit
//! coefficients move with the atoms — the lattice-summed nuclear attraction,
//! the Ewald energy of the nuclei, and for Kohn–Sham the derivatives of the
//! basis values and of the weights of the atom-centred partition. None of
//! these derivative kernels exists here, and a force that leaves one out is
//! smooth, plausible and wrong. So this module does not offer an analytic
//! force. It differentiates the converged energy numerically, as a labelled
//! finite-difference driver, and states the error it can estimate.
//!
//! # The stencil
//!
//! Every Cartesian coordinate of every atom of the reference cell is moved
//! by `±h` and, with [`Stencil::richardson`], by `±2h`; at each displaced
//! structure the whole calculation is rebuilt — lattice sums, fit, grid and
//! self-consistent cycle — with every basis shell of the moved atom moved
//! with it. With `D(h) = −[E(+h) − E(−h)]/2h` the force is
//!
//! ```text
//! F = D(h)                         (two points, error O(h²), not estimated)
//! F = [4 D(h) − D(2h)] / 3         (Richardson, error O(h⁴))
//! ```
//!
//! and with Richardson the reported error estimate of each component is
//! `|D(h) − D(2h)|/3`, the estimated error of `D(h)`, which bounds that of
//! the extrapolated value as long as the expansion in `h` holds. Displacing
//! an atom moves it with every one of its periodic images: the derivative is
//! that of the energy per cell, and the force is the force on each image.
//!
//! # The energy differentiated
//!
//! The total energy per cell with fixed occupations, and the free energy
//! `E − σS` with smearing: the free energy is the functional the smeared
//! cycle minimises, so it is the one whose derivative is a force
//! (Hellmann–Feynman holds for it, not for `E`).
//!
//! # What the stencil cannot see, and what it refuses
//!
//! The energy is a smooth function of the positions except where a
//! truncation changes: a lattice-sum term that crosses its threshold, a
//! direction of `S(k)` projected out, a grid point that enters or leaves.
//! Each changes the energy by about its threshold, which a difference over
//! `2h` divides by `2h`. The thresholds of [`Settings`] are therefore part of
//! the force error, and the tests measure that error through the net force,
//! which translational invariance makes zero: [`ForcesResult::net_force`]
//! is reported with every result. A change of the number of projected
//! directions between stencil points is refused. Every stencil point must
//! converge to [`MAX_CONVERGENCE`] or tighter; a smeared state with a free
//! moment must keep the moment of the reference, so a state that flips at a
//! displaced structure is refused rather than differenced.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_dft::functional::Functional;
use qemicore_pbc::kpoints::{Centering, MeshSpec};
use qemicore_pbc::{Crystal, Site};

use crate::cell::{Cell, KPoints};
use crate::rks::{self, KsSettings};
use crate::settings::Settings;
use crate::uhf::{self, Spin};
use crate::{rhf, uks};

/// Largest SCF convergence threshold accepted: every stencil point must
/// converge at least this tightly, in Hartree (orbital gradient).
pub const MAX_CONVERGENCE: f64 = 1e-8;
/// Default displacement, in Bohr.
pub const DEFAULT_STEP: f64 = 5e-3;
/// Smallest displacement accepted, in Bohr.
pub const MIN_STEP: f64 = 1e-4;
/// Largest displacement accepted, in Bohr.
pub const MAX_STEP: f64 = 5e-2;
/// Most atoms per cell the driver differentiates: each costs six or twelve
/// complete calculations.
pub const MAX_ATOMS: usize = 32;

/// The electronic-structure method whose energy is differentiated.
#[derive(Clone, Copy)]
pub enum Method<'f> {
    /// Restricted Hartree–Fock ([`crate::rhf`]).
    Rhf,
    /// Restricted Kohn–Sham or a global hybrid ([`crate::rks`]).
    Rks {
        /// The functional.
        functional: &'f dyn Functional,
        /// The quadrature.
        ks: KsSettings,
    },
    /// Unrestricted Hartree–Fock ([`crate::uhf`]).
    Uhf {
        /// The spin state.
        spin: Spin,
        /// Initial site moments, one per atom, or empty for the core start
        /// (see [`crate::uhf::run_from`]).
        initial_moments: &'f [f64],
    },
    /// Unrestricted Kohn–Sham ([`crate::uks`]).
    Uks {
        /// The functional.
        functional: &'f dyn Functional,
        /// The quadrature.
        ks: KsSettings,
        /// The spin state.
        spin: Spin,
        /// Initial site moments, one per atom, or empty for the core start.
        initial_moments: &'f [f64],
    },
}

impl std::fmt::Debug for Method<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Rhf => f.write_str("Rhf"),
            Self::Rks { functional, .. } => write!(f, "Rks({})", functional.name()),
            Self::Uhf { spin, .. } => write!(f, "Uhf({spin:?})"),
            Self::Uks {
                functional, spin, ..
            } => write!(f, "Uks({}, {spin:?})", functional.name()),
        }
    }
}

/// The finite-difference stencil.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stencil {
    /// Displacement `h`, in Bohr.
    pub step: f64,
    /// Whether to add the points at `±2h` and extrapolate.
    pub richardson: bool,
}

impl Default for Stencil {
    /// [`DEFAULT_STEP`] with Richardson extrapolation.
    fn default() -> Self {
        Self {
            step: DEFAULT_STEP,
            richardson: true,
        }
    }
}

/// Which energy was differentiated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Differentiated {
    /// The total energy, with fixed occupations.
    Energy,
    /// The free energy `E − σS`, with smearing.
    FreeEnergy,
}

/// Forces on the atoms of the reference cell.
#[derive(Debug, Clone, PartialEq)]
pub struct ForcesResult {
    /// The energy differentiated, at the reference structure, per cell.
    pub energy: f64,
    /// Which energy that is.
    pub differentiated: Differentiated,
    /// `−dE/dR` on each atom, Cartesian, in Hartree per Bohr, in the
    /// cell's atom order: extrapolated with Richardson, the central
    /// difference otherwise.
    pub forces: Vec<[f64; 3]>,
    /// The central difference `D(h)` of each component.
    pub central: Vec<[f64; 3]>,
    /// `|D(h) − D(2h)|/3` of each component with Richardson extrapolation;
    /// `None` for two points.
    pub error_estimate: Option<Vec<[f64; 3]>>,
    /// Sum of the forces over the atoms, in Hartree per Bohr: zero for the
    /// exact energy by translational invariance, so a measure of the noise.
    pub net_force: [f64; 3],
    /// The stencil used.
    pub stencil: Stencil,
    /// Complete calculations made, the reference included.
    pub evaluations: usize,
    /// Largest final residual over every calculation, in Hartree.
    pub worst_residual: f64,
}

/// One converged calculation: the energy differentiated, which energy it
/// is, its final residual, its projected directions and its moment.
struct Sample {
    energy: f64,
    differentiated: Differentiated,
    residual: f64,
    dropped: Vec<usize>,
    moment: f64,
}

/// Forces on every atom of `cell` by finite differences of the energy of
/// `method` on the mesh of `kpoints`.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a step outside
/// [`MIN_STEP`]`..=`[`MAX_STEP`], a [`Settings::convergence`] looser than
/// [`MAX_CONVERGENCE`] and settings out of range;
/// [`QError::Unsupported`] above [`MAX_ATOMS`];
/// [`QError::Numeric`] when a stencil point projects a different number of
/// directions out of `S(k)` than the reference, or ends at another moment;
/// and propagates every refusal and failure of the calculation itself,
/// non-convergence ([`QError::ScfNoConvergence`]) and cancellation included.
pub fn run(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    method: Method<'_>,
    settings: &Settings,
    stencil: Stencil,
) -> Result<ForcesResult> {
    let ctx = ctx.child("gbloch/forces");
    admit(cell, settings, stencil)?;
    let atoms = cell.atoms().len();
    let spec = MeshSpec {
        divisions: kpoints.divisions(),
        centering: Centering::Gamma,
        half_shift: [false; 3],
    };
    let reference = evaluate(&ctx, cell, kpoints, method, settings)?;
    let mut evaluations = 1;
    let mut worst_residual = reference.residual;
    let mut energy_at = |atom: usize, axis: usize, shift: f64| -> Result<f64> {
        ctx.check_cancelled()?;
        let point = displaced(&ctx, cell, spec, method, settings, atom, axis, shift)?;
        evaluations += 1;
        worst_residual = worst_residual.max(point.residual);
        if point.dropped != reference.dropped {
            return Err(QError::Numeric {
                operation: "gbloch::forces".into(),
                message: format!(
                    "moving atom {atom} by {shift:e} Bohr along axis {axis} changes the \
                     directions projected out of S(k) ({:?} against {:?}): the energy is not \
                     smooth there; change the step or linear_dependency_threshold",
                    point.dropped, reference.dropped
                ),
            });
        }
        if (point.moment - reference.moment).abs() > 1e-6 {
            return Err(QError::Numeric {
                operation: "gbloch::forces".into(),
                message: format!(
                    "moving atom {atom} by {shift:e} Bohr along axis {axis} changes the moment \
                     from {} to {}: the state is not the reference state",
                    reference.moment, point.moment
                ),
            });
        }
        Ok(point.energy)
    };
    let h = stencil.step;
    let mut central = vec![[0.0; 3]; atoms];
    let mut forces = vec![[0.0; 3]; atoms];
    let mut estimate = stencil.richardson.then(|| vec![[0.0; 3]; atoms]);
    for atom in 0..atoms {
        for axis in 0..3 {
            let near = -(energy_at(atom, axis, h)? - energy_at(atom, axis, -h)?) / (2.0 * h);
            central[atom][axis] = near;
            forces[atom][axis] = near;
            if let Some(estimate) = estimate.as_mut() {
                let far = -(energy_at(atom, axis, 2.0 * h)? - energy_at(atom, axis, -2.0 * h)?)
                    / (4.0 * h);
                forces[atom][axis] = (4.0 * near - far) / 3.0;
                estimate[atom][axis] = (near - far).abs() / 3.0;
            }
        }
    }
    let mut net_force = [0.0; 3];
    for force in &forces {
        for (sum, f) in net_force.iter_mut().zip(force) {
            *sum += f;
        }
    }
    Ok(ForcesResult {
        energy: reference.energy,
        differentiated: reference.differentiated,
        forces,
        central,
        error_estimate: estimate,
        net_force,
        stencil,
        evaluations,
        worst_residual,
    })
}

/// The refusals of [`run`] that need no calculation.
fn admit(cell: &Cell<'_>, settings: &Settings, stencil: Stencil) -> Result<()> {
    settings.validate()?;
    if !(stencil.step.is_finite() && (MIN_STEP..=MAX_STEP).contains(&stencil.step)) {
        return Err(QError::InvalidInput {
            field: "gbloch.forces.step".into(),
            message: format!(
                "{:e} Bohr is outside {MIN_STEP:e}..={MAX_STEP:e}",
                stencil.step
            ),
        });
    }
    if settings.convergence > MAX_CONVERGENCE {
        return Err(QError::InvalidInput {
            field: "gbloch.convergence".into(),
            message: format!(
                "{:e} Hartree is too loose for finite-difference forces: every stencil point \
                 must converge to {MAX_CONVERGENCE:e} or tighter",
                settings.convergence
            ),
        });
    }
    let atoms = cell.atoms().len();
    if atoms > MAX_ATOMS {
        return Err(QError::Unsupported {
            what: format!("finite-difference forces on {atoms} atoms per cell"),
            hint: Some(format!(
                "the driver makes six or twelve complete calculations per atom and stops at \
                 {MAX_ATOMS} atoms"
            )),
        });
    }
    Ok(())
}

/// The calculation at the structure of `cell` with atom `atom` moved by
/// `shift` Bohr along Cartesian `axis`, its shells moved with it.
#[allow(clippy::too_many_arguments)] // The structure, the method and one displacement.
fn displaced(
    ctx: &Ctx,
    cell: &Cell<'_>,
    spec: MeshSpec,
    method: Method<'_>,
    settings: &Settings,
    atom: usize,
    axis: usize,
    shift: f64,
) -> Result<Sample> {
    let crystal = cell.crystal();
    let lattice = *crystal.lattice();
    let mut sites: Vec<Site> = crystal.sites().to_vec();
    let mut position = cell.atoms()[atom].position;
    match axis {
        0 => position.x += shift,
        1 => position.y += shift,
        _ => position.z += shift,
    }
    sites[atom].fractional = lattice.fractional(position)?;
    let moved = Crystal::new(ctx, lattice, crystal.periodic(), sites)?;
    let recentred = |basis: &BasisSet| -> BasisSet {
        let mut out = basis.clone();
        for shell in out.shells.iter_mut().filter(|s| s.atom == atom) {
            shell.center = position;
        }
        out
    };
    let moved_cell = Cell::open_from_basis_sets(
        ctx,
        &moved,
        0,
        recentred(cell.basis()),
        recentred(cell.auxiliary()),
    )?;
    let moved_kpoints = KPoints::new(ctx, &moved_cell, spec)?;
    evaluate(ctx, &moved_cell, &moved_kpoints, method, settings)
}

/// One converged calculation of `method`.
fn evaluate(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    method: Method<'_>,
    settings: &Settings,
) -> Result<Sample> {
    let pick = |energy: f64, smeared: Option<&crate::occupations::Smeared>| match smeared {
        Some(s) => (s.energy_free, Differentiated::FreeEnergy),
        None => (energy, Differentiated::Energy),
    };
    let (energy, differentiated, residual, dropped, moment) = match method {
        Method::Rhf => {
            let s = rhf::run(ctx, cell, kpoints, settings)?;
            let (e, d) = pick(s.energy_total, s.smearing.as_ref());
            (e, d, s.residual, s.overlap_dropped, 0.0)
        }
        Method::Rks { functional, ks } => {
            let s = rks::run(ctx, cell, kpoints, functional, settings, &ks)?.state;
            let (e, d) = pick(s.energy_total, s.smearing.as_ref());
            (e, d, s.residual, s.overlap_dropped, 0.0)
        }
        Method::Uhf {
            spin,
            initial_moments,
        } => {
            let s = uhf::run_from(ctx, cell, kpoints, settings, spin, initial_moments)?;
            let (e, d) = pick(s.energy_total, s.smearing.as_ref());
            (e, d, s.residual, s.overlap_dropped, s.moment)
        }
        Method::Uks {
            functional,
            ks,
            spin,
            initial_moments,
        } => {
            let s = uks::run_from(
                ctx,
                cell,
                kpoints,
                functional,
                settings,
                &ks,
                spin,
                initial_moments,
            )?
            .state;
            let (e, d) = pick(s.energy_total, s.smearing.as_ref());
            (e, d, s.residual, s.overlap_dropped, s.moment)
        }
    };
    Ok(Sample {
        energy,
        differentiated,
        residual,
        dropped,
        moment,
    })
}
