//! The dipole correction of a slab, and the planar-averaged electrostatic
//! profile that shows it.
//!
//! # The problem
//!
//! A slab is computed in a cell that repeats along its normal. If the slab
//! carries a dipole moment `M` along the normal (per cell, of area `A` and
//! height `L`, volume `Ω = AL`), the potential of an isolated slab steps by
//! `4πM/A` between its two vacuum sides. The periodic Poisson solution cannot
//! step: it replaces the step by a uniform field `4πM/Ω` through the whole
//! cell, which polarises the slab, tilts the vacuum level and makes energy and
//! forces converge only as `1/L`.
//!
//! # The correction
//!
//! Let `ρ_tot` be the total charge density (ions positive, electrons negative)
//! and `ρ̄(z)` its planar average. The laterally uniform parts of the isolated
//! and of the periodic electrostatic potentials both solve `φ'' = −4πρ̄`
//! inside the cell, so they differ by a linear function, fixed by the step:
//!
//! `φ_isolated(z) − φ_periodic(z) = (4πM/Ω) ζ(z) + const`,
//!
//! with `ζ ∈ [−L/2, L/2)` the height measured from the middle of the cell that
//! starts at the plane where the sawtooth jumps, and
//!
//! `M = Σ_a Z_a ζ_a − ∫ ζ(r) n(r) d³r`.
//!
//! Every laterally varying component already decays exponentially into the
//! vacuum and needs no correction. Inserting the difference into
//! `E = ½∫ρ_tot φ` gives the energy that must be **added** to the periodic
//! total energy,
//!
//! `E_dip = 2π M² / Ω ≥ 0`,
//!
//! which is the slab term of Yeh and Berkowitz for point charges and the
//! corrected energy expression of Bengtsson for a density. As a functional of
//! the density it is differentiated like every other term: the potential an
//! electron feels gains
//!
//! `V_dip(r) = δE_dip/δn(r) = −(4πM/Ω) ζ(r)`,
//!
//! the sawtooth of Neugebauer and Scheffler, and an ion of valence `Z_a` feels
//! the force `−(4πM/Ω) Z_a n̂` along the normal. Self-consistency in `M` is
//! automatic: `V_dip` is rebuilt from each trial density.
//!
//! # Sign convention
//!
//! `M > 0` means positive charge displaced towards increasing height. Then the
//! electrostatic potential `φ` is **higher** by `4πM/A` on the upper vacuum
//! side, and the electron potential energy this crate works with, `V = −φ`, is
//! **lower** there by the same amount: [`Profile::step`] is
//! `V(above) − V(below) = −4πM/A`.
//!
//! # The jump
//!
//! The sawtooth must jump somewhere, and where it does the functional is only
//! meaningful if there is no charge. The plane is put in the middle of the
//! widest gap between atomic planes ([`crate::system::Slab`]), and a run is
//! refused when the planar-averaged valence density on the grid planes next to
//! it exceeds [`PLANE_DENSITY_LIMIT`] (the starting density is screened at
//! [`START_SCREEN`] times that, so a hopeless cell stops at once): with
//! density there the dipole depends on where the jump is, and so would every
//! number derived from it. On the grid
//! `ζ` is a fixed table, the energy is a function of the grid values of the
//! density, and `V_dip` is its exact derivative, so forces remain derivatives
//! of the energy that is computed.
//!
//! # What this is not
//!
//! Not a two-dimensional Poisson solver: the cell is still periodic, and a
//! vacuum too thin to separate the slab from its image is not repaired by the
//! correction. A charged slab is refused — the uniform background of a charged
//! cell has no isolated-slab limit. The constant in the potential is left
//! where the periodic solution puts it (zero cell average of the Hartree
//! potential), so eigenvalues are not referred to a vacuum level; the profile
//! reports both vacuum plateaus so the caller can do that. No stress.

use qemicore_common::{Result, ctx::Ctx};
use qemicore_tensor::reduce;

use crate::{
    basis::{invalid, unsupported},
    forces::require_converged,
    scf::{self, Ground, total_density},
    system::{Slab, System},
};

/// Largest planar-averaged valence density, in electrons/Bohr³, tolerated on
/// the grid planes beside the sawtooth's jump at the end of a run.
pub const PLANE_DENSITY_LIMIT: f64 = 1e-4;

/// The starting density is screened at this multiple of
/// [`PLANE_DENSITY_LIMIT`]: superposed atomic densities have longer tails than
/// the self-consistent density, and the screen exists only to stop a run whose
/// vacuum is plainly too thin before it spends any time.
pub const START_SCREEN: f64 = 10.0;

/// The laterally averaged electrostatics of a slab along its normal.
#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    /// Index of the open lattice direction.
    pub axis: usize,
    /// Cell height along the normal in Bohr.
    pub height: f64,
    /// Area of the periodic cell in Bohr².
    pub area: f64,
    /// Width of the vacuum gap that holds the jump, in Bohr.
    pub vacuum: f64,
    /// Whether the ground state was computed with the correction.
    pub corrected: bool,
    /// Cell dipole moment `M` along the normal, in e·Bohr.
    pub dipole: f64,
    /// `E_dip = 2πM²/Ω` in Hartree (already inside the total energy when
    /// `corrected`; what is missing from it when not).
    pub energy: f64,
    /// `−4πM/A`: the step of the electron potential energy from the lower to
    /// the upper vacuum side of an isolated slab, in Hartree.
    pub step: f64,
    /// Sawtooth coordinate `ζ` of every grid plane along the normal, in Bohr.
    pub zeta: Vec<f64>,
    /// Planar-averaged electron potential energy `V_H + V_ion (+ V_dip)` on
    /// every grid plane, in Hartree.
    pub potential: Vec<f64>,
    /// Planar-averaged valence density on every grid plane, in electrons/Bohr³.
    pub density: Vec<f64>,
    /// Larger of the planar-averaged densities on the planes beside the jump.
    pub plane_density: f64,
}

/// Mean of a grid field over each plane perpendicular to lattice direction `axis`.
pub(crate) fn planar_average(dims: [usize; 3], axis: usize, field: &[f64]) -> Vec<f64> {
    let mut sums = vec![0.0; dims[axis]];
    let mut index = 0;
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                sums[[i, j, k][axis]] += field[index];
                index += 1;
            }
        }
    }
    let per_plane = (field.len() / dims[axis]) as f64;
    sums.iter().map(|s| s / per_plane).collect()
}

/// `M = Σ_a Z_a ζ_a − (Ω/N) Σ_j ζ_j n_j` for the total valence density `n`.
pub(crate) fn moment(system: &System, slab: &Slab, total: &[f64]) -> f64 {
    let element = system.cell.volume() / total.len() as f64;
    slab.ion_dipole - element * reduce::dot(&slab.zeta, total)
}

/// The correction for a cell of volume `Ω` (Bohr³) with dipole moment `M`
/// (e·Bohr) along the normal of its periodic plane: the energy `2πM²/Ω` to
/// add to the periodic total energy, in Hartree, and the coefficient
/// `−4πM/Ω` that multiplies `ζ` in the electron's potential energy and the
/// valence `Z` in the force on an ion along the normal, in Hartree/Bohr.
#[must_use]
pub fn energy_and_field(volume: f64, moment: f64) -> (f64, f64) {
    (
        2.0 * std::f64::consts::PI * moment * moment / volume,
        -4.0 * std::f64::consts::PI * moment / volume,
    )
}

/// The sawtooth potential `−(4πM/Ω) ζ` on the grid and the energy `2πM²/Ω`.
pub(crate) fn correction(system: &System, slab: &Slab, moment: f64) -> (Vec<f64>, f64) {
    let (energy, field) = energy_and_field(system.cell.volume(), moment);
    (slab.zeta.iter().map(|z| field * z).collect(), energy)
}

/// The larger planar-averaged density on the grid planes beside the jump: the
/// plane it sits on and both neighbours when it is on one, otherwise the two
/// it lies between.
pub(crate) fn plane_density(system: &System, slab: &Slab, total: &[f64]) -> f64 {
    let dims = system.grid.dims();
    let average = planar_average(dims, slab.axis, total);
    let count = dims[slab.axis];
    let position = slab.plane * count as f64;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    // In [0, count]: the plane is a fraction of the cell.
    let below = position.floor() as usize % count;
    let mut worst = average[below].abs().max(average[(below + 1) % count].abs());
    if (position - position.round()).abs() < 1e-9 {
        worst = worst.max(average[(below + count - 1) % count].abs());
    }
    worst
}

/// Refuse a density that reaches the jump of the sawtooth.
pub(crate) fn check_plane(
    system: &System,
    slab: &Slab,
    total: &[f64],
    starting: bool,
) -> Result<()> {
    let found = plane_density(system, slab, total);
    let (what, limit) = if starting {
        ("a starting", START_SCREEN * PLANE_DENSITY_LIMIT)
    } else {
        ("a final", PLANE_DENSITY_LIMIT)
    };
    if found.is_nan() || found > limit {
        return Err(unsupported(
            format!(
                "a dipole correction with {what} density {found:e} electrons/Bohr³ at the dipole plane (limit {limit:e})"
            ),
            "the vacuum gap of the slab is too thin for the sawtooth to jump in empty space; widen it, or turn the correction off and accept periodic electrostatics",
        ));
    }
    Ok(())
}

/// The planar-averaged electrostatic profile, dipole moment and potential
/// step of a converged slab ground state.
///
/// # Errors
/// Refuses an unconverged ground state and a cell that is not a slab;
/// propagates transform memory errors and cancellation.
pub fn run(ctx: &Ctx, ground: &Ground) -> Result<Profile> {
    ctx.check_cancelled()?;
    require_converged(ground, "slab profiles")?;
    let system = ground.system();
    let Some(slab) = system.slab() else {
        return Err(invalid(
            "pw.slab",
            "a slab profile needs a crystal with exactly one nonperiodic direction",
        ));
    };
    let dims = system.grid.dims();
    let total = total_density(&ground.density);
    let dipole = moment(system, slab, &total);
    let (sawtooth, energy) = correction(system, slab, dipole);
    let corrected = ground.settings().dipole_correction;
    let (hartree, _) = scf::hartree(ctx, &system.cell, &system.grid, &total)?;
    let electrostatic: Vec<f64> = (0..total.len())
        .map(|j| {
            let periodic = hartree[j] + system.local[j];
            if corrected {
                periodic + sawtooth[j]
            } else {
                periodic
            }
        })
        .collect();
    Ok(Profile {
        axis: slab.axis,
        height: slab.height,
        area: slab.area,
        vacuum: slab.vacuum,
        corrected,
        dipole,
        energy,
        step: -4.0 * std::f64::consts::PI * dipole / slab.area,
        zeta: planar_average(dims, slab.axis, &slab.zeta),
        potential: planar_average(dims, slab.axis, &electrostatic),
        density: planar_average(dims, slab.axis, &total),
        plane_density: plane_density(system, slab, &total),
    })
}
