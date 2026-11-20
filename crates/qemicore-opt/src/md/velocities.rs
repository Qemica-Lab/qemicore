//! Initial velocities, rigid-motion removal and the kinetic energy.

use qemicore_mol::Molecule;

use super::Invariance;
use super::thermostat::Normal;
use crate::project::RigidModes;

/// Rigid motions an [`Invariance`] removes for this structure: the discovered
/// rank of the mass-weighted rigid modes (six, five when linear, three for one
/// atom) when isolated, three in a cell, none in an external field.
pub(super) fn removed_modes(invariance: Invariance, structure: &Molecule, masses: &[f64]) -> usize {
    match invariance {
        Invariance::Isolated => RigidModes::mass_weighted(structure, masses).count(),
        Invariance::Periodic => 3,
        Invariance::External => 0,
    }
}

/// Remove the rigid motions of `invariance` from `v`, in place.
///
/// Isolated: the components of `√m·v` along the orthonormal mass-weighted
/// translation and rotation generators are removed, which zeroes the total
/// momentum and the angular momentum about the centre of mass together.
/// Periodic: the centre-of-mass velocity is subtracted.
pub(super) fn project(
    invariance: Invariance,
    structure: &Molecule,
    masses: &[f64],
    v: &mut [[f64; 3]],
) {
    match invariance {
        Invariance::Isolated => {
            let modes = RigidModes::mass_weighted(structure, masses);
            let mut weighted: Vec<f64> = v
                .iter()
                .zip(masses)
                .flat_map(|(vel, m)| vel.map(|c| c * m.sqrt()))
                .collect();
            modes.purge(&mut weighted);
            for ((vel, m), chunk) in v.iter_mut().zip(masses).zip(weighted.chunks_exact(3)) {
                for axis in 0..3 {
                    vel[axis] = chunk[axis] / m.sqrt();
                }
            }
        }
        Invariance::Periodic => {
            let total: f64 = masses.iter().sum();
            let mut momentum = [0.0; 3];
            for (vel, m) in v.iter().zip(masses) {
                for axis in 0..3 {
                    momentum[axis] += m * vel[axis];
                }
            }
            for vel in v.iter_mut() {
                for axis in 0..3 {
                    vel[axis] -= momentum[axis] / total;
                }
            }
        }
        Invariance::External => {}
    }
}

/// Maxwell–Boltzmann velocities at `kt`: each component normal with variance
/// `kT/m`, drawn atom by atom, x then y then z.
pub(super) fn maxwell_boltzmann(normal: &mut Normal, masses: &[f64], kt: f64) -> Vec<[f64; 3]> {
    masses
        .iter()
        .map(|m| {
            let sigma = (kt / m).sqrt();
            [
                sigma * normal.next(),
                sigma * normal.next(),
                sigma * normal.next(),
            ]
        })
        .collect()
}

/// Scale `v` so its instantaneous temperature over `dof` is exactly `kt`.
/// Velocities with no kinetic energy, or a zero target, are left at rest.
pub(super) fn rescale_to(v: &mut [[f64; 3]], masses: &[f64], kt: f64, dof: usize) {
    let kinetic = kinetic(masses, v);
    if kinetic <= 0.0 || kt <= 0.0 {
        for vel in v.iter_mut() {
            *vel = [0.0; 3];
        }
        return;
    }
    let factor = (0.5 * dof as f64 * kt / kinetic).sqrt();
    for vel in v.iter_mut() {
        for c in vel.iter_mut() {
            *c *= factor;
        }
    }
}

/// `½ Σ m v²`, summed in atom order.
pub(super) fn kinetic(masses: &[f64], v: &[[f64; 3]]) -> f64 {
    0.5 * v
        .iter()
        .zip(masses)
        .map(|(vel, m)| m * (vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2]))
        .sum::<f64>()
}
