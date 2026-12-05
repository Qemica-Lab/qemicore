//! Bond lengths held fixed along a trajectory.
//!
//! The fastest motion in a molecule sets the time step, and that motion is
//! almost always the stretch of a bond to hydrogen (a period near 10 fs).
//! Holding those lengths at their starting values removes it, and the step
//! can then follow the next fastest motion instead.
//!
//! The scheme is RATTLE (Andersen 1983), the velocity-Verlet form of SHAKE
//! (Ryckaert, Ciccotti and Berendsen 1977). After the drift the positions
//! are moved back onto the constraints along the bond directions *before*
//! the drift, and the same displacement over the step is added to the
//! velocities; after the second half kick the component of each bonded
//! pair's relative velocity along its bond is removed. Both are solved one
//! constraint at a time, repeated until every constraint holds
//! ([`TOLERANCE`]). Constraint forces act along a fixed length and do no
//! work, so the conserved quantity of the unconstrained integrator stays
//! conserved; each constraint removes one degree of freedom.
//!
//! What it does not do: angles, or the correction of free energies for the
//! removed motion (a constrained ensemble is not the unconstrained one: the
//! constrained lengths do not fluctuate, and averages that depend on them
//! differ).

use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;

/// Relative error a constraint may be left with: `|r² − d²| / d²` for a
/// length, `|v·r| / d²` times the step for a velocity.
pub const TOLERANCE: f64 = 1e-12;

/// Sweeps over the constraints before the solve is given up.
pub const MAX_SWEEPS: usize = 500;

/// Bonds closer than this fraction of the covalent-radius sum count as bonds
/// to hydrogen in [`hydrogen_bonds`].
pub const BOND_FRACTION: f64 = 1.3;

fn invalid(message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: "md.constraints".into(),
        message: message.into(),
    }
}

fn separation(structure: &Molecule, i: usize, j: usize) -> [f64; 3] {
    let (a, b) = (structure.atoms[i].position, structure.atoms[j].position);
    [a.x - b.x, a.y - b.y, a.z - b.z]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The bonds between a hydrogen and a heavier atom in `structure`: each
/// hydrogen with its nearest non-hydrogen atom, when that atom is within
/// [`BOND_FRACTION`] of the two covalent radii's sum. A hydrogen bonded to
/// nothing heavier (H₂) gets no constraint.
///
/// # Errors
/// [`QError::InvalidInput`] for an element without a covalent radius.
pub fn hydrogen_bonds(structure: &Molecule) -> Result<Vec<[usize; 2]>> {
    let radii = qemicore_mol::radii::cordero();
    let radius = |z: u32| {
        radii
            .get(z)
            .ok_or_else(|| invalid(format!("no covalent radius for Z = {z}")))
    };
    let mut bonds = Vec::new();
    for (h, atom) in structure.atoms.iter().enumerate() {
        if atom.z != 1 {
            continue;
        }
        let mut nearest: Option<(usize, f64)> = None;
        for (other, heavy) in structure.atoms.iter().enumerate() {
            if heavy.z == 1 {
                continue;
            }
            let s = separation(structure, h, other);
            let distance = dot(s, s).sqrt();
            if distance < BOND_FRACTION * (radius(1)? + radius(heavy.z)?)
                && nearest.is_none_or(|(_, least)| distance < least)
            {
                nearest = Some((other, distance));
            }
        }
        if let Some((heavy, _)) = nearest {
            bonds.push([heavy, h]);
        }
    }
    Ok(bonds)
}

/// The constrained pairs of one run and the lengths they are held at.
#[derive(Debug, Clone)]
pub(super) struct Bonds {
    pairs: Vec<[usize; 2]>,
    /// Squared lengths, bohr².
    squared: Vec<f64>,
}

impl Bonds {
    /// The constraints of `pairs` at the lengths they have in `structure`.
    pub(super) fn new(structure: &Molecule, pairs: &[[usize; 2]]) -> Result<Self> {
        let atoms = structure.atoms.len();
        let mut squared = Vec::with_capacity(pairs.len());
        for (index, &[i, j]) in pairs.iter().enumerate() {
            if i >= atoms || j >= atoms || i == j {
                return Err(invalid(format!(
                    "pair {index} ({i}, {j}) does not name two different atoms of {atoms}"
                )));
            }
            if pairs[..index]
                .iter()
                .any(|&[a, b]| (a, b) == (i, j) || (a, b) == (j, i))
            {
                return Err(invalid(format!("pair ({i}, {j}) is given twice")));
            }
            let s = separation(structure, i, j);
            let d2 = dot(s, s);
            if d2 <= 0.0 || !d2.is_finite() {
                return Err(invalid(format!("atoms {i} and {j} coincide")));
            }
            squared.push(d2);
        }
        Ok(Self {
            pairs: pairs.to_vec(),
            squared,
        })
    }

    pub(super) fn count(&self) -> usize {
        self.pairs.len()
    }

    /// Move the drifted `structure` back onto the constraints along the bond
    /// directions of `before` (the positions the drift started from), and
    /// add the displacement over `dt` to the velocities.
    pub(super) fn positions(
        &self,
        structure: &mut Molecule,
        before: &Molecule,
        v: &mut [[f64; 3]],
        masses: &[f64],
        dt: f64,
    ) -> Result<()> {
        for _ in 0..MAX_SWEEPS {
            let mut worst = 0.0_f64;
            for (&[i, j], &d2) in self.pairs.iter().zip(&self.squared) {
                let s = separation(structure, i, j);
                let excess = dot(s, s) - d2;
                worst = worst.max(excess.abs() / d2);
                if excess.abs() <= TOLERANCE * d2 {
                    continue;
                }
                let old = separation(before, i, j);
                let (wi, wj) = (1.0 / masses[i], 1.0 / masses[j]);
                let along = dot(s, old);
                if along.abs() < 1e-3 * d2 {
                    return Err(QError::Numeric {
                        operation: "md".into(),
                        message: format!(
                            "the bond between atoms {i} and {j} turned too far in one step to be \
                             held at its length; shorten the time step"
                        ),
                    });
                }
                let g = excess / (2.0 * (wi + wj) * along);
                for axis in 0..3 {
                    let (di, dj) = (-g * wi * old[axis], g * wj * old[axis]);
                    match axis {
                        0 => {
                            structure.atoms[i].position.x += di;
                            structure.atoms[j].position.x += dj;
                        }
                        1 => {
                            structure.atoms[i].position.y += di;
                            structure.atoms[j].position.y += dj;
                        }
                        _ => {
                            structure.atoms[i].position.z += di;
                            structure.atoms[j].position.z += dj;
                        }
                    }
                    v[i][axis] += di / dt;
                    v[j][axis] += dj / dt;
                }
            }
            if worst <= TOLERANCE {
                return Ok(());
            }
        }
        Err(QError::Numeric {
            operation: "md".into(),
            message: format!(
                "the bond-length constraints did not converge in {MAX_SWEEPS} sweeps; shorten \
                 the time step"
            ),
        })
    }

    /// Remove the component of each constrained pair's relative velocity
    /// along its bond. `dt` only sets the scale the residual is judged on.
    pub(super) fn velocities(
        &self,
        structure: &Molecule,
        v: &mut [[f64; 3]],
        masses: &[f64],
        dt: f64,
    ) -> Result<()> {
        for _ in 0..MAX_SWEEPS {
            let mut worst = 0.0_f64;
            for (&[i, j], &d2) in self.pairs.iter().zip(&self.squared) {
                let s = separation(structure, i, j);
                let relative = [v[i][0] - v[j][0], v[i][1] - v[j][1], v[i][2] - v[j][2]];
                let rate = dot(s, relative);
                worst = worst.max(rate.abs() * dt / d2);
                if rate.abs() * dt <= TOLERANCE * d2 {
                    continue;
                }
                let (wi, wj) = (1.0 / masses[i], 1.0 / masses[j]);
                let k = rate / ((wi + wj) * d2);
                for axis in 0..3 {
                    v[i][axis] -= k * wi * s[axis];
                    v[j][axis] += k * wj * s[axis];
                }
            }
            if worst <= TOLERANCE {
                return Ok(());
            }
        }
        Err(QError::Numeric {
            operation: "md".into(),
            message: format!(
                "the velocity constraints did not converge in {MAX_SWEEPS} sweeps; shorten the \
                 time step"
            ),
        })
    }
}
