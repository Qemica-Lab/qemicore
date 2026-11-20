//! Removing rigid-body motion from a step.
//!
//! # The problem
//!
//! In Cartesian coordinates the energy is exactly flat along six directions:
//! three translations and three rotations (five for a linear molecule, three
//! for a single atom). The Hessian is singular there and the gradient is zero
//! there — analytically. Numerically neither is exact, so an unprojected step
//! picks up a rigid-body component: the molecule drifts and turns while it
//! optimizes.
//!
//! That is harmless for the energy and corrosive for everything else. The
//! displacement convergence criteria measure a step that is mostly rotation and
//! report no progress. The BFGS update learns curvature for a direction that
//! has none, and a near-singular Hessian is where a quasi-Newton step becomes
//! enormous. The final coordinates are in a frame nobody chose, which makes two
//! optimizations of the same molecule hard to compare — including the test that
//! says perturbed starting structures reach the same minimum.
//!
//! # The fix
//!
//! Build an orthonormal basis of the rigid-body subspace and project it out of
//! both the gradient and the Hessian. What is left is the `3N − 6` dimensional
//! space where the energy actually varies.
//!
//! The **rank is discovered, not assumed**. A linear molecule has five
//! rigid-body modes because rotation about its own axis moves no atom; a single
//! atom has three. Gram–Schmidt with a drop threshold finds that by itself, and
//! hard-coding six would leave a linear molecule with a spurious mode whose
//! projection removes a real degree of freedom — a bend, exactly the coordinate
//! that takes a linear structure off axis.

use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

/// Norm below which a candidate mode is discarded during orthogonalization.
///
/// A rotation generator that survives orthogonalization against the
/// translations with a norm this small is not a distinct motion — it is the
/// axis of a linear molecule, where the raw generator is identically zero. The
/// value is far above the rounding of an `O(1)` Gram–Schmidt and far below any
/// genuine mode, so nothing sits near it.
const DROP: f64 = 1e-6;

/// An orthonormal basis for the translations and rotations of one geometry.
#[derive(Debug, Clone)]
pub struct RigidModes {
    /// Orthonormal vectors of length `3N`.
    basis: Vec<Vec<f64>>,
    /// Cartesian dimension, `3N`.
    dimension: usize,
}

impl RigidModes {
    /// Build the basis for this geometry, in plain Cartesian displacements.
    ///
    /// What a geometry optimization needs: the step it takes is a Cartesian
    /// displacement, so the modes it must not step along are the Cartesian
    /// rigid-body ones.
    #[must_use]
    pub fn of(mol: &Molecule) -> Self {
        Self::weighted(mol, &vec![1.0; mol.atoms.len()])
    }

    /// Build the basis in **mass-weighted** coordinates.
    ///
    /// What a vibrational analysis needs, and it is a different subspace. The
    /// eigenvectors of a mass-weighted Hessian live in coordinates `q = √m · x`,
    /// where a uniform translation is not `(1,1,…,1)` but `(√m₁,√m₁,√m₁,√m₂,…)`
    /// — so projecting the *Cartesian* rigid modes out of a mass-weighted
    /// Hessian removes the wrong six directions and leaves six wrong
    /// frequencies mixed into the real ones.
    ///
    /// Rotations are taken about the **centre of mass** for the same reason
    /// rather than the centroid: only there do the mass-weighted rotation
    /// generators come out orthogonal to the translations, which is what makes
    /// the rank count trustworthy.
    ///
    /// `masses` are in electron masses, one per atom, in input order.
    #[must_use]
    pub fn mass_weighted(mol: &Molecule, masses: &[f64]) -> Self {
        let roots: Vec<f64> = masses.iter().map(|m| m.sqrt()).collect();
        Self::weighted(mol, &roots)
    }

    /// The shared construction. `weight[i]` scales atom `i`'s contribution and
    /// the origin is the weighted centroid — which is the centroid for unit
    /// weights and the centre of mass for `√m`.
    ///
    /// The choice of origin does not change the *span* — a rotation about
    /// another point differs from one about the centroid by a translation, and
    /// translations are already in the set — but it keeps the generators
    /// `O(molecular size)` rather than `O(distance from origin)`, so a structure
    /// far from the origin does not arrive with rotation vectors that swamp the
    /// translations.
    fn weighted(mol: &Molecule, weight: &[f64]) -> Self {
        let n = mol.atoms.len();
        let dimension = 3 * n;
        // The weighted centroid. With `√m` weights the translation vector is
        // `√m` per component, so the centre that makes rotations orthogonal to
        // it is the one weighted by `√m · √m = m` — the centre of mass.
        let total: f64 = weight.iter().map(|w| w * w).sum();
        let mut centre = [0.0; 3];
        for (atom, w) in mol.atoms.iter().zip(weight) {
            let share = w * w / total;
            centre[0] += atom.position.x * share;
            centre[1] += atom.position.y * share;
            centre[2] += atom.position.z * share;
        }

        let mut candidates: Vec<Vec<f64>> = Vec::with_capacity(6);
        for axis in 0..3 {
            let mut t = vec![0.0; dimension];
            for (i, w) in weight.iter().enumerate() {
                t[3 * i + axis] = *w;
            }
            candidates.push(t);
        }
        for axis in 0..3 {
            let mut omega = [0.0; 3];
            omega[axis] = 1.0;
            let mut r = vec![0.0; dimension];
            for (i, (atom, w)) in mol.atoms.iter().zip(weight).enumerate() {
                let d = [
                    atom.position.x - centre[0],
                    atom.position.y - centre[1],
                    atom.position.z - centre[2],
                ];
                r[3 * i] = w * (omega[1] * d[2] - omega[2] * d[1]);
                r[3 * i + 1] = w * (omega[2] * d[0] - omega[0] * d[2]);
                r[3 * i + 2] = w * (omega[0] * d[1] - omega[1] * d[0]);
            }
            candidates.push(r);
        }

        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(6);
        for mut candidate in candidates {
            for kept in &basis {
                let overlap: f64 = kept.iter().zip(&candidate).map(|(a, b)| a * b).sum();
                for (c, k) in candidate.iter_mut().zip(kept) {
                    *c -= overlap * k;
                }
            }
            let norm = candidate.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > DROP {
                for c in &mut candidate {
                    *c /= norm;
                }
                basis.push(candidate);
            }
        }

        Self { basis, dimension }
    }

    /// Number of rigid-body modes found: six, five for a linear molecule, three
    /// for a single atom.
    #[must_use]
    pub fn count(&self) -> usize {
        self.basis.len()
    }

    /// Dimension of the space this acts on, `3N`.
    #[must_use]
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Extend the purged subspace by further directions — the Wilson rows of
    /// held coordinates — orthonormalized against what is already there.
    ///
    /// A row that lies inside the subspace already (or is zero) is dropped
    /// rather than kept as noise, by the same threshold the rigid generators
    /// use; two constraints on one coordinate therefore purge it once.
    #[must_use]
    pub fn with_rows(mut self, rows: &[Vec<f64>]) -> Self {
        for row in rows {
            let mut v = row.clone();
            for mode in &self.basis {
                let overlap: f64 = mode.iter().zip(&v).map(|(a, b)| a * b).sum();
                for (x, m) in v.iter_mut().zip(mode) {
                    *x -= overlap * m;
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > DROP {
                for x in &mut v {
                    *x /= norm;
                }
                self.basis.push(v);
            }
        }
        self
    }

    /// Remove the rigid-body component of a vector, in place.
    pub fn purge(&self, v: &mut [f64]) {
        for mode in &self.basis {
            let overlap: f64 = mode.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
            for (x, m) in v.iter_mut().zip(mode) {
                *x -= overlap * m;
            }
        }
    }

    /// How much of `v` lies inside the rigid-body subspace, as a fraction of its
    /// squared norm.
    ///
    /// Used to tell a rigid-body eigenvector of a projected Hessian from a
    /// genuine vibration. Classifying by eigenvalue instead — "the six closest
    /// to zero are the rigid ones" — is what everyone writes first and it fails
    /// on exactly the molecules that matter: a floppy torsion near 10 cm⁻¹ has
    /// a smaller eigenvalue than a rigid mode carrying numerical noise, so the
    /// real mode gets discarded and a spurious one reported in its place.
    #[must_use]
    pub fn rigid_fraction(&self, v: &[f64]) -> f64 {
        let norm: f64 = v.iter().map(|x| x * x).sum();
        if norm <= 0.0 {
            return 0.0;
        }
        let inside: f64 = self
            .basis
            .iter()
            .map(|mode| {
                let overlap: f64 = mode.iter().zip(v).map(|(a, b)| a * b).sum();
                overlap * overlap
            })
            .sum();
        inside / norm
    }

    /// `vᵀ M v` for each rigid-body mode `v`.
    ///
    /// The curvature a matrix claims along directions that should have none.
    /// Applied to an **unprojected** Hessian this is a real diagnostic: it is
    /// zero at a stationary point and not otherwise. Applied to a projected one
    /// it is zero by construction and says nothing, which is the trap it exists
    /// to avoid — see [`crate::vibrations`].
    #[must_use]
    pub fn rayleigh(&self, m: &Matrix<f64>) -> Vec<f64> {
        self.basis
            .iter()
            .map(|v| {
                (0..self.dimension)
                    .map(|i| v[i] * (0..self.dimension).map(|j| m.get(i, j) * v[j]).sum::<f64>())
                    .sum()
            })
            .collect()
    }

    /// The projector `P = I − VVᵀ` onto the non-rigid subspace.
    ///
    /// Symmetric and idempotent, both tested. Built explicitly rather than
    /// applied implicitly because the Hessian needs `P H P` and there is no
    /// reason to hand-roll a matrix triple product the tensor layer already has.
    #[must_use]
    pub fn projector(&self) -> Matrix<f64> {
        let n = self.dimension;
        let mut p = Matrix::identity(n);
        for mode in &self.basis {
            for i in 0..n {
                for j in 0..n {
                    p.set(i, j, p.get(i, j) - mode[i] * mode[j]);
                }
            }
        }
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_mol::{Atom, Point};

    fn molecule(atoms: Vec<(&str, [f64; 3])>) -> Molecule {
        Molecule::new(
            atoms
                .into_iter()
                .map(|(s, p)| Atom::new(s, Point::bohr(p[0], p[1], p[2])).expect("atom"))
                .collect(),
            0,
            1,
        )
        .expect("molecule")
    }

    fn water() -> Molecule {
        molecule(vec![
            ("O", [0.0, 0.0, 0.0]),
            ("H", [0.0, 1.43, 1.11]),
            ("H", [0.0, -1.43, 1.11]),
        ])
    }

    #[test]
    fn a_bent_molecule_has_six_rigid_modes() {
        assert_eq!(RigidModes::of(&water()).count(), 6);
    }

    /// The rank is discovered rather than assumed, and this is the case that
    /// makes the difference: rotation about a linear molecule's own axis moves
    /// no atom, so there are five modes. Projecting six would remove a bend —
    /// the coordinate that takes the structure off axis, and the only
    /// interesting one it has.
    #[test]
    fn a_linear_molecule_has_five() {
        let carbon_dioxide = molecule(vec![
            ("O", [0.0, 0.0, -2.2]),
            ("C", [0.0, 0.0, 0.0]),
            ("O", [0.0, 0.0, 2.2]),
        ]);
        assert_eq!(RigidModes::of(&carbon_dioxide).count(), 5);
    }

    /// A single atom can only translate, so the projector annihilates
    /// everything and no step exists. `rfo::run` returns before reaching here,
    /// but the rank is what says so.
    #[test]
    fn a_single_atom_has_three() {
        let modes = RigidModes::of(&molecule(vec![("Ne", [0.3, -1.0, 2.0])]));
        assert_eq!(modes.count(), 3);
        assert_eq!(modes.dimension(), 3);
    }

    #[test]
    fn the_basis_is_orthonormal() {
        let modes = RigidModes::of(&water());
        for (i, a) in modes.basis.iter().enumerate() {
            for (j, b) in modes.basis.iter().enumerate() {
                let overlap: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
                let expected = f64::from(u8::from(i == j));
                assert!(
                    (overlap - expected).abs() < 1e-12,
                    "<{i}|{j}> = {overlap:.3e}, expected {expected}"
                );
            }
        }
    }

    /// A pure translation is entirely rigid-body, so nothing survives.
    #[test]
    fn a_translation_projects_to_nothing() {
        let modes = RigidModes::of(&water());
        let mut v = vec![0.0; modes.dimension()];
        for i in 0..3 {
            v[3 * i + 1] = 0.7;
        }
        modes.purge(&mut v);
        let worst = v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        assert!(worst < 1e-12, "a translation must not survive: {worst:.3e}");
    }

    /// A bend is not rigid-body motion, so it must survive untouched in norm.
    /// Asserted because a projector that removed everything would pass the test
    /// above and be useless.
    #[test]
    fn an_internal_distortion_survives() {
        let modes = RigidModes::of(&water());
        let mut v = vec![0.0; modes.dimension()];
        v[4] = 0.1;
        v[7] = -0.1;
        let before = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        modes.purge(&mut v);
        let after = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(
            after > 0.5 * before,
            "a symmetric bend is not rigid-body motion: {before:.3e} -> {after:.3e}"
        );
    }

    #[test]
    fn the_projector_is_symmetric_and_idempotent() {
        let p = RigidModes::of(&water()).projector();
        assert!(p.is_symmetric(1e-12), "P must be symmetric");
        let pp = p.matmul(&p).expect("P*P");
        for i in 0..p.rows() {
            for j in 0..p.cols() {
                assert!(
                    (pp.get(i, j) - p.get(i, j)).abs() < 1e-12,
                    "P is not idempotent at ({i},{j})"
                );
            }
        }
    }
}
