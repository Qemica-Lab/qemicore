//! Level shifting: raise the virtual orbitals to damp the SCF step.
//!
//! # What it does
//!
//! Add a constant `b` to every virtual orbital energy, leaving the occupied ones
//! alone. The occupied–virtual gap widens by `b`, and since the size of the
//! orbital rotation each cycle scales roughly as `1/(ε_a − ε_i)`, the step
//! shrinks. A system whose SCF oscillates because it keeps overshooting a small
//! gap stops overshooting.
//!
//! # Why it does not change the answer
//!
//! This is the property that makes level shifting safe to leave on, and it is
//! worth being precise about. At convergence the density commutes with the Fock
//! matrix, so the occupied space is spanned by eigenvectors. Adding
//! `b·(1 − D)` — a multiple of the projector onto the *virtual* space — leaves
//! every occupied eigenvector an eigenvector with an unchanged eigenvalue, and
//! moves only the virtual eigenvalues. The occupied space, and hence the density
//! and the energy, are fixed points of the shifted problem exactly when they are
//! fixed points of the unshifted one.
//!
//! Two consequences follow, and both are handled by the callers. The converged
//! *orbital energies* are shifted for virtuals, so the drivers diagonalize the
//! unshifted Fock matrix before returning. And the convergence test must use the
//! unshifted commutator, or a shift would look like convergence.
//!
//! # Cost
//!
//! It slows the approach once the iteration is close, because it damps steps
//! that no longer need damping. That is why it is off by default and is a knob
//! for systems that need it, not a global default.

use qemicore_common::Result;
use qemicore_tensor::dense::Matrix;

/// The occupied-space projector in the orthonormal basis, `Xᵀ S P Sᵀ X`.
///
/// `density` is the *single-spin* density `C_occ C_occᵀ` — half the closed-shell
/// density. The identity `C_occ = X C̃_occ` with `Xᵀ S X = I` makes this exactly
/// `C̃_occ C̃_occᵀ`, which is the projector wanted, and it holds unchanged when
/// linear dependencies have made `X` rectangular.
///
/// # Errors
/// Propagates matrix multiplication failures.
pub fn occupied_projector(
    x: &Matrix<f64>,
    overlap: &Matrix<f64>,
    density: &Matrix<f64>,
) -> Result<Matrix<f64>> {
    let sx = overlap.matmul(x)?;
    sx.transpose().matmul(density)?.matmul(&sx)
}

/// Apply `F̃ ← F̃ + b (I − D)` in the orthonormal basis.
///
/// # Errors
/// Propagates matrix failures.
pub fn apply(fock_ortho: &Matrix<f64>, projector: &Matrix<f64>, shift: f64) -> Result<Matrix<f64>> {
    let virtual_projector = Matrix::identity(projector.rows()).axpy(-1.0, projector)?;
    fock_ortho.axpy(shift, &virtual_projector)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_common::ctx::Ctx;
    use qemicore_tensor::linalg;

    /// A two-level model: overlap `S`, one occupied orbital, one virtual.
    fn model() -> (Matrix<f64>, Matrix<f64>, Matrix<f64>) {
        let mut overlap = Matrix::identity(2);
        overlap.set(0, 1, 0.3);
        overlap.set(1, 0, 0.3);
        let x = linalg::sqrt_inv_sym(&Ctx::new(), &overlap, 1e-10).expect("X");

        // Occupied orbital: the lower eigenvector of a model Fock matrix.
        let mut fock = Matrix::zeros(2, 2);
        fock.set(0, 0, -1.0);
        fock.set(1, 1, 0.5);
        fock.set(0, 1, -0.2);
        fock.set(1, 0, -0.2);
        (overlap, x, fock)
    }

    /// The projector must be idempotent and have the right trace — one occupied
    /// orbital means `Tr D = 1`, whatever basis it is expressed in.
    #[test]
    fn the_projector_is_idempotent_with_the_electron_count_as_its_trace() {
        let (overlap, x, fock) = model();
        let f_ortho = x
            .transpose()
            .matmul(&fock)
            .expect("m")
            .matmul(&x)
            .expect("m");
        let (_, c_ortho) = linalg::eigh(&Ctx::new(), &f_ortho).expect("eigh");
        let c = x.matmul(&c_ortho).expect("C");

        let mut density = Matrix::zeros(2, 2);
        for mu in 0..2 {
            for nu in 0..2 {
                density.set(mu, nu, c.get(mu, 0) * c.get(nu, 0));
            }
        }

        let d = occupied_projector(&x, &overlap, &density).expect("projector");
        let trace: f64 = (0..d.rows()).map(|i| d.get(i, i)).sum();
        assert!((trace - 1.0).abs() < 1e-13, "trace {trace}");

        let squared = d.matmul(&d).expect("D²");
        let error = squared.axpy(-1.0, &d).expect("D²−D").max_abs();
        assert!(error < 1e-13, "not idempotent, off by {error:e}");
    }

    /// The defining behaviour: virtual eigenvalues move by exactly the shift,
    /// occupied ones do not move at all.
    #[test]
    fn the_shift_moves_virtual_energies_and_leaves_occupied_ones() {
        let (overlap, x, fock) = model();
        let f_ortho = x
            .transpose()
            .matmul(&fock)
            .expect("m")
            .matmul(&x)
            .expect("m");
        let (energies, c_ortho) = linalg::eigh(&Ctx::new(), &f_ortho).expect("eigh");
        let c = x.matmul(&c_ortho).expect("C");

        let mut density = Matrix::zeros(2, 2);
        for mu in 0..2 {
            for nu in 0..2 {
                density.set(mu, nu, c.get(mu, 0) * c.get(nu, 0));
            }
        }
        let d = occupied_projector(&x, &overlap, &density).expect("projector");

        let shift = 0.75;
        let shifted = apply(&f_ortho, &d, shift).expect("shift");
        let (moved, _) = linalg::eigh(&Ctx::new(), &shifted).expect("eigh");

        assert!(
            (moved[0] - energies[0]).abs() < 1e-13,
            "occupied energy moved from {} to {}",
            energies[0],
            moved[0]
        );
        assert!(
            (moved[1] - energies[1] - shift).abs() < 1e-13,
            "virtual energy moved from {} to {}, expected {}",
            energies[1],
            moved[1],
            energies[1] + shift
        );
    }

    /// A zero shift must be a no-op, so leaving the feature off costs nothing
    /// and cannot perturb the determinism contract.
    #[test]
    fn a_zero_shift_changes_nothing() {
        let (overlap, x, fock) = model();
        let f_ortho = x
            .transpose()
            .matmul(&fock)
            .expect("m")
            .matmul(&x)
            .expect("m");
        let density = Matrix::zeros(2, 2);
        let d = occupied_projector(&x, &overlap, &density).expect("projector");
        let shifted = apply(&f_ortho, &d, 0.0).expect("shift");
        assert_eq!(shifted.as_slice(), f_ortho.as_slice());
    }
}
