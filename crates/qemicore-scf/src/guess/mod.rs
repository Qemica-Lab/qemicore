//! Initial guesses.
//!
//! `InitialGuessProvider` is the trait `qemicore-ai` implements
//! under the never-worse fallback guarantee; the deterministic
//! guesses here remain the default and the fallback.
//!
//! # Why the guess is not a detail
//!
//! SCF is a fixed-point iteration with more than one fixed point. A converged
//! result is stationary, but nothing about convergence guarantees it is the
//! *lowest* stationary point — and the starting density decides which one the
//! iteration finds. Standard guesses sometimes
//! converge silently to the wrong SCF solution on difficult systems.
//!
//! This is not hypothetical here. With the bare core-Hamiltonian guess, N2 at
//! its equilibrium bond length converged cleanly (residual 3e-10) to
//! `-106.767` Ha, while the same code at a slightly shorter bond found
//! `-107.420` — a non-monotonic potential curve produced by hopping between
//! solution branches, with no warning at any geometry. The energy was wrong by
//! 0.65 Ha and every convergence check was green.

pub mod core;
pub mod guided;
pub mod gwh;
pub mod provider;
pub mod sad;

pub use provider::{Guess, GuessInputs, InitialGuessProvider, seed};

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_ints::IntegralEngine;
use qemicore_mol::{Molecule, Occupation};
use qemicore_tensor::dense::Matrix;

use crate::driver::{density_from_coefficients, diagonalize};

/// Which initial guess to build the first density from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InitialGuess {
    /// Diagonalize the bare core Hamiltonian.
    ///
    /// Cheap and simple, but it neglects electron repulsion entirely, so its
    /// orbital ordering can differ from the converged one — which is how it
    /// steers the iteration onto the wrong branch.
    Core,
    /// Generalized Wolfsberg–Helmholz.
    ///
    /// Scales the off-diagonal core elements by the overlap,
    /// `F_ij = ½ k S_ij (H_ii + H_jj)` with `k = 1.75`, which crudely mimics the
    /// screening the core guess omits. It costs one extra matrix build and is
    /// dramatically more reliable than the core guess.
    Gwh,
    /// Superposition of atomic densities.
    ///
    /// Converges each element present as a spherically averaged isolated atom
    /// and lays those densities down the block diagonal, so the molecule starts
    /// with its electrons already roughly where they belong. See [`sad`].
    ///
    /// The default. It is the most expensive of the three — one small SCF per
    /// *element* — but that cost is microseconds against the molecular integral
    /// build, and it is the only guess that resolves the degenerate-shell
    /// failures the other two leave behind.
    #[default]
    Sad,
}

/// Build the initial alpha and beta densities.
///
/// Densities rather than a Fock matrix, because [`InitialGuess::Sad`] produces
/// one directly and has no operator to hand back. The other two reach the same
/// place by diagonalizing their matrix and occupying the result, so the drivers
/// see one shape regardless of which guess ran.
///
/// # Errors
/// Propagates integral, linear-algebra, and cancellation failures.
pub fn initial_density(
    ctx: &Ctx,
    guess: InitialGuess,
    mol: &Molecule,
    basis: &BasisSet,
    engine: &dyn IntegralEngine,
    h_core: &Matrix<f64>,
    overlap: &Matrix<f64>,
    x: &Matrix<f64>,
    occ: Occupation,
) -> Result<(Matrix<f64>, Matrix<f64>)> {
    ctx.check_cancelled()?;
    let nbf = h_core.rows();

    let fock = match guess {
        InitialGuess::Core => h_core.clone(),
        InitialGuess::Gwh => gwh::build(h_core, overlap)?,
        InitialGuess::Sad => {
            let density = sad::build(ctx, mol, basis, engine)?;
            // A non-finite guess would poison every subsequent iteration, and an
            // atomic SCF that misbehaved is not a reason to fail a molecular
            // calculation that has not started. Fall back rather than propagate.
            if density.as_slice().iter().all(|v| v.is_finite()) {
                // Split the spin-summed atomic density evenly. The atoms were
                // spherically averaged, so there is no spin polarization in them
                // to preserve; UHF finds any it wants from here.
                let half = density.axpy(-0.5, &density)?;
                return Ok((half.clone(), half));
            }
            gwh::build(h_core, overlap)?
        }
    };

    let (_, coefficients) = diagonalize(ctx, &fock, x)?;
    Ok((
        density_from_coefficients(&coefficients, occ.alpha, nbf, 1.0),
        density_from_coefficients(&coefficients, occ.beta, nbf, 1.0),
    ))
}
