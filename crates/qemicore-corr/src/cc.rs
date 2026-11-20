//! Coupled-cluster theory on a closed-shell reference.
//!
//! The methods here, each its own module with its own card:
//!
//! - [`ccsd`], the iterative singles-and-doubles model, and [`triples`], the
//!   perturbative `(T)` correction evaluated from converged CCSD amplitudes:
//!   together CCSD(T), over dense four-index integrals;
//! - [`factorized`], the same two from three-index factors — density-fitted
//!   or Cholesky-decomposed integrals — with neither the `nbf⁴` array, the
//!   `v⁴` block nor the `o·v³` block;
//! - [`pno`], CCSD(T) with the amplitudes restricted to pair natural
//!   orbitals of localised occupied orbitals, in projected-atomic-orbital
//!   domains on three-index factors ([`pno::domain`]);
//! - [`eom`], equation-of-motion CCSD for excitation energies and transition
//!   properties on a converged ground state, with singlets also from
//!   three-index factors in [`eom::factorized`].
//!
//! Open shells are in [`unrestricted`]: CCSD and `(T)` for a determinant with
//! separate α and β orbitals, with its own reference type. Everything else in
//! this module refuses unequal α and β occupations by name.
//!
//! One function evaluates the CCSD residual for all of them that solve it.
//!
//! # What a reference is, here
//!
//! MP2 takes orbitals and orbital energies and trusts that they belong
//! together. Coupled cluster does not get to: its amplitude equations contain
//! the whole Fock matrix, and what a caller believes about their orbitals —
//! that they are orthonormal, that they diagonalise the Fock operator, that
//! the occupied–virtual block vanishes — changes which equations are being
//! solved. So [`Reference`] carries the *Hamiltonian* (core matrix, overlap,
//! two-electron integrals) beside the orbitals, and everything else is
//! computed from those and measured:
//!
//! - orthonormality `CᵀSC = 1` is checked, and refused when it fails;
//! - the Fock matrix is built from the orbitals' own density, so no orbital
//!   energy is taken on trust;
//! - the Brillouin condition `f_ia = 0` and the canonical condition
//!   `f_ij = ε_i δ_ij`, `f_ab = ε_a δ_ab` are *measured* and reported. CCSD
//!   keeps every Fock term and so is correct without either; `(T)`, whose
//!   closed formula assumes both, refuses a reference that violates them.
//!
//! The energy of the reference determinant comes out of the same build and is
//! returned, so a caller holding an SCF energy can verify that the Hamiltonian
//! it passed is the one its orbitals were converged in.
//!
//! # Storage, stated plainly
//!
//! This first form holds the molecular-orbital integrals as dense four-index
//! blocks, the `v⁴` particle block included, and builds them from the dense
//! `nbf⁴` atomic-orbital array through [`crate::ao2mo::full`]. That is
//! `O(N⁴)` memory with no factorisation, bounded by [`MAX_ACTIVE_ORBITALS`]
//! and admitted against the context's memory budget before anything is
//! allocated. Density-fitted or Cholesky-decomposed integrals, and a
//! particle ladder evaluated from them, are what lift that ceiling: that is
//! [`factorized`], which takes three-index factors in place of the array,
//! forms neither it nor the `v⁴` block, and solves these same equations —
//! the residual and the triples kernel are shared with it, not repeated.

use qemicore_tensor::dense::Matrix;

#[cfg(test)]
mod former;
mod system;
mod tensor;

pub mod ccsd;
pub mod eom;
pub mod factorized;
pub mod frozen_natural;
pub mod pno;
pub mod triples;
pub mod unrestricted;

pub use ccsd::{CcsdResult, CcsdSettings};
pub use triples::TriplesResult;

/// Largest number of correlated orbitals (active occupied plus virtual) the
/// dense form accepts.
///
/// A ceiling on the algorithm rather than on the machine: at 128 orbitals one
/// `n⁴` array is 2.1 GiB and two are alive while the integral blocks are
/// sorted. A larger problem belongs to a factorised implementation, and
/// refusing it by name is better than discovering the limit as an allocation
/// failure an hour in.
pub const MAX_ACTIVE_ORBITALS: usize = 128;

/// Largest deviation of `CᵀSC` from the identity that still counts as an
/// orthonormal orbital set.
pub const ORTHONORMALITY_TOLERANCE: f64 = 1e-8;

/// Largest Fock element, in Hartree, that still counts as zero when deciding
/// whether a reference is canonical Hartree–Fock: `|f_ia|`, and `|f_ij|`,
/// `|f_ab|` off the diagonal.
///
/// A converged SCF leaves these at the scale of its own convergence
/// threshold, a hundred times below this. CCSD does not use the tolerance at
/// all — it carries the terms — so it only decides what `(T)` accepts and
/// whether an MP2 energy is reported.
pub const CANONICAL_TOLERANCE: f64 = 1e-6;

/// A closed-shell reference determinant and the Hamiltonian it lives in.
///
/// Everything is in the atomic-orbital basis except the orbitals themselves.
/// The one-electron matrix is whatever the reference was converged with —
/// kinetic plus nuclear attraction for a plain molecule, with any external
/// field, effective core potential or scalar-relativistic correction already
/// in it; this module cannot tell and does not need to.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// One-electron Hamiltonian, `nbf × nbf`, symmetric.
    pub core_hamiltonian: &'a Matrix<f64>,
    /// Overlap matrix, `nbf × nbf`, symmetric.
    pub overlap: &'a Matrix<f64>,
    /// Two-electron integrals `(μν|λσ)`, chemists' notation, flat `nbf⁴`,
    /// indexed `((μ·n + ν)·n + λ)·n + σ`.
    pub eri: &'a [f64],
    /// Orbital coefficients, `nbf × nmo`, orbitals in columns, occupied
    /// columns first.
    pub coefficients: &'a Matrix<f64>,
    /// Occupied α orbitals: columns `..alpha`.
    pub alpha: usize,
    /// Occupied β orbitals. Equal to `alpha` for the closed shell this module
    /// implements; anything else is an open-shell reference and is refused by
    /// name.
    pub beta: usize,
}
