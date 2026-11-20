//! Coupled-cluster theory on an unrestricted reference: open shells.
//!
//! The closed-shell methods of the parent module take one set of orbitals,
//! each holding two electrons, and refuse anything else. A radical, a
//! triplet, or a bond stretched until the restricted determinant breaks has
//! no such determinant. The methods here take a determinant with separate α
//! and β orbitals and separate α and β electron counts:
//!
//! - [`ccsd`], unrestricted CCSD (UCCSD);
//! - [`triples`], the perturbative `(T)` correction on its amplitudes:
//!   together UCCSD(T).
//!
//! # What a reference is, here
//!
//! [`Reference`] is the parent module's reference with two orbital sets: the
//! Hamiltonian in atomic orbitals — core matrix, overlap, two-electron
//! integrals — and, for each spin, a coefficient matrix and the number of
//! occupied columns. As there, nothing about the orbitals is taken on trust.
//! Each spin's orbitals must be orthonormal; each spin's Fock matrix
//!
//! ```text
//! F_σ = h + J[P_α + P_β] − K[P_σ]
//! ```
//!
//! is rebuilt from the orbitals' own densities; and how far the determinant is
//! from a canonical UHF solution — the occupied–virtual block and the
//! off-diagonal parts of the other two, both spins — is measured and reported.
//!
//! Three kinds of determinant are therefore accepted, and told apart by
//! measurement, not by a flag:
//!
//! - **UHF**: both Fock matrices diagonal in their own orbitals. Everything
//!   here applies.
//! - **A closed shell** passed with the same orbitals for both spins
//!   ([`Reference::from_restricted`]). The unrestricted equations then
//!   reproduce the closed-shell ones, which is tested to `1e-9` Eh and is the
//!   main check on every term of both.
//! - **ROHF, or any other single determinant**: one orbital set with unequal
//!   occupations, or orbitals from another calculation. The occupied–virtual
//!   Fock blocks do not vanish; CCSD keeps every Fock term and is correct
//!   (ROHF-based UCCSD, in the unrestricted spin-orbital formalism — not the
//!   spin-restricted or spin-adapted open-shell coupled-cluster variants).
//!   `(T)` in its canonical form ([`triples::run`]) needs canonical orbitals
//!   and a vanishing occupied–virtual block, and refuses such a reference by
//!   name. ROHF-CCSD(T) is three steps: [`semicanonical`] rotates each
//!   spin's occupied and virtual orbitals until its Fock matrix is diagonal
//!   in both blocks, [`ccsd::run`] solves the amplitudes in those orbitals,
//!   and [`triples::run_semicanonical`] evaluates `(T)` with the term the
//!   remaining occupied–virtual block calls for (Watts, Gauss and Bartlett).
//!
//! # Spin
//!
//! An unrestricted determinant is not an eigenfunction of `S²`, and neither
//! is the coupled-cluster wavefunction built on it — though it is usually
//! much closer. Both are reported: `⟨S²⟩` of the reference determinant, the
//! value `S_z(S_z + 1)` a pure state of that `S_z` would have, and the
//! projected value `⟨Φ|S² e^T|Φ⟩` of the CCSD wavefunction (see
//! [`ccsd::UccsdResult::s_squared_projected`] for what that is and is not).
//!
//! # Frozen core
//!
//! One count applies to both spins: the lowest `n` α orbitals and the lowest
//! `n` β orbitals stay in the determinant and its Fock matrices and are absent
//! from every excitation. A count above either spin's occupation is refused;
//! freezing different numbers of α and β orbitals cannot be expressed.
//!
//! # Storage, stated plainly
//!
//! Dense, like the closed-shell first form, and larger. The molecular-orbital
//! integrals are three `n⁴` arrays — `(αα|αα)`, `(ββ|ββ)`, `(αα|ββ)` — built
//! from the dense `nbf⁴` atomic-orbital array and sorted into antisymmetrised
//! blocks, of which every spin-conserving one is stored (six per four-index
//! quantity; the `v⁴` particle block in its three canonical ones). For equal
//! α and β counts that is about six times the closed-shell CCSD's storage
//! and three times its particle ladder. [`MAX_ACTIVE_ORBITALS`] bounds it and
//! the context's memory budget admits it before anything is allocated.
//! The same two methods from density-fitted or Cholesky factors, with none
//! of those arrays, are [`factorized`].

use qemicore_tensor::dense::Matrix;

mod blocks;
mod system;

pub mod ccsd;
pub mod factorized;
pub mod semicanonical;
pub mod triples;

pub use ccsd::UccsdResult;
pub use triples::UtriplesResult;

/// Largest number of correlated orbitals of one spin (active occupied plus
/// virtual) the unrestricted dense form accepts.
///
/// A ceiling on the algorithm, as the parent module's is, and lower because
/// more is held: three `n⁴` molecular-orbital arrays are alive while the
/// integral blocks are sorted, which at 96 orbitals is 1.9 GiB — the footprint
/// the closed-shell form reaches at its own ceiling.
pub const MAX_ACTIVE_ORBITALS: usize = 96;

/// One spin's orbitals in a single-determinant reference.
#[derive(Debug, Clone, Copy)]
pub struct SpinOrbitals<'a> {
    /// Orbital coefficients, `nbf × nmo`, orbitals in columns, occupied
    /// columns first.
    pub coefficients: &'a Matrix<f64>,
    /// Occupied orbitals of this spin: columns `..occupied`. May be zero.
    pub occupied: usize,
}

/// A single-determinant reference with separate α and β orbitals, and the
/// Hamiltonian it lives in.
///
/// Everything is in the atomic-orbital basis except the orbitals themselves.
/// The one-electron matrix is whatever the reference was converged with, as
/// for [`super::Reference`]. Either spin may hold more electrons than the
/// other.
#[derive(Debug, Clone, Copy)]
pub struct Reference<'a> {
    /// One-electron Hamiltonian, `nbf × nbf`, symmetric.
    pub core_hamiltonian: &'a Matrix<f64>,
    /// Overlap matrix, `nbf × nbf`, symmetric.
    pub overlap: &'a Matrix<f64>,
    /// Two-electron integrals `(μν|λσ)`, chemists' notation, flat `nbf⁴`,
    /// indexed `((μ·n + ν)·n + λ)·n + σ`.
    pub eri: &'a [f64],
    /// The α orbitals and their occupation.
    pub alpha: SpinOrbitals<'a>,
    /// The β orbitals and their occupation. The matrix has the shape of the
    /// α one: both sets span the same space.
    pub beta: SpinOrbitals<'a>,
}

impl<'a> Reference<'a> {
    /// A one-orbital-set reference in the unrestricted formalism: both spins
    /// read the same coefficient matrix, α occupying its first
    /// `reference.alpha` columns and β its first `reference.beta`.
    ///
    /// With equal counts this is a closed shell, and the unrestricted methods
    /// reproduce the closed-shell ones. With unequal counts it is a
    /// restricted open-shell determinant (ROHF orbitals), which the
    /// closed-shell entry points refuse: UCCSD accepts it, and `(T)` does
    /// once the orbitals are semicanonical ([`semicanonical::orbitals`]).
    #[must_use]
    pub fn from_restricted(reference: &super::Reference<'a>) -> Self {
        Self {
            core_hamiltonian: reference.core_hamiltonian,
            overlap: reference.overlap,
            eri: reference.eri,
            alpha: SpinOrbitals {
                coefficients: reference.coefficients,
                occupied: reference.alpha,
            },
            beta: SpinOrbitals {
                coefficients: reference.coefficients,
                occupied: reference.beta,
            },
        }
    }
}
