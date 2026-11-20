//! Spin–orbit coupling operators.
//!
//! Here: the one-electron Breit–Pauli spin–orbit operator over point nuclei,
//! as a real spatial matrix (see [`crate::magnetic`] for every convention),
//! and — in [`mean_field`] — the two-electron spin–orbit integrals and the
//! spin–orbit mean-field (SOMF) effective one-electron operator built from
//! them, with a one-centre (AMFI-style) variant — and, in [`x2c`], the
//! one-electron operator picture-changed by the spin-free X2C-1e
//! decoupling, with those two-electron terms on top of it.
//!
//! # The operator, and the one real matrix every piece is stated as
//!
//! The Breit–Pauli spin–orbit Hamiltonian is
//!
//! ```text
//! H_SO = (α²/2) Σ_i Σ_C Z_C (r_iC × p_i)/r_iC³ · s_i
//!      − (α²/2) Σ_{i≠j} (r_ij × p_i)/r_ij³ · (s_i + 2 s_j)
//! ```
//!
//! (spin–same-orbit `s_i` and spin–other-orbit `2 s_j`). Both two-electron
//! terms share one spatial integral, so one kernel serves both. Every matrix
//! returned here is a **real antisymmetric** `Z_k`, `k = x, y, z`, defined so
//! that an effective one-electron spin–orbit operator is
//!
//! ```text
//! h_SO = −i (α²/2) Σ_k Z_k s_k
//! ```
//!
//! — for the bare one-electron term `Z_k = Σ_C Z_C P^C_k`
//! ([`breit_pauli_one_electron`]). Nothing here applies `α²/2` or `−i`: the
//! consumer that assembles a physical coupling does (and states it).
//!
//! # What is not here
//!
//! - **Picture change beyond one electron.** [`x2c`] transforms the
//!   one-electron operator with the spin-free X2C-1e decoupling; the
//!   two-electron terms stay Breit–Pauli, and spin–orbit coupling inside the
//!   decoupling (the full X2C-1e) is not formed. [`OutOfScope::PictureChange`].
//! - **Two-component SCF.** Spin–orbit enters only as an operator between
//!   spin-free states (state interaction); no SCF here or in
//!   `qemicore-scf` is two-component. [`OutOfScope::TwoComponentScf`].
//! - **Spherical-atom AMFI.** The one-centre variant keeps the one-centre
//!   two-electron terms over the *molecular* density's atomic blocks, not
//!   over separately computed spherical atomic densities.
//!   [`OutOfScope::AtomicDensities`].
//! - **Screened effective charges** (Koseki-type `Z_eff`) are not tabulated
//!   here; [`crate::magnetic::paramagnetic_spin_orbit_sum`] takes any charges
//!   a caller supplies.

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

pub mod mean_field;
pub mod x2c;

/// `Σ_C Z_C ⟨μ|(r_C × ∇)_k / r_C³|ν⟩` over the nuclei of `mol`, in atom
/// order: real and antisymmetric.
///
/// The operator is `H_SO = (α²/2) Σ_C Z_C (r_C × p)/r_C³ · s` with
/// `p = −i∇`, so its spatial matrix is `−i (α²/2)` times this one (or
/// `−i g_e α²/4` with the free-electron `g_e`). Point nuclei and bare
/// charges `Z_C`; screened effective charges go through
/// [`crate::magnetic::paramagnetic_spin_orbit_sum`].
///
/// # Errors
/// As [`crate::magnetic::paramagnetic_spin_orbit_sum`].
pub fn breit_pauli_one_electron(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
) -> Result<[Matrix<f64>; 3]> {
    let nuclei: Vec<(f64, [f64; 3])> = mol
        .atoms
        .iter()
        .map(|a| (f64::from(a.z), [a.position.x, a.position.y, a.position.z]))
        .collect();
    crate::magnetic::paramagnetic_spin_orbit_sum(ctx, basis, &nuclei)
}

/// Spin–orbit capabilities outside this module, each refused by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutOfScope {
    /// The X2C picture change beyond the one-electron spin-free-decoupled
    /// operator of [`x2c`]: of the two-electron terms, and the full X2C-1e
    /// decoupling with spin–orbit coupling inside it.
    PictureChange,
    /// A two-component (spin–orbit) SCF.
    TwoComponentScf,
    /// AMFI over separately computed spherical atomic densities.
    AtomicDensities,
}

impl OutOfScope {
    /// The refusal a caller returns for this capability.
    #[must_use]
    pub fn refusal(self) -> qemicore_common::QError {
        let (what, hint) = match self {
            Self::PictureChange => (
                "the X2C picture change of the two-electron spin-orbit terms, or the full X2C-1e \
                 decoupling with spin-orbit coupling inside it",
                "soc::x2c picture-changes the one-electron operator with the spin-free X2C-1e \
                 decoupling; the two-electron mean field is Breit-Pauli",
            ),
            Self::TwoComponentScf => (
                "a two-component (spin-orbit) SCF",
                "spin-orbit coupling enters only by state interaction between spin-free states",
            ),
            Self::AtomicDensities => (
                "AMFI over spherical atomic densities",
                "the one-centre approximation uses the molecular density's atomic blocks",
            ),
        };
        qemicore_common::QError::Unsupported {
            what: what.into(),
            hint: Some(hint.into()),
        }
    }
}
