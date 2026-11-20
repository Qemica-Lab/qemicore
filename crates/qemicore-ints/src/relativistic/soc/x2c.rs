//! The X2C picture change of the one-electron spin–orbit operator, and the
//! spin–orbit mean field built on it.
//!
//! # The operator
//!
//! In the restricted-kinetic-balance Dirac matrix the small–small block
//! carries `(σ·p) V (σ·p) = p·Vp + i σ·(pV × p)`. The spin-free X2C of
//! [`crate::relativistic::x2c`] decouples with the first term alone. Keeping
//! that **spin-free decoupling** `X`, `R` and transforming the second term
//! with it gives the one-electron spin–orbit operator
//!
//! ```text
//! h^l_SO = (α²/4) Rᵀ Xᵀ w^l X R,   w^l_μν = ε_lmn ⟨∂_m μ| V |∂_n ν⟩,
//! ```
//!
//! the one-electron term of the "sf-X2C + so-DKH1" Hamiltonian of Li, Xiao
//! and Liu (J. Chem. Phys. 137, 154114, 2012), in the form of Eq. (12) of
//! Zhang, Xiao and Liu (arXiv:2201.10783, 2022), which was read. Integrating
//! `w^l` by parts gives `w^l = −Σ_C Z_C P^C_l`, minus the Breit–Pauli
//! spatial matrix of [`super::breit_pauli_one_electron`], so in this
//! module's convention (`h_SO = −i (α²/2) Σ_k Z_k s_k`, see [`super`])
//!
//! ```text
//! Z^X2C_k = Lᵀ Z^BP_k L,   L = X_u R_u C,
//! ```
//!
//! with `Z^BP` evaluated in the decontracted (primitive) basis and `L` the
//! small-component lift of
//! [`MolecularHamiltonian::small_component`](crate::relativistic::x2c::MolecularHamiltonian).
//! As `c → ∞`, `X → 1`, `R → 1` and `Z^X2C → Z^BP` (to `O(1/c²)`, tested).
//! PySCF exposes the same pieces (`_x2c1e_xmatrix`, `_get_r`,
//! `int1e_pnucxp`); the fixture holds the two to each other, and to the
//! spin-dependent part of PySCF's full X2C-1e Hamiltonian.
//!
//! # The approximation, named
//!
//! - **Spin–orbit outside the decoupling.** The full X2C-1e puts `σ·(pV × p)`
//!   into the Dirac matrix before decoupling; here `X` and `R` are the
//!   spin-free ones ([`ONE_ELECTRON_APPROXIMATION`]). On the fixture
//!   molecules (H₂O, HCl, HBr in STO-3G) the remainder is 20–31 % of the
//!   picture change itself, which is 0.06 %, 0.5 % and 2.6 % of the
//!   Breit–Pauli operator (largest element).
//! - **Two-electron terms at the Breit–Pauli level** ([`run`]): the
//!   SOMF (or one-centre) two-electron mean field of [`super::mean_field`],
//!   untransformed — the so-DKH1 two-electron term with `X = R = 1`
//!   ([`TWO_ELECTRON_APPROXIMATION`]), over the density the caller supplies.
//! - **Point nuclei only.** A Gaussian nuclear model changes `V` inside `w`;
//!   the finite-nucleus spin–orbit integrals are not here
//!   ([`OutOfScope::FiniteNucleus`]).
//!
//! # What is not here
//!
//! The two-component SCF (variational spin–orbit,
//! [`super::OutOfScope::TwoComponentScf`]), the two-electron picture change,
//! the full X2C-1e (spin–orbit inside the decoupling), and X2CAMF-type
//! atomic mean fields of the Dirac–Coulomb(–Breit) operator.

use qemicore_basis::BasisSet;
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

use super::mean_field::{self, Approximation};
use crate::relativistic::x2c::{MolecularHamiltonian, NuclearModel, point_nuclear_hamiltonian};

/// The one-electron approximation, as recorded in provenance.
pub const ONE_ELECTRON_APPROXIMATION: &str = "one-electron spin-orbit operator picture-changed \
    with the spin-free X2C-1e decoupling (sf-X2C + so-DKH1 one-electron term, (alpha^2/4) R^T X^T \
    w X R); spin-orbit coupling inside the decoupling (full X2C-1e) omitted";

/// The two-electron approximation of [`run`], as recorded in provenance.
pub const TWO_ELECTRON_APPROXIMATION: &str = "two-electron spin-orbit mean field at the \
    Breit-Pauli level, without picture change (X = R = 1 in the so-DKH1 two-electron term)";

/// Capabilities next to this operator, each refused by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutOfScope {
    /// The spin–orbit integrals of a finite (Gaussian) nucleus.
    FiniteNucleus,
}

impl OutOfScope {
    /// The refusal a caller returns for this capability.
    #[must_use]
    pub fn refusal(self) -> QError {
        match self {
            Self::FiniteNucleus => QError::Unsupported {
                what: "the X2C spin-orbit operator of a finite (Gaussian) nucleus".into(),
                hint: Some(
                    "the spin-orbit integrals are point-nuclear; use point nuclei for the X2C \
                     decoupling"
                        .into(),
                ),
            },
        }
    }
}

/// The picture-changed one-electron operator and its Breit–Pauli parent,
/// each three real antisymmetric matrices in the contracted AO basis.
#[derive(Debug, Clone)]
pub struct OneElectron {
    /// `Z^X2C_k = Lᵀ Z^BP_k(primitive) L`: the spatial operator of
    /// `h_SO = −i (α²/2) Σ_k Z_k s_k`.
    pub matrices: [Matrix<f64>; 3],
    /// `Σ_C Z_C P^C` in the contracted basis (bare point charges), for
    /// comparison.
    pub breit_pauli: [Matrix<f64>; 3],
    /// Functions of the decontracted basis the decoupling ran in.
    pub primitive_functions: usize,
    /// `max |Z^X2C − Z^BP| / max |Z^BP|` over the three components.
    pub relative_change: f64,
}

fn invalid(message: &str) -> QError {
    QError::InvalidInput {
        field: "soc.x2c".into(),
        message: message.into(),
    }
}

/// `Lᵀ Z_k L` for each component, antisymmetrised (the transform of an
/// antisymmetric matrix is antisymmetric; this only removes rounding).
pub(crate) fn transform(z: &[Matrix<f64>; 3], lift: &Matrix<f64>) -> Result<[Matrix<f64>; 3]> {
    let mut out: [Matrix<f64>; 3] = std::array::from_fn(|_| Matrix::zeros(0, 0));
    for (target, m) in out.iter_mut().zip(z) {
        let full = lift.transpose().matmul(m)?.matmul(lift)?;
        let n = full.rows();
        let mut a = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                a.set(i, j, 0.5 * (full.get(i, j) - full.get(j, i)));
            }
        }
        *target = a;
    }
    Ok(out)
}

fn nuclei(mol: &Molecule) -> Vec<(f64, [f64; 3])> {
    mol.atoms
        .iter()
        .map(|a| (f64::from(a.z), [a.position.x, a.position.y, a.position.z]))
        .collect()
}

/// The picture-changed operator from an existing molecular X2C Hamiltonian
/// of `mol` (point nuclei), in its contracted AO basis.
///
/// # Errors
/// [`OutOfScope::FiniteNucleus`] for a Gaussian nuclear model;
/// [`QError::InvalidInput`] for lifts that do not match the Hamiltonian's
/// primitive basis; memory, cancellation and the integral engine's limits.
pub fn one_electron_from(
    ctx: &Ctx,
    mol: &Molecule,
    h: &MolecularHamiltonian<'_>,
) -> Result<[Matrix<f64>; 3]> {
    ctx.check_cancelled()?;
    if !matches!(h.nuclear_model, NuclearModel::Point) {
        return Err(OutOfScope::FiniteNucleus.refusal());
    }
    let primitive = h.expansion.basis();
    let (nu, nc) = (primitive.n_functions(), h.overlap.rows());
    let lift = &h.small_component;
    if lift.rows() != nu || lift.cols() != nc || !lift.all_finite() {
        return Err(invalid(
            "the small-component lift does not match the primitive basis",
        ));
    }
    ctx.memory()
        .check(8 * 3 * (2 * nu * nu + 2 * nu * nc + nc * nc) as u64)?;
    let z = crate::magnetic::paramagnetic_spin_orbit_sum(ctx, primitive, &nuclei(mol))?;
    let out = transform(&z, lift)?;
    if out.iter().any(|m| !m.all_finite()) {
        return Err(QError::Numeric {
            operation: "X2C spin-orbit picture change".into(),
            message: "nonfinite transformed operator".into(),
        });
    }
    ctx.check_cancelled()?;
    Ok(out)
}

/// Decontract, decouple (spin-free X2C-1e, point nuclei) and return the
/// picture-changed one-electron spin–orbit operator of `mol` in `basis`.
///
/// # Errors
/// As [`point_nuclear_hamiltonian`] (s/p/d shells, at most 128 original
/// and primitive functions) and [`one_electron_from`].
pub fn one_electron(ctx: &Ctx, mol: &Molecule, basis: &BasisSet) -> Result<OneElectron> {
    let ctx = &ctx.child("soc.x2c");
    let h = point_nuclear_hamiltonian(ctx, mol, basis)?;
    let matrices = one_electron_from(ctx, mol, &h)?;
    let primitive_functions = h.expansion.basis().n_functions();
    drop(h);
    let breit_pauli = super::breit_pauli_one_electron(ctx, mol, basis)?;
    let scale = breit_pauli
        .iter()
        .map(Matrix::max_abs)
        .fold(f64::MIN_POSITIVE, f64::max);
    let mut change = 0.0_f64;
    for (a, b) in matrices.iter().zip(&breit_pauli) {
        change = change.max(a.axpy(-1.0, b)?.max_abs());
    }
    Ok(OneElectron {
        matrices,
        breit_pauli,
        primitive_functions,
        relative_change: change / scale,
    })
}

/// The spin–orbit mean field with the X2C one-electron term.
#[derive(Debug, Clone)]
pub struct MeanField {
    /// `one_electron` is the picture-changed operator, the two-electron
    /// parts are those of [`super::mean_field`], and `total` is their sum.
    pub mean_field: mean_field::MeanField,
    /// The Breit–Pauli one-electron operator the X2C one replaces.
    pub breit_pauli_one_electron: [Matrix<f64>; 3],
    /// [`OneElectron::relative_change`].
    pub relative_change: f64,
}

/// `Z = Z^X2C(1e) − J + 1.5 K`: the X2C one-electron operator with the
/// Breit–Pauli two-electron mean field of `density` (total, `Dα + Dβ`) —
/// [`ONE_ELECTRON_APPROXIMATION`] and [`TWO_ELECTRON_APPROXIMATION`].
///
/// # Errors
/// As [`one_electron`] and [`mean_field::run`].
pub fn run(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    approximation: Approximation,
) -> Result<MeanField> {
    let ctx = &ctx.child("soc.x2c.mean_field");
    mean_field::validate(ctx, basis, density)?;
    let one = one_electron(ctx, mol, basis)?;
    let field = mean_field::with_one_electron(ctx, basis, density, approximation, one.matrices)?;
    Ok(MeanField {
        mean_field: field,
        breit_pauli_one_electron: one.breit_pauli,
        relative_change: one.relative_change,
    })
}

#[cfg(test)]
mod tests;
