//! The spatial spin–orbit operator `Z^k` in the AO basis, chosen by name:
//! the one-electron Breit–Pauli operator, its mean-field (SOMF) or one-centre
//! (AMFI-style) form, and each of the three with the one-electron term
//! picture-changed by the spin-free X2C-1e decoupling
//! (`qemicore_ints::relativistic::soc::x2c`).
//!
//! [`build`] returns AO matrices; [`super::to_orbitals`] puts them in the
//! orbitals of the states and [`super::run`] couples the states. The
//! convention is the module's: `H_SO = −i (α²/2) Σ_k Z^k s_k`.
//!
//! An X2C operator belongs with spin-free X2C states: the X2C RHF of
//! `qemicore_scf::x2c` with its CIS states built over the X2C core
//! (`qemicore_dft::tddft::Molecular::x2c`) or CASCI roots over the same core
//! (`Rhf::hamiltonian.hcore` into `qemicore_corr::active`), and its density
//! for the two-electron terms — `tests/soc_x2c_states.rs` holds that whole
//! chain to PySCF. [`build`] does not see the states and cannot check it;
//! with nonrelativistic states it is an operator comparison at fixed states
//! (`tests/soc_x2c.rs`). Its decoupling is rebuilt here for point nuclei,
//! the same deterministic construction as the point-nuclear X2C reference.

use qemicore_basis::BasisSet;
use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_ints::relativistic::soc::mean_field::{self, Approximation};
use qemicore_ints::relativistic::soc::{self as ints, x2c};
use qemicore_mol::Molecule;
use qemicore_tensor::dense::Matrix;

/// Which effective one-electron spin–orbit operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// The bare one-electron Breit–Pauli operator.
    OneElectron,
    /// The spin–orbit mean field (SOMF).
    Somf,
    /// The one-centre (AMFI-style) mean field.
    Amfi,
    /// The X2C picture-changed one-electron operator alone.
    X2cOneElectron,
    /// The X2C one-electron operator with the Breit–Pauli SOMF two-electron terms.
    X2cSomf,
    /// The X2C one-electron operator with the one-centre two-electron terms.
    X2cAmfi,
}

impl Kind {
    /// Every kind, in [`Self::name`] order.
    pub const ALL: [Self; 6] = [
        Self::Somf,
        Self::Amfi,
        Self::OneElectron,
        Self::X2cSomf,
        Self::X2cAmfi,
        Self::X2cOneElectron,
    ];

    /// The name a job file uses.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Somf => "somf",
            Self::Amfi => "amfi",
            Self::OneElectron => "one_electron",
            Self::X2cSomf => "x2c_somf",
            Self::X2cAmfi => "x2c_amfi",
            Self::X2cOneElectron => "x2c_one_electron",
        }
    }

    /// The kind of a [`Self::name`].
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.name() == name)
    }

    /// Whether the one-electron term is picture-changed.
    #[must_use]
    pub fn is_x2c(self) -> bool {
        matches!(self, Self::X2cOneElectron | Self::X2cSomf | Self::X2cAmfi)
    }

    /// The two-electron terms kept, if any.
    #[must_use]
    pub fn two_electron(self) -> Option<Approximation> {
        match self {
            Self::OneElectron | Self::X2cOneElectron => None,
            Self::Somf | Self::X2cSomf => Some(Approximation::Full),
            Self::Amfi | Self::X2cAmfi => Some(Approximation::OneCentre),
        }
    }

    /// What the operator approximates or leaves out, for an error budget's
    /// omissions (the states' own errors are the caller's).
    #[must_use]
    pub fn approximations(self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.is_x2c() {
            out.push(x2c::ONE_ELECTRON_APPROXIMATION);
        } else {
            out.push(
                "picture change of the spin-orbit operator: the Breit-Pauli operator, \
                 untransformed",
            );
        }
        match self.two_electron() {
            None => out.push(
                "the two-electron (screening) spin-orbit terms: the bare one-electron operator \
                 overestimates couplings",
            ),
            Some(approximation) => {
                if self.is_x2c() {
                    out.push(x2c::TWO_ELECTRON_APPROXIMATION);
                }
                if approximation == Approximation::OneCentre {
                    out.push(
                        "the two-electron spin-orbit terms with functions on more than one atom \
                         (one-centre mean field)",
                    );
                }
            }
        }
        out.push("two-component (variational) spin-orbit effects: state interaction only");
        out
    }
}

/// The operator and its one-electron part, AO basis.
#[derive(Debug, Clone)]
pub struct AoOperator {
    /// Which operator.
    pub kind: Kind,
    /// `Z^k`, real antisymmetric.
    pub spatial: [Matrix<f64>; 3],
    /// Its one-electron part (Breit–Pauli or X2C).
    pub one_electron: [Matrix<f64>; 3],
    /// For an X2C kind, `max |Z^X2C(1e) − Z^BP(1e)| / max |Z^BP(1e)|`.
    pub picture_change: Option<f64>,
}

/// Build `kind` for `mol` in `basis`; `density` (total, `Dα + Dβ`) feeds the
/// two-electron terms and is otherwise unused.
///
/// # Errors
/// The integral and mean-field errors of `qemicore_ints::relativistic::soc`
/// (and of the X2C decoupling for an X2C kind: s/p/d shells, at most 128
/// original and primitive functions, point nuclei).
pub fn build(
    ctx: &Ctx,
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix<f64>,
    kind: Kind,
) -> Result<AoOperator> {
    let ctx = &ctx.child("soc.ao_operator");
    Ok(match (kind.is_x2c(), kind.two_electron()) {
        (false, None) => {
            let z = ints::breit_pauli_one_electron(ctx, mol, basis)?;
            AoOperator {
                kind,
                spatial: z.clone(),
                one_electron: z,
                picture_change: None,
            }
        }
        (false, Some(approximation)) => {
            let field = mean_field::run(ctx, mol, basis, density, approximation)?;
            AoOperator {
                kind,
                spatial: field.total,
                one_electron: field.one_electron,
                picture_change: None,
            }
        }
        (true, None) => {
            let one = x2c::one_electron(ctx, mol, basis)?;
            AoOperator {
                kind,
                spatial: one.matrices.clone(),
                one_electron: one.matrices,
                picture_change: Some(one.relative_change),
            }
        }
        (true, Some(approximation)) => {
            let field = x2c::run(ctx, mol, basis, density, approximation)?;
            AoOperator {
                kind,
                spatial: field.mean_field.total,
                one_electron: field.mean_field.one_electron,
                picture_change: Some(field.relative_change),
            }
        }
    })
}
