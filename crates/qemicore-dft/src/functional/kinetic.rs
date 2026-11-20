//! The kinetic-energy density as a functional ingredient.
//!
//! A meta-GGA reads, beside the spin densities and their gradient invariants,
//! the positive orbital kinetic-energy density of each spin,
//!
//! ```text
//! τ_σ(r) = ½ Σ_i^occ |∇ψ_iσ(r)|² = ½ Σ_μν P^σ_μν ∇φ_μ(r)·∇φ_ν(r)
//! ```
//!
//! in Hartree per cubic Bohr. It is not a functional of the density at a
//! point, so it cannot be recovered from a [`Density`](super::Density): the
//! caller that owns the orbitals or the density matrix must supply it, and a
//! caller that cannot must refuse the functional.
//!
//! # Why this is a second channel and not two more fields of `Density`
//!
//! Every existing functional, every response kernel and every caller in the
//! other engines is written against the five-variable [`Density`](super::Density)
//! and its [`Value`]. Widening those types would touch all of
//! them and change the layout the point loops store. Instead `τ` travels beside
//! the density ([`Kinetic`]), its derivative beside the value ([`MetaValue`]),
//! and a functional announces that it needs the channel through
//! [`Functional::needs_kinetic`]. For a
//! functional that does not, nothing changes: not the arithmetic, not the
//! storage, not the bits.
//!
//! # What a consumer owes
//!
//! `∂e/∂τ_σ` enters the Kohn–Sham matrix as `½ ∫ (∂e/∂τ_σ) ∇φ_μ·∇φ_ν`, a term
//! with no counterpart in a GGA. A consumer that evaluates a meta-GGA and omits
//! it gets an energy that is not stationary at its own converged orbitals, and
//! one that hands a meta-GGA to a `τ`-free path gets no number at all (see
//! [`Functional::evaluate`]). Every consumer
//! therefore either threads `τ` through, or calls [`refuse`] and names itself.

use qemicore_common::{QError, Result};

use super::{Functional, Value};

/// Positive orbital kinetic-energy densities at one point.
#[derive(Debug, Clone, Copy, Default)]
pub struct Kinetic<T = f64> {
    /// `τ_α = ½ Σ_i |∇ψ_iα|²`.
    pub tau_alpha: T,
    /// `τ_β = ½ Σ_i |∇ψ_iβ|²`.
    pub tau_beta: T,
}

impl Kinetic {
    /// A closed-shell point: each spin carries half the spin-summed `τ`.
    #[must_use]
    pub fn restricted(tau: f64) -> Self {
        Self {
            tau_alpha: 0.5 * tau,
            tau_beta: 0.5 * tau,
        }
    }
}

/// A meta-GGA's energy density and its derivatives at one point.
#[derive(Debug, Clone, Copy, Default)]
pub struct MetaValue<T = f64> {
    /// Energy density and its derivatives with respect to the spin densities
    /// and the gradient invariants, at fixed `τ`.
    pub value: Value<T>,
    /// `∂e/∂τ_α` at fixed density and gradient invariants.
    pub v_tau_alpha: T,
    /// `∂e/∂τ_β`.
    pub v_tau_beta: T,
}

/// The coarsest atom-centred quadrature a functional accepts: radial shells
/// per atom and the angular degree integrated exactly on the valence shells.
///
/// Stated by the functional ([`Functional::minimum_grid`]) and enforced where
/// the grid meets it. It lives beside the kinetic-energy channel because the
/// functionals that need one are the meta-GGAs whose dependence on `τ` is
/// stiff; nothing about it is specific to `τ`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridFloor {
    /// Fewest radial shells per atom.
    pub radial: usize,
    /// Lowest angular degree.
    pub angular_degree: u32,
}

/// What a functional states about [`crate::grid::GridScheme::Lebedev`]
/// ([`super::Functional::lebedev_grid`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LebedevGrid {
    /// Integrated on that scheme, on any grid (`None`) or at this floor and
    /// above. A floor's `radial` is the setting, the shell count of an atom
    /// heavier than helium; its `angular_degree` is the setting, which takes
    /// the rule of [`crate::grid::lebedev::matched`].
    Validated(Option<GridFloor>),
    /// Not measured on that scheme: refused there.
    NotValidated,
}

impl LebedevGrid {
    /// Refuse a grid of that scheme this functional is not integrated on.
    ///
    /// # Errors
    /// Returns [`QError::Unsupported`] for a functional not validated on the
    /// scheme and for a grid below its floor there.
    pub fn admit(self, functional: &str, radial: usize, angular_degree: u32) -> Result<()> {
        match self {
            Self::Validated(None) => Ok(()),
            Self::Validated(Some(floor)) => floor.admit(functional, radial, angular_degree),
            Self::NotValidated => Err(QError::Unsupported {
                what: format!("{functional} on the Lebedev grid scheme"),
                hint: Some(format!(
                    "{functional} has a grid floor that was measured on the product grid only; \
                     use the product grid scheme"
                )),
            }),
        }
    }
}

impl GridFloor {
    /// Refuse a grid of `radial` shells and angular degree `angular_degree`
    /// that is coarser than this floor in either direction.
    ///
    /// # Errors
    /// Returns [`QError::Unsupported`] naming `functional`, the grid offered
    /// and the grid required.
    pub fn admit(self, functional: &str, radial: usize, angular_degree: u32) -> Result<()> {
        if radial < self.radial || angular_degree < self.angular_degree {
            return Err(QError::Unsupported {
                what: format!(
                    "{functional} on an integration grid of {radial} radial shells and angular \
                     degree {angular_degree}"
                ),
                hint: Some(format!(
                    "{functional} is integrated on at least {} radial shells per atom at angular \
                     degree {}; coarser grids leave quadrature errors far above those of a GGA \
                     on the same grid",
                    self.radial, self.angular_degree
                )),
            });
        }
        Ok(())
    }
}

/// Refuse a functional of the kinetic-energy density on behalf of a consumer
/// that has no `τ` to give it.
///
/// `consumer` names the code path in the words a user would recognise
/// ("analytic XC kernel", "sampled-grid quadrature"); the functional names
/// itself.
///
/// # Errors
/// Returns [`QError::Unsupported`] when `functional` reads `τ`, and nothing
/// otherwise.
pub fn refuse(functional: &dyn Functional, consumer: &str) -> Result<()> {
    if functional.needs_kinetic() {
        return Err(QError::Unsupported {
            what: format!("{consumer} for the meta-GGA {}", functional.name()),
            hint: Some(
                "this path does not supply the kinetic-energy density or its response; \
                 meta-GGAs are available for molecular single points and nuclear gradients"
                    .into(),
            ),
        });
    }
    Ok(())
}
