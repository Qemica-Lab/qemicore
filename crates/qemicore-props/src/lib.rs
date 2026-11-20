//! Properties and analysis.
//!
//! The stage the architecture terminates in and that nothing
//! implemented — and the actual deliverable for many users, since ML
//! training data is charges and multipoles rather than total energies.
//!
//! # Why this is its own crate
//!
//! The layering is explicit: properties must not live inside `qemicore-scf`,
//! or every property addition touches the SCF driver, and they must not depend
//! on `qemicore-workflow`, or the orchestration layer becomes a dependency of
//! the chemistry. It sits above `corr` because a property may be computed from a
//! correlated density, and below `workflow` because `workflow` consumes it.
//!
//! # The interface is densities, coefficients and operators, not result types
//!
//! Property routines consume density/coefficient data and basis or operator
//! views rather than an `RhfResult`. One reason is layering — this crate does not depend on `scf` at
//! all — and the better one is that it makes the same code serve RHF, UHF, ROHF
//! and DFT without knowing which produced the density. A spin population is the
//! analysis of a difference of two matrices; nothing about that should need to
//! know where they came from.

pub mod bader;
pub mod bond_order;
pub mod cm5;
pub mod cube;
pub mod dipole;
pub mod ecp;
pub mod esp;
pub mod expectation;
pub mod field;
pub mod gtensor;
pub mod hexadecapole;
pub mod hirshfeld_i;
pub mod hyperfine;
pub mod hyperpolarizability;
pub mod localize;
pub mod molden;
mod moment_validation;
pub mod multipole;
pub mod native_moments;
pub mod nmr;
pub mod octupole;
pub mod operators;
pub mod polarizability;
pub mod population;
pub mod quadrupole;
pub mod soc;
pub mod spectroscopy;
pub mod x2c;

#[cfg(test)]
mod moment_tests;

pub use dipole::{Dipole, dipole};
pub use esp::{Esp, esp};
pub use hexadecapole::{Hexadecapole, hexadecapole};
pub use hyperpolarizability::Hyperpolarizability;
pub use localize::{Localized, Scheme, localize};
pub use multipole::{Multipole, MultipoleComponent, multipole};
pub use octupole::{Octupole, octupole};
pub use polarizability::{DEFAULT_FIELD, Polarizability};
pub use population::{Populations, lowdin, mulliken, spin_populations};
pub use quadrupole::{Quadrupole, quadrupole};
