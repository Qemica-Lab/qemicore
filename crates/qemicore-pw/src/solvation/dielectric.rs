//! The density-dependent dielectric of the self-consistent continuum
//! (SCCS) and the quantum surface and volume built from the same switch.
//!
//! The switch is a pointwise function of the electron density and knows
//! nothing of plane waves, so it lives below both engines, in
//! [`qemicore_solv::sccs::dielectric`], where the Gaussian-basis molecular
//! continuum (`qemicore_solv::sccs::molecular`) evaluates the same function
//! on its all-electron density. This module re-exports it unchanged: the
//! plane-wave path `solvation::dielectric::Switch` keeps working, and the two
//! engines cannot drift apart in the function they call the SCCS dielectric.

pub use qemicore_solv::sccs::dielectric::*;
