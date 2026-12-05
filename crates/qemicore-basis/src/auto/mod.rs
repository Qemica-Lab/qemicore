//! Choosing and adapting a basis set for the problem in hand.
//!
//! [`ladder`] is the correlation-consistent ladder and its extrapolation;
//! [`adapt`] re-contracts a published set for a molecule from a density of that
//! molecule. [`select`] is the policy that chooses a treatment for a job that
//! names none (`method.basis = "auto"`).
pub mod adapt;
pub mod ladder;
pub mod select;
