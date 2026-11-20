//! Gradients.
//!
//! [`numerical`] finite differences ship first. That is not a placeholder:
//! the choice is deliberate, because it is embarrassingly parallel,
//! cheap to write, and — most importantly — it is the **correctness oracle**
//! every analytic gradient is validated against.
//! Analytic HF/DFT gradients land alongside it in `scf::grad::analytic`, and the
//! agreement test between the two is the gate.

pub mod analytic;
pub mod autodiff;
pub mod numerical;

pub use numerical::{Gradient, numerical_gradient};
