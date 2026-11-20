//! Empirical dispersion corrections: D3(BJ)/D4 dispersion ships with the
//! functionals.
//!
//! A dispersion correction is a function of the nuclear positions (and, for
//! D4, of the total charge) alone. It has no Fock contribution and does not
//! change the density; it adds an energy, and a nuclear gradient, to a
//! converged SCF. That is why it lives beside the functionals rather than
//! inside [`crate::contribution`]: the SCF never sees it, and a corrected
//! total energy is the SCF energy plus the correction, exactly
//! ([`d3::Dispersion::add_to_energy`]).
//!
//! What exists:
//!
//! - [`d3`] — DFT-D3 with Becke–Johnson damping, energy and analytic
//!   gradient, the Axilrod–Teller–Muto three-body term optional (off by
//!   default).
//! - [`d4`] — DFT-D4 (EEQ charges, Becke–Johnson damping, three-body term on
//!   by default), energy and analytic gradient including the charge
//!   response.
//! - [`hessian`] — the nuclear Hessian of either correction, by central
//!   differences of its analytic gradient ([`d3::hessian`], [`d4::hessian`]),
//!   added to an electronic Hessian so that frequencies describe the
//!   corrected surface.
//! - [`eeq`] — the EEQ-2019 charge model D4 uses.
//! - Damping rows for the curated functionals and an extended set (more
//!   functionals, double hybrids with their own `s6`), and an explicit
//!   override of `s6`, `s8`, `a1`, `a2` and `s9` ([`d3::DampingOverride`])
//!   that energy, gradient and Hessian all honour.
//! - [`data`] — the vendored tables (LGPL-3.0-or-later data from
//!   simple-dftd3 and dftd4, Apache-2.0 data from multicharge; see
//!   `data/dispersion/README.md`).

pub mod d3;
pub mod d4;
pub mod data;
pub mod eeq;
pub mod hessian;
