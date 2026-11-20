//! Initial-state preparation and overlap analysis.
//!
//! Phase estimation returns the ground energy with a probability equal to the
//! overlap of its initial state with the ground state, and that overlap is
//! what decays on strongly correlated systems. This crate builds initial
//! states, turns them into circuits, and — as a first-class result, not a
//! diagnostic — says how good they are.
//!
//! - [`system`] is the active-space Hamiltonian as plain arrays and
//!   [`expansion`] a determinant expansion: Hartree–Fock, MP2-inspired,
//!   selected-CI and CAS states all enter as one.
//! - [`dmrg`] is a minimal native two-site DMRG that produces a
//!   matrix-product state ([`mps`]) with both particle numbers conserved, and
//!   [`entropy`] reads one- and two-orbital entropies and the mutual
//!   information from it.
//! - [`sum_of_slaters`] prepares a determinant expansion and [`mps_prep`] a
//!   matrix-product state as logical circuits over the gate set of
//!   `qemicore_qir`, with every ancilla returned to `|0⟩` and the gates of
//!   each circuit counted ([`gates`]).
//! - [`overlap`] reports the overlap of a trial state with the ground state:
//!   exactly when the sector can be diagonalised ([`exact`]), by rigorous
//!   bounds when a spectral gap is known, and as a labelled estimate
//!   otherwise, with the repetition count phase estimation then needs.
//!
//! # Conventions
//!
//! Spin orbital `2p` is the α and `2p + 1` the β spin of spatial orbital `p`;
//! qubit `j` is spin orbital `j` under the Jordan–Wigner mapping of
//! `qemicore_ops`, least significant bit first. A determinant is the `u64` of
//! its occupation bits and its coefficient is the amplitude of that
//! computational basis state, so a determinant expansion, a statevector and
//! a CI vector of the correlation layer agree without a relabelling or a
//! sign. Integrals are `h_pq` and chemists' `(pq|rs)` over real orthonormal
//! orbitals. Everything is real: complex coefficients are not represented.
//!
//! The crate depends on nothing above the quantum IR and the simulators. The
//! job layer converts SCF and correlation results into the plain inputs here.

pub mod dmrg;
pub mod entropy;
pub mod exact;
pub mod expansion;
pub mod gates;
pub mod mps;
pub mod mps_prep;
mod numeric;
pub mod overlap;
mod site;
pub mod sum_of_slaters;
pub mod system;

pub use expansion::{Double, Expansion, Truncated};
pub use gates::GateCounts;
pub use mps::Mps;
pub use numeric::RANK_TOLERANCE;
pub use system::System;
