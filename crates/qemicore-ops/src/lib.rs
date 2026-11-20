//! Quantum operator algebra, implemented natively.
//!
//! The pieces the quantum stack shares and nothing molecular needs: Pauli
//! strings and sums of them, the Jordan–Wigner mapping of a second-quantized
//! Hamiltonian, and — for systems small enough to hold — the exact matrix of a
//! qubit Hamiltonian, which is what makes a bound *checkable* rather than only
//! *stated*.
//!
//! # Why this crate exists before the quantum IR does
//!
//! The real-time dynamics resource estimate comes first among the
//! quantum algorithms beyond the ground state, because its bound is a theorem
//! about commutator norms and those are a definition over the qubit
//! Hamiltonian's terms. That needs the qubit Hamiltonian, so this crate starts
//! with exactly the three things the bound needs: the mapping that produces
//! the terms, the algebra that says which of them anticommute, and the exact
//! evolution on a small system that says whether the bound bounds.
//!
//! The same three things give **full configuration interaction** on the same
//! small systems — the exact ground state of the qubit Hamiltonian is the FCI
//! energy — which is the reference the error-budget coverage test has
//! been waiting for.
//!
//! # Conventions
//!
//! Spin orbital `2p` is the α spin of spatial orbital `p` and `2p + 1` its β
//! spin, interleaved rather than blocked, so a closed-shell reference occupies
//! the first `2·n_occ` qubits. Qubit `j` is bit `j` of a basis-state index,
//! least significant first. A Pauli string is stored as two bit masks, so this
//! crate stops at 64 qubits and says so; exact matrices stop far earlier, and
//! each function states its own ceiling.

pub mod complex;
pub mod fock;
pub mod jordan_wigner;
pub mod pauli;

pub use complex::Complex;
pub use pauli::{Pauli, PauliString, PauliSum};
