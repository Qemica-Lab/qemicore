//! Native simulators for the logical circuits of `qemicore_qir`.
//!
//! Four backends execute the same [`qemicore_qir::Circuit`] and share one
//! measurement stream ([`rng`]), so a circuit that more than one of them can
//! execute gives the same classical outcomes on each for one seed:
//!
//! - [`statevector`] holds all `2^n` amplitudes and is the reference the
//!   others are validated against;
//! - [`stabilizer`] holds an Aaronson–Gottesman tableau and simulates Clifford
//!   circuits on thousands of qubits — the validator for error-correcting
//!   codes;
//! - [`mps`] holds a matrix-product state and reports the weight every
//!   truncation discarded;
//! - [`logical`] checks that a circuit is a program over the fault-tolerant
//!   gate set, executes it without noise on one of the first two, and reports
//!   the logical resources it used; with [`synthesis`] it first approximates
//!   any other rotation by a Clifford+`T` word at a stated error.
//!
//! A fifth, [`tensornet`], does not execute a circuit step by step at all: it
//! contracts the unitary circuit as a general tensor network, in a greedy
//! order, for chosen amplitudes or expectation values.
//!
//! Noisy error-correction experiments are separate from the circuit type:
//! [`frame`] samples Clifford circuits under Pauli noise by Pauli frames and
//! declares detectors and observables, [`union_find`] decodes their detector
//! error model (unweighted or log-likelihood weighted), [`matching`] decodes
//! the same graph exactly by minimum-weight perfect matching, and [`memory`]
//! runs a rotated surface-code memory experiment, under uniform, SD6 or
//! SI1000 circuit noise, for a logical error rate per round.
//!
//! Everything here is safe Rust with no dependency beyond the workspace and
//! rayon. There is no GPU path in this build: an optional `cuda`
//! feature needs a dependency and hardware this crate does not have.

pub mod frame;
pub mod logical;
pub mod matching;
pub mod memory;
pub mod mps;
pub mod rng;
pub mod stabilizer;
pub mod statevector;
mod svd;
pub mod synthesis;
pub mod tensornet;
pub mod union_find;
