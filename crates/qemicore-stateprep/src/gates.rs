//! Gate counts of a lowered preparation circuit, read off the circuit itself.
//!
//! The counts are of the gates as emitted, before any optimisation pass, so
//! they are what the construction costs and not what a compiler could make of
//! it. A rotation is counted whatever its angle, zero included.

use qemicore_qir::circuit::{Circuit, Gate};

/// What a preparation circuit is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateCounts {
    /// Every instruction.
    pub total: usize,
    /// Arbitrary-angle rotations (`Rx`, `Ry`, `Rz`, `Phase`).
    pub rotations: usize,
    /// One-qubit gates that are not rotations (the `X` gates of basis-state
    /// writes and of controls on `|0⟩`).
    pub one_qubit: usize,
    /// Two-qubit gates (`CX`, `CZ`, ...).
    pub two_qubit: usize,
    /// Toffoli-class three-qubit gates (`CCX`, `CCZ`).
    pub toffoli: usize,
    /// Circuit depth.
    pub depth: usize,
}

impl GateCounts {
    /// Count the gates of `circuit`.
    #[must_use]
    pub fn of(circuit: &Circuit) -> Self {
        let rotations = circuit
            .count(|g| matches!(g, Gate::Rx(_) | Gate::Ry(_) | Gate::Rz(_) | Gate::Phase(_)));
        Self {
            total: circuit.len(),
            rotations,
            one_qubit: circuit.count(|g| g.arity() == 1) - rotations,
            two_qubit: circuit.count(|g| g.arity() == 2),
            toffoli: circuit.count(|g| g.arity() == 3),
            depth: circuit.depth(),
        }
    }
}
