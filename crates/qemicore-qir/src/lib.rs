//! The native quantum program IR.
//!
//! Three levels, each built on the one below.
//!
//! [`circuit`] is the logical circuit — the level the simulators execute and
//! the interchange formats read and write.
//!
//! [`program`] is the level above it, where a block encoding or a walk
//! operator is an object with registers, a meaning and a cost, and not a gate
//! list. Its nodes are built and lowered by the method modules:
//! [`state_prep`] (PREPARE by a rotation tree), [`select`] (SELECT by unary
//! iteration), [`block_encoding`] (the LCU encoding `PREPARE†·SELECT·PREPARE`),
//! [`walk`] (the qubitization walk operator), [`trotter`] (Trotter–Suzuki
//! product formulas), [`fourier`] (the quantum Fourier transform) and [`qpe`]
//! (phase estimation over any of them), with [`pauli_rotation`],
//! [`multi_control`] and [`control`] as the primitives they share.
//!
//! Three families build on those for vibrations and dynamics:
//! [`vibrational`] (truncated bosonic Hamiltonians as Pauli sums under the
//! unary, binary and Gray encodings, and their Trotter evolution),
//! [`vibronic`] (the Gaussian boson sampler of a Franck–Condon profile and
//! its exact output amplitudes) and [`nuclear`] (first-quantized grid
//! wavepacket propagation on one surface or two coupled ones).
//!
//! [`optimize`] rewrites logical circuits: a pass pipeline that preserves the
//! unitary, global phase included, and a Clifford+T-aware count.
//!
//! [`unitary`] is the dense meaning of a circuit, to a stated ceiling. It is
//! what every lowering and every pass in this crate is tested against, with
//! the operator on the other side of the comparison built independently
//! through `qemicore_ops`.
//!
//! Everything here is native: no framework is consulted to build, lower or
//! check a circuit.

pub mod block_encoding;
pub mod circuit;
pub mod control;
pub mod fourier;
pub mod multi_control;
pub mod nuclear;
pub mod optimize;
pub mod pauli_rotation;
pub mod program;
pub mod qpe;
pub mod select;
pub mod state_prep;
pub mod trotter;
pub mod unitary;
pub mod vibrational;
pub mod vibronic;
pub mod walk;

pub use circuit::{Circuit, Gate, Instruction};
pub use program::{Counts, Layout, Lowered, Meaning, Node, Register, Role};
