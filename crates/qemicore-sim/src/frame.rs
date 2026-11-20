//! Noisy Clifford circuits: Pauli-frame sampling, detectors and their error
//! model.
//!
//! [`crate::stabilizer`] runs one noiseless Clifford circuit exactly. An
//! error-correction experiment needs something else: millions of shots of one
//! circuit under stochastic Pauli noise, and from each shot only the parities
//! the noiseless circuit fixes. This module supplies that.
//!
//! # The circuit
//!
//! A [`NoisyCircuit`] is a list of [`Op`]s on a qubit register: the Clifford
//! gates of the tableau (`h`, `s`, `sdg`, `sx`, `sxdg`, the Paulis, `cx`,
//! `cz`, `swap`), resets and measurements in the `Z` and `X` bases, and noise
//! channels — an `X` or `Z` flip with probability `p`, and single- and
//! two-qubit depolarizing channels that apply each non-identity Pauli with
//! probability `p/3` or `p/15`. Every measurement appends one record. A
//! **detector** is a parity of records that the noiseless circuit fixes; an
//! **observable** is a parity of records that the noiseless circuit fixes and
//! that a logical error flips. Both are declared on the circuit by record
//! index.
//!
//! # Pauli-frame sampling
//!
//! A shot is the noiseless circuit with a Pauli error `F` (the *frame*)
//! riding along. A Clifford `U` sends `F` to `U F U†`, which on the
//! symplectic bits is the tableau's update rule without the sign; a noise
//! channel multiplies a random Pauli into `F`; a `Z`-basis measurement reads
//! the noiseless outcome flipped by the frame's `x` bit (`z` bit for `X`).
//! So a detector fires exactly when the parity of its records' flips is odd,
//! and the noiseless outcomes themselves are never needed to sample detection
//! events: Pauli-frame simulation as Stim uses it (Gidney 2021). Sixty-four shots run at once, one per bit of a word.
//!
//! A measurement or reset leaves its qubit in an eigenstate of the measured
//! basis, so the frame's component that commutes with it (`z` after a
//! `Z`-basis one) is a stabilizer of the state and is *randomized*: a
//! deterministic parity cannot see it, and a parity that is not deterministic
//! becomes a fair coin instead of a silent constant. [`run`] uses that to
//! refuse a circuit whose declared detectors or observables are not
//! deterministic: it samples 128 noiseless shots first, and a parity that
//! ever fires is refused. A non-deterministic parity passes that check with
//! probability `2⁻¹²⁸`.
//!
//! The noiseless measurement record — a reference sample — is computed once
//! on the [`crate::stabilizer`] tableau, and [`Samples::measurements`] is that
//! record flipped by the frame. Detection events and observable flips do not
//! depend on it.
//!
//! # The error model
//!
//! [`error_model`] lists every elementary fault — each Pauli of each channel —
//! with the detectors and observables it flips, by propagating it alone
//! through the rest of the circuit (64 faults to a pass), and merges faults
//! with the same effect by XOR-combining their probabilities. That is the
//! detector error model a decoder is built from ([`crate::union_find`]).
//!
//! A depolarizing channel is sampled as Stim samples it — one of its
//! non-identity Paulis with probability `p/3` (`p/15`), the others then
//! excluded — but enters the error model as the composition of independent
//! channels that equals it exactly: three of strength
//! `q = (1 − √(1 − 4p/3))/2`, or fifteen of strength
//! `q = (1 − (1 − 16p/15)^(1/8))/2` (the Pauli-group characters multiply).
//! So mechanisms are independent events and the model's probabilities are
//! exact; `tests/memory.rs` holds detector and pair rates computed from the
//! model against sampled ones, and both against rates counted by hand.
//!
//! [`NoisyCircuit::to_stim`] writes a circuit in Stim's text format, op for
//! op, so the same circuit can be handed to an external simulator.
//!
//! # Determinism
//!
//! Shots are drawn in batches of 64. Batch `b` draws from its own
//! [`SplitMix64`] stream, seeded from the run seed and `b` alone, and batches
//! are combined in order, so a run is bitwise identical at every thread count.
//!
//! # What is not here
//!
//! Non-Pauli noise (amplitude damping, coherent errors, leakage), correlated
//! noise across non-adjacent qubits, idle noise unless written as channels
//! (the memory experiment writes it, [`crate::memory::Noise`]), classically
//! controlled gates and non-Clifford gates. No run of Stim itself has been
//! compared: [`NoisyCircuit::to_stim`] exists for that, and the comparison
//! needs Stim installed, which this build does not do.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_qir::circuit::Gate;
use rayon::prelude::*;

use crate::rng::SplitMix64;
use crate::stabilizer::Tableau;

/// Largest register the frame sampler accepts: the tableau's.
pub const MAX_QUBITS: usize = crate::stabilizer::MAX_QUBITS;

/// Most observables a circuit may declare: one bit of a `u64` each.
pub const MAX_OBSERVABLES: usize = 64;

/// Shots in one bit-parallel batch.
pub const BATCH: usize = 64;

/// Noiseless shots sampled to check that every declared parity is fixed.
const DETERMINISM_SHOTS: usize = 128;

/// One instruction of a noisy circuit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Op {
    /// A one-qubit Clifford gate.
    Gate1 {
        /// One of `h`, `s`, `sdg`, `sx`, `sxdg`, `x`, `y`, `z`.
        gate: Gate,
        /// Operand.
        qubit: usize,
    },
    /// A two-qubit Clifford gate.
    Gate2 {
        /// One of `cx` (operands control, target), `cz`, `swap`.
        gate: Gate,
        /// First operand.
        a: usize,
        /// Second operand.
        b: usize,
    },
    /// Reset to `|0⟩`.
    ResetZ(usize),
    /// Reset to `|+⟩`.
    ResetX(usize),
    /// Measure in the `Z` basis, appending one record.
    MeasureZ(usize),
    /// Measure in the `X` basis, appending one record.
    MeasureX(usize),
    /// `X` with probability `p`.
    XError {
        /// Operand.
        qubit: usize,
        /// Probability.
        p: f64,
    },
    /// `Z` with probability `p`.
    ZError {
        /// Operand.
        qubit: usize,
        /// Probability.
        p: f64,
    },
    /// Each of `X`, `Y`, `Z` with probability `p/3`.
    Depolarize1 {
        /// Operand.
        qubit: usize,
        /// Total probability.
        p: f64,
    },
    /// Each of the fifteen non-identity two-qubit Paulis with probability `p/15`.
    Depolarize2 {
        /// First operand.
        a: usize,
        /// Second operand.
        b: usize,
        /// Total probability.
        p: f64,
    },
}

/// A parity of measurement records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parity {
    /// Record indices, in the order they were declared.
    pub records: Vec<usize>,
}

/// A Clifford circuit with Pauli noise, detectors and observables.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NoisyCircuit {
    qubits: usize,
    ops: Vec<Op>,
    measurements: usize,
    detectors: Vec<Parity>,
    observables: Vec<Parity>,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: format!("frame.{field}"),
        message,
    }
}

impl NoisyCircuit {
    /// An empty circuit on `qubits` qubits.
    ///
    /// # Errors
    /// [`QError::Unsupported`] above [`MAX_QUBITS`].
    pub fn new(qubits: usize) -> Result<Self> {
        if qubits > MAX_QUBITS {
            return Err(QError::Unsupported {
                what: format!("a noisy circuit on {qubits} qubits"),
                hint: Some(format!("the frame sampler stops at {MAX_QUBITS} qubits")),
            });
        }
        Ok(Self {
            qubits,
            ..Self::default()
        })
    }

    /// Number of qubits.
    #[must_use]
    pub const fn qubits(&self) -> usize {
        self.qubits
    }

    /// The instructions, in order.
    #[must_use]
    pub fn ops(&self) -> &[Op] {
        &self.ops
    }

    /// Measurement records the circuit produces.
    #[must_use]
    pub const fn measurements(&self) -> usize {
        self.measurements
    }

    /// The declared detectors.
    #[must_use]
    pub fn detectors(&self) -> &[Parity] {
        &self.detectors
    }

    /// The declared observables.
    #[must_use]
    pub fn observables(&self) -> &[Parity] {
        &self.observables
    }

    fn check_qubit(&self, qubit: usize) -> Result<()> {
        if qubit >= self.qubits {
            return Err(invalid(
                "qubit",
                format!("qubit {qubit} is outside a register of {}", self.qubits),
            ));
        }
        Ok(())
    }

    fn check_pair(&self, a: usize, b: usize) -> Result<()> {
        self.check_qubit(a)?;
        self.check_qubit(b)?;
        if a == b {
            return Err(invalid("qubit", format!("qubit {a} is repeated")));
        }
        Ok(())
    }

    fn check_probability(p: f64) -> Result<()> {
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(invalid(
                "probability",
                format!("{p} is not a probability in [0, 1]"),
            ));
        }
        Ok(())
    }

    /// Append a Clifford gate.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for a gate outside the supported set (`cy` is
    /// among them; write it as `sdg`, `cx`, `s`); [`QError::InvalidInput`] for
    /// a wrong operand count, an operand outside the register or a repeated one.
    pub fn gate(&mut self, gate: Gate, qubits: &[usize]) -> Result<()> {
        match (gate, qubits) {
            (
                Gate::H | Gate::S | Gate::Sdg | Gate::Sx | Gate::Sxdg | Gate::X | Gate::Y | Gate::Z,
                &[qubit],
            ) => {
                self.check_qubit(qubit)?;
                self.ops.push(Op::Gate1 { gate, qubit });
            }
            (Gate::Cx | Gate::Cz | Gate::Swap, &[a, b]) => {
                self.check_pair(a, b)?;
                self.ops.push(Op::Gate2 { gate, a, b });
            }
            (
                Gate::H
                | Gate::S
                | Gate::Sdg
                | Gate::Sx
                | Gate::Sxdg
                | Gate::X
                | Gate::Y
                | Gate::Z
                | Gate::Cx
                | Gate::Cz
                | Gate::Swap,
                _,
            ) => {
                return Err(invalid(
                    "gate",
                    format!("`{}` takes {} operands", gate.name(), gate.arity()),
                ));
            }
            _ => {
                return Err(QError::Unsupported {
                    what: format!("the gate `{}` in a noisy circuit", gate.name()),
                    hint: Some(
                        "the frame sampler propagates h, s, sdg, sx, sxdg, x, y, z, cx, cz \
                         and swap"
                            .into(),
                    ),
                });
            }
        }
        Ok(())
    }

    /// Append a `Z`-basis reset.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a qubit outside the register.
    pub fn reset_z(&mut self, qubit: usize) -> Result<()> {
        self.check_qubit(qubit)?;
        self.ops.push(Op::ResetZ(qubit));
        Ok(())
    }

    /// Append an `X`-basis reset.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a qubit outside the register.
    pub fn reset_x(&mut self, qubit: usize) -> Result<()> {
        self.check_qubit(qubit)?;
        self.ops.push(Op::ResetX(qubit));
        Ok(())
    }

    /// Append a `Z`-basis measurement; returns its record index.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a qubit outside the register.
    pub fn measure_z(&mut self, qubit: usize) -> Result<usize> {
        self.check_qubit(qubit)?;
        self.ops.push(Op::MeasureZ(qubit));
        self.measurements += 1;
        Ok(self.measurements - 1)
    }

    /// Append an `X`-basis measurement; returns its record index.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a qubit outside the register.
    pub fn measure_x(&mut self, qubit: usize) -> Result<usize> {
        self.check_qubit(qubit)?;
        self.ops.push(Op::MeasureX(qubit));
        self.measurements += 1;
        Ok(self.measurements - 1)
    }

    /// Append an `X` flip with probability `p`. A zero probability appends nothing.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a bad qubit or probability.
    pub fn x_error(&mut self, qubit: usize, p: f64) -> Result<()> {
        self.check_qubit(qubit)?;
        Self::check_probability(p)?;
        if p > 0.0 {
            self.ops.push(Op::XError { qubit, p });
        }
        Ok(())
    }

    /// Append a `Z` flip with probability `p`. A zero probability appends nothing.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a bad qubit or probability.
    pub fn z_error(&mut self, qubit: usize, p: f64) -> Result<()> {
        self.check_qubit(qubit)?;
        Self::check_probability(p)?;
        if p > 0.0 {
            self.ops.push(Op::ZError { qubit, p });
        }
        Ok(())
    }

    /// Append a one-qubit depolarizing channel. A zero probability appends nothing.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a bad qubit or probability.
    pub fn depolarize1(&mut self, qubit: usize, p: f64) -> Result<()> {
        self.check_qubit(qubit)?;
        Self::check_probability(p)?;
        if p > 0.0 {
            self.ops.push(Op::Depolarize1 { qubit, p });
        }
        Ok(())
    }

    /// Append a two-qubit depolarizing channel. A zero probability appends nothing.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for bad qubits or probability.
    pub fn depolarize2(&mut self, a: usize, b: usize, p: f64) -> Result<()> {
        self.check_pair(a, b)?;
        Self::check_probability(p)?;
        if p > 0.0 {
            self.ops.push(Op::Depolarize2 { a, b, p });
        }
        Ok(())
    }

    fn check_records(&self, records: &[usize]) -> Result<()> {
        if let Some(&bad) = records.iter().find(|&&r| r >= self.measurements) {
            return Err(invalid(
                "record",
                format!(
                    "record {bad} does not exist yet ({} measurements so far)",
                    self.measurements
                ),
            ));
        }
        Ok(())
    }

    /// Declare a detector over existing records; returns its index.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a record that does not exist yet.
    pub fn detector(&mut self, records: &[usize]) -> Result<usize> {
        self.check_records(records)?;
        self.detectors.push(Parity {
            records: records.to_vec(),
        });
        Ok(self.detectors.len() - 1)
    }

    /// Declare an observable over existing records; returns its index.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a record that does not exist yet;
    /// [`QError::Unsupported`] past [`MAX_OBSERVABLES`].
    pub fn observable(&mut self, records: &[usize]) -> Result<usize> {
        self.check_records(records)?;
        if self.observables.len() == MAX_OBSERVABLES {
            return Err(QError::Unsupported {
                what: format!("more than {MAX_OBSERVABLES} observables"),
                hint: Some("observable flips are packed into one u64 per shot".into()),
            });
        }
        self.observables.push(Parity {
            records: records.to_vec(),
        });
        Ok(self.observables.len() - 1)
    }

    /// The circuit in Stim's text format (Gidney 2021), for comparison with
    /// an external simulator.
    ///
    /// Every op maps one to one: `H`, `S`, `S_DAG`, `SQRT_X`, `SQRT_X_DAG`,
    /// the Paulis, `CX`, `CZ`, `SWAP`, `R`, `RX`, `M`, `MX`, `X_ERROR`,
    /// `Z_ERROR`, `DEPOLARIZE1` and `DEPOLARIZE2` (whose disjoint `p/3` and
    /// `p/15` components are this sampler's). Detectors and observables are
    /// declared after the last op, by `rec[-k]` offsets from the end of the
    /// record, so their record sets are exactly the declared ones; Stim's
    /// detector and observable indices are this circuit's. Probabilities are
    /// written in Rust's shortest round-trip form, so Stim reads the same
    /// `f64`. Nothing here runs Stim.
    #[must_use]
    pub fn to_stim(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        for op in &self.ops {
            // Writing to a String cannot fail.
            let _ = match *op {
                Op::Gate1 { gate, qubit } => {
                    let name = match gate {
                        Gate::H => "H",
                        Gate::S => "S",
                        Gate::Sdg => "S_DAG",
                        Gate::Sx => "SQRT_X",
                        Gate::Sxdg => "SQRT_X_DAG",
                        Gate::X => "X",
                        Gate::Y => "Y",
                        _ => "Z",
                    };
                    writeln!(out, "{name} {qubit}")
                }
                Op::Gate2 { gate, a, b } => {
                    let name = match gate {
                        Gate::Cx => "CX",
                        Gate::Cz => "CZ",
                        _ => "SWAP",
                    };
                    writeln!(out, "{name} {a} {b}")
                }
                Op::ResetZ(q) => writeln!(out, "R {q}"),
                Op::ResetX(q) => writeln!(out, "RX {q}"),
                Op::MeasureZ(q) => writeln!(out, "M {q}"),
                Op::MeasureX(q) => writeln!(out, "MX {q}"),
                Op::XError { qubit, p } => writeln!(out, "X_ERROR({p:?}) {qubit}"),
                Op::ZError { qubit, p } => writeln!(out, "Z_ERROR({p:?}) {qubit}"),
                Op::Depolarize1 { qubit, p } => writeln!(out, "DEPOLARIZE1({p:?}) {qubit}"),
                Op::Depolarize2 { a, b, p } => writeln!(out, "DEPOLARIZE2({p:?}) {a} {b}"),
            };
        }
        let offsets = |parity: &Parity| -> String {
            parity.records.iter().fold(String::new(), |mut text, &r| {
                let _ = write!(text, " rec[-{}]", self.measurements - r);
                text
            })
        };
        for detector in &self.detectors {
            let _ = writeln!(out, "DETECTOR{}", offsets(detector));
        }
        for (k, observable) in self.observables.iter().enumerate() {
            let _ = writeln!(out, "OBSERVABLE_INCLUDE({k}){}", offsets(observable));
        }
        out
    }

    /// The noiseless measurement record, computed on the stabilizer tableau
    /// with the measurement stream seeded by `seed`.
    ///
    /// # Errors
    /// [`QError::MemoryExceeded`] for a tableau over budget;
    /// [`QError::Cancelled`].
    pub fn reference(&self, ctx: &Ctx, seed: u64) -> Result<Vec<bool>> {
        let mut tableau = Tableau::new(ctx, self.qubits)?;
        let mut rng = SplitMix64::new(seed);
        let mut record = Vec::with_capacity(self.measurements);
        for op in &self.ops {
            ctx.check_cancelled()?;
            match *op {
                Op::Gate1 { gate, qubit } => tableau.apply_gate(gate, &[qubit])?,
                Op::Gate2 { gate, a, b } => tableau.apply_gate(gate, &[a, b])?,
                Op::ResetZ(q) => {
                    tableau.reset(q, &mut rng)?;
                }
                Op::ResetX(q) => {
                    tableau.reset(q, &mut rng)?;
                    tableau.apply_gate(Gate::H, &[q])?;
                }
                Op::MeasureZ(q) => record.push(tableau.measure(q, &mut rng)?.outcome),
                Op::MeasureX(q) => {
                    tableau.apply_gate(Gate::H, &[q])?;
                    record.push(tableau.measure(q, &mut rng)?.outcome);
                    tableau.apply_gate(Gate::H, &[q])?;
                }
                Op::XError { .. }
                | Op::ZError { .. }
                | Op::Depolarize1 { .. }
                | Op::Depolarize2 { .. } => {}
            }
        }
        Ok(record)
    }
}

/// The frames of one batch: an `x` and a `z` word per qubit.
struct Frames {
    x: Vec<u64>,
    z: Vec<u64>,
}

/// How a pass treats noise and the commuting components left by resets and
/// measurements.
enum Mode<'a> {
    /// Sample every channel; randomize commuting components.
    Sample(&'a mut SplitMix64),
    /// No channel fires and nothing is randomized: noiseless and exact.
    Silent,
    /// Sample nothing; randomize commuting components.
    Randomize(&'a mut SplitMix64),
}

/// A word whose bit `i` is set with probability `p`, independently.
fn bernoulli(rng: &mut SplitMix64, p: f64) -> u64 {
    if p >= 1.0 {
        return u64::MAX;
    }
    let mut word = 0;
    for bit in 0..BATCH {
        if rng.next_f64() < p {
            word |= 1 << bit;
        }
    }
    word
}

/// A uniform index in `0..n` for small `n`.
fn uniform(rng: &mut SplitMix64, n: usize) -> usize {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "a draw in [0, 1) times a small n floors to 0..n"
    )]
    let index = (rng.next_f64() * n as f64) as usize;
    index.min(n - 1)
}

/// `(x, z)` bits of Pauli `k` in `1..=3`: `X`, `Y`, `Z`.
const fn pauli_bits(k: usize) -> (bool, bool) {
    (k & 1 != 0, k & 2 != 0)
}

impl Frames {
    fn new(qubits: usize) -> Self {
        Self {
            x: vec![0; qubits],
            z: vec![0; qubits],
        }
    }

    /// Conjugate the frame by one gate. Signs are not tracked: a frame is a
    /// Pauli error up to phase.
    fn gate1(&mut self, gate: Gate, q: usize) {
        match gate {
            Gate::H => std::mem::swap(&mut self.x[q], &mut self.z[q]),
            Gate::S | Gate::Sdg => self.z[q] ^= self.x[q],
            Gate::Sx | Gate::Sxdg => self.x[q] ^= self.z[q],
            _ => {}
        }
    }

    fn gate2(&mut self, gate: Gate, a: usize, b: usize) {
        match gate {
            Gate::Cx => {
                self.x[b] ^= self.x[a];
                self.z[a] ^= self.z[b];
            }
            Gate::Cz => {
                self.z[a] ^= self.x[b];
                self.z[b] ^= self.x[a];
            }
            _ => {
                self.x.swap(a, b);
                self.z.swap(a, b);
            }
        }
    }

    /// Multiply a Pauli on the lanes of `mask`.
    fn apply(&mut self, q: usize, (x, z): (bool, bool), mask: u64) {
        if x {
            self.x[q] ^= mask;
        }
        if z {
            self.z[q] ^= mask;
        }
    }

    /// Run `ops` once, writing each measurement's flips into `flips`.
    fn pass(&mut self, ops: &[Op], flips: &mut [u64], mut mode: Mode<'_>) {
        let mut record = 0;
        for op in ops {
            self.step(op, flips, &mut record, &mut mode);
        }
    }

    /// Apply one op; a measurement writes `flips[*record]` and advances it.
    fn step(&mut self, op: &Op, flips: &mut [u64], record: &mut usize, mode: &mut Mode<'_>) {
        match *op {
            Op::Gate1 { gate, qubit } => self.gate1(gate, qubit),
            Op::Gate2 { gate, a, b } => self.gate2(gate, a, b),
            Op::ResetZ(q) => {
                self.x[q] = 0;
                self.z[q] = randomizer(mode);
            }
            Op::ResetX(q) => {
                self.z[q] = 0;
                self.x[q] = randomizer(mode);
            }
            Op::MeasureZ(q) => {
                flips[*record] = self.x[q];
                *record += 1;
                self.z[q] ^= randomizer(mode);
            }
            Op::MeasureX(q) => {
                flips[*record] = self.z[q];
                *record += 1;
                self.x[q] ^= randomizer(mode);
            }
            Op::XError { qubit, p } => {
                if let Mode::Sample(rng) = mode {
                    self.x[qubit] ^= bernoulli(rng, p);
                }
            }
            Op::ZError { qubit, p } => {
                if let Mode::Sample(rng) = mode {
                    self.z[qubit] ^= bernoulli(rng, p);
                }
            }
            Op::Depolarize1 { qubit, p } => {
                if let Mode::Sample(rng) = mode {
                    let hits = bernoulli(rng, p);
                    for bit in set_bits(hits) {
                        let pauli = pauli_bits(1 + uniform(rng, 3));
                        self.apply(qubit, pauli, 1 << bit);
                    }
                }
            }
            Op::Depolarize2 { a, b, p } => {
                if let Mode::Sample(rng) = mode {
                    let hits = bernoulli(rng, p);
                    for bit in set_bits(hits) {
                        let k = 1 + uniform(rng, 15);
                        self.apply(a, pauli_bits(k & 3), 1 << bit);
                        self.apply(b, pauli_bits(k >> 2), 1 << bit);
                    }
                }
            }
        }
    }
}

fn randomizer(mode: &mut Mode<'_>) -> u64 {
    match mode {
        Mode::Sample(rng) | Mode::Randomize(rng) => rng.next_u64(),
        Mode::Silent => 0,
    }
}

fn set_bits(mut word: u64) -> impl Iterator<Item = u32> {
    std::iter::from_fn(move || {
        (word != 0).then(|| {
            let bit = word.trailing_zeros();
            word &= word - 1;
            bit
        })
    })
}

fn parity(flips: &[u64], records: &[usize]) -> u64 {
    records.iter().fold(0, |acc, &r| acc ^ flips[r])
}

/// The stream seed of batch `b` of a run seeded `seed`: one SplitMix64 output
/// of a counter offset by the batch, so batches never share a stream.
fn batch_seed(seed: u64, batch: u64) -> u64 {
    // An odd multiplier distinct from the generator's increment.
    let mut rng = SplitMix64::new(seed ^ batch.wrapping_mul(0xD1B5_4A32_D192_ED03));
    rng.next_u64()
}

/// Detection events and observable flips of a run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Samples {
    shots: usize,
    detectors: usize,
    observables: usize,
    measurements: usize,
    /// `[batch][detector]` words.
    detection: Vec<u64>,
    /// `[batch][observable]` words.
    observable: Vec<u64>,
    /// `[batch][record]` flip words.
    flips: Vec<u64>,
    reference: Vec<bool>,
}

impl Samples {
    /// Shots sampled.
    #[must_use]
    pub const fn shots(&self) -> usize {
        self.shots
    }

    /// Whether detector `detector` fired in shot `shot`.
    #[must_use]
    pub fn detection(&self, shot: usize, detector: usize) -> bool {
        let word = self.detection[(shot / BATCH) * self.detectors + detector];
        word >> (shot % BATCH) & 1 == 1
    }

    /// The detectors that fired in `shot`, ascending.
    #[must_use]
    pub fn detection_events(&self, shot: usize) -> Vec<usize> {
        (0..self.detectors)
            .filter(|&d| self.detection(shot, d))
            .collect()
    }

    /// The observables flipped in `shot`, bit `k` for observable `k`.
    #[must_use]
    pub fn observable_flips(&self, shot: usize) -> u64 {
        let base = (shot / BATCH) * self.observables;
        (0..self.observables).fold(0, |acc, k| {
            acc | ((self.observable[base + k] >> (shot % BATCH) & 1) << k)
        })
    }

    /// The measured record of `shot`: the tableau's noiseless reference
    /// record, flipped by the frame.
    #[must_use]
    pub fn measurements(&self, shot: usize) -> Vec<bool> {
        let base = (shot / BATCH) * self.measurements;
        (0..self.measurements)
            .map(|r| self.reference[r] ^ (self.flips[base + r] >> (shot % BATCH) & 1 == 1))
            .collect()
    }
}

fn check_deterministic(circuit: &NoisyCircuit) -> Result<()> {
    let mut rng = SplitMix64::new(0x5EED_DE7E_C70A);
    let mut flips = vec![0; circuit.measurements];
    for _ in 0..DETERMINISM_SHOTS / BATCH {
        let mut frames = Frames::new(circuit.qubits);
        frames.pass(&circuit.ops, &mut flips, Mode::Randomize(&mut rng));
        for (kind, parities) in [
            ("detector", &circuit.detectors),
            ("observable", &circuit.observables),
        ] {
            if let Some(index) = parities
                .iter()
                .position(|d| parity(&flips, &d.records) != 0)
            {
                return Err(invalid(
                    kind,
                    format!(
                        "{kind} {index} is not fixed by the noiseless circuit: its parity is \
                         random, so it detects nothing"
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Sample `shots` shots of `circuit` from `seed`.
///
/// # Errors
/// [`QError::InvalidInput`] for a declared detector or observable the
/// noiseless circuit does not fix; [`QError::MemoryExceeded`] for a sample
/// set or tableau over budget; [`QError::Cancelled`], checked per batch.
pub fn run(ctx: &Ctx, circuit: &NoisyCircuit, shots: usize, seed: u64) -> Result<Samples> {
    ctx.check_cancelled()?;
    check_deterministic(circuit)?;
    let reference = circuit.reference(ctx, seed)?;
    let batches = shots.div_ceil(BATCH);
    let words = batches
        .saturating_mul(circuit.measurements + circuit.detectors.len() + circuit.observables.len());
    let bytes = u64::try_from(words.saturating_mul(8)).unwrap_or(u64::MAX);
    if bytes >= qemicore_common::ctx::MemoryBudget::THRESHOLD {
        ctx.memory().check(bytes)?;
    }
    let per_batch: Vec<Result<(Vec<u64>, Vec<u64>, Vec<u64>)>> = (0..batches)
        .into_par_iter()
        .map(|batch| {
            ctx.check_cancelled()?;
            let mut rng = SplitMix64::new(batch_seed(seed, batch as u64));
            let mut frames = Frames::new(circuit.qubits);
            let mut flips = vec![0; circuit.measurements];
            frames.pass(&circuit.ops, &mut flips, Mode::Sample(&mut rng));
            // Lanes past the last shot are cleared, so counts never see them.
            let live = if batch + 1 == batches && !shots.is_multiple_of(BATCH) {
                (1u64 << (shots % BATCH)) - 1
            } else {
                u64::MAX
            };
            for word in &mut flips {
                *word &= live;
            }
            let detection = circuit
                .detectors
                .iter()
                .map(|d| parity(&flips, &d.records))
                .collect();
            let observable = circuit
                .observables
                .iter()
                .map(|o| parity(&flips, &o.records))
                .collect();
            Ok((detection, observable, flips))
        })
        .collect();
    let mut samples = Samples {
        shots,
        detectors: circuit.detectors.len(),
        observables: circuit.observables.len(),
        measurements: circuit.measurements,
        detection: Vec::with_capacity(batches * circuit.detectors.len()),
        observable: Vec::with_capacity(batches * circuit.observables.len()),
        flips: Vec::with_capacity(batches * circuit.measurements),
        reference,
    };
    for batch in per_batch {
        let (detection, observable, flips) = batch?;
        samples.detection.extend(detection);
        samples.observable.extend(observable);
        samples.flips.extend(flips);
    }
    Ok(samples)
}

/// One class of faults with the same effect.
#[derive(Debug, Clone, PartialEq)]
pub struct Mechanism {
    /// Probability that an odd number of the class's faults occur.
    pub probability: f64,
    /// Detectors flipped, ascending.
    pub detectors: Vec<usize>,
    /// Observables flipped, bit `k` for observable `k`.
    pub observables: u64,
}

/// Every elementary fault of a circuit, by effect.
#[derive(Debug, Clone, PartialEq)]
pub struct ErrorModel {
    /// Number of detectors of the circuit.
    pub detectors: usize,
    /// Number of observables of the circuit.
    pub observables: usize,
    /// Classes with a nonzero effect, ordered by effect.
    pub mechanisms: Vec<Mechanism>,
}

/// One elementary fault: a Pauli on one or two qubits after op `at`.
struct Fault {
    at: usize,
    paulis: [(usize, (bool, bool)); 2],
    probability: f64,
}

/// The probability `q` of each of three independent `X`, `Y`, `Z` channels
/// whose composition is a one-qubit depolarizing channel of strength `p`.
///
/// Composing independent channels multiplies their Pauli-group characters:
/// every non-identity Pauli anticommutes with two of the three components,
/// so `(1 − 2q)² = 1 − 4p/3`. The decomposition exists for `p ≤ 3/4`, the
/// fully depolarizing point; `None` above it.
#[must_use]
pub fn depolarize1_component(p: f64) -> Option<f64> {
    let character = 1.0 - 4.0 * p / 3.0;
    (character >= 0.0).then(|| 0.5 * (1.0 - character.sqrt()))
}

/// The probability `q` of each of fifteen independent two-qubit Pauli
/// channels whose composition is a two-qubit depolarizing channel of
/// strength `p`: every non-identity two-qubit Pauli anticommutes with eight
/// of the fifteen, so `(1 − 2q)⁸ = 1 − 16p/15`. `None` above `p = 15/16`.
#[must_use]
pub fn depolarize2_component(p: f64) -> Option<f64> {
    let character = 1.0 - 16.0 * p / 15.0;
    (character >= 0.0).then(|| 0.5 * (1.0 - character.powf(0.125)))
}

fn faults(ops: &[Op]) -> Result<Vec<Fault>> {
    let mut list = Vec::new();
    let none = (usize::MAX, (false, false));
    let beyond = |what: &str, p: f64, limit: &str| QError::Unsupported {
        what: format!("a {what} depolarizing channel of strength {p} in a detector error model"),
        hint: Some(format!(
            "above {limit} the channel is not a composition of independent Pauli channels, \
             so no error model of independent mechanisms describes it"
        )),
    };
    for (at, op) in ops.iter().enumerate() {
        match *op {
            Op::XError { qubit, p } => list.push(Fault {
                at,
                paulis: [(qubit, (true, false)), none],
                probability: p,
            }),
            Op::ZError { qubit, p } => list.push(Fault {
                at,
                paulis: [(qubit, (false, true)), none],
                probability: p,
            }),
            Op::Depolarize1 { qubit, p } => {
                let q = depolarize1_component(p).ok_or_else(|| beyond("one-qubit", p, "3/4"))?;
                for k in 1..=3 {
                    list.push(Fault {
                        at,
                        paulis: [(qubit, pauli_bits(k)), none],
                        probability: q,
                    });
                }
            }
            Op::Depolarize2 { a, b, p } => {
                let q = depolarize2_component(p).ok_or_else(|| beyond("two-qubit", p, "15/16"))?;
                for k in 1..=15 {
                    list.push(Fault {
                        at,
                        paulis: [(a, pauli_bits(k & 3)), (b, pauli_bits(k >> 2))],
                        probability: q,
                    });
                }
            }
            _ => {}
        }
    }
    Ok(list)
}

/// The detector error model of `circuit`.
///
/// Each depolarizing channel enters as its exact decomposition into
/// independent Pauli components ([`depolarize1_component`],
/// [`depolarize2_component`]), so for a circuit whose channels are all within
/// those ranges every mechanism is an independent event and the model's
/// probabilities are exact, not first order: the probability that any parity
/// of detectors and observables is odd is `(1 − Π(1 − 2p_m))/2` over the
/// mechanisms that flip it.
///
/// # Errors
/// As [`run`]'s determinism check; [`QError::Unsupported`] for a
/// depolarizing channel above `3/4` (one qubit) or `15/16` (two qubits);
/// [`QError::Cancelled`] per pass.
pub fn error_model(ctx: &Ctx, circuit: &NoisyCircuit) -> Result<ErrorModel> {
    ctx.check_cancelled()?;
    check_deterministic(circuit)?;
    let faults = faults(&circuit.ops)?;
    let mut effects: std::collections::BTreeMap<(Vec<usize>, u64), f64> =
        std::collections::BTreeMap::new();
    let mut flips = vec![0; circuit.measurements];
    for chunk in faults.chunks(BATCH) {
        ctx.check_cancelled()?;
        let start = chunk[0].at;
        let mut frames = Frames::new(circuit.qubits);
        // Records before the first fault of the chunk are untouched.
        let skipped = circuit.ops[..start]
            .iter()
            .filter(|op| matches!(op, Op::MeasureZ(_) | Op::MeasureX(_)))
            .count();
        flips[..skipped].fill(0);
        let mut record = skipped;
        let mut next = 0;
        for (index, op) in circuit.ops.iter().enumerate().skip(start) {
            frames.step(op, &mut flips, &mut record, &mut Mode::Silent);
            // A fault "at" op `index` happens just after it.
            while next < chunk.len() && chunk[next].at == index {
                for &(q, pauli) in &chunk[next].paulis {
                    if q != usize::MAX {
                        frames.apply(q, pauli, 1 << next);
                    }
                }
                next += 1;
            }
        }
        for (lane, fault) in chunk.iter().enumerate() {
            let detectors: Vec<usize> = circuit
                .detectors
                .iter()
                .enumerate()
                .filter(|(_, d)| parity(&flips, &d.records) >> lane & 1 == 1)
                .map(|(i, _)| i)
                .collect();
            let observables = circuit
                .observables
                .iter()
                .enumerate()
                .fold(0, |acc, (k, o)| {
                    acc | ((parity(&flips, &o.records) >> lane & 1) << k)
                });
            if detectors.is_empty() && observables == 0 {
                continue;
            }
            let entry = effects.entry((detectors, observables)).or_insert(0.0);
            *entry = *entry * (1.0 - fault.probability) + fault.probability * (1.0 - *entry);
        }
    }
    Ok(ErrorModel {
        detectors: circuit.detectors.len(),
        observables: circuit.observables.len(),
        mechanisms: effects
            .into_iter()
            .map(|((detectors, observables), probability)| Mechanism {
                probability,
                detectors,
                observables,
            })
            .collect(),
    })
}
