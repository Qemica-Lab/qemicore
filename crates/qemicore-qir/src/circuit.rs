//! The logical circuit: the lowest level of the IR and the one every simulator
//! and every interchange format reads.
//!
//! # Conventions
//!
//! Qubit `j` is bit `j` of a basis-state index, least significant first — the
//! convention of `qemicore_ops`, so a Pauli sum and a circuit over the same
//! register agree without a relabelling. For a controlled gate the controls
//! come first in the operand list and the target last.
//!
//! Rotations are `R_P(θ) = exp(-i θ P / 2)`. [`Gate::Phase`] is
//! `diag(1, e^{iθ})`, which differs from `Rz(θ)` by the global phase
//! `e^{iθ/2}`. The circuit carries a global phase so that a rewrite which
//! trades one for the other stays an identity of operators and not only of
//! measurement statistics: a pass that is used inside a controlled block
//! cannot afford to lose it.
//!
//! Instructions run in the order they were pushed. A gate may be conditioned
//! on one classical bit, which is the feed-forward a teleportation or a
//! syndrome-extraction circuit needs and nothing more.

use qemicore_common::{QError, Result};
use qemicore_ops::Complex;

/// Largest register a circuit may declare.
///
/// Set by what the stabilizer and matrix-product simulators admit. A
/// statevector stops far earlier and states its own ceiling, as does the
/// two-mask Pauli type of `qemicore_ops`, which holds 64 qubits.
pub const MAX_QUBITS: usize = 4096;

/// A gate of the logical gate set.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Gate {
    /// Hadamard.
    H,
    /// Pauli X.
    X,
    /// Pauli Y.
    Y,
    /// Pauli Z.
    Z,
    /// `S = diag(1, i)`.
    S,
    /// `S† = diag(1, -i)`.
    Sdg,
    /// `√X`, with `Sx² = X` exactly.
    Sx,
    /// `(√X)†`.
    Sxdg,
    /// `T = diag(1, e^{iπ/4})`.
    T,
    /// `T†`.
    Tdg,
    /// `exp(-i θ X / 2)`.
    Rx(f64),
    /// `exp(-i θ Y / 2)`.
    Ry(f64),
    /// `exp(-i θ Z / 2)`.
    Rz(f64),
    /// `diag(1, e^{iθ})`.
    Phase(f64),
    /// Controlled X; operands `[control, target]`.
    Cx,
    /// Controlled Y; operands `[control, target]`.
    Cy,
    /// Controlled Z; symmetric in its operands.
    Cz,
    /// Exchange of two qubits.
    Swap,
    /// Toffoli; operands `[control, control, target]`.
    Ccx,
    /// Doubly controlled Z; symmetric in its operands.
    Ccz,
}

impl Gate {
    /// Number of qubits the gate acts on.
    #[must_use]
    pub const fn arity(self) -> usize {
        match self {
            Self::Cx | Self::Cy | Self::Cz | Self::Swap => 2,
            Self::Ccx | Self::Ccz => 3,
            _ => 1,
        }
    }

    /// Lower-case mnemonic, as OpenQASM 3's standard library spells it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::H => "h",
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
            Self::S => "s",
            Self::Sdg => "sdg",
            Self::Sx => "sx",
            Self::Sxdg => "sxdg",
            Self::T => "t",
            Self::Tdg => "tdg",
            Self::Rx(_) => "rx",
            Self::Ry(_) => "ry",
            Self::Rz(_) => "rz",
            Self::Phase(_) => "p",
            Self::Cx => "cx",
            Self::Cy => "cy",
            Self::Cz => "cz",
            Self::Swap => "swap",
            Self::Ccx => "ccx",
            Self::Ccz => "ccz",
        }
    }

    /// The rotation angle, for the four parameterised gates.
    #[must_use]
    pub const fn angle(self) -> Option<f64> {
        match self {
            Self::Rx(t) | Self::Ry(t) | Self::Rz(t) | Self::Phase(t) => Some(t),
            _ => None,
        }
    }

    /// Whether the gate is in the Clifford group *by construction*.
    ///
    /// A rotation is never reported as Clifford, even at a multiple of `π/2`:
    /// deciding that from a float is a tolerance, and a pass that wants it
    /// must state the tolerance it used.
    #[must_use]
    pub const fn is_clifford(self) -> bool {
        matches!(
            self,
            Self::H
                | Self::X
                | Self::Y
                | Self::Z
                | Self::S
                | Self::Sdg
                | Self::Sx
                | Self::Sxdg
                | Self::Cx
                | Self::Cy
                | Self::Cz
                | Self::Swap
        )
    }

    /// The inverse gate.
    #[must_use]
    pub fn adjoint(self) -> Self {
        match self {
            Self::S => Self::Sdg,
            Self::Sdg => Self::S,
            Self::Sx => Self::Sxdg,
            Self::Sxdg => Self::Sx,
            Self::T => Self::Tdg,
            Self::Tdg => Self::T,
            Self::Rx(t) => Self::Rx(-t),
            Self::Ry(t) => Self::Ry(-t),
            Self::Rz(t) => Self::Rz(-t),
            Self::Phase(t) => Self::Phase(-t),
            other => other,
        }
    }

    /// The 2×2 matrix of a one-qubit gate, row-major `[m00, m01, m10, m11]`;
    /// `None` for a gate on more than one qubit.
    #[must_use]
    pub fn matrix(self) -> Option<[Complex; 4]> {
        let c = Complex::new;
        let r = std::f64::consts::FRAC_1_SQRT_2;
        let zero = Complex::ZERO;
        let one = Complex::ONE;
        let diag = |phase: Complex| [one, zero, zero, phase];
        Some(match self {
            Self::H => [c(r, 0.0), c(r, 0.0), c(r, 0.0), c(-r, 0.0)],
            Self::X => [zero, one, one, zero],
            Self::Y => [zero, c(0.0, -1.0), c(0.0, 1.0), zero],
            Self::Z => diag(c(-1.0, 0.0)),
            Self::S => diag(c(0.0, 1.0)),
            Self::Sdg => diag(c(0.0, -1.0)),
            Self::Sx => [c(0.5, 0.5), c(0.5, -0.5), c(0.5, -0.5), c(0.5, 0.5)],
            Self::Sxdg => [c(0.5, -0.5), c(0.5, 0.5), c(0.5, 0.5), c(0.5, -0.5)],
            Self::T => diag(c(r, r)),
            Self::Tdg => diag(c(r, -r)),
            Self::Rx(t) => {
                let (s, k) = (t / 2.0).sin_cos();
                [c(k, 0.0), c(0.0, -s), c(0.0, -s), c(k, 0.0)]
            }
            Self::Ry(t) => {
                let (s, k) = (t / 2.0).sin_cos();
                [c(k, 0.0), c(-s, 0.0), c(s, 0.0), c(k, 0.0)]
            }
            Self::Rz(t) => {
                let (s, k) = (t / 2.0).sin_cos();
                [c(k, -s), zero, zero, c(k, s)]
            }
            Self::Phase(t) => {
                let (s, k) = t.sin_cos();
                diag(c(k, s))
            }
            Self::Cx | Self::Cy | Self::Cz | Self::Swap | Self::Ccx | Self::Ccz => return None,
        })
    }
}

/// One step of a circuit.
#[derive(Debug, Clone, PartialEq)]
pub enum Instruction {
    /// Apply a gate, optionally only when a classical bit holds `1`.
    Gate {
        /// The gate.
        gate: Gate,
        /// Its operands: controls first, target last.
        qubits: Vec<usize>,
        /// Classical bit that must hold `1` for the gate to act.
        condition: Option<usize>,
    },
    /// Measure a qubit in the computational basis into a classical bit.
    Measure {
        /// The measured qubit.
        qubit: usize,
        /// The classical bit that receives the outcome.
        clbit: usize,
    },
    /// Return a qubit to `|0⟩`.
    Reset {
        /// The qubit reset.
        qubit: usize,
    },
}

impl Instruction {
    /// The qubits the instruction touches.
    #[must_use]
    pub fn qubits(&self) -> &[usize] {
        match self {
            Self::Gate { qubits, .. } => qubits,
            Self::Measure { qubit, .. } | Self::Reset { qubit } => std::slice::from_ref(qubit),
        }
    }
}

/// An ordered list of instructions over a fixed quantum and classical register.
#[derive(Debug, Clone, PartialEq)]
pub struct Circuit {
    qubits: usize,
    clbits: usize,
    global_phase: f64,
    instructions: Vec<Instruction>,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

impl Circuit {
    /// An empty circuit on `qubits` qubits and `clbits` classical bits.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] above [`MAX_QUBITS`] in either register.
    pub fn new(qubits: usize, clbits: usize) -> Result<Self> {
        if qubits > MAX_QUBITS || clbits > MAX_QUBITS {
            return Err(invalid(
                "circuit.registers",
                format!(
                    "{qubits} qubits and {clbits} classical bits exceed the limit of {MAX_QUBITS}"
                ),
            ));
        }
        Ok(Self {
            qubits,
            clbits,
            global_phase: 0.0,
            instructions: Vec::new(),
        })
    }

    /// Size of the quantum register.
    #[must_use]
    pub const fn qubits(&self) -> usize {
        self.qubits
    }

    /// Size of the classical register.
    #[must_use]
    pub const fn clbits(&self) -> usize {
        self.clbits
    }

    /// The global phase `φ`: the circuit implements `e^{iφ}` times the product
    /// of its gates.
    #[must_use]
    pub const fn global_phase(&self) -> f64 {
        self.global_phase
    }

    /// Add to the global phase.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a non-finite phase.
    pub fn add_global_phase(&mut self, phase: f64) -> Result<()> {
        if !phase.is_finite() {
            return Err(invalid(
                "circuit.global_phase",
                format!("{phase} is not finite"),
            ));
        }
        self.global_phase += phase;
        Ok(())
    }

    /// The instructions, in execution order.
    #[must_use]
    pub fn instructions(&self) -> &[Instruction] {
        &self.instructions
    }

    /// Number of instructions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.instructions.len()
    }

    /// Whether the circuit has no instructions.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.instructions.is_empty()
    }

    fn check_qubits(&self, gate: Gate, qubits: &[usize]) -> Result<()> {
        if qubits.len() != gate.arity() {
            return Err(invalid(
                "circuit.gate",
                format!(
                    "{} takes {} qubits, {} given",
                    gate.name(),
                    gate.arity(),
                    qubits.len()
                ),
            ));
        }
        for (i, &q) in qubits.iter().enumerate() {
            if q >= self.qubits {
                return Err(invalid(
                    "circuit.gate",
                    format!("qubit {q} is outside a register of {}", self.qubits),
                ));
            }
            if qubits[..i].contains(&q) {
                return Err(invalid(
                    "circuit.gate",
                    format!("{} names qubit {q} twice", gate.name()),
                ));
            }
        }
        if gate.angle().is_some_and(|t| !t.is_finite()) {
            return Err(invalid(
                "circuit.gate",
                format!("{} has a non-finite angle", gate.name()),
            ));
        }
        Ok(())
    }

    /// Append a gate.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a wrong operand count, an operand outside
    /// the register, a repeated operand or a non-finite angle.
    pub fn gate(&mut self, gate: Gate, qubits: &[usize]) -> Result<&mut Self> {
        self.check_qubits(gate, qubits)?;
        self.instructions.push(Instruction::Gate {
            gate,
            qubits: qubits.to_vec(),
            condition: None,
        });
        Ok(self)
    }

    /// Append a gate that acts only when classical bit `clbit` holds `1`.
    ///
    /// # Errors
    /// As [`Circuit::gate`], and for a classical bit outside the register.
    pub fn gate_if(&mut self, clbit: usize, gate: Gate, qubits: &[usize]) -> Result<&mut Self> {
        self.check_qubits(gate, qubits)?;
        self.check_clbit(clbit)?;
        self.instructions.push(Instruction::Gate {
            gate,
            qubits: qubits.to_vec(),
            condition: Some(clbit),
        });
        Ok(self)
    }

    fn check_clbit(&self, clbit: usize) -> Result<()> {
        if clbit >= self.clbits {
            return Err(invalid(
                "circuit.clbit",
                format!(
                    "classical bit {clbit} is outside a register of {}",
                    self.clbits
                ),
            ));
        }
        Ok(())
    }

    /// Append a computational-basis measurement.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a qubit or classical bit outside its register.
    pub fn measure(&mut self, qubit: usize, clbit: usize) -> Result<&mut Self> {
        if qubit >= self.qubits {
            return Err(invalid(
                "circuit.measure",
                format!("qubit {qubit} is outside a register of {}", self.qubits),
            ));
        }
        self.check_clbit(clbit)?;
        self.instructions
            .push(Instruction::Measure { qubit, clbit });
        Ok(self)
    }

    /// Append a reset to `|0⟩`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a qubit outside the register.
    pub fn reset(&mut self, qubit: usize) -> Result<&mut Self> {
        if qubit >= self.qubits {
            return Err(invalid(
                "circuit.reset",
                format!("qubit {qubit} is outside a register of {}", self.qubits),
            ));
        }
        self.instructions.push(Instruction::Reset { qubit });
        Ok(self)
    }

    /// Append every instruction of `other`, with its global phase.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when `other` needs a larger register.
    pub fn append(&mut self, other: &Self) -> Result<&mut Self> {
        if other.qubits > self.qubits || other.clbits > self.clbits {
            return Err(invalid(
                "circuit.append",
                format!(
                    "a circuit on {}+{} bits does not fit one on {}+{}",
                    other.qubits, other.clbits, self.qubits, self.clbits
                ),
            ));
        }
        self.global_phase += other.global_phase;
        self.instructions.extend(other.instructions.iter().cloned());
        Ok(self)
    }

    /// Whether every instruction is an unconditioned gate, so the circuit is
    /// one unitary.
    #[must_use]
    pub fn is_unitary(&self) -> bool {
        self.instructions.iter().all(|i| {
            matches!(
                i,
                Instruction::Gate {
                    condition: None,
                    ..
                }
            )
        })
    }

    /// The inverse circuit.
    ///
    /// # Errors
    /// [`QError::Unsupported`] when the circuit measures, resets or conditions
    /// a gate: none of those has an inverse.
    pub fn adjoint(&self) -> Result<Self> {
        if !self.is_unitary() {
            return Err(QError::Unsupported {
                what: "the adjoint of a circuit with measurement, reset or classical control"
                    .into(),
                hint: None,
            });
        }
        let instructions = self
            .instructions
            .iter()
            .rev()
            .map(|i| match i {
                Instruction::Gate { gate, qubits, .. } => Instruction::Gate {
                    gate: gate.adjoint(),
                    qubits: qubits.clone(),
                    condition: None,
                },
                other => other.clone(),
            })
            .collect();
        Ok(Self {
            qubits: self.qubits,
            clbits: self.clbits,
            global_phase: -self.global_phase,
            instructions,
        })
    }

    /// Number of gates for which `predicate` holds.
    #[must_use]
    pub fn count(&self, predicate: impl Fn(Gate) -> bool) -> usize {
        self.instructions
            .iter()
            .filter(|i| matches!(i, Instruction::Gate { gate, .. } if predicate(*gate)))
            .count()
    }

    /// Circuit depth: the longest chain of instructions that share a qubit.
    ///
    /// A conditioned gate is also ordered after the measurement that wrote its
    /// classical bit.
    #[must_use]
    pub fn depth(&self) -> usize {
        let mut qubit_level = vec![0usize; self.qubits];
        let mut clbit_level = vec![0usize; self.clbits];
        let mut depth = 0;
        for instruction in &self.instructions {
            let mut level = instruction
                .qubits()
                .iter()
                .map(|&q| qubit_level[q])
                .max()
                .unwrap_or(0);
            match instruction {
                Instruction::Gate {
                    condition: Some(c), ..
                } => level = level.max(clbit_level[*c]),
                Instruction::Measure { clbit, .. } => level = level.max(clbit_level[*clbit]),
                _ => {}
            }
            level += 1;
            for &q in instruction.qubits() {
                qubit_level[q] = level;
            }
            if let Instruction::Measure { clbit, .. } = instruction {
                clbit_level[*clbit] = level;
            }
            depth = depth.max(level);
        }
        depth
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mul(a: [Complex; 4], b: [Complex; 4]) -> [Complex; 4] {
        [
            a[0] * b[0] + a[1] * b[2],
            a[0] * b[1] + a[1] * b[3],
            a[2] * b[0] + a[3] * b[2],
            a[2] * b[1] + a[3] * b[3],
        ]
    }

    fn close(a: [Complex; 4], b: [Complex; 4]) -> bool {
        a.iter().zip(&b).all(|(x, y)| (*x - *y).abs() < 1e-14)
    }

    const ONE_QUBIT: [Gate; 14] = [
        Gate::H,
        Gate::X,
        Gate::Y,
        Gate::Z,
        Gate::S,
        Gate::Sdg,
        Gate::Sx,
        Gate::Sxdg,
        Gate::T,
        Gate::Tdg,
        Gate::Rx(0.37),
        Gate::Ry(-1.2),
        Gate::Rz(2.9),
        Gate::Phase(0.61),
    ];

    #[test]
    fn every_one_qubit_gate_times_its_adjoint_is_the_identity() {
        let identity = [Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::ONE];
        for gate in ONE_QUBIT {
            let m = gate.matrix().unwrap();
            let d = gate.adjoint().matrix().unwrap();
            assert!(close(mul(m, d), identity), "{gate:?}");
            // The adjoint's matrix is the conjugate transpose, not merely an inverse.
            let dagger = [m[0].conj(), m[2].conj(), m[1].conj(), m[3].conj()];
            assert!(close(d, dagger), "{gate:?}");
        }
    }

    #[test]
    fn the_named_roots_square_to_what_they_are_roots_of() {
        let m = |g: Gate| g.matrix().unwrap();
        assert!(close(mul(m(Gate::Sx), m(Gate::Sx)), m(Gate::X)));
        assert!(close(mul(m(Gate::S), m(Gate::S)), m(Gate::Z)));
        assert!(close(mul(m(Gate::T), m(Gate::T)), m(Gate::S)));
        // Phase and Rz differ by exactly the stated global phase.
        let t = 0.83;
        let (s, k) = (t / 2.0_f64).sin_cos();
        let phase = Complex::new(k, s);
        let rz = m(Gate::Rz(t));
        assert!(close(m(Gate::Phase(t)), rz.map(|x| x * phase)));
    }

    #[test]
    fn operands_are_validated() {
        let mut c = Circuit::new(3, 1).unwrap();
        assert!(c.gate(Gate::Cx, &[0]).is_err());
        assert!(c.gate(Gate::Cx, &[0, 0]).is_err());
        assert!(c.gate(Gate::H, &[3]).is_err());
        assert!(c.gate(Gate::Rz(f64::NAN), &[0]).is_err());
        assert!(c.measure(0, 1).is_err());
        assert!(c.gate_if(1, Gate::X, &[0]).is_err());
        assert!(c.is_empty());
        assert!(Circuit::new(MAX_QUBITS + 1, 0).is_err());
    }

    #[test]
    fn depth_counts_the_longest_chain_including_feed_forward() {
        let mut c = Circuit::new(3, 1).unwrap();
        c.gate(Gate::H, &[0]).unwrap();
        c.gate(Gate::H, &[2]).unwrap();
        c.gate(Gate::Cx, &[0, 1]).unwrap();
        assert_eq!(c.depth(), 2);
        c.measure(1, 0).unwrap();
        // Acts on an otherwise idle qubit, but must wait for the outcome.
        c.gate_if(0, Gate::X, &[2]).unwrap();
        assert_eq!(c.depth(), 4);
        assert_eq!(c.count(Gate::is_clifford), 4);
        assert!(!c.is_unitary());
        assert!(c.adjoint().is_err());
    }

    #[test]
    fn the_adjoint_reverses_order_and_negates_the_phase() {
        let mut c = Circuit::new(2, 0).unwrap();
        c.gate(Gate::T, &[0]).unwrap();
        c.gate(Gate::Cx, &[0, 1]).unwrap();
        c.add_global_phase(0.25).unwrap();
        let d = c.adjoint().unwrap();
        assert_eq!(
            d.instructions()[1],
            Instruction::Gate {
                gate: Gate::Tdg,
                qubits: vec![0],
                condition: None
            }
        );
        assert!((d.global_phase() + 0.25).abs() < 1e-15);
        assert_eq!(d.adjoint().unwrap(), c);
    }
}
