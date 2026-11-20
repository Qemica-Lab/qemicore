//! Preparation of an arbitrary real-amplitude state on `k` qubits.
//!
//! # The scheme
//!
//! A rotation tree of uniformly controlled `Ry` gates (Möttönen *et al.*
//! 2004; Shende, Bullock and Markov 2006). The qubits are prepared from the
//! most significant down. Qubit `j` is rotated by an angle that depends on
//! the value `x` already written on the qubits above it:
//!
//! ```text
//! θ_j(x) = 2·atan2(n_1, n_0)
//! ```
//!
//! where `n_0` and `n_1` are the norms of the amplitudes that continue the
//! prefix `x` with bit `j` clear and set. On the last qubit the two norms are
//! the two amplitudes themselves, **with their signs** — `Ry(2·atan2(a_1, a_0))`
//! sends `|0⟩` to `(a_0|0⟩ + a_1|1⟩)/r` for either sign of either — so a
//! state with negative amplitudes is prepared exactly, by `Ry` gates alone,
//! and with no phase left over. A prefix of zero norm takes the angle zero.
//!
//! A uniformly controlled rotation on `c` controls is `2^c` plain rotations
//! alternating with `2^c` CX gates whose controls follow the Gray code: the
//! CX before a rotation flips its sign for the control values of odd parity
//! against the Gray word reached so far, so the plain angles `φ` are the
//! Walsh–Hadamard transform of the wanted ones, `φ_j = 2^{-c} Σ_x
//! (-1)^{x·g_j} θ_x`. The whole preparation is `2^k - 1` rotations and
//! `2^k - 2` CX gates.
//!
//! # What is not done
//!
//! The amplitudes must already be normalised, to [`NORM_TOLERANCE`]; a vector
//! that is not is refused and never rescaled. [`Prepare::from_weights`] is the
//! explicit route from non-negative weights to `√(w_l/Σw)`, and it returns
//! the sum it divided by. Complex amplitudes are not prepared.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};

use crate::circuit::{Circuit, Gate};
use crate::control;
use crate::program::{Counts, Layout, Lowered, admit, append_mapped};

/// Largest register a state is prepared on: `2^20` amplitudes and as many
/// rotations.
pub const MAX_QUBITS: usize = 20;

/// How far `Σ a_l²` may sit from one.
pub const NORM_TOLERANCE: f64 = 1e-12;

/// The preparation of one real-amplitude state, as a node.
#[derive(Debug, Clone, PartialEq)]
pub struct Prepare {
    qubits: usize,
    amplitudes: Vec<f64>,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// In-place Walsh–Hadamard transform: `out[g] = Σ_x (-1)^{x·g} in[x]`.
fn walsh_hadamard(values: &mut [f64]) {
    let mut half = 1;
    while half < values.len() {
        for block in values.chunks_exact_mut(2 * half) {
            let (lo, hi) = block.split_at_mut(half);
            for (a, b) in lo.iter_mut().zip(hi) {
                let (x, y) = (*a, *b);
                *a = x + y;
                *b = x - y;
            }
        }
        half *= 2;
    }
}

/// Append a uniformly controlled `Ry`: `Ry(angles[x])` on `target` when the
/// controls, least significant first, hold `x`.
fn multiplexed_ry(
    circuit: &mut Circuit,
    controls: &[usize],
    target: usize,
    angles: &[f64],
) -> Result<()> {
    let count = angles.len();
    let mut plain = angles.to_vec();
    walsh_hadamard(&mut plain);
    for j in 0..count {
        let gray = j ^ (j >> 1);
        circuit.gate(Gate::Ry(plain[gray] / count as f64), &[target])?;
        if !controls.is_empty() {
            // The bit in which this Gray word differs from the next; the last
            // step returns to zero through the top bit.
            let bit = if j + 1 == count {
                controls.len() - 1
            } else {
                (j + 1).trailing_zeros() as usize
            };
            circuit.gate(Gate::Cx, &[controls[bit], target])?;
        }
    }
    Ok(())
}

impl Prepare {
    /// The preparation of `Σ_l amplitudes[l] |l⟩`, index bit `j` on qubit `j`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when the number of amplitudes is not a power
    /// of two, one is not finite, or their squares do not sum to one within
    /// [`NORM_TOLERANCE`]; [`QError::Unsupported`] above [`MAX_QUBITS`].
    pub fn new(amplitudes: &[f64]) -> Result<Self> {
        if !amplitudes.len().is_power_of_two() {
            return Err(invalid(
                "state_prep.amplitudes",
                format!("{} amplitudes is not a power of two", amplitudes.len()),
            ));
        }
        let qubits = amplitudes.len().trailing_zeros() as usize;
        if qubits > MAX_QUBITS {
            return Err(QError::Unsupported {
                what: format!("a state preparation on {qubits} qubits"),
                hint: Some(format!(
                    "the rotation tree stops at {MAX_QUBITS} qubits; it is exponential in \
                     the register by construction"
                )),
            });
        }
        if amplitudes.iter().any(|a| !a.is_finite()) {
            return Err(invalid(
                "state_prep.amplitudes",
                "an amplitude is not finite".into(),
            ));
        }
        let norm: f64 = amplitudes.iter().map(|a| a * a).sum();
        if (norm - 1.0).abs() > NORM_TOLERANCE {
            return Err(invalid(
                "state_prep.amplitudes",
                format!(
                    "the squared amplitudes sum to {norm}, not 1 within {NORM_TOLERANCE:e}; \
                     a state is not rescaled here"
                ),
            ));
        }
        Ok(Self {
            qubits,
            amplitudes: amplitudes.to_vec(),
        })
    }

    /// The preparation of `Σ_l √(w_l/W) |l⟩` with `W = Σ_l w_l`, padded with
    /// zero amplitudes to the next power of two, and `W`.
    ///
    /// This is PREPARE for a linear combination with weights `w_l`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for no weights, a negative or non-finite
    /// weight, or weights that sum to zero; and as [`Self::new`].
    pub fn from_weights(weights: &[f64]) -> Result<(Self, f64)> {
        if weights.is_empty() || weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err(invalid(
                "state_prep.weights",
                "weights must be finite, non-negative and at least one in number".into(),
            ));
        }
        let total: f64 = weights.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return Err(invalid(
                "state_prep.weights",
                format!("the weights sum to {total}, which normalises nothing"),
            ));
        }
        let mut amplitudes = vec![0.0; weights.len().next_power_of_two()];
        for (a, w) in amplitudes.iter_mut().zip(weights) {
            *a = (w / total).sqrt();
        }
        Ok((Self::new(&amplitudes)?, total))
    }

    /// Size of the prepared register.
    #[must_use]
    pub const fn qubits(&self) -> usize {
        self.qubits
    }

    /// The amplitudes, as given.
    #[must_use]
    pub fn amplitudes(&self) -> &[f64] {
        &self.amplitudes
    }

    /// The rotation angles of the tree: entry `j` holds `θ_j(x)` for every
    /// prefix `x` on the qubits above qubit `j`.
    #[must_use]
    pub fn angles(&self) -> Vec<Vec<f64>> {
        // norms[j][i]: norm of the block of 2^j amplitudes starting at i·2^j.
        // Level zero keeps the signs, which is what makes the leaves exact.
        let mut levels = vec![self.amplitudes.clone()];
        for _ in 0..self.qubits {
            let below = &levels[levels.len() - 1];
            let next = below.chunks_exact(2).map(|p| p[0].hypot(p[1])).collect();
            levels.push(next);
        }
        (0..self.qubits)
            .map(|j| {
                levels[j]
                    .chunks_exact(2)
                    .map(|p| 2.0 * p[1].atan2(p[0]))
                    .collect()
            })
            .collect()
    }

    /// Append the preparation, or its inverse, on `qubits` — entry `j` is the
    /// circuit qubit that carries index bit `j`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] when `qubits` does not name the register;
    /// [`QError::Unsupported`], [`QError::MemoryExceeded`] or
    /// [`QError::Cancelled`] as [`admit`] refuses.
    pub fn emit(
        &self,
        ctx: &Ctx,
        circuit: &mut Circuit,
        qubits: &[usize],
        inverse: bool,
    ) -> Result<()> {
        if qubits.len() != self.qubits {
            return Err(invalid(
                "state_prep.qubits",
                format!(
                    "{} qubits given for a register of {}",
                    qubits.len(),
                    self.qubits
                ),
            ));
        }
        admit(ctx, 2 * self.amplitudes.len() as u64)?;
        let mut local = Circuit::new(self.qubits, 0)?;
        let angles = self.angles();
        for j in (0..self.qubits).rev() {
            ctx.check_cancelled()?;
            let controls: Vec<usize> = (j + 1..self.qubits).collect();
            multiplexed_ry(&mut local, &controls, j, &angles[j])?;
        }
        if self.qubits == 0 && self.amplitudes[0] < 0.0 {
            // No qubit carries the sign of the one amplitude; the phase does.
            local.add_global_phase(std::f64::consts::PI)?;
        }
        if inverse {
            local = local.adjoint()?;
        }
        append_mapped(circuit, &local, qubits)
    }

    /// The registers: the prepared qubits as the system, then the control if
    /// any.
    #[must_use]
    pub fn layout(&self, controlled: bool) -> Layout {
        Layout::new(self.qubits, 0, controlled, 0, 0)
    }

    /// The structural counts. Controlled gate by gate, each of the `2^k - 2`
    /// CX gates becomes a Toffoli.
    #[must_use]
    pub fn counts(&self, controlled: bool) -> Counts {
        Counts {
            prepare: 1,
            toffoli: if controlled {
                (self.amplitudes.len() as u64).saturating_sub(2)
            } else {
                0
            },
            ..Counts::default()
        }
    }

    /// Lower to a circuit on the qubits of [`Self::layout`].
    ///
    /// # Errors
    /// As [`Self::emit`].
    pub fn lower(&self, ctx: &Ctx, controlled: bool) -> Result<Circuit> {
        let mut plain = Circuit::new(self.qubits, 0)?;
        let qubits: Vec<usize> = (0..self.qubits).collect();
        self.emit(ctx, &mut plain, &qubits, false)?;
        if controlled {
            control::controlled(ctx, &plain)
        } else {
            Ok(plain)
        }
    }
}

/// Lower the preparation of `Σ_l amplitudes[l] |l⟩` from `|0…0⟩`.
///
/// # Errors
/// As [`Prepare::new`] and [`Prepare::lower`].
pub fn run(ctx: &Ctx, amplitudes: &[f64]) -> Result<Lowered> {
    let node = Prepare::new(amplitudes)?;
    Ok(Lowered {
        layout: node.layout(false),
        counts: node.counts(false),
        circuit: node.lower(ctx, false)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_walsh_hadamard_transform_is_the_signed_sum_it_is_documented_as() {
        let input = [0.3, -1.1, 2.0, 0.7, -0.4, 0.9, 1.3, -2.2];
        let mut fast = input;
        walsh_hadamard(&mut fast);
        for (g, value) in fast.iter().enumerate() {
            let slow: f64 = input
                .iter()
                .enumerate()
                .map(|(x, v)| {
                    if (x & g).count_ones().is_multiple_of(2) {
                        *v
                    } else {
                        -*v
                    }
                })
                .sum();
            assert!((value - slow).abs() < 1e-14);
        }
    }

    #[test]
    fn the_circuit_has_the_stated_size() {
        let ctx = Ctx::new();
        for k in 0..=4usize {
            let dim = 1usize << k;
            let amplitudes = vec![1.0 / (dim as f64).sqrt(); dim];
            let lowered = run(&ctx, &amplitudes).unwrap();
            assert_eq!(lowered.circuit.count(|g| matches!(g, Gate::Ry(_))), dim - 1);
            assert_eq!(
                lowered.circuit.count(|g| g == Gate::Cx),
                dim.saturating_sub(2)
            );
            let node = Prepare::new(&amplitudes).unwrap();
            let controlled = node.lower(&ctx, true).unwrap();
            assert_eq!(
                controlled.count(|g| g.arity() == 3) as u64,
                node.counts(true).toffoli
            );
        }
    }

    #[test]
    fn unnormalised_and_malformed_vectors_are_refused_not_rescaled() {
        assert!(Prepare::new(&[1.0, 1.0]).is_err());
        assert!(Prepare::new(&[1.0, 0.0, 0.0]).is_err());
        assert!(Prepare::new(&[]).is_err());
        assert!(Prepare::new(&[f64::NAN, 0.0]).is_err());
        assert!(Prepare::new(&[1.0 + 1e-10, 0.0]).is_err());
        assert!(Prepare::new(&[1.0, 0.0]).is_ok());
        assert!(Prepare::from_weights(&[]).is_err());
        assert!(Prepare::from_weights(&[1.0, -0.5]).is_err());
        assert!(Prepare::from_weights(&[0.0, 0.0]).is_err());
        let (node, total) = Prepare::from_weights(&[1.0, 2.0, 1.0]).unwrap();
        assert!((total - 4.0).abs() < 1e-15);
        assert_eq!(node.qubits(), 2);
        assert!((node.amplitudes()[1] - 0.5_f64.sqrt()).abs() < 1e-15);
        assert!(node.amplitudes()[3].abs() < 1e-300);
    }

    #[test]
    fn the_ceiling_the_budget_and_a_cancellation_are_honoured() {
        let mut big = vec![0.0; 1usize << (MAX_QUBITS + 1)];
        big[0] = 1.0;
        assert!(matches!(
            Prepare::new(&big),
            Err(QError::Unsupported { .. })
        ));
        let amplitudes = vec![0.25; 16];
        let small = Ctx::new().with_memory_limit(512);
        assert!(matches!(
            run(&small, &amplitudes),
            Err(QError::MemoryExceeded { .. })
        ));
        let ctx = Ctx::new();
        ctx.cancel_token().cancel();
        assert!(matches!(
            run(&ctx, &amplitudes),
            Err(QError::Cancelled { .. })
        ));
    }
}
