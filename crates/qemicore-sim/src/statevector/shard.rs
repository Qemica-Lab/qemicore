//! The statevector's arithmetic, for a register held in pieces.
//!
//! A caller that splits the `2^n` amplitudes of a register over several
//! holders — `qemicore_dist` shards them over worker processes by their top
//! qubits — needs the per-amplitude updates and the reduction grains of
//! [`Statevector`](super::Statevector) from outside it. Everything here *is*
//! that code: [`lower`] is the lowering [`apply_gate`](super::Statevector::apply_gate)
//! runs, [`apply`] the sweep it calls, [`collapse`] the measurement rule, and
//! the three `*_grain` functions the grain partials every reduction folds.
//! Nothing is a second implementation, so a holder that applies the same
//! steps to the same amplitudes gets the same bits.
//!
//! # Halves held apart
//!
//! A step whose target is a qubit the holder does not own pairs each of its
//! amplitudes with one held elsewhere. [`apply_half`] performs one side of
//! that pair update, given the partner's amplitudes on the indices the
//! step's (holder-local) controls select, in index order: the lower side
//! computes `u₀₀·p + u₀₁·q` and the upper `u₁₀·p + u₁₁·q`, the very
//! expressions of the in-process pair update, so the two sides together are
//! that update to the bit. A diagonal or one-sided phase needs no partner.

use qemicore_common::Result;
use qemicore_ops::Complex;
use qemicore_qir::circuit::Gate;

use super::{
    GRAIN, Kernel, apply_kernel, bilinear_grain as bilinear, check_qubit, invalid,
    norm_grain as norm, weights,
};

/// Amplitudes per reduction grain: the in-process reductions sum each run of
/// this many consecutive amplitudes from zero and then fold the runs in
/// index order. A holder of whole grains reproduces them exactly.
pub const REDUCTION_GRAIN: usize = GRAIN;

/// The shape of a step's kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// A general 2×2 matrix; four values, row-major.
    Matrix,
    /// `diag(d0, d1)`; two values.
    Diagonal,
    /// `diag(1, d1)`; one value.
    Phase,
    /// The exchange of the two halves; no value.
    Flip,
}

impl Shape {
    /// Number of complex values the kernel carries.
    #[must_use]
    pub const fn values(self) -> usize {
        match self {
            Self::Matrix => 4,
            Self::Diagonal => 2,
            Self::Phase => 1,
            Self::Flip => 0,
        }
    }
}

/// One kernel application: a kernel on `target` under a control mask.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    target: usize,
    controls: usize,
    kernel: Kernel,
}

impl Step {
    /// A step from its parts, as [`Self::shape`] and [`Self::values`] give
    /// them.
    ///
    /// # Errors
    /// `QError::InvalidInput` for the wrong number of values, a non-finite
    /// value, or a control on the target.
    pub fn new(shape: Shape, target: usize, controls: usize, values: &[Complex]) -> Result<Self> {
        if values.len() != shape.values() {
            return Err(invalid(
                "statevector.step",
                format!(
                    "a {shape:?} kernel carries {} values, not {}",
                    shape.values(),
                    values.len()
                ),
            ));
        }
        if values
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(invalid(
                "statevector.step",
                "a kernel value is not finite".into(),
            ));
        }
        if target >= usize::BITS as usize || (controls >> target) & 1 == 1 {
            return Err(invalid(
                "statevector.step",
                format!("target {target} is not a qubit apart from the controls {controls:#b}"),
            ));
        }
        let kernel = match (shape, values) {
            (Shape::Matrix, &[a, b, c, d]) => Kernel::Matrix([a, b, c, d]),
            (Shape::Diagonal, &[a, b]) => Kernel::Diagonal(a, b),
            (Shape::Phase, &[a]) => Kernel::Phase(a),
            _ => Kernel::Flip,
        };
        Ok(Self {
            target,
            controls,
            kernel,
        })
    }

    /// The target qubit.
    #[must_use]
    pub const fn target(&self) -> usize {
        self.target
    }

    /// The control mask: bit `j` set for a control on qubit `j`.
    #[must_use]
    pub const fn controls(&self) -> usize {
        self.controls
    }

    /// The kernel's shape.
    #[must_use]
    pub const fn shape(&self) -> Shape {
        match self.kernel {
            Kernel::Matrix(_) => Shape::Matrix,
            Kernel::Diagonal(..) => Shape::Diagonal,
            Kernel::Phase(_) => Shape::Phase,
            Kernel::Flip => Shape::Flip,
        }
    }

    /// The kernel's values, as [`Self::new`] takes them.
    #[must_use]
    pub fn values(&self) -> Vec<Complex> {
        match self.kernel {
            Kernel::Matrix(m) => m.to_vec(),
            Kernel::Diagonal(a, b) => vec![a, b],
            Kernel::Phase(a) => vec![a],
            Kernel::Flip => Vec::new(),
        }
    }

    /// Whether one side of the pair update reads the other: true for a
    /// matrix and an exchange, false for a diagonal and a phase.
    #[must_use]
    pub const fn mixes(&self) -> bool {
        matches!(self.kernel, Kernel::Matrix(_) | Kernel::Flip)
    }

    /// The same kernel on other operands — a holder's own numbering of the
    /// target and controls.
    #[must_use]
    pub const fn with_operands(self, target: usize, controls: usize) -> Self {
        Self {
            target,
            controls,
            kernel: self.kernel,
        }
    }
}

/// A gate on a register of `register` qubits as the steps
/// [`Statevector::apply_gate`](super::Statevector::apply_gate) applies, in
/// order, after the same checks.
///
/// # Errors
/// As `apply_gate`.
pub fn lower(gate: Gate, qubits: &[usize], register: usize) -> Result<Vec<Step>> {
    super::validate(gate, qubits, register)?;
    Ok(super::lower(gate, qubits)?
        .applications()
        .iter()
        .map(|&(target, controls, kernel)| Step {
            target,
            controls,
            kernel,
        })
        .collect())
}

/// The outcome a measurement of `qubit` reads from the outcome weights
/// `[p0, p1]` and the draw, and the step that collapses the state onto it —
/// the rule of [`Statevector::measure`](super::Statevector::measure).
///
/// # Errors
/// `QError::Numeric` when the outcome drawn has no weight, as `measure`.
pub fn collapse(qubit: usize, p0: f64, p1: f64, draw: f64) -> Result<(bool, Step)> {
    let (outcome, kernel) = super::collapse(p0, p1, draw)?;
    Ok((
        outcome,
        Step {
            target: qubit,
            controls: 0,
            kernel,
        },
    ))
}

/// The `X` a reset applies after reading `1`.
#[must_use]
pub const fn flip(qubit: usize) -> Step {
    Step {
        target: qubit,
        controls: 0,
        kernel: Kernel::Flip,
    }
}

/// The factor `e^{iφ}` [`Statevector::apply_global_phase`](super::Statevector::apply_global_phase)
/// multiplies by; `None` for a phase of zero, which it skips.
///
/// # Errors
/// `QError::InvalidInput` for a non-finite phase.
pub fn phase_factor(phase: f64) -> Result<Option<Complex>> {
    super::phase_factor(phase)
}

/// Multiply every amplitude by `factor`, as the global phase is applied.
pub fn rotate(amplitudes: &mut [Complex], factor: Complex) {
    for z in amplitudes.iter_mut() {
        *z = factor * *z;
    }
}

/// Apply `step` to `amplitudes`, a whole register in the step's numbering.
///
/// # Errors
/// `QError::InvalidInput` for a length that is not a power of two, a
/// target outside it, or controls outside it.
pub fn apply(amplitudes: &mut [Complex], step: &Step, parallel: bool) -> Result<()> {
    let qubits = register_of(amplitudes.len())?;
    check_qubit(step.target, qubits)?;
    if step.controls >> qubits != 0 {
        return Err(invalid(
            "statevector.step",
            format!(
                "controls {:#b} outside a register of {qubits}",
                step.controls
            ),
        ));
    }
    apply_kernel(
        amplitudes,
        step.target,
        step.controls,
        &step.kernel,
        parallel,
    );
    Ok(())
}

/// One side of a step whose target is a qubit `mine` does not hold.
///
/// `mine` holds the amplitudes with the target bit clear (`upper == false`)
/// or set (`upper == true`); `step.controls()` is in `mine`'s own numbering,
/// and its target is ignored. For a step that [mixes](Step::mixes), `theirs`
/// holds the partner's amplitudes on the indices the controls select, in
/// index order — what [`active`] returns on the partner; otherwise it must be
/// empty.
///
/// # Errors
/// `QError::InvalidInput` for a length that is not a power of two, controls
/// outside it, or a partner of the wrong length.
pub fn apply_half(
    mine: &mut [Complex],
    theirs: &[Complex],
    step: &Step,
    upper: bool,
) -> Result<()> {
    let qubits = register_of(mine.len())?;
    let controls = step.controls;
    if controls >> qubits != 0 {
        return Err(invalid(
            "statevector.step",
            format!("controls {controls:#b} outside a register of {qubits}"),
        ));
    }
    let want = if step.mixes() {
        mine.len() >> controls.count_ones()
    } else {
        0
    };
    if theirs.len() != want {
        return Err(invalid(
            "statevector.step",
            format!(
                "the partner sent {} amplitudes for a step that reads {want}",
                theirs.len()
            ),
        ));
    }
    let selected = (0..mine.len()).filter(|j| j & controls == controls);
    match step.kernel {
        Kernel::Matrix([m00, m01, m10, m11]) => {
            for (j, &t) in selected.zip(theirs) {
                let z = mine[j];
                // The pair update of `Dense`, with p the lower amplitude and q
                // the upper one.
                mine[j] = if upper {
                    m10 * t + m11 * z
                } else {
                    m00 * z + m01 * t
                };
            }
        }
        Kernel::Flip => {
            for (j, &t) in selected.zip(theirs) {
                mine[j] = t;
            }
        }
        Kernel::Diagonal(d0, d1) => {
            let d = if upper { d1 } else { d0 };
            for j in selected {
                mine[j] = d * mine[j];
            }
        }
        Kernel::Phase(d1) => {
            if upper {
                for j in selected {
                    mine[j] = d1 * mine[j];
                }
            }
        }
    }
    Ok(())
}

/// The amplitudes on the indices whose `controls` bits are all set, in index
/// order: what a partner needs for [`apply_half`].
#[must_use]
pub fn active(amplitudes: &[Complex], controls: usize) -> Vec<Complex> {
    amplitudes
        .iter()
        .enumerate()
        .filter(|(j, _)| j & controls == controls)
        .map(|(_, z)| *z)
        .collect()
}

/// One grain's share of the squared norm, as `norm_squared` sums it.
#[must_use]
pub fn norm_grain(chunk: &[Complex]) -> f64 {
    norm(chunk)
}

/// One grain's `[Σ|a|² with the bit clear, Σ|a|² with it set]` for `qubit`,
/// the grain starting at amplitude index `offset`, as a measurement sums it.
#[must_use]
pub fn weights_grain(chunk: &[Complex], offset: usize, qubit: usize) -> [f64; 2] {
    weights(chunk, offset, qubit)
}

/// One grain's share of `Σᵢ (-1)^{|i∧z|} conj(a_{i⊕x}) aᵢ`, as a Pauli
/// expectation sums it, before the factor `i^{n_Y}`.
///
/// `chunk` starts at index `offset`; `partner` holds the amplitudes from
/// index `partner_offset` on, and must contain every `i ⊕ x` of the chunk.
///
/// # Panics
/// If `partner` does not contain them.
#[must_use]
pub fn bilinear_grain(
    chunk: &[Complex],
    offset: usize,
    partner: &[Complex],
    partner_offset: usize,
    x: usize,
    z: usize,
) -> Complex {
    bilinear(chunk, offset, partner, partner_offset, x, z)
}

fn register_of(len: usize) -> Result<usize> {
    if !len.is_power_of_two() {
        return Err(invalid(
            "statevector.amplitudes",
            format!("{len} amplitudes are not a register"),
        ));
    }
    Ok(len.trailing_zeros() as usize)
}

#[cfg(test)]
mod tests {
    use super::super::Statevector;
    use super::*;
    use qemicore_common::ctx::Ctx;

    /// A register split in two by its top qubit: steps on the top qubit,
    /// applied as two halves, are the whole-register update to the bit.
    #[test]
    fn two_halves_are_the_whole_update() {
        let ctx = Ctx::new();
        let n = 5;
        let mut whole = Statevector::zero(&ctx, n).expect("state");
        for q in 0..n {
            whole.apply_gate(Gate::H, &[q]).expect("h");
            whole
                .apply_gate(Gate::Rz(0.3 + q as f64), &[q])
                .expect("rz");
        }
        let top = n - 1;
        let half = 1 << top;
        let gates: [(Gate, Vec<usize>); 6] = [
            (Gate::Ry(0.7), vec![top]),
            (Gate::Cx, vec![1, top]),
            (Gate::T, vec![top]),
            (Gate::Cy, vec![0, top]),
            (Gate::Rz(-1.1), vec![top]),
            (Gate::Ccx, vec![0, 2, top]),
        ];
        let mut lo = whole.amplitudes()[..half].to_vec();
        let mut hi = whole.amplitudes()[half..].to_vec();
        for (gate, qubits) in gates {
            whole.apply_gate(gate, &qubits).expect("whole");
            for step in lower(gate, &qubits, n).expect("lower") {
                assert_eq!(step.target(), top);
                let local = step.with_operands(0, step.controls());
                let (from_lo, from_hi) = if step.mixes() {
                    (active(&lo, local.controls()), active(&hi, local.controls()))
                } else {
                    (Vec::new(), Vec::new())
                };
                apply_half(&mut lo, &from_hi, &local, false).expect("lo");
                apply_half(&mut hi, &from_lo, &local, true).expect("hi");
            }
        }
        for (a, b) in lo.iter().chain(&hi).zip(whole.amplitudes()) {
            assert_eq!(
                (a.re.to_bits(), a.im.to_bits()),
                (b.re.to_bits(), b.im.to_bits())
            );
        }
        let rebuilt = Step::new(
            Shape::Matrix,
            2,
            1,
            &lower(Gate::H, &[2], n).expect("h")[0].values(),
        )
        .expect("rebuilt");
        assert_eq!(rebuilt.shape(), Shape::Matrix);
        assert!(Step::new(Shape::Phase, 1, 0b10, &[Complex::ONE]).is_err());
        assert!(Step::new(Shape::Flip, 1, 0, &[Complex::ONE]).is_err());
    }
}
