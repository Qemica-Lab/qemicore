//! Shared test support: a fixed-seed generator and the reference side of
//! every comparison, built from `qemicore_ops` and `qemicore_tensor` alone.
//!
//! Nothing here calls a lowering. The operators a lowered circuit is compared
//! with are assembled from the Pauli algebra and a Hermitian eigensolver, so
//! an agreement is between two independent computations.
#![allow(dead_code, reason = "each test file uses its own part of this module")]

use qemicore_common::ctx::Ctx;
use qemicore_ops::{Complex, Pauli, PauliString, PauliSum};
use qemicore_qir::circuit::{Circuit, Gate};
use qemicore_qir::unitary;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::hermitian;

/// SplitMix64 (Steele, Lea and Flood 2014): a fixed-seed generator with no
/// state beyond one word, so a failing case is reproduced by its seed.
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub(crate) fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in `[lo, hi)`.
    pub(crate) fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }

    /// Uniform in `0..n`.
    pub(crate) fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next_u64() % n as u64).unwrap()
    }
}

/// A random Pauli string on `qubits` qubits, every factor drawn from I, X, Y, Z.
pub(crate) fn random_string(rng: &mut Rng, qubits: usize) -> PauliString {
    let mut string = PauliString::IDENTITY;
    for q in 0..qubits {
        let pauli = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z][rng.below(4)];
        let single = PauliString::single(q, pauli);
        string = PauliString {
            x: string.x | single.x,
            z: string.z | single.z,
        };
    }
    string
}

/// A Hermitian Pauli sum of `terms` distinct random strings with real
/// coefficients of either sign, bounded away from zero.
pub(crate) fn random_pauli_sum(rng: &mut Rng, qubits: usize, terms: usize) -> PauliSum {
    let mut sum = PauliSum::new(qubits).unwrap();
    while sum.len() < terms {
        let string = random_string(rng, qubits);
        if sum.coefficient(&string).abs() > 0.0 {
            continue;
        }
        let magnitude = rng.range(0.1, 1.0);
        let sign = if rng.below(2) == 0 { 1.0 } else { -1.0 };
        sum.add(string, Complex::real(sign * magnitude));
    }
    sum
}

/// The basis state `|index⟩` of dimension `dim`.
pub(crate) fn basis_state(dim: usize, index: usize) -> Vec<Complex> {
    let mut state = vec![Complex::ZERO; dim];
    state[index] = Complex::ONE;
    state
}

/// The circuit applied to `state`.
pub(crate) fn evolved(ctx: &Ctx, circuit: &Circuit, mut state: Vec<Complex>) -> Vec<Complex> {
    unitary::apply(ctx, circuit, &mut state).unwrap();
    state
}

/// `‖a - b‖_∞` over the entries of two vectors.
pub(crate) fn distance(a: &[Complex], b: &[Complex]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x - *y).abs())
        .fold(0.0, f64::max)
}

/// The largest entrywise difference of two matrices.
pub(crate) fn max_diff(a: &Matrix<Complex>, b: &Matrix<Complex>) -> f64 {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    distance(a.as_slice(), b.as_slice())
}

/// The matrix of a Pauli sum, column by column through `PauliSum::apply`.
pub(crate) fn operator_matrix(sum: &PauliSum) -> Matrix<Complex> {
    let dim = 1usize << sum.qubits();
    let mut data = Vec::with_capacity(dim * dim);
    for column in 0..dim {
        data.extend(sum.apply(&basis_state(dim, column)).unwrap());
    }
    Matrix::from_col_major(dim, dim, data).unwrap()
}

/// Eigenvalues and eigenvectors (columns) of a Hermitian Pauli sum.
pub(crate) fn eigen(ctx: &Ctx, sum: &PauliSum) -> (Vec<f64>, Matrix<Complex>) {
    hermitian::eigh(ctx, &sum.to_hermitian_matrix(ctx).unwrap()).unwrap()
}

/// `exp(-i·H·time)` from the eigendecomposition of `H`.
pub(crate) fn exact_evolution(ctx: &Ctx, sum: &PauliSum, time: f64) -> Matrix<Complex> {
    let (energies, vectors) = eigen(ctx, sum);
    let dim = energies.len();
    let mut out = Matrix::<Complex>::zeros(dim, dim);
    for (k, energy) in energies.iter().enumerate() {
        let angle = -energy * time;
        let phase = Complex::new(angle.cos(), angle.sin());
        for col in 0..dim {
            let weight = phase * vectors.get(col, k).conj();
            for row in 0..dim {
                out.set(row, col, out.get(row, col) + vectors.get(row, k) * weight);
            }
        }
    }
    out
}

/// A matrix product.
pub(crate) fn product(a: &Matrix<Complex>, b: &Matrix<Complex>) -> Matrix<Complex> {
    let mut out = Matrix::<Complex>::zeros(a.rows(), b.cols());
    for col in 0..b.cols() {
        for mid in 0..a.cols() {
            let factor = b.get(mid, col);
            for row in 0..a.rows() {
                out.set(row, col, out.get(row, col) + a.get(row, mid) * factor);
            }
        }
    }
    out
}

/// The conjugate transpose.
pub(crate) fn dagger(a: &Matrix<Complex>) -> Matrix<Complex> {
    let mut out = Matrix::<Complex>::zeros(a.cols(), a.rows());
    for row in 0..a.rows() {
        for col in 0..a.cols() {
            out.set(col, row, a.get(row, col).conj());
        }
    }
    out
}

/// `|0⟩⟨0|⊗1 + |1⟩⟨1|⊗u`, the control on the qubit above those of `u`.
pub(crate) fn controlled_matrix(u: &Matrix<Complex>) -> Matrix<Complex> {
    let dim = u.rows();
    let mut out = Matrix::<Complex>::zeros(2 * dim, 2 * dim);
    for i in 0..dim {
        out.set(i, i, Complex::ONE);
        for j in 0..dim {
            out.set(dim + i, dim + j, u.get(i, j));
        }
    }
    out
}

/// The top-left `dim × dim` block of the circuit's unitary: the body qubits
/// `0..log2(dim)` free, every qubit above them entering and leaving in `|0⟩`.
/// Also returns the largest amplitude found outside that block's rows, which
/// is zero exactly when the upper qubits are returned clean.
pub(crate) fn body_block(ctx: &Ctx, circuit: &Circuit, dim: usize) -> (Matrix<Complex>, f64) {
    let full = 1usize << circuit.qubits();
    let mut data = Vec::with_capacity(dim * dim);
    let mut leak: f64 = 0.0;
    for column in 0..dim {
        let out = evolved(ctx, circuit, basis_state(full, column));
        leak = out[dim..].iter().map(|a| a.abs()).fold(leak, f64::max);
        data.extend_from_slice(&out[..dim]);
    }
    (Matrix::from_col_major(dim, dim, data).unwrap(), leak)
}

/// A random circuit over the whole gate set, with angles drawn so that
/// cancellations, merges and named angles all occur.
pub(crate) fn random_circuit(rng: &mut Rng, qubits: usize, gates: usize) -> Circuit {
    use std::f64::consts::FRAC_PI_4;
    let mut circuit = Circuit::new(qubits, 0).unwrap();
    circuit.add_global_phase(rng.range(-1.0, 1.0)).unwrap();
    let mut last: Option<(Gate, Vec<usize>)> = None;
    while circuit.len() < gates {
        // One time in six, undo or repeat the previous gate.
        if let Some((gate, operands)) = &last
            && rng.below(6) == 0
        {
            let again = if rng.below(2) == 0 {
                gate.adjoint()
            } else {
                *gate
            };
            circuit.gate(again, operands).unwrap();
            continue;
        }
        let angle = if rng.below(2) == 0 {
            FRAC_PI_4 * (rng.below(17) as f64 - 8.0)
        } else {
            rng.range(-7.0, 7.0)
        };
        let gate = match rng.below(20) {
            0 => Gate::H,
            1 => Gate::X,
            2 => Gate::Y,
            3 => Gate::Z,
            4 => Gate::S,
            5 => Gate::Sdg,
            6 => Gate::Sx,
            7 => Gate::Sxdg,
            8 => Gate::T,
            9 => Gate::Tdg,
            10 => Gate::Rx(angle),
            11 => Gate::Ry(angle),
            12 => Gate::Rz(angle),
            13 => Gate::Phase(angle),
            14 => Gate::Cx,
            15 => Gate::Cy,
            16 => Gate::Cz,
            17 => Gate::Swap,
            18 => Gate::Ccx,
            _ => Gate::Ccz,
        };
        let mut operands: Vec<usize> = Vec::new();
        while operands.len() < gate.arity() {
            let q = rng.below(qubits);
            if !operands.contains(&q) {
                operands.push(q);
            }
        }
        circuit.gate(gate, &operands).unwrap();
        last = Some((gate, operands));
    }
    circuit
}
