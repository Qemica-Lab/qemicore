//! References for the early-fault-tolerant solver tests, written without the
//! code under test: model Hamiltonians, exact evolution through
//! `qemicore_ops::fock`, operator action through `PauliSum::apply`, and a
//! classical Rayleigh–Ritz on explicitly orthonormalised vectors.
#![allow(
    dead_code,
    unreachable_pub,
    reason = "each test binary uses a different subset of this shared module"
)]

use qemicore_common::ctx::Ctx;
use qemicore_ops::{Complex, Pauli, PauliString, PauliSum, fock};
use qemicore_sim::rng::SplitMix64;
use qemicore_sim::statevector::Statevector;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::hermitian;

/// `−J Σ Z_i Z_{i+1} − g Σ X_i` on a ring of `n` sites.
pub fn ising_ring(n: usize, j: f64, g: f64) -> PauliSum {
    let mut h = PauliSum::new(n).unwrap();
    for i in 0..n {
        let (_, zz) =
            PauliString::single(i, Pauli::Z).mul(&PauliString::single((i + 1) % n, Pauli::Z));
        h.add(zz, Complex::real(-j));
        h.add(PauliString::single(i, Pauli::X), Complex::real(-g));
    }
    h
}

/// The ground energy of [`ising_ring`] for even `n` and positive `j`, `g`,
/// from the free-fermion solution: the ground state lies in the even-parity
/// sector, whose momenta are `k = (2m + 1)π/n`, and
/// `E₀ = −Σ_k √(J² + g² − 2Jg cos k)` (Pfeuty, Ann. Phys. 57, 79 (1970), for
/// the model; the finite-ring momenta are the standard antiperiodic ones).
pub fn ising_ring_ground_energy(n: usize, j: f64, g: f64) -> f64 {
    -(0..n)
        .map(|m| {
            let k = (2 * m + 1) as f64 * std::f64::consts::PI / n as f64;
            (j * j + g * g - 2.0 * j * g * k.cos()).sqrt()
        })
        .sum::<f64>()
}

/// A random Hermitian Pauli sum: `terms` distinct non-identity strings with
/// coefficients uniform in `[−1, 1]`, plus an identity offset. Strings with
/// an odd number of `Y` make the matrix complex.
pub fn random_hermitian(rng: &mut SplitMix64, qubits: usize, terms: usize) -> PauliSum {
    let mut h = PauliSum::new(qubits).unwrap();
    let mask = (1u64 << qubits) - 1;
    h.add(PauliString::IDENTITY, Complex::real(rng.next_f64() - 0.5));
    while h.len() < terms + 1 {
        let string = PauliString {
            x: rng.next_u64() & mask,
            z: rng.next_u64() & mask,
        };
        if string != PauliString::IDENTITY {
            h.add(string, Complex::real(2.0 * rng.next_f64() - 1.0));
        }
    }
    h
}

pub fn inner(a: &[Complex], b: &[Complex]) -> Complex {
    a.iter()
        .zip(b)
        .fold(Complex::ZERO, |acc, (x, y)| acc + x.conj() * *y)
}

pub fn norm(a: &[Complex]) -> f64 {
    inner(a, a).re.sqrt()
}

pub fn state_of(qubits: usize, raw: &[Complex]) -> Statevector {
    let n = norm(raw);
    Statevector::from_amplitudes(qubits, raw.iter().map(|z| z.scale(1.0 / n)).collect()).unwrap()
}

/// A random real state.
pub fn random_real_state(rng: &mut SplitMix64, qubits: usize) -> Statevector {
    let raw: Vec<Complex> = (0..1usize << qubits)
        .map(|_| Complex::real(rng.next_f64() - 0.5))
        .collect();
    state_of(qubits, &raw)
}

/// The eigenvectors of a real Hamiltonian's dense matrix, by the real
/// symmetric solver directly: `(energies, columns)`.
pub fn real_eigenpairs(ctx: &Ctx, h: &PauliSum) -> (Vec<f64>, Vec<Vec<Complex>>) {
    let m = h.to_matrix().unwrap();
    let (values, vectors) = qemicore_tensor::linalg::eigh(ctx, &m).unwrap();
    let columns = (0..m.rows())
        .map(|k| {
            (0..m.rows())
                .map(|r| Complex::real(vectors.get(r, k)))
                .collect()
        })
        .collect();
    (values, columns)
}

/// A state with weight `p0` on the ground vector of a real Hamiltonian and
/// the rest spread evenly over the next `others` eigenvectors.
pub fn state_with_overlap(ctx: &Ctx, h: &PauliSum, p0: f64, others: usize) -> Statevector {
    let (_, columns) = real_eigenpairs(ctx, h);
    let mut raw = vec![Complex::ZERO; columns[0].len()];
    let rest = ((1.0 - p0) / others as f64).sqrt();
    for (k, column) in columns.iter().enumerate().take(others + 1) {
        let weight = if k == 0 { p0.sqrt() } else { rest };
        for (r, v) in raw.iter_mut().zip(column) {
            *r += v.scale(weight);
        }
    }
    state_of(h.qubits(), &raw)
}

/// `⟨ψ|e^{-iHt}|ψ⟩` through `fock::evolve_exact`.
pub fn exact_signal(ctx: &Ctx, h: &PauliSum, state: &Statevector, t: f64) -> Complex {
    let evolved = fock::evolve_exact(ctx, h, state.amplitudes(), t).unwrap();
    inner(state.amplitudes(), &evolved)
}

/// `P|v⟩` through a one-term Pauli sum.
pub fn apply_string(qubits: usize, string: PauliString, v: &[Complex]) -> Vec<Complex> {
    let mut sum = PauliSum::new(qubits).unwrap();
    sum.add(string, Complex::ONE);
    sum.apply(v).unwrap()
}

/// `T_k(H/λ)|ψ⟩` for `k = 0..=top` by the three-term recurrence.
pub fn chebyshev_vectors(
    h: &PauliSum,
    lambda: f64,
    psi: &[Complex],
    top: usize,
) -> Vec<Vec<Complex>> {
    let scaled = |v: &[Complex]| -> Vec<Complex> {
        h.apply(v)
            .unwrap()
            .iter()
            .map(|z| z.scale(1.0 / lambda))
            .collect()
    };
    let mut out = vec![psi.to_vec()];
    if top >= 1 {
        out.push(scaled(psi));
    }
    for k in 2..=top {
        let next: Vec<Complex> = scaled(&out[k - 1])
            .iter()
            .zip(&out[k - 2])
            .map(|(a, b)| a.scale(2.0) - *b)
            .collect();
        out.push(next);
    }
    out
}

/// Rayleigh–Ritz values of `h` in the span of `vectors`: modified
/// Gram–Schmidt twice over, directions with residual norm below `1e-9`
/// dropped, then the projected matrix diagonalised.
pub fn ritz_values(ctx: &Ctx, h: &PauliSum, vectors: &[Vec<Complex>]) -> Vec<f64> {
    let mut basis: Vec<Vec<Complex>> = Vec::new();
    for v in vectors {
        let mut w = v.clone();
        for _ in 0..2 {
            for q in &basis {
                let c = inner(q, &w);
                for (x, y) in w.iter_mut().zip(q) {
                    *x = *x - c * *y;
                }
            }
        }
        let n = norm(&w);
        if n > 1e-9 {
            basis.push(w.iter().map(|z| z.scale(1.0 / n)).collect());
        }
    }
    let m = basis.len();
    let images: Vec<Vec<Complex>> = basis.iter().map(|q| h.apply(q).unwrap()).collect();
    let mut projected = Matrix::zeros(m, m);
    for (i, left) in basis.iter().enumerate() {
        for (j, image) in images.iter().enumerate().skip(i) {
            let value = inner(left, image);
            if i == j {
                projected.set(i, i, Complex::real(value.re));
            } else {
                projected.set(i, j, value);
                projected.set(j, i, value.conj());
            }
        }
    }
    hermitian::eigh(ctx, &projected).unwrap().0
}
