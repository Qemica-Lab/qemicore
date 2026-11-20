//! The exact spectrum of a small Hamiltonian: the oracle and the classical
//! default of the early-fault-tolerant solvers.
//!
//! Three uses, all honest only because the dimension is `2^n` with `n` small:
//!
//! - the **exact-evolution oracle** of [`crate::hadamard_test`], which lets an
//!   algorithm be studied apart from product-formula error:
//!   `⟨ψ|e^{-iHt}|ψ⟩ = Σ_k |⟨k|ψ⟩|² e^{-iE_k t}`;
//! - the **measured product-formula error** — the distance between a lowered
//!   circuit's unitary and `e^{-iHt}`;
//! - the **classical default** every solver result carries beside its own
//!   energy (a quantum solver sits behind a classical one).
//!
//! # Conventions
//!
//! Eigenvalues ascend. Column `k` of the eigenvector matrix is `|k⟩` in the
//! computational basis of `qemicore_ops`. A Hamiltonian whose strings all
//! carry an even number of `Y` is real in that basis and goes through the
//! real symmetric eigensolver; any other Hermitian sum goes through the
//! complex Hermitian one. The choice is a function of the strings alone.
//! This module shares no code with `qemicore_ops::fock`, whose
//! `evolve_exact` is the independent reference the tests hold it to.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, PauliSum};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::{hermitian, linalg};

/// Largest register diagonalised: a `1024 × 1024` complex eigenvector matrix
/// is 16 MiB, and the complex Jacobi solver is cubic in the dimension.
pub const MAX_EXACT_QUBITS: usize = 10;

/// Smallest weight `Σ|⟨k|ψ⟩|²` over an eigenspace that counts as support.
/// Below it an eigenvalue is invisible to every signal this crate reads.
pub const WEIGHT_FLOOR: f64 = 1e-12;

/// Eigenvalues closer than this, relative to `max(1, |E|)`, are one level.
pub const DEGENERACY_TOLERANCE: f64 = 1e-9;

/// One energy level and the weight a state has on its eigenspace.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Level {
    /// The eigenvalue (the first of a degenerate cluster).
    pub energy: f64,
    /// `Σ |⟨k|ψ⟩|²` over the eigenvectors of the cluster.
    pub weight: f64,
}

/// What exact diagonalisation says about a Hamiltonian and an initial state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Classical {
    /// Dimension of the matrix that was diagonalised.
    pub dimension: usize,
    /// The lowest eigenvalue of the whole matrix.
    pub lowest_eigenvalue: f64,
    /// The lowest eigenvalue the state has weight above [`WEIGHT_FLOOR`] on:
    /// what every overlap-based estimator converges to.
    pub ground_energy: f64,
    /// The state's weight on that level, `p₀`.
    pub overlap: f64,
}

/// Eigenvalues and eigenvectors of one Hamiltonian.
#[derive(Debug, Clone)]
pub struct Spectrum {
    qubits: usize,
    energies: Vec<f64>,
    vectors: Matrix<Complex>,
}

fn mismatch(dim: usize, len: usize) -> QError {
    QError::InvalidInput {
        field: "state".into(),
        message: format!("{len} amplitudes for a {dim}-dimensional space"),
    }
}

impl Spectrum {
    /// Diagonalise `hamiltonian`.
    ///
    /// # Errors
    /// [`QError::Unsupported`] above [`MAX_EXACT_QUBITS`];
    /// [`QError::Numeric`] or [`QError::InvalidInput`] for an operator that
    /// is not Hermitian or not finite; [`QError::MemoryExceeded`];
    /// [`QError::Cancelled`].
    pub fn new(ctx: &Ctx, hamiltonian: &PauliSum) -> Result<Self> {
        let qubits = hamiltonian.qubits();
        if qubits > MAX_EXACT_QUBITS {
            return Err(QError::Unsupported {
                what: format!("the exact spectrum of a {qubits}-qubit Hamiltonian"),
                hint: Some(format!(
                    "exact diagonalisation stops at {MAX_EXACT_QUBITS} qubits; use a \
                     product-formula or walk unitary, which need no spectrum"
                )),
            });
        }
        ctx.check_cancelled()?;
        let dim = 1usize << qubits;
        // The eigenvectors are kept for the life of the spectrum; the solver
        // reserves its own workspace.
        ctx.memory().check(16 * (dim as u64) * (dim as u64))?;
        let real = hamiltonian.terms().all(|(s, _)| s.y_count() % 2 == 0);
        if real {
            let (energies, vectors) = linalg::eigh(ctx, &hamiltonian.to_matrix()?)?;
            let mut complex = Matrix::zeros(dim, dim);
            for column in 0..dim {
                for row in 0..dim {
                    complex.set(row, column, Complex::real(vectors.get(row, column)));
                }
            }
            return Ok(Self {
                qubits,
                energies,
                vectors: complex,
            });
        }
        let (energies, vectors) = hermitian::eigh(ctx, &hamiltonian.to_hermitian_matrix(ctx)?)?;
        Ok(Self {
            qubits,
            energies,
            vectors,
        })
    }

    /// Number of qubits.
    #[must_use]
    pub const fn qubits(&self) -> usize {
        self.qubits
    }

    /// The eigenvalues, ascending.
    #[must_use]
    pub fn energies(&self) -> &[f64] {
        &self.energies
    }

    /// The eigenvectors, one per column, in the order of the eigenvalues.
    #[must_use]
    pub const fn vectors(&self) -> &Matrix<Complex> {
        &self.vectors
    }

    /// `⟨k|ψ⟩` for every eigenvector.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a vector of the wrong length.
    pub fn coefficients(&self, state: &[Complex]) -> Result<Vec<Complex>> {
        let dim = self.energies.len();
        if state.len() != dim {
            return Err(mismatch(dim, state.len()));
        }
        Ok((0..dim)
            .map(|k| {
                self.vectors
                    .column(k)
                    .iter()
                    .zip(state)
                    .fold(Complex::ZERO, |acc, (v, a)| acc + v.conj() * *a)
            })
            .collect())
    }

    /// `f(H)|ψ⟩` for a function of the eigenvalue.
    ///
    /// # Errors
    /// As [`Self::coefficients`].
    pub fn apply(&self, state: &[Complex], f: impl Fn(f64) -> Complex) -> Result<Vec<Complex>> {
        let coefficients = self.coefficients(state)?;
        let mut out = vec![Complex::ZERO; state.len()];
        for (k, c) in coefficients.iter().enumerate() {
            let scaled = *c * f(self.energies[k]);
            for (o, v) in out.iter_mut().zip(self.vectors.column(k)) {
                *o += *v * scaled;
            }
        }
        Ok(out)
    }

    /// `e^{-iHt}|ψ⟩`.
    ///
    /// # Errors
    /// As [`Self::coefficients`].
    pub fn evolve(&self, state: &[Complex], time: f64) -> Result<Vec<Complex>> {
        self.apply(state, |e| phase(-e * time))
    }

    /// The levels `state` has weight on, ascending, degenerate eigenvalues
    /// merged and levels below [`WEIGHT_FLOOR`] left out.
    ///
    /// # Errors
    /// As [`Self::coefficients`].
    pub fn levels(&self, state: &[Complex]) -> Result<Vec<Level>> {
        let mut levels: Vec<Level> = Vec::new();
        for (c, &energy) in self.coefficients(state)?.iter().zip(&self.energies) {
            match levels.last_mut() {
                Some(last)
                    if (energy - last.energy).abs()
                        <= DEGENERACY_TOLERANCE * last.energy.abs().max(1.0) =>
                {
                    last.weight += c.norm_sqr();
                }
                _ => levels.push(Level {
                    energy,
                    weight: c.norm_sqr(),
                }),
            }
        }
        levels.retain(|level| level.weight > WEIGHT_FLOOR);
        Ok(levels)
    }

    /// The classical default: the lowest eigenvalue, and the lowest one the
    /// state overlaps with its weight there.
    ///
    /// # Errors
    /// As [`Self::coefficients`]; [`QError::Numeric`] for a state with no
    /// weight anywhere, which is not a state.
    pub fn classical(&self, state: &[Complex]) -> Result<Classical> {
        let levels = self.levels(state)?;
        let ground = levels.first().ok_or_else(|| QError::Numeric {
            operation: "exact::classical".into(),
            message: "the state has no weight on any eigenvector".into(),
        })?;
        Ok(Classical {
            dimension: self.energies.len(),
            lowest_eigenvalue: self.energies[0],
            ground_energy: ground.energy,
            overlap: ground.weight,
        })
    }

    /// `‖U − e^{-iH·time}‖_F` for a matrix `U` in the computational basis:
    /// an upper bound on the spectral-norm distance.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for a matrix of the wrong shape;
    /// [`QError::Cancelled`].
    pub fn distance_to_evolution(
        &self,
        ctx: &Ctx,
        unitary: &Matrix<Complex>,
        time: f64,
    ) -> Result<f64> {
        let dim = self.energies.len();
        if unitary.rows() != dim || unitary.cols() != dim {
            return Err(QError::InvalidInput {
                field: "unitary".into(),
                message: format!(
                    "a {}×{} matrix for a {dim}-dimensional space",
                    unitary.rows(),
                    unitary.cols()
                ),
            });
        }
        let mut basis = vec![Complex::ZERO; dim];
        let mut total = 0.0;
        for column in 0..dim {
            ctx.check_cancelled()?;
            basis[column] = Complex::ONE;
            let exact = self.evolve(&basis, time)?;
            basis[column] = Complex::ZERO;
            total += exact
                .iter()
                .zip(unitary.column(column))
                .fold(0.0, |acc, (a, b)| acc + (*a - *b).norm_sqr());
        }
        Ok(total.sqrt())
    }
}

/// `e^{iθ}`.
#[must_use]
pub fn phase(theta: f64) -> Complex {
    let (sin, cos) = theta.sin_cos();
    Complex::new(cos, sin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_ops::{Pauli, PauliString};

    #[test]
    fn a_single_qubit_spectrum_and_its_levels() {
        let ctx = Ctx::new();
        let mut h = PauliSum::new(1).unwrap();
        h.add(PauliString::single(0, Pauli::Y), Complex::real(0.5));
        let spectrum = Spectrum::new(&ctx, &h).unwrap();
        assert!((spectrum.energies()[0] + 0.5).abs() < 1e-14);
        assert!((spectrum.energies()[1] - 0.5).abs() < 1e-14);
        // |0⟩ is an equal mixture of the two eigenvectors of Y.
        let zero = [Complex::ONE, Complex::ZERO];
        let levels = spectrum.levels(&zero).unwrap();
        assert_eq!(levels.len(), 2);
        assert!((levels[0].weight - 0.5).abs() < 1e-14);
        // e^{-iYt/2}|0⟩ = cos(t/2)|0⟩ + sin(t/2)|1⟩.
        let evolved = spectrum.evolve(&zero, 0.8).unwrap();
        assert!((evolved[0].re - 0.4_f64.cos()).abs() < 1e-14);
        assert!((evolved[1].re - 0.4_f64.sin()).abs() < 1e-14);
        assert!(spectrum.coefficients(&[Complex::ONE]).is_err());
    }
}
