//! The exact spectrum of a small Hamiltonian: the oracle and the classical
//! default of the early-fault-tolerant solvers.
//!
//! Three uses, all honest only because the matrix diagonalised is small —
//! the whole `2^n` space of at most [`MAX_EXACT_QUBITS`] qubits, or, for a
//! wider register, the block of one particle-number sector
//! ([`Spectrum::in_sector`]) when the Hamiltonian conserves it and the state
//! lies in it:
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

/// Largest block of one particle-number sector diagonalised whole: eight
/// electrons in eight orbitals are 4900 determinants, whose eigenvectors are
/// 384 MiB as complex numbers.
pub const MAX_SECTOR_DIMENSION: usize = 5000;

/// Largest modulus a column of the Hamiltonian may carry out of a sector,
/// relative to the largest modulus it carries inside, for the sector to
/// count as conserved. The strings of a Jordan–Wigner fermion operator leave
/// the sector one by one and cancel in the sum, to rounding.
pub const SECTOR_LEAK_TOLERANCE: f64 = 1e-10;

/// Largest weight a state may carry outside the sector of a sector spectrum,
/// relative to its squared norm.
pub const SECTOR_WEIGHT_TOLERANCE: f64 = 1e-12;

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

/// Eigenvalues and eigenvectors of one Hamiltonian: of its whole matrix, or
/// of its block in one particle-number sector.
#[derive(Debug, Clone)]
pub struct Spectrum {
    qubits: usize,
    energies: Vec<f64>,
    vectors: Matrix<Complex>,
    /// The computational-basis states of the sector, ascending, when the
    /// spectrum is a sector's: row `r` of an eigenvector is the amplitude of
    /// `basis[r]`. `None` for the whole space, whose rows are the states.
    basis: Option<Vec<usize>>,
}

/// The qubits of even index among the first `qubits`, as a mask: the α spin
/// orbitals of the Jordan–Wigner layout (spin orbital `2p` is α of `p`).
const fn even_mask(qubits: usize) -> usize {
    let all = if qubits >= usize::BITS as usize {
        usize::MAX
    } else {
        (1usize << qubits) - 1
    };
    all & (usize::MAX / 3)
}

/// The particle-number sector a state lies in: the number of set qubits of
/// even index and of odd index that every basis state with a nonzero
/// amplitude shares. `None` for a state that mixes sectors, or the zero
/// vector.
#[must_use]
pub fn sector_of(qubits: usize, state: &[Complex]) -> Option<(u32, u32)> {
    let even = even_mask(qubits);
    let mut found = None;
    for (index, amplitude) in state.iter().enumerate() {
        if *amplitude == Complex::ZERO {
            continue;
        }
        let counts = ((index & even).count_ones(), (index & !even).count_ones());
        match found {
            None => found = Some(counts),
            Some(sector) if sector == counts => {}
            Some(_) => return None,
        }
    }
    found
}

/// Basis states of the sector with `even` set qubits of even index and `odd`
/// of odd index, on `qubits` qubits.
#[must_use]
pub fn sector_dimension(qubits: usize, even: u32, odd: u32) -> u128 {
    let choose = |n: usize, k: u32| -> u128 {
        let (n, k) = (n as u128, u128::from(k));
        if k > n {
            return 0;
        }
        (0..k.min(n - k)).fold(1u128, |acc, i| acc * (n - i) / (i + 1))
    };
    choose(qubits.div_ceil(2), even) * choose(qubits / 2, odd)
}

fn mismatch(dim: usize, len: usize) -> QError {
    QError::InvalidInput {
        field: "state".into(),
        message: format!("{len} amplitudes for a {dim}-dimensional space"),
    }
}

/// The block of `hamiltonian` on the basis states `basis` of the sector
/// `(even, odd)`, column by column from the action of every string; refused
/// when a column leaves the sector by more than [`SECTOR_LEAK_TOLERANCE`].
fn sector_block(
    ctx: &Ctx,
    hamiltonian: &PauliSum,
    basis: &[usize],
    (even, odd): (u32, u32),
) -> Result<Matrix<Complex>> {
    let dim = basis.len();
    let terms: Vec<(qemicore_ops::PauliString, Complex)> =
        hamiltonian.terms().map(|(s, c)| (*s, *c)).collect();
    let mut block = Matrix::<Complex>::zeros(dim, dim);
    let mut leaks: std::collections::BTreeMap<u64, Complex> = std::collections::BTreeMap::new();
    for (column, &state) in basis.iter().enumerate() {
        ctx.check_cancelled()?;
        leaks.clear();
        let mut largest = 0.0f64;
        for (string, coefficient) in &terms {
            let (factor, target) = string.apply_basis(state as u64);
            #[allow(
                clippy::cast_possible_truncation,
                reason = "a basis state of at most 30 qubits"
            )]
            match basis.binary_search(&(target as usize)) {
                Ok(row) => {
                    let value = block.get(row, column) + *coefficient * factor;
                    largest = largest.max(value.norm_sqr());
                    block.set(row, column, value);
                }
                Err(_) => {
                    *leaks.entry(target).or_insert(Complex::ZERO) += *coefficient * factor;
                }
            }
        }
        let leak = leaks.values().fold(0.0f64, |acc, v| acc.max(v.norm_sqr()));
        if leak.sqrt() > SECTOR_LEAK_TOLERANCE * largest.sqrt().max(f64::MIN_POSITIVE) {
            return Err(QError::Unsupported {
                what: "the exact spectrum of a sector the Hamiltonian does not conserve".into(),
                hint: Some(format!(
                    "the Hamiltonian takes the basis state {state} out of the sector with \
                     {even} and {odd} set qubits of even and odd index; a sector spectrum \
                     is for a Jordan-Wigner fermion operator and a state of one sector"
                )),
            });
        }
    }
    Ok(block)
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
                basis: None,
            });
        }
        let (energies, vectors) = hermitian::eigh(ctx, &hamiltonian.to_hermitian_matrix(ctx)?)?;
        Ok(Self {
            qubits,
            energies,
            vectors,
            basis: None,
        })
    }

    /// Diagonalise the block of `hamiltonian` in the particle-number sector
    /// with `even` set qubits of even index and `odd` of odd index — `N_α`
    /// and `N_β` of a Jordan–Wigner fermion operator.
    ///
    /// The block is built from the action of every string on the sector's
    /// basis states. A string may leave the sector; the sum must not, and is
    /// refused when a column carries more than [`SECTOR_LEAK_TOLERANCE`] of
    /// its largest element out of it. What the spectrum then says —
    /// [`Self::evolve`], [`Self::levels`], [`Self::classical`] — is exact for
    /// a state inside the sector and refused for any other, and its
    /// `lowest_eigenvalue` is the sector's, not the operator's.
    ///
    /// # Errors
    /// [`QError::Unsupported`] for a sector of more than
    /// [`MAX_SECTOR_DIMENSION`] states, an empty one, a register that does
    /// not fit an index, or a Hamiltonian that does not conserve the sector;
    /// [`QError::Numeric`] or [`QError::InvalidInput`] for an operator that
    /// is not Hermitian or not finite; [`QError::MemoryExceeded`];
    /// [`QError::Cancelled`].
    pub fn in_sector(ctx: &Ctx, hamiltonian: &PauliSum, even: u32, odd: u32) -> Result<Self> {
        let qubits = hamiltonian.qubits();
        let dimension = sector_dimension(qubits, even, odd);
        if dimension == 0 || dimension > MAX_SECTOR_DIMENSION as u128 || qubits > 30 {
            return Err(QError::Unsupported {
                what: format!(
                    "the exact spectrum of a sector of {dimension} states on {qubits} qubits"
                ),
                hint: Some(format!(
                    "a particle-number sector is diagonalised whole up to                      {MAX_SECTOR_DIMENSION} states; use a product-formula or walk unitary,                      which need no spectrum"
                )),
            });
        }
        ctx.check_cancelled()?;
        #[allow(
            clippy::cast_possible_truncation,
            reason = "bounded by MAX_SECTOR_DIMENSION above"
        )]
        let dim = dimension as usize;
        // The eigenvectors kept, and the block they are solved from.
        ctx.memory().check(24 * (dim as u64) * (dim as u64))?;
        let mask = even_mask(qubits);
        let basis: Vec<usize> = (0..1usize << qubits)
            .filter(|&index| {
                (index & mask).count_ones() == even && (index & !mask).count_ones() == odd
            })
            .collect();
        let real = hamiltonian.terms().all(|(s, _)| s.y_count() % 2 == 0);
        let block = sector_block(ctx, hamiltonian, &basis, (even, odd))?;
        if real {
            // The Hermitian part, exactly symmetric: the two triangles are
            // the same sum taken in two orders.
            let mut symmetric = Matrix::<f64>::zeros(dim, dim);
            for column in 0..dim {
                for row in 0..=column {
                    let mean = 0.5 * (block.get(row, column).re + block.get(column, row).re);
                    symmetric.set(row, column, mean);
                    symmetric.set(column, row, mean);
                }
            }
            drop(block);
            let (energies, vectors) = linalg::eigh(ctx, &symmetric)?;
            drop(symmetric);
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
                basis: Some(basis),
            });
        }
        let mut hermitian_part = Matrix::<Complex>::zeros(dim, dim);
        for column in 0..dim {
            hermitian_part.set(column, column, Complex::real(block.get(column, column).re));
            for row in 0..column {
                let mean = (block.get(row, column) + block.get(column, row).conj()).scale(0.5);
                hermitian_part.set(row, column, mean);
                hermitian_part.set(column, row, mean.conj());
            }
        }
        drop(block);
        let (energies, vectors) = hermitian::eigh(ctx, &hermitian_part)?;
        Ok(Self {
            qubits,
            energies,
            vectors,
            basis: Some(basis),
        })
    }

    /// The basis states of the sector the spectrum was built in, ascending;
    /// `None` for the spectrum of the whole space.
    #[must_use]
    pub fn sector(&self) -> Option<&[usize]> {
        self.basis.as_deref()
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
        if let Some(basis) = &self.basis {
            let space = 1usize << self.qubits;
            if state.len() != space {
                return Err(mismatch(space, state.len()));
            }
            let total = state.iter().fold(0.0, |acc, a| acc + a.norm_sqr());
            let inside = basis.iter().fold(0.0, |acc, &b| acc + state[b].norm_sqr());
            if (total - inside).abs() > SECTOR_WEIGHT_TOLERANCE * total.max(f64::MIN_POSITIVE) {
                return Err(QError::InvalidInput {
                    field: "state".into(),
                    message: format!(
                        "the state carries {:.3e} of its weight outside the particle-number                          sector this spectrum was diagonalised in",
                        (total - inside) / total
                    ),
                });
            }
            return Ok((0..dim)
                .map(|k| {
                    self.vectors
                        .column(k)
                        .iter()
                        .zip(basis)
                        .fold(Complex::ZERO, |acc, (v, &b)| acc + v.conj() * state[b])
                })
                .collect());
        }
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
        if let Some(basis) = &self.basis {
            // Inside the sector first, then scattered to its basis states.
            let mut block = vec![Complex::ZERO; basis.len()];
            for (k, c) in coefficients.iter().enumerate() {
                let scaled = *c * f(self.energies[k]);
                for (o, v) in block.iter_mut().zip(self.vectors.column(k)) {
                    *o += *v * scaled;
                }
            }
            for (value, &b) in block.iter().zip(basis) {
                out[b] = *value;
            }
            return Ok(out);
        }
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
        if self.basis.is_some() {
            return Err(QError::InvalidInput {
                field: "unitary".into(),
                message: "a sector spectrum holds one block of the Hamiltonian; the distance \
                          of a whole unitary from its evolution needs the whole spectrum"
                    .into(),
            });
        }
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
