//! Pauli strings and weighted sums of them.
//!
//! A string is two bit masks: bit `j` of `x` says the string acts as `X` or
//! `Y` on qubit `j`, bit `j` of `z` says `Z` or `Y`, and both set means `Y`.
//! That is the symplectic representation, and it is used because the two
//! questions this crate asks most — do two strings commute, and what is their
//! product — are each a handful of bit operations in it.
//!
//! A [`PauliSum`] keeps its terms in a `BTreeMap`, so iteration order is a
//! property of the strings and not of insertion history. That matters: a
//! product formula's error bound depends on the order the terms are taken in,
//! and a bound computed in one order must describe an evolution run in the
//! same one.

use std::collections::BTreeMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

use crate::complex::Complex;

/// The four single-qubit Paulis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pauli {
    /// Identity.
    I,
    /// `σ_x`.
    X,
    /// `σ_y`.
    Y,
    /// `σ_z`.
    Z,
}

impl Pauli {
    /// The `(x, z)` bits of this Pauli.
    #[must_use]
    pub fn bits(self) -> (bool, bool) {
        match self {
            Self::I => (false, false),
            Self::X => (true, false),
            Self::Y => (true, true),
            Self::Z => (false, true),
        }
    }

    fn from_bits(x: bool, z: bool) -> Self {
        match (x, z) {
            (false, false) => Self::I,
            (true, false) => Self::X,
            (true, true) => Self::Y,
            (false, true) => Self::Z,
        }
    }

    /// Index into the product table: I, X, Y, Z.
    fn code(self) -> usize {
        match self {
            Self::I => 0,
            Self::X => 1,
            Self::Y => 2,
            Self::Z => 3,
        }
    }
}

/// `i^k` in the single-qubit product `P·Q = i^k R`, indexed `[P][Q]`.
///
/// Every entry was checked against the 2×2 matrices in the tests below rather
/// than recalled: `X·Y = iZ`, `Y·Z = iX`, `Z·X = iY`, and the reverse orders
/// pick up a minus sign, which is `k = 3`.
const PHASE: [[u32; 4]; 4] = [
    [0, 0, 0, 0], // I·_
    [0, 0, 1, 3], // X·I, X·X, X·Y = iZ, X·Z = -iY
    [0, 3, 0, 1], // Y·I, Y·X = -iZ, Y·Y, Y·Z = iX
    [0, 1, 3, 0], // Z·I, Z·X = iY, Z·Y = -iX, Z·Z
];

/// A tensor product of single-qubit Paulis, without a coefficient.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PauliString {
    /// Bit `j` set: `X` or `Y` on qubit `j`.
    pub x: u64,
    /// Bit `j` set: `Z` or `Y` on qubit `j`.
    pub z: u64,
}

/// The most qubits a string can address.
pub const MAX_QUBITS: usize = 64;

impl PauliString {
    /// The identity on every qubit.
    pub const IDENTITY: Self = Self { x: 0, z: 0 };

    /// A single Pauli on one qubit.
    ///
    /// # Panics
    /// If `qubit >= 64`; callers construct sums through [`PauliSum`], which
    /// checks its qubit count once.
    #[must_use]
    pub fn single(qubit: usize, pauli: Pauli) -> Self {
        assert!(
            qubit < MAX_QUBITS,
            "a Pauli string addresses at most 64 qubits"
        );
        let (x, z) = pauli.bits();
        Self {
            x: u64::from(x) << qubit,
            z: u64::from(z) << qubit,
        }
    }

    /// The Pauli on one qubit.
    #[must_use]
    pub fn at(&self, qubit: usize) -> Pauli {
        Pauli::from_bits((self.x >> qubit) & 1 == 1, (self.z >> qubit) & 1 == 1)
    }

    /// Qubits the string acts on non-trivially.
    #[must_use]
    pub fn weight(&self) -> u32 {
        (self.x | self.z).count_ones()
    }

    /// How many `Y` factors the string carries.
    #[must_use]
    pub fn y_count(&self) -> u32 {
        (self.x & self.z).count_ones()
    }

    /// Whether the two strings commute.
    ///
    /// Two Pauli strings either commute or anticommute, and they anticommute
    /// exactly when they differ on an odd number of qubits where neither is the
    /// identity — the symplectic inner product.
    #[must_use]
    pub fn commutes(&self, other: &Self) -> bool {
        ((self.x & other.z) ^ (self.z & other.x))
            .count_ones()
            .is_multiple_of(2)
    }

    /// `self · other`, as a phase and a string: `self · other = phase × string`.
    #[must_use]
    pub fn mul(&self, other: &Self) -> (Complex, Self) {
        let mut k = 0u32;
        let mut touched = self.x | self.z | other.x | other.z;
        while touched != 0 {
            let j = touched.trailing_zeros() as usize;
            touched &= touched - 1;
            k += PHASE[self.at(j).code()][other.at(j).code()];
        }
        (
            Complex::i_pow(k),
            Self {
                x: self.x ^ other.x,
                z: self.z ^ other.z,
            },
        )
    }

    /// Apply to a computational basis state: `P|bits⟩ = phase × |bits'⟩`.
    ///
    /// `X` flips a bit, `Z` contributes `(−1)^bit`, and `Y = i·X·Z` contributes
    /// both plus a factor of `i` — so the phase is `i^(#Y)` times `(−1)` to the
    /// number of set bits under the `z` mask, and the new state is `bits ^ x`.
    #[must_use]
    pub fn apply_basis(&self, bits: u64) -> (Complex, u64) {
        let sign = if (self.z & bits).count_ones().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        (Complex::i_pow(self.y_count()).scale(sign), bits ^ self.x)
    }

    /// A label like `XIZY`, qubit zero first.
    #[must_use]
    pub fn label(&self, qubits: usize) -> String {
        (0..qubits)
            .map(|j| match self.at(j) {
                Pauli::I => 'I',
                Pauli::X => 'X',
                Pauli::Y => 'Y',
                Pauli::Z => 'Z',
            })
            .collect()
    }
}

/// A weighted sum of Pauli strings on a fixed number of qubits.
#[derive(Debug, Clone, PartialEq)]
pub struct PauliSum {
    qubits: usize,
    terms: BTreeMap<PauliString, Complex>,
}

/// Below this magnitude a coefficient is arithmetic noise and is dropped.
pub const PRUNE_THRESHOLD: f64 = 1e-12;

impl PauliSum {
    /// The zero operator on `qubits` qubits.
    ///
    /// # Errors
    /// Returns [`QError::Unsupported`] above 64 qubits — the string
    /// representation is two `u64` masks.
    pub fn new(qubits: usize) -> Result<Self> {
        if qubits > MAX_QUBITS {
            return Err(QError::Unsupported {
                what: format!("{qubits} qubits"),
                hint: Some(
                    "Pauli strings are stored as 64-bit masks, so this build stops at 64 \
                     qubits — 32 spatial orbitals"
                        .into(),
                ),
            });
        }
        Ok(Self {
            qubits,
            terms: BTreeMap::new(),
        })
    }

    /// Qubits the operator acts on.
    #[must_use]
    pub fn qubits(&self) -> usize {
        self.qubits
    }

    /// Number of terms with a non-zero coefficient.
    #[must_use]
    pub fn len(&self) -> usize {
        self.terms.len()
    }

    /// Whether the operator has no terms.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// The terms, in the canonical order.
    pub fn terms(&self) -> impl Iterator<Item = (&PauliString, &Complex)> {
        self.terms.iter()
    }

    /// The coefficient of one string, zero if absent.
    #[must_use]
    pub fn coefficient(&self, string: &PauliString) -> Complex {
        self.terms.get(string).copied().unwrap_or(Complex::ZERO)
    }

    /// Add `c × string`, accumulating onto an existing term.
    pub fn add(&mut self, string: PauliString, c: Complex) {
        *self.terms.entry(string).or_insert(Complex::ZERO) += c;
    }

    /// Add every term of `other`.
    ///
    /// # Panics
    /// If the qubit counts differ.
    pub fn add_sum(&mut self, other: &Self) {
        assert_eq!(
            self.qubits, other.qubits,
            "operators on different registers"
        );
        for (s, c) in &other.terms {
            self.add(*s, *c);
        }
    }

    /// Multiply every coefficient by `c`.
    pub fn scale(&mut self, c: Complex) {
        for v in self.terms.values_mut() {
            *v = *v * c;
        }
    }

    /// The operator product `self · other`.
    ///
    /// # Panics
    /// If the qubit counts differ.
    #[must_use]
    pub fn mul(&self, other: &Self) -> Self {
        assert_eq!(
            self.qubits, other.qubits,
            "operators on different registers"
        );
        let mut out = Self {
            qubits: self.qubits,
            terms: BTreeMap::new(),
        };
        for (a, ca) in &self.terms {
            for (b, cb) in &other.terms {
                let (phase, s) = a.mul(b);
                out.add(s, *ca * *cb * phase);
            }
        }
        out
    }

    /// Drop terms whose magnitude is below `threshold`.
    pub fn prune(&mut self, threshold: f64) {
        self.terms.retain(|_, c| c.abs() > threshold);
    }

    /// `Σ |c|` — the coefficient one-norm, which bounds the operator norm.
    #[must_use]
    pub fn one_norm(&self) -> f64 {
        self.terms.values().map(|c| c.abs()).sum()
    }

    /// The largest imaginary part among the coefficients.
    ///
    /// A Hermitian sum of Pauli strings has real coefficients; this is what a
    /// caller checks before treating one as real.
    #[must_use]
    pub fn max_imaginary(&self) -> f64 {
        self.terms.values().map(|c| c.im.abs()).fold(0.0, f64::max)
    }

    /// Apply the operator to a state vector of length `2^qubits`.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] if the vector has the wrong length.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the target index came from a usize index and the x mask fits it"
    )]
    pub fn apply(&self, state: &[Complex]) -> Result<Vec<Complex>> {
        let dim = dimension(self.qubits)?;
        if state.len() != dim {
            return Err(QError::InvalidInput {
                field: "state".into(),
                message: format!(
                    "a state on {} qubits has {dim} amplitudes, not {}",
                    self.qubits,
                    state.len()
                ),
            });
        }
        let mut out = vec![Complex::ZERO; dim];
        for (string, c) in &self.terms {
            for (bits, amplitude) in state.iter().enumerate() {
                if amplitude.re == 0.0 && amplitude.im == 0.0 {
                    continue;
                }
                let (phase, target) = string.apply_basis(bits as u64);
                out[target as usize] += *c * phase * *amplitude;
            }
        }
        Ok(out)
    }

    /// The exact `2^n × 2^n` matrix, which must come out real.
    ///
    /// A Hamiltonian from real orbitals is real in the occupation basis, so
    /// every imaginary entry is arithmetic noise and anything larger is a bug
    /// or a complex Hamiltonian this function does not serve;
    /// [`Self::to_hermitian_matrix`] serves that one.
    ///
    /// # Errors
    /// Returns [`QError::Unsupported`] above [`MAX_MATRIX_QUBITS`], and
    /// [`QError::Numeric`] if an entry has an imaginary part above
    /// [`PRUNE_THRESHOLD`] — the honest failure for a Hamiltonian that is not
    /// real rather than a real matrix with the imaginary part discarded.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the target index came from a usize index and the x mask fits it"
    )]
    pub fn to_matrix(&self) -> Result<Matrix<f64>> {
        if self.qubits > MAX_MATRIX_QUBITS {
            return Err(QError::Unsupported {
                what: format!("an exact {}-qubit matrix", self.qubits),
                hint: Some(format!(
                    "dense matrices stop at {MAX_MATRIX_QUBITS} qubits ({} × {} doubles); \
                     the bound in qemicore_resource::dynamics needs no matrix",
                    1usize << MAX_MATRIX_QUBITS,
                    1usize << MAX_MATRIX_QUBITS
                )),
            });
        }
        let dim = dimension(self.qubits)?;
        let mut out = Matrix::zeros(dim, dim);
        let mut worst_imaginary: f64 = 0.0;
        for (string, c) in &self.terms {
            for bits in 0..dim {
                let (phase, target) = string.apply_basis(bits as u64);
                let entry = *c * phase;
                worst_imaginary = worst_imaginary.max(entry.im.abs());
                let row = target as usize;
                out.set(row, bits, out.get(row, bits) + entry.re);
            }
        }
        if worst_imaginary > PRUNE_THRESHOLD {
            return Err(QError::Numeric {
                operation: "PauliSum::to_matrix".into(),
                message: format!(
                    "an entry has imaginary part {worst_imaginary:.3e}; the operator is not \
                     real in the computational basis"
                ),
            });
        }
        Ok(out)
    }

    /// The exact `2^n × 2^n` matrix of a Hermitian operator, complex entries
    /// kept.
    ///
    /// What [`Self::to_matrix`] refuses: a Hamiltonian over complex orbitals is
    /// Hermitian without being real in the computational basis. The entries
    /// are summed in the canonical term order, checked for Hermiticity to
    /// [`crate::fock::complex::HERMITICITY_TOLERANCE`] — relative to the
    /// operator without its identity term, so the scalar offset does not
    /// loosen the check — and returned as the exactly Hermitian part, which is
    /// what [`qemicore_tensor::hermitian::eigh`] accepts. Complex storage is twice
    /// the real matrix's, so the same [`MAX_MATRIX_QUBITS`] ceiling is checked
    /// against the budget of `ctx` at sixteen bytes an entry; the matrix is
    /// returned, so it is admitted and not held.
    ///
    /// # Errors
    /// Returns [`QError::Unsupported`] above [`MAX_MATRIX_QUBITS`];
    /// [`QError::Numeric`] for a nonfinite coefficient or entry, one whose
    /// modulus overflows, or a matrix that is not Hermitian to that tolerance
    /// — above it the anti-Hermitian part is refused, never dropped;
    /// [`QError::InvalidInput`] for a term acting outside the register;
    /// [`QError::MemoryExceeded`]; and [`QError::Cancelled`].
    pub fn to_hermitian_matrix(&self, ctx: &Ctx) -> Result<Matrix<Complex>> {
        crate::fock::complex::hermitian_matrix(ctx, self)
    }
}

/// The most qubits a state vector is built for: `2^40` amplitudes is eight
/// terabytes, and the shift that sizes the vector overflows at 64 regardless.
pub const MAX_STATE_QUBITS: usize = 40;

/// `2^qubits`, refused where it cannot be represented or allocated.
///
/// # Errors
/// Returns [`QError::Unsupported`] above [`MAX_STATE_QUBITS`].
pub fn dimension(qubits: usize) -> Result<usize> {
    if qubits > MAX_STATE_QUBITS {
        return Err(QError::Unsupported {
            what: format!("a state vector on {qubits} qubits"),
            hint: Some(format!("state vectors stop at {MAX_STATE_QUBITS} qubits")),
        });
    }
    Ok(1usize << qubits)
}

/// The most qubits [`PauliSum::to_matrix`] will build: `2^12 × 2^12` doubles is
/// 128 MiB, and the next step is 2 GiB.
pub const MAX_MATRIX_QUBITS: usize = 12;

#[cfg(test)]
mod tests {
    use super::*;

    fn single_matrix(p: Pauli) -> [[Complex; 2]; 2] {
        let o = Complex::ZERO;
        let one = Complex::ONE;
        let i = Complex::I;
        match p {
            Pauli::I => [[one, o], [o, one]],
            Pauli::X => [[o, one], [one, o]],
            Pauli::Y => [[o, -i], [i, o]],
            Pauli::Z => [[one, o], [o, -one]],
        }
    }

    fn matmul(a: [[Complex; 2]; 2], b: [[Complex; 2]; 2]) -> [[Complex; 2]; 2] {
        let mut out = [[Complex::ZERO; 2]; 2];
        for (r, row) in out.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = a[r][0] * b[0][c] + a[r][1] * b[1][c];
            }
        }
        out
    }

    /// Every entry of the phase table against the 2×2 matrices.
    #[test]
    fn the_product_table_matches_the_matrices() {
        let all = [Pauli::I, Pauli::X, Pauli::Y, Pauli::Z];
        for p in all {
            for q in all {
                let (phase, r) = PauliString::single(0, p).mul(&PauliString::single(0, q));
                let expected = matmul(single_matrix(p), single_matrix(q));
                let got = single_matrix(r.at(0));
                for row in 0..2 {
                    for col in 0..2 {
                        let lhs = phase * got[row][col];
                        assert!(
                            (lhs - expected[row][col]).abs() < 1e-15,
                            "{p:?}·{q:?}: entry ({row},{col}) is {lhs:?}, expected {:?}",
                            expected[row][col]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn commutation_is_the_symplectic_product() {
        let x0 = PauliString::single(0, Pauli::X);
        let z0 = PauliString::single(0, Pauli::Z);
        let z1 = PauliString::single(1, Pauli::Z);
        assert!(!x0.commutes(&z0));
        assert!(x0.commutes(&z1));
        // XX and ZZ anticommute on each qubit, so commute overall.
        let (_, xx) = x0.mul(&PauliString::single(1, Pauli::X));
        let (_, zz) = z0.mul(&z1);
        assert!(xx.commutes(&zz));
        // XX and ZI differ on one qubit: anticommute.
        assert!(!xx.commutes(&z0));
    }

    /// Applying a string to basis states must agree with its matrix.
    #[test]
    fn apply_agrees_with_the_matrix() {
        let mut h = PauliSum::new(2).unwrap();
        let (_, xy) = PauliString::single(0, Pauli::X).mul(&PauliString::single(1, Pauli::Y));
        h.add(xy, Complex::real(0.7));
        h.add(PauliString::single(1, Pauli::Z), Complex::real(-0.2));
        // Y·Y has an even Y count so the matrix is real; X·Y alone is not.
        assert!(
            h.to_matrix().is_err(),
            "an odd Y count is not a real operator"
        );

        let mut g = PauliSum::new(2).unwrap();
        let (_, yy) = PauliString::single(0, Pauli::Y).mul(&PauliString::single(1, Pauli::Y));
        g.add(yy, Complex::real(0.7));
        g.add(PauliString::single(1, Pauli::Z), Complex::real(-0.2));
        let m = g.to_matrix().unwrap();
        for bits in 0..4usize {
            let mut e = vec![Complex::ZERO; 4];
            e[bits] = Complex::ONE;
            let v = g.apply(&e).unwrap();
            for (row, amplitude) in v.iter().enumerate() {
                assert!((amplitude.re - m.get(row, bits)).abs() < 1e-15);
                assert!(amplitude.im.abs() < 1e-15);
            }
        }
        // YY on |00> gives -|11>: Y|0> = i|1> twice is i² = -1.
        let (phase, target) = yy.apply_basis(0);
        assert_eq!(target, 0b11);
        assert_eq!(phase, -Complex::ONE);
    }

    #[test]
    fn products_of_sums_distribute() {
        let mut a = PauliSum::new(1).unwrap();
        a.add(PauliString::single(0, Pauli::X), Complex::real(1.0));
        a.add(PauliString::single(0, Pauli::Z), Complex::real(2.0));
        let p = a.mul(&a);
        // (X + 2Z)² = X² + 4Z² + 2(XZ + ZX) = 5·I, since XZ = -ZX. The two Y
        // contributions land on ONE map entry and cancel there, so before
        // pruning the sum holds I and a zero-coefficient Y.
        assert_eq!(p.len(), 2);
        assert!(p.coefficient(&PauliString::single(0, Pauli::Y)).abs() < 1e-15);
        let mut pruned = p.clone();
        pruned.prune(PRUNE_THRESHOLD);
        assert_eq!(pruned.len(), 1);
        assert_eq!(
            pruned.coefficient(&PauliString::IDENTITY),
            Complex::real(5.0)
        );
    }

    #[test]
    fn labels_read_qubit_zero_first() {
        let (_, s) = PauliString::single(0, Pauli::X).mul(&PauliString::single(2, Pauli::Z));
        assert_eq!(s.label(3), "XIZ");
        assert_eq!(s.weight(), 2);
    }
}
