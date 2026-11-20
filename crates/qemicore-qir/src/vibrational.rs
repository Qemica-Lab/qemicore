//! Bosonic Hamiltonians on qubits: a truncated vibrational Hamiltonian as a
//! Pauli sum under three encodings, and its Trotter evolution as a circuit.
//!
//! # The operator
//!
//! A [`BosonicHamiltonian`] is a sum of products of one-mode operators,
//!
//! ```text
//! H = Σ_t c_t ⊗_{m ∈ t} O_{t,m}
//! ```
//!
//! each `O_{t,m}` a real symmetric `d_m × d_m` matrix in the retained levels of
//! mode `m`. That is the shape of the Watson Hamiltonian in a truncated
//! harmonic-oscillator basis — `(ω/2)(p² + q²)` per mode and `c·Π q_m^{n_m}` per
//! anharmonic monomial — and of any other Hamiltonian built from one-mode
//! matrices. This crate sits below `qemicore_opt`, which owns the Watson
//! Hamiltonian, so the type is generic and `qemicore_opt` fills it.
//!
//! # The three encodings
//!
//! Mode `m` occupies a contiguous block of qubits, mode 0 first, and within a
//! block qubit `k` is bit `k`:
//!
//! - [`Encoding::Unary`] — `d_m` qubits, level `n` is qubit `n` set and no
//!   other: `|n⟩⟨n| → ½(1 − Z_n)` and `|m⟩⟨n| + |n⟩⟨m| → ½(X_m X_n + Y_m Y_n)`
//!   (McArdle *et al.* 2019).
//! - [`Encoding::Binary`] — `⌈log₂ d_m⌉` qubits, level `n` is the integer `n`.
//! - [`Encoding::Gray`] — the same width, level `n` is the reflected Gray code
//!   `n ⊕ (n >> 1)`, so neighbouring levels differ in one bit (Sawaya *et al.*
//!   2020).
//!
//! The two compact encodings embed the matrix in the `2^b × 2^b` space by its
//! code words, with zeros elsewhere, and expand it by the trace formula
//! `c_P = 2^{-b} Tr(P O)`. Unused code words — when `d_m` is not a power of two
//! — are decoupled zero-energy states of the operator, and unused one-hot
//! patterns are the same for the unary encoding.
//!
//! A product over modes is the tensor product of its factors' Pauli sums.
//! [`encode`] multiplies every product out, merges equal strings across all
//! products and drops those whose merged coefficient falls below
//! [`COEFFICIENT_TOLERANCE`] of the largest — the cancellations between
//! products are to round-off, not to zero — and returns a
//! [`qemicore_ops::PauliSum`], the type the simulators and the Trotter
//! lowering take. The identity coefficient is kept, so the encoded operator
//! has the spectrum of `H` on the code space, offset included.
//!
//! # The evolution
//!
//! [`run`] lowers `exp(−iHt)` of the encoded operator through
//! [`crate::trotter`], term order the canonical order of the Pauli sum: the
//! same order `qemicore_resource::dynamics` bounds the error in.
//!
//! **The product formula does not leak out of the code space, and the reason
//! is the term order.** The exact evolution never leaves the code space,
//! because the operator does not couple it to the rest of the register.
//! Individual Pauli strings do — `X₀X₁` alone takes `|00⟩` to `|11⟩` — so a
//! product formula in an arbitrary order would leak. In the canonical order
//! of the Pauli sum, which sorts by the `x` mask first, all strings of one
//! `x` mask are adjacent; for a real symmetric operator each has an even
//! number of `Y`s, so any two of them commute (`|x∧(z₁⊕z₂)|` is even), and
//! their exponentials compose to the exponential of their sum. That sum is the
//! part of `H` that moves a basis index by `x`, and it inherits `H`'s zero
//! blocks between code words and the rest. So every factor of the formula
//! preserves the code space exactly, whatever the step: the tests measure
//! the leaked probability at `10⁻³⁰`. [`Layout::decode`] says which basis
//! states are code words, so a caller can keep measuring it.
//!
//! # What is not here
//!
//! - No state preparation beyond basis states of the code space
//!   ([`Layout::index`]); a VSCF or VCI state would need a preparation circuit.
//! - No phase estimation: the frequency analysis built on these circuits lives
//!   with its classical comparison in `qemicore_opt::anharmonic::quantum`.
//! - No term grouping, ordering heuristic or symmetry-adapted encoding.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_ops::{Complex, PauliString, PauliSum};
use qemicore_tensor::dense::Matrix;

use crate::program::Lowered;
use crate::trotter;

/// Largest number of levels a mode may keep: six binary qubits, and a
/// trace decomposition of `4⁶` strings per factor.
pub const MAX_LEVELS: usize = 64;

/// Widest register: the Pauli strings of `qemicore_ops` are two 64-bit masks.
pub const MAX_QUBITS: usize = qemicore_ops::pauli::MAX_QUBITS;

/// Ceiling on the strings expanded before merging. Above it nothing is built.
pub const MAX_EXPANDED_TERMS: usize = 1 << 20;

/// Merged coefficients at or below this fraction of the largest are dropped:
/// three orders above double-precision round-off on these sums.
pub const COEFFICIENT_TOLERANCE: f64 = 1e-12;

/// Largest asymmetry `|O_ij − O_ji|` accepted in a one-mode factor, relative
/// to its largest element.
pub const SYMMETRY_TOLERANCE: f64 = 1e-12;

/// How the levels of a mode are written into qubits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    /// One qubit per level (one-hot).
    Unary,
    /// Levels as binary integers, least significant bit first.
    Binary,
    /// Levels as reflected Gray codes, least significant bit first.
    Gray,
}

impl Encoding {
    /// The name results and messages use.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Unary => "unary",
            Self::Binary => "binary",
            Self::Gray => "gray",
        }
    }

    /// Qubits a mode of `levels` levels takes: `d` unary, `⌈log₂ d⌉` compact.
    #[must_use]
    pub fn qubits(self, levels: usize) -> usize {
        match self {
            Self::Unary => levels,
            Self::Binary | Self::Gray => {
                let mut bits = 0;
                while bits < usize::BITS as usize && (1_usize << bits) < levels {
                    bits += 1;
                }
                bits
            }
        }
    }

    /// The bit pattern of `level` within its mode's block.
    #[must_use]
    pub const fn code(self, level: usize) -> usize {
        match self {
            Self::Unary => 1 << level,
            Self::Binary => level,
            Self::Gray => level ^ (level >> 1),
        }
    }
}

/// One factor of a product: a real symmetric matrix on one mode's levels.
#[derive(Debug, Clone, PartialEq)]
pub struct Factor {
    /// The mode it acts on.
    pub mode: usize,
    /// `d_mode × d_mode`, real symmetric.
    pub matrix: Matrix<f64>,
}

/// `coefficient · ⊗ factors`; modes not named carry the identity.
#[derive(Debug, Clone, PartialEq)]
pub struct Product {
    /// Real coefficient.
    pub coefficient: f64,
    /// Factors on distinct modes, in strictly ascending mode order.
    pub factors: Vec<Factor>,
}

/// A sum of products of one-mode operators on truncated modes.
#[derive(Debug, Clone, PartialEq)]
pub struct BosonicHamiltonian {
    levels: Vec<usize>,
    products: Vec<Product>,
}

fn invalid(field: &str, message: impl Into<String>) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message: message.into(),
    }
}

impl BosonicHamiltonian {
    /// A Hamiltonian over modes of `levels[m]` levels.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for no modes, a level count outside
    /// `2..=`[`MAX_LEVELS`], a product with no factor, a factor on a mode out
    /// of range or out of ascending order, of the wrong size, not finite or
    /// not symmetric to [`SYMMETRY_TOLERANCE`], or a coefficient that is not
    /// finite.
    pub fn new(levels: &[usize], products: Vec<Product>) -> Result<Self> {
        if levels.is_empty() || levels.iter().any(|d| !(2..=MAX_LEVELS).contains(d)) {
            return Err(invalid(
                "vibrational.levels",
                format!("expected at least one mode with 2..={MAX_LEVELS} levels each"),
            ));
        }
        for (index, product) in products.iter().enumerate() {
            let ascending = product
                .factors
                .windows(2)
                .all(|pair| pair[0].mode < pair[1].mode);
            if product.factors.is_empty() || !ascending || !product.coefficient.is_finite() {
                return Err(invalid(
                    "vibrational.products",
                    format!(
                        "product {index} needs a finite coefficient and at least one factor, \
                         modes strictly ascending"
                    ),
                ));
            }
            for factor in &product.factors {
                let Some(&d) = levels.get(factor.mode) else {
                    return Err(invalid(
                        "vibrational.products",
                        format!(
                            "product {index} names mode {} of {}",
                            factor.mode,
                            levels.len()
                        ),
                    ));
                };
                let m = &factor.matrix;
                let scale = m.max_abs();
                let symmetric = (0..d).all(|i| {
                    (0..i).all(|j| (m.get(i, j) - m.get(j, i)).abs() <= SYMMETRY_TOLERANCE * scale)
                });
                if m.rows() != d || m.cols() != d || !m.all_finite() || !symmetric {
                    return Err(invalid(
                        "vibrational.products",
                        format!(
                            "product {index}: the factor on mode {} must be a finite real \
                             symmetric {d}x{d} matrix",
                            factor.mode
                        ),
                    ));
                }
            }
        }
        Ok(Self {
            levels: levels.to_vec(),
            products,
        })
    }

    /// Retained levels per mode.
    #[must_use]
    pub fn levels(&self) -> &[usize] {
        &self.levels
    }

    /// The products.
    #[must_use]
    pub fn products(&self) -> &[Product] {
        &self.products
    }

    /// The dense matrix in the product basis, mode 0 the most significant
    /// digit: the classical object the encoded operator must reproduce.
    ///
    /// # Errors
    /// [`QError::Unsupported`] above 4096 product states;
    /// [`QError::MemoryExceeded`] from the budget.
    pub fn dense(&self, ctx: &Ctx) -> Result<Matrix<f64>> {
        let dimension = self
            .levels
            .iter()
            .try_fold(1_usize, |acc, d| acc.checked_mul(*d).filter(|n| *n <= 4096));
        let Some(dimension) = dimension else {
            return Err(QError::Unsupported {
                what: "a dense bosonic Hamiltonian above 4096 product states".into(),
                hint: Some("encode it and work with the Pauli sum instead".into()),
            });
        };
        let mut out = Matrix::zeros_budgeted(ctx, dimension, dimension)?;
        let digits = |mut index: usize| {
            let mut occupation = vec![0; self.levels.len()];
            for (slot, d) in self.levels.iter().enumerate().rev() {
                occupation[slot] = index % d;
                index /= d;
            }
            occupation
        };
        for row in 0..dimension {
            ctx.check_cancelled()?;
            let left = digits(row);
            for column in 0..dimension {
                let right = digits(column);
                let mut value = 0.0;
                for product in &self.products {
                    let mut element = product.coefficient;
                    for (mode, (l, r)) in left.iter().zip(&right).enumerate() {
                        match product.factors.iter().find(|f| f.mode == mode) {
                            Some(factor) => element *= factor.matrix.get(*l, *r),
                            None if l != r => element = 0.0,
                            None => {}
                        }
                    }
                    value += element;
                }
                out.set(row, column, value);
            }
        }
        Ok(out)
    }
}

/// Where each mode sits in the register under one encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    encoding: Encoding,
    levels: Vec<usize>,
    offsets: Vec<usize>,
    qubits: usize,
}

impl Layout {
    /// The register for modes of `levels` levels.
    ///
    /// # Errors
    /// [`QError::Unsupported`] above [`MAX_QUBITS`].
    pub fn new(levels: &[usize], encoding: Encoding) -> Result<Self> {
        let mut offsets = Vec::with_capacity(levels.len());
        let mut qubits = 0_usize;
        for d in levels {
            offsets.push(qubits);
            qubits += encoding.qubits(*d);
        }
        if qubits > MAX_QUBITS {
            return Err(QError::Unsupported {
                what: format!("a {} encoding on {qubits} qubits", encoding.name()),
                hint: Some(format!(
                    "Pauli strings stop at {MAX_QUBITS} qubits; the compact encodings need \
                     log2 of the levels per mode"
                )),
            });
        }
        Ok(Self {
            encoding,
            levels: levels.to_vec(),
            offsets,
            qubits,
        })
    }

    /// The encoding.
    #[must_use]
    pub const fn encoding(&self) -> Encoding {
        self.encoding
    }

    /// Total qubits.
    #[must_use]
    pub const fn qubits(&self) -> usize {
        self.qubits
    }

    /// First qubit of each mode's block.
    #[must_use]
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// The computational basis index of the product state with
    /// `occupation[m]` quanta in mode `m`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] for the wrong number of modes or a level that
    /// is not retained.
    pub fn index(&self, occupation: &[usize]) -> Result<usize> {
        if occupation.len() != self.levels.len()
            || occupation.iter().zip(&self.levels).any(|(n, d)| n >= d)
        {
            return Err(invalid(
                "vibrational.occupation",
                format!(
                    "expected one retained level per mode for levels {:?}, got {occupation:?}",
                    self.levels
                ),
            ));
        }
        Ok(occupation
            .iter()
            .zip(&self.offsets)
            .fold(0, |acc, (n, offset)| {
                acc | (self.encoding.code(*n) << offset)
            }))
    }

    /// The occupation a basis state encodes, or `None` when it is not a code
    /// word of every mode.
    #[must_use]
    pub fn decode(&self, index: usize) -> Option<Vec<usize>> {
        let mut occupation = Vec::with_capacity(self.levels.len());
        for (d, offset) in self.levels.iter().zip(&self.offsets) {
            let width = self.encoding.qubits(*d);
            let block = (index >> offset) & ((1_usize << width) - 1);
            occupation.push((0..*d).find(|n| self.encoding.code(*n) == block)?);
        }
        Some(occupation)
    }
}

/// A Hamiltonian under one encoding.
#[derive(Debug, Clone, PartialEq)]
pub struct Encoded {
    /// Where the modes sit.
    pub layout: Layout,
    /// The operator, identity term included.
    pub operator: PauliSum,
    /// Strings expanded before merging.
    pub expanded: usize,
    /// Strings dropped by [`COEFFICIENT_TOLERANCE`].
    pub cancelled: usize,
}

impl Encoded {
    /// The identity coefficient.
    #[must_use]
    pub fn identity(&self) -> f64 {
        self.operator.coefficient(&PauliString::IDENTITY).re
    }

    /// `Σ|c_P|` over the non-identity strings.
    #[must_use]
    pub fn one_norm(&self) -> f64 {
        self.operator
            .terms()
            .filter(|(s, _)| **s != PauliString::IDENTITY)
            .map(|(_, c)| c.re.abs())
            .sum()
    }
}

/// `(x, z, coefficient)` strings on one block.
type Local = Vec<(u64, u64, f64)>;

/// One-hot rules: `½(1 − Z_n)` on the diagonal, `½(X_m X_n + Y_m Y_n)` off it.
fn unary(matrix: &Matrix<f64>) -> Local {
    let d = matrix.rows();
    let mut out = Vec::new();
    let identity: f64 = (0..d).map(|n| 0.5 * matrix.get(n, n)).sum();
    if identity != 0.0 {
        out.push((0, 0, identity));
    }
    for n in 0..d {
        let value = matrix.get(n, n);
        if value != 0.0 {
            out.push((0, 1 << n, -0.5 * value));
        }
    }
    for m in 0..d {
        for n in (m + 1)..d {
            let value = 0.5 * (matrix.get(m, n) + matrix.get(n, m));
            if value != 0.0 {
                let pair = (1_u64 << m) | (1 << n);
                out.push((pair, 0, 0.5 * value));
                out.push((pair, pair, 0.5 * value));
            }
        }
    }
    out
}

/// Trace formula over the code words of a compact encoding.
///
/// With `P(x, z)` the string with `X` or `Y` where `x` is set and `Z` or `Y`
/// where `z` is set, `P = i^{|x∧z|} X^x Z^z`, so
/// `c_P = 2^{-b} i^{-|x∧z|} Σ_s (−1)^{|s∧z|} O[s⊕x, s]` over the embedded
/// matrix. For a real symmetric `O` the terms with an odd number of `Y`s
/// vanish and the rest are real, with sign `(−1)^{|x∧z|/2}`.
fn compact(matrix: &Matrix<f64>, encoding: Encoding) -> Local {
    let d = matrix.rows();
    let bits = encoding.qubits(d);
    let size = 1_usize << bits;
    // The embedded matrix, by code word.
    let mut level_of = vec![None; size];
    for n in 0..d {
        level_of[encoding.code(n)] = Some(n);
    }
    let element = |row: usize, column: usize| match (level_of[row], level_of[column]) {
        (Some(i), Some(j)) => 0.5 * (matrix.get(i, j) + matrix.get(j, i)),
        _ => 0.0,
    };
    let mut out = Vec::new();
    for x in 0..size {
        for z in 0..size {
            let ys = (x & z).count_ones();
            if ys % 2 == 1 {
                continue;
            }
            let mut sum = 0.0;
            for s in 0..size {
                let value = element(s ^ x, s);
                if value == 0.0 {
                    continue;
                }
                if (s & z).count_ones() % 2 == 1 {
                    sum -= value;
                } else {
                    sum += value;
                }
            }
            if ys % 4 == 2 {
                sum = -sum;
            }
            let coefficient = sum / size as f64;
            if coefficient != 0.0 {
                out.push((x as u64, z as u64, coefficient));
            }
        }
    }
    out
}

fn local(matrix: &Matrix<f64>, encoding: Encoding) -> Local {
    match encoding {
        Encoding::Unary => unary(matrix),
        Encoding::Binary | Encoding::Gray => compact(matrix, encoding),
    }
}

/// Encode `hamiltonian` under `encoding` as a Pauli sum.
///
/// # Errors
/// [`QError::Unsupported`] above [`MAX_QUBITS`] or [`MAX_EXPANDED_TERMS`];
/// [`QError::MemoryExceeded`] and [`QError::Cancelled`] from the context.
pub fn encode(ctx: &Ctx, hamiltonian: &BosonicHamiltonian, encoding: Encoding) -> Result<Encoded> {
    ctx.check_cancelled()?;
    let layout = Layout::new(hamiltonian.levels(), encoding)?;
    let products: Vec<Vec<(usize, Local)>> = hamiltonian
        .products()
        .iter()
        .map(|product| {
            product
                .factors
                .iter()
                .map(|f| (layout.offsets[f.mode], local(&f.matrix, encoding)))
                .collect()
        })
        .collect();
    let expanded = products.iter().fold(0_usize, |acc, factors| {
        acc.saturating_add(
            factors
                .iter()
                .fold(1_usize, |n, (_, l)| n.saturating_mul(l.len())),
        )
    });
    if expanded > MAX_EXPANDED_TERMS {
        return Err(QError::Unsupported {
            what: format!(
                "a {} encoding expanding to {expanded} Pauli strings",
                encoding.name()
            ),
            hint: Some(format!(
                "the construction stops at {MAX_EXPANDED_TERMS} strings; \
                 qemicore_opt::anharmonic::bosonic_resource bounds the count without building it"
            )),
        });
    }
    // Two masks and a coefficient per merged string, with the tree's overhead.
    ctx.memory().check(
        u64::try_from(expanded)
            .unwrap_or(u64::MAX)
            .saturating_mul(64),
    )?;
    let mut merged = std::collections::BTreeMap::<(u64, u64), f64>::new();
    for (product, factors) in hamiltonian.products().iter().zip(&products) {
        ctx.check_cancelled()?;
        expand(factors, 0, 0, 0, product.coefficient, &mut merged);
    }
    let largest = merged.values().fold(0.0_f64, |acc, c| acc.max(c.abs()));
    let floor = COEFFICIENT_TOLERANCE * largest;
    let mut operator = PauliSum::new(layout.qubits())?;
    let mut cancelled = 0;
    for ((x, z), coefficient) in merged {
        if coefficient.abs() <= floor {
            cancelled += 1;
            continue;
        }
        operator.add(PauliString { x, z }, Complex::real(coefficient));
    }
    Ok(Encoded {
        layout,
        operator,
        expanded,
        cancelled,
    })
}

fn expand(
    factors: &[(usize, Local)],
    position: usize,
    x: u64,
    z: u64,
    coefficient: f64,
    merged: &mut std::collections::BTreeMap<(u64, u64), f64>,
) {
    let Some((offset, strings)) = factors.get(position) else {
        *merged.entry((x, z)).or_insert(0.0) += coefficient;
        return;
    };
    for (lx, lz, c) in strings {
        expand(
            factors,
            position + 1,
            x | (lx << offset),
            z | (lz << offset),
            coefficient * c,
            merged,
        );
    }
}

/// The encoded Hamiltonian and the product formula for `exp(−iHt)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Evolution {
    /// The operator evolved under.
    pub encoded: Encoded,
    /// The product-formula circuit on its qubits.
    pub lowered: Lowered,
}

/// Encode `hamiltonian` and lower the product formula `options` names for
/// `exp(−iHt)`.
///
/// `time` is in the inverse of the Hamiltonian's energy unit, as a phase: a
/// Hamiltonian in cm⁻¹ evolves for `time` in cm with phases `E·time`.
///
/// # Errors
/// As [`encode`] and [`crate::trotter::run`].
pub fn run(
    ctx: &Ctx,
    hamiltonian: &BosonicHamiltonian,
    encoding: Encoding,
    time: f64,
    options: trotter::Options,
) -> Result<Evolution> {
    let encoded = encode(ctx, hamiltonian, encoding)?;
    let lowered = trotter::run(ctx, &encoded.operator, time, options)?;
    Ok(Evolution { encoded, lowered })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qemicore_tensor::linalg::eigh;

    fn symmetric(d: usize, seed: u64) -> Matrix<f64> {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let mut m = Matrix::zeros(d, d);
        for i in 0..d {
            for j in 0..=i {
                let v = next();
                m.set(i, j, v);
                m.set(j, i, v);
            }
        }
        m
    }

    fn model() -> BosonicHamiltonian {
        let levels = [3, 3];
        let products = vec![
            Product {
                coefficient: 1.0,
                factors: vec![Factor {
                    mode: 0,
                    matrix: symmetric(3, 1),
                }],
            },
            Product {
                coefficient: 0.7,
                factors: vec![Factor {
                    mode: 1,
                    matrix: symmetric(3, 2),
                }],
            },
            Product {
                coefficient: -0.3,
                factors: vec![
                    Factor {
                        mode: 0,
                        matrix: symmetric(3, 3),
                    },
                    Factor {
                        mode: 1,
                        matrix: symmetric(3, 4),
                    },
                ],
            },
        ];
        BosonicHamiltonian::new(&levels, products).unwrap()
    }

    /// The encoded operator restricted to the code words is the dense
    /// product-basis matrix, element by element, for all three encodings; and
    /// it never couples a code word to a non-code word.
    #[test]
    fn every_encoding_reproduces_the_product_basis_matrix_on_the_code_space() {
        let ctx = Ctx::new();
        let h = model();
        let dense = h.dense(&ctx).unwrap();
        for encoding in [Encoding::Unary, Encoding::Binary, Encoding::Gray] {
            let encoded = encode(&ctx, &h, encoding).unwrap();
            let matrix = encoded.operator.to_matrix().unwrap();
            let layout = &encoded.layout;
            let size = 1_usize << layout.qubits();
            for column in 0..size {
                for row in 0..size {
                    let value = matrix.get(row, column);
                    match (layout.decode(row), layout.decode(column)) {
                        (Some(r), Some(c)) => {
                            let expected = dense.get(r[0] * 3 + r[1], c[0] * 3 + c[1]);
                            assert!((value - expected).abs() < 1e-13, "{encoding:?}");
                        }
                        (Some(_), None) | (None, Some(_)) => {
                            assert!(value.abs() < 1e-13, "{encoding:?} couples out of the code");
                        }
                        (None, None) => {}
                    }
                }
            }
        }
    }

    #[test]
    fn widths_codes_and_decoding_are_the_definitions() {
        assert_eq!(Encoding::Unary.qubits(3), 3);
        assert_eq!(Encoding::Binary.qubits(3), 2);
        assert_eq!(Encoding::Gray.qubits(5), 3);
        let gray: Vec<_> = (0..8).map(|n| Encoding::Gray.code(n)).collect();
        assert_eq!(gray, [0, 1, 3, 2, 6, 7, 5, 4]);
        for pair in gray.windows(2) {
            assert_eq!((pair[0] ^ pair[1]).count_ones(), 1);
        }
        let layout = Layout::new(&[3, 4], Encoding::Gray).unwrap();
        assert_eq!(layout.qubits(), 4);
        let index = layout.index(&[2, 3]).unwrap();
        assert_eq!(index, 3 | (2 << 2));
        assert_eq!(layout.decode(index), Some(vec![2, 3]));
        assert_eq!(
            layout.decode(2),
            None,
            "Gray code word 2 is level 3 of three"
        );
        assert!(layout.index(&[3, 0]).is_err());
    }

    /// The Trotter circuit of the encoded operator, at many steps, reproduces
    /// the exact evolution of the dense matrix from a code word.
    #[test]
    fn the_product_formula_evolves_a_code_word_as_the_dense_matrix_does() {
        let ctx = Ctx::new();
        let h = model();
        let dense = h.dense(&ctx).unwrap();
        let (values, vectors) = eigh(&ctx, &dense).unwrap();
        let time = 0.9;
        // Exact: start in |1,2⟩, product index 1·3 + 2 = 5.
        let start = 5;
        let exact: Vec<Complex> = (0..9)
            .map(|row| {
                let mut acc = Complex::ZERO;
                for (k, e) in values.iter().enumerate() {
                    let weight = vectors.get(row, k) * vectors.get(start, k);
                    acc += Complex::new((-e * time).cos(), (-e * time).sin()).scale(weight);
                }
                acc
            })
            .collect();
        for encoding in [Encoding::Binary, Encoding::Gray, Encoding::Unary] {
            let evolution = run(
                &ctx,
                &h,
                encoding,
                time,
                trotter::Options {
                    order: 2,
                    steps: 200,
                },
            )
            .unwrap();
            let layout = &evolution.encoded.layout;
            let mut state = vec![Complex::ZERO; 1 << layout.qubits()];
            state[layout.index(&[1, 2]).unwrap()] = Complex::ONE;
            crate::unitary::apply(&ctx, &evolution.lowered.circuit, &mut state).unwrap();
            for (product, amplitude) in exact.iter().enumerate() {
                let index = layout.index(&[product / 3, product % 3]).unwrap();
                let error = (state[index] - *amplitude).abs();
                assert!(error < 1e-4, "{encoding:?}: {error:.3e}");
            }
        }
    }

    /// One coarse first-order step from every code word leaves no
    /// probability outside the code space: the canonical order groups the
    /// strings of one `x` mask, and each group preserves it.
    #[test]
    fn the_canonical_order_keeps_the_code_space() {
        let ctx = Ctx::new();
        let h = model();
        for encoding in [Encoding::Unary, Encoding::Binary, Encoding::Gray] {
            let evolution = run(
                &ctx,
                &h,
                encoding,
                2.0,
                trotter::Options { order: 1, steps: 1 },
            )
            .unwrap();
            let layout = &evolution.encoded.layout;
            for start in 0..9 {
                let mut state = vec![Complex::ZERO; 1 << layout.qubits()];
                state[layout.index(&[start / 3, start % 3]).unwrap()] = Complex::ONE;
                crate::unitary::apply(&ctx, &evolution.lowered.circuit, &mut state).unwrap();
                let leaked: f64 = state
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| layout.decode(*index).is_none())
                    .map(|(_, a)| a.norm_sqr())
                    .sum();
                assert!(leaked < 1e-24, "{encoding:?} from {start}: {leaked:.3e}");
            }
        }
    }

    #[test]
    fn malformed_hamiltonians_are_refused() {
        let ok = |levels: &[usize], products| BosonicHamiltonian::new(levels, products).is_ok();
        assert!(!ok(&[], vec![]));
        assert!(!ok(&[1], vec![]));
        let mut asymmetric = Matrix::zeros(2, 2);
        asymmetric.set(0, 1, 1.0);
        let bad = vec![Product {
            coefficient: 1.0,
            factors: vec![Factor {
                mode: 0,
                matrix: asymmetric,
            }],
        }];
        assert!(!ok(&[2], bad));
        let out_of_range = vec![Product {
            coefficient: 1.0,
            factors: vec![Factor {
                mode: 1,
                matrix: Matrix::identity(2),
            }],
        }];
        assert!(!ok(&[2], out_of_range));
        assert!(Layout::new(&[64, 2], Encoding::Unary).is_err());
    }
}
