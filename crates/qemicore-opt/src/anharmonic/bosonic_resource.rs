//! What simulating the Watson Hamiltonian on qubits costs: definitions and
//! exact constructions, nothing else.
//!
//! # The two encodings
//!
//! Mode `m` keeps `d_m` harmonic-oscillator levels
//! ([`Hamiltonian::levels`]). Its register is a contiguous block of qubits,
//! mode 0 first, and within a block qubit `k` is bit `k`:
//!
//! - **Unary (one-hot):** `d_m` qubits, level `n` is the basis state with
//!   qubit `n` set and no other. `|n⟩⟨n| → ½(1 − Z_n)` and
//!   `|m⟩⟨n| + |n⟩⟨m| → ½(X_m X_n + Y_m Y_n)`.
//! - **Binary (compact):** `⌈log₂ d_m⌉` qubits, level `n` is the basis state
//!   whose bits spell `n`, least significant first. The `d_m × d_m` matrix is
//!   embedded in the `2^b × 2^b` one with zeros and expanded in Pauli strings
//!   by the trace formula. When `d_m` is not a power of two the unused code
//!   words are decoupled zero-energy states: harmless to dynamics started in
//!   the physical space, visible in the spectrum, and stated here because a
//!   different padding would give different counts.
//!
//! So the **qubit count** is `Σ d_m` or `Σ ⌈log₂ d_m⌉` — `M·d` and
//! `M·⌈log₂ d⌉` for a uniform truncation. That is a definition.
//!
//! # The term count
//!
//! The Hamiltonian is a sum of products of one-mode matrices: `(ω/2)(p² + q²)`
//! for each mode and `c·Π q_m^{n_m}` for each anharmonic monomial, every
//! factor the block of the exact operator in the truncated basis
//! ([`super::ho`]). Each factor is encoded linearly as above and a product
//! over modes is the tensor product of its factors' Pauli sums.
//!
//! [`run`] **constructs that operator** — expands every product, merges equal
//! strings across all terms, drops the ones that cancel — and counts what is
//! left. The Pauli-term count, the one-norm `λ = Σ |c_P|` over non-identity
//! strings and the identity coefficient are then exact properties of the
//! encoded operator, and the strings themselves are returned
//! ([`Encoded::operator`]) so that the claim can be checked: the tests rebuild
//! the matrix from them and compare its spectrum with [`super::vci`].
//!
//! When the expansion would exceed [`Settings::max_pauli_terms`], or the
//! register is wider than [`MAX_QUBITS`], nothing is constructed. The counts
//! reported are then **upper bounds** — the sum over products of the product
//! of their factors' string counts, and the same with one-norms — and
//! [`Encoded::basis`] says [`Basis::UpperBound`]. Merging and cancellation can
//! only lower them. A bound is never presented as a count.
//!
//! # The step cost
//!
//! A first-order Trotter step exponentiates each non-identity Pauli string
//! once, so its cost in Pauli rotations **is** the Pauli-term count
//! ([`Encoded::rotations_per_trotter_step`]). That is also a definition.
//!
//! Nothing further is offered. Turning rotations into T gates needs a
//! synthesis precision and an error budget split between Trotter error and
//! synthesis error; a Trotter step count needs commutator norms. Neither is
//! derived here, so neither is reported — an invented constant in a resource
//! estimate is worse than its absence. `qemicore_resource::bosonic` derives
//! both for the operator `qemicore_qir::vibrational` builds — the same strings
//! as [`Encoded::operator`] in the binary encoding — from the commutator sums
//! and a cited synthesis model.

use std::collections::BTreeMap;

use qemicore_common::Result;
use qemicore_common::ctx::Ctx;
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::workspace::Reservation;

use super::watson::{Hamiltonian, MAX_DEGREE};
use super::{OmittedTerm, invalid};

/// Widest register a constructed operator may have: the strings are stored
/// as two 128-bit masks.
pub const MAX_QUBITS: usize = 128;

/// Default ceiling on the expanded Pauli strings a construction may hold.
pub const DEFAULT_MAX_PAULI_TERMS: usize = 200_000;

/// Default relative magnitude below which a merged coefficient counts as
/// cancelled.
///
/// Strings that cancel between terms do so to round-off, not to zero. `1e-12`
/// of the largest coefficient is three orders above double-precision
/// round-off on these sums and far below any coefficient that is there on
/// purpose.
pub const DEFAULT_COEFFICIENT_TOLERANCE: f64 = 1e-12;

/// Controls for [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    /// Largest number of expanded (pre-merge) Pauli strings to construct;
    /// above it the counts are upper bounds.
    pub max_pauli_terms: usize,
    /// A merged coefficient at or below this fraction of the largest is
    /// counted as cancelled and dropped.
    pub coefficient_tolerance: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            max_pauli_terms: DEFAULT_MAX_PAULI_TERMS,
            coefficient_tolerance: DEFAULT_COEFFICIENT_TOLERANCE,
        }
    }
}

/// How levels are written into qubits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    /// One qubit per level.
    Unary,
    /// Levels as binary integers.
    Binary,
}

/// Where a reported count comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    /// The encoded operator was built and its strings counted.
    Constructed,
    /// Nothing was built; the figure bounds the count from above.
    UpperBound,
}

/// `coefficient · P`, with `P` a tensor product of `I`, `X`, `Y`, `Z`.
///
/// Qubit `k` carries `X` if bit `k` of `x` alone is set, `Z` if bit `k` of
/// `z` alone, `Y` if both, and the identity if neither.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PauliTerm {
    /// Qubits with an `X` or `Y`.
    pub x: u128,
    /// Qubits with a `Z` or `Y`.
    pub z: u128,
    /// Coefficient in cm⁻¹.
    pub coefficient: f64,
}

/// The Hamiltonian under one encoding.
#[derive(Debug, Clone, PartialEq)]
pub struct Encoded {
    /// The encoding.
    pub encoding: Encoding,
    /// Qubits: `Σ d_m` unary, `Σ ⌈log₂ d_m⌉` binary. A definition.
    pub qubits: usize,
    /// Whether the figures below were counted or bound.
    pub basis: Basis,
    /// Non-identity Pauli strings.
    pub pauli_terms: usize,
    /// `λ = Σ |c_P|` over the non-identity strings, in cm⁻¹.
    pub one_norm: f64,
    /// Pauli rotations in one first-order Trotter step: one per non-identity
    /// string, so equal to [`Self::pauli_terms`] and of the same basis.
    pub rotations_per_trotter_step: usize,
    /// Coefficient of the identity, in cm⁻¹; `None` when nothing was built.
    pub identity_coefficient: Option<f64>,
    /// Strings whose merged coefficient fell below the tolerance; `None`
    /// when nothing was built.
    pub cancelled_terms: Option<usize>,
    /// The non-identity strings, ordered by `(x, z)`; `None` when nothing was
    /// built.
    pub operator: Option<Vec<PauliTerm>>,
}

/// Resource figures for the bosonic simulation of one Watson Hamiltonian.
#[derive(Debug, Clone, PartialEq)]
pub struct Estimate {
    /// Number of modes.
    pub modes: usize,
    /// Retained levels per mode.
    pub levels: Vec<usize>,
    /// Anharmonic monomials coupling exactly `k` modes, at index `k`.
    pub coupling_terms: [usize; MAX_DEGREE + 1],
    /// Products of one-mode operators in the Hamiltonian: one harmonic term
    /// per mode plus the anharmonic monomials.
    pub product_terms: usize,
    /// Unary encoding.
    pub unary: Encoded,
    /// Binary encoding.
    pub binary: Encoded,
    /// What the Hamiltonian does not contain.
    pub omitted: Vec<OmittedTerm>,
}

/// Qubits a mode of `levels` levels takes under `encoding`.
#[must_use]
pub fn qubits_per_mode(levels: usize, encoding: Encoding) -> usize {
    match encoding {
        Encoding::Unary => levels,
        Encoding::Binary => {
            let mut bits = 0;
            while bits < usize::BITS as usize && (1_usize << bits) < levels {
                bits += 1;
            }
            bits
        }
    }
}

/// Count qubits and Pauli terms for `hamiltonian` under both encodings.
///
/// # Errors
/// - [`qemicore_common::QError::InvalidInput`] for a coefficient tolerance
///   outside `0..1` or a zero Pauli ceiling.
/// - [`qemicore_common::QError::MemoryExceeded`] and
///   [`qemicore_common::QError::Cancelled`] from the context.
pub fn run(ctx: &Ctx, hamiltonian: &Hamiltonian, settings: &Settings) -> Result<Estimate> {
    ctx.check_cancelled()?;
    if !settings.coefficient_tolerance.is_finite()
        || !(0.0..1.0).contains(&settings.coefficient_tolerance)
        || settings.max_pauli_terms == 0
    {
        return Err(invalid(
            "bosonic_resource.settings",
            "expected a coefficient tolerance in 0..1 and a positive Pauli-term ceiling",
        ));
    }
    let stage = ctx.stage("bosonic_resource");
    let ctx = &*stage;
    let unary = encode(ctx, hamiltonian, Encoding::Unary, settings)?;
    let binary = encode(ctx, hamiltonian, Encoding::Binary, settings)?;
    Ok(Estimate {
        modes: hamiltonian.modes(),
        levels: hamiltonian.levels().to_vec(),
        coupling_terms: hamiltonian.coupling_counts(),
        product_terms: hamiltonian.modes() + hamiltonian.terms().len(),
        unary,
        binary,
        omitted: hamiltonian.omitted().to_vec(),
    })
}

/// A Pauli sum on one mode's own qubits.
type Local = Vec<(u128, u128, f64)>;

/// One product of the Hamiltonian, as encoded factors.
struct Product {
    coefficient: f64,
    /// `(qubit offset, local Pauli sum)` per factor.
    factors: Vec<(usize, Local)>,
}

fn encode(
    ctx: &Ctx,
    hamiltonian: &Hamiltonian,
    encoding: Encoding,
    settings: &Settings,
) -> Result<Encoded> {
    let (qubits, products) = products(ctx, hamiltonian, encoding)?;

    // What an expansion would hold before merging: an upper bound on the
    // count, and the size the construction has to be admitted for.
    let mut expanded = 0_usize;
    let mut norm_bound = 0.0;
    for product in &products {
        let mut strings = 1_usize;
        let mut norm = product.coefficient.abs();
        for (_, factor) in &product.factors {
            strings = strings.saturating_mul(factor.len());
            let mut factor_norm = 0.0;
            for (_, _, coefficient) in factor {
                factor_norm += coefficient.abs();
            }
            norm *= factor_norm;
        }
        expanded = expanded.saturating_add(strings);
        norm_bound += norm;
    }
    if qubits > MAX_QUBITS || expanded > settings.max_pauli_terms {
        return Ok(Encoded {
            encoding,
            qubits,
            basis: Basis::UpperBound,
            pauli_terms: expanded,
            one_norm: norm_bound,
            rotations_per_trotter_step: expanded,
            identity_coefficient: None,
            cancelled_terms: None,
            operator: None,
        });
    }

    // Two masks, a coefficient and the tree's own bookkeeping per string.
    let bytes = u64::try_from(expanded)
        .unwrap_or(u64::MAX)
        .saturating_mul(96);
    let _memory = Reservation::new(ctx, bytes)?;
    let mut merged: BTreeMap<(u128, u128), f64> = BTreeMap::new();
    for product in &products {
        ctx.check_cancelled()?;
        expand(product, 0, 0, 0, product.coefficient, &mut merged);
    }

    let identity_coefficient = merged.remove(&(0, 0)).unwrap_or(0.0);
    let largest = merged
        .values()
        .fold(0.0_f64, |largest, c| largest.max(c.abs()));
    let floor = settings.coefficient_tolerance * largest;
    let mut operator = Vec::with_capacity(merged.len());
    let mut one_norm = 0.0;
    let mut cancelled = 0_usize;
    for ((x, z), coefficient) in merged {
        if coefficient.abs() <= floor {
            cancelled += 1;
            continue;
        }
        one_norm += coefficient.abs();
        operator.push(PauliTerm { x, z, coefficient });
    }
    Ok(Encoded {
        encoding,
        qubits,
        basis: Basis::Constructed,
        pauli_terms: operator.len(),
        one_norm,
        rotations_per_trotter_step: operator.len(),
        identity_coefficient: Some(identity_coefficient),
        cancelled_terms: Some(cancelled),
        operator: Some(operator),
    })
}

/// The register width and every product of the Hamiltonian with its factors
/// encoded on their own qubits.
fn products(
    ctx: &Ctx,
    hamiltonian: &Hamiltonian,
    encoding: Encoding,
) -> Result<(usize, Vec<Product>)> {
    let mut offsets = Vec::with_capacity(hamiltonian.modes());
    let mut qubits = 0_usize;
    for levels in hamiltonian.levels() {
        offsets.push(qubits);
        qubits += qubits_per_mode(*levels, encoding);
    }
    let local = |matrix: &Matrix<f64>| match encoding {
        Encoding::Unary => unary(matrix),
        Encoding::Binary => binary(matrix),
    };
    let mut products = Vec::with_capacity(hamiltonian.modes() + hamiltonian.terms().len());
    for (mode, offset) in offsets.iter().enumerate() {
        ctx.check_cancelled()?;
        products.push(Product {
            coefficient: 1.0,
            factors: vec![(*offset, local(&hamiltonian.harmonic_matrix(mode)))],
        });
    }
    for term in hamiltonian.terms() {
        ctx.check_cancelled()?;
        products.push(Product {
            coefficient: term.coefficient,
            factors: term
                .powers
                .iter()
                .map(|(mode, power)| {
                    (
                        offsets[*mode],
                        local(&hamiltonian.position_power(*mode, *power)),
                    )
                })
                .collect(),
        });
    }
    Ok((qubits, products))
}

/// Multiply out one product's factors, accumulating into `merged`.
fn expand(
    product: &Product,
    position: usize,
    x: u128,
    z: u128,
    coefficient: f64,
    merged: &mut BTreeMap<(u128, u128), f64>,
) {
    let Some((offset, factor)) = product.factors.get(position) else {
        *merged.entry((x, z)).or_insert(0.0) += coefficient;
        return;
    };
    for (local_x, local_z, local_coefficient) in factor {
        expand(
            product,
            position + 1,
            x | (local_x << offset),
            z | (local_z << offset),
            coefficient * local_coefficient,
            merged,
        );
    }
}

/// One-hot encoding of a real symmetric matrix: `½(1 − Z_n)` on the diagonal,
/// `½(X_m X_n + Y_m Y_n)` off it. Exact zeros produce no string.
fn unary(matrix: &Matrix<f64>) -> Local {
    let d = matrix.rows();
    let mut out = Vec::new();
    let mut identity = 0.0;
    for n in 0..d {
        identity += 0.5 * matrix.get(n, n);
    }
    if identity != 0.0 {
        out.push((0, 0, identity));
    }
    for n in 0..d {
        let value = matrix.get(n, n);
        if value != 0.0 {
            out.push((0, 1_u128 << n, -0.5 * value));
        }
    }
    for m in 0..d {
        for n in (m + 1)..d {
            let value = matrix.get(m, n);
            if value != 0.0 {
                let pair = (1_u128 << m) | (1_u128 << n);
                out.push((pair, 0, 0.5 * value));
                out.push((pair, pair, 0.5 * value));
            }
        }
    }
    out
}

/// Compact encoding of a real symmetric matrix: zero-padded to a power of
/// two and expanded by `c_P = Tr(P·O)/2^b`.
///
/// With `P(x, z) = i^{|x∧z|} X^x Z^z`, the coefficient is
/// `i^{|x∧z|} 2^{-b} Σ_s (−1)^{|s∧z|} O[s, s⊕x]`. For a real symmetric `O`
/// it vanishes when `|x∧z|` — the number of `Y`s — is odd, and is real
/// otherwise. Exact zeros produce no string.
fn binary(matrix: &Matrix<f64>) -> Local {
    let d = matrix.rows();
    let bits = qubits_per_mode(d, Encoding::Binary);
    let size = 1_usize << bits;
    let mut out = Vec::new();
    for x in 0..size {
        for z in 0..size {
            let ys = (x & z).count_ones();
            if ys % 2 == 1 {
                continue;
            }
            let mut sum = 0.0;
            for s in 0..size {
                let t = s ^ x;
                if s >= d || t >= d {
                    continue;
                }
                let element = matrix.get(s, t);
                if (s & z).count_ones() % 2 == 1 {
                    sum -= element;
                } else {
                    sum += element;
                }
            }
            if ys % 4 == 2 {
                sum = -sum;
            }
            let coefficient = sum / size as f64;
            if coefficient != 0.0 {
                out.push((x as u128, z as u128, coefficient));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qubit_widths_are_the_definitions() {
        for (levels, bits) in [(2, 1), (3, 2), (4, 2), (5, 3), (8, 3), (9, 4), (64, 6)] {
            assert_eq!(qubits_per_mode(levels, Encoding::Binary), bits);
            assert_eq!(qubits_per_mode(levels, Encoding::Unary), levels);
        }
    }

    /// Two levels, by hand: `[[a, b], [b, c]] = ½(a+c)·1 + ½(a−c)·Z + b·X`.
    #[test]
    fn a_two_level_matrix_decomposes_as_written_out() {
        let mut matrix = Matrix::zeros(2, 2);
        matrix.set(0, 0, 3.0);
        matrix.set(1, 1, 7.0);
        matrix.set(0, 1, 2.0);
        matrix.set(1, 0, 2.0);
        assert_eq!(
            binary(&matrix),
            vec![(0, 0, 5.0), (0, 1, -2.0), (1, 0, 2.0)]
        );
        // One-hot on two qubits: ½(3+7) − (3/2)Z₀ − (7/2)Z₁ + X₀X₁ + Y₀Y₁.
        assert_eq!(
            unary(&matrix),
            vec![
                (0, 0, 5.0),
                (0, 1, -1.5),
                (0, 2, -3.5),
                (3, 0, 1.0),
                (3, 3, 1.0)
            ]
        );
    }

    /// `Y⊗Y` is real and symmetric; its only string is `(x, z) = (3, 3)` with
    /// coefficient one. This pins the sign convention for an even number of
    /// `Y`s.
    #[test]
    fn the_y_phase_convention_is_hermitian() {
        let mut yy = Matrix::zeros(4, 4);
        for (i, j, v) in [(0, 3, -1.0), (1, 2, 1.0), (2, 1, 1.0), (3, 0, -1.0)] {
            yy.set(i, j, v);
        }
        assert_eq!(binary(&yy), vec![(3, 3, 1.0)]);
    }

    #[test]
    fn settings_are_validated() {
        let h = Hamiltonian::new(&[1000.0], vec![], &[2], &[]).unwrap();
        for settings in [
            Settings {
                max_pauli_terms: 0,
                ..Settings::default()
            },
            Settings {
                coefficient_tolerance: 1.0,
                ..Settings::default()
            },
            Settings {
                coefficient_tolerance: f64::NAN,
                ..Settings::default()
            },
        ] {
            assert!(run(&Ctx::new(), &h, &settings).is_err());
        }
    }
}
