//! The Hamiltonian in determinant space, for systems small enough to hold.
//!
//! This is the crate's own exact reference: the sparse matrix of the
//! Hamiltonian of a [`System`] over the determinants of its `(N_α, N_β)`
//! sector, built by applying ladder operators to occupation bit strings, and
//! its lowest eigenpairs. The overlap analysis uses it to say what the
//! overlap with the true ground state *is* when that can be known, and the
//! energy and variance of a determinant expansion come from the same
//! operator application.
//!
//! # Conventions
//!
//! A determinant is a `u64` whose bit `2p` is the α and bit `2p + 1` the β
//! occupation of orbital `p`, and its coefficient is the amplitude of the
//! Jordan–Wigner basis state with those bits: the determinant is the product
//! of its creation operators in ascending mode order, applied to the vacuum.
//! A ladder operator on mode `j` picks up `−1` for every occupied mode below
//! `j`. That is the convention of `qemicore_ops` and of the correlation
//! layer's fixed-orbital CI, so their vectors can be handed here unchanged.
//!
//! The matrix is built row by row in parallel, each row owned by one task and
//! merged in a fixed order, so it is bitwise the same at every thread count.

use std::collections::BTreeMap;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use crate::numeric::{DavidsonOptions, davidson, dot};
use crate::system::{System, invalid};

/// Largest sector the determinant-space matrix is built for.
pub const MAX_DETERMINANTS: usize = 16_384;

/// Sectors up to this size are diagonalised densely; larger ones by
/// Davidson's method.
pub const DENSE_DIMENSION: usize = 256;

/// Residual norm, relative to `max(1, |E|)`, the iterative solve must reach.
pub const RESIDUAL_TOLERANCE: f64 = 1e-10;

/// Operator applications after which the iterative solve is declared failed.
pub const MAX_APPLICATIONS: usize = 4000;

/// Apply a creation or annihilation operator on spin orbital `mode`.
///
/// `None` when the result vanishes; otherwise the new bits and the
/// Jordan–Wigner sign.
#[must_use]
pub fn ladder(bits: u64, mode: usize, create: bool) -> Option<(u64, f64)> {
    let bit = 1_u64 << mode;
    if (bits & bit != 0) == create {
        return None;
    }
    let sign = if (bits & (bit - 1)).count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    Some((bits ^ bit, sign))
}

fn binomial(n: usize, k: usize) -> u128 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    (1..=k).fold(1_u128, |count, i| count * (n - k + i) as u128 / i as u128)
}

/// Number of determinants with `alpha` and `beta` electrons in `orbitals`
/// orbitals, saturating at `u128::MAX` never reached below 33 orbitals.
#[must_use]
pub fn sector_dimension(orbitals: usize, alpha: usize, beta: usize) -> u128 {
    binomial(orbitals, alpha).saturating_mul(binomial(orbitals, beta))
}

fn combinations(n: usize, left: usize, start: usize, spin: usize, mask: u64, out: &mut Vec<u64>) {
    if left == 0 {
        out.push(mask);
        return;
    }
    for p in start..=n - left {
        combinations(
            n,
            left - 1,
            p + 1,
            spin,
            mask | (1_u64 << (2 * p + spin)),
            out,
        );
    }
}

/// The determinants of a sector, ascending.
///
/// # Errors
/// [`QError::InvalidInput`] for a sector the orbitals cannot hold;
/// [`QError::Unsupported`] above [`MAX_DETERMINANTS`].
pub fn sector_determinants(orbitals: usize, alpha: usize, beta: usize) -> Result<Vec<u64>> {
    if orbitals == 0
        || orbitals > crate::system::MAX_ORBITALS
        || alpha > orbitals
        || beta > orbitals
    {
        return Err(invalid(
            "exact.sector",
            format!(
                "{alpha} alpha and {beta} beta electrons in {orbitals} orbitals is not a sector"
            ),
        ));
    }
    let dimension = sector_dimension(orbitals, alpha, beta);
    if dimension > MAX_DETERMINANTS as u128 {
        return Err(QError::Unsupported {
            what: format!("an exact treatment of a sector of {dimension} determinants"),
            hint: Some(format!(
                "the determinant-space reference stops at {MAX_DETERMINANTS} determinants"
            )),
        });
    }
    let (mut a, mut b) = (Vec::new(), Vec::new());
    combinations(orbitals, alpha, 0, 0, 0, &mut a);
    combinations(orbitals, beta, 0, 1, 0, &mut b);
    let mut out = Vec::with_capacity(a.len() * b.len());
    for x in &a {
        for y in &b {
            out.push(x | y);
        }
    }
    out.sort_unstable();
    Ok(out)
}

/// `H|bits⟩` without the core energy, as determinants and coefficients,
/// ascending in the determinant and with repeats merged.
///
/// The caller has validated the system; the bits must lie within its
/// orbitals.
#[must_use]
pub fn apply_to_determinant(system: &System, bits: u64) -> Vec<(u64, f64)> {
    let n = system.orbitals();
    let mut out: BTreeMap<u64, f64> = BTreeMap::new();
    for q in 0..2 * n {
        let Some((after_q, sign_q)) = ladder(bits, q, false) else {
            continue;
        };
        for p in (q % 2..2 * n).step_by(2) {
            if let Some((target, sign_p)) = ladder(after_q, p, true) {
                *out.entry(target).or_insert(0.0) +=
                    sign_q * sign_p * system.one_body.get(p / 2, q / 2);
            }
        }
        // ½ (pq|rs) a†_pσ a†_rτ a_sτ a_qσ: a_q first, then a_s, a†_r, a†_p.
        for s in 0..2 * n {
            let Some((after_s, sign_s)) = ladder(after_q, s, false) else {
                continue;
            };
            for r in (s % 2..2 * n).step_by(2) {
                let Some((after_r, sign_r)) = ladder(after_s, r, true) else {
                    continue;
                };
                for p in (q % 2..2 * n).step_by(2) {
                    if let Some((target, sign_p)) = ladder(after_r, p, true) {
                        *out.entry(target).or_insert(0.0) += 0.5
                            * sign_q
                            * sign_s
                            * sign_r
                            * sign_p
                            * system.g(p / 2, q / 2, r / 2, s / 2);
                    }
                }
            }
        }
    }
    out.into_iter().collect()
}

/// The sparse Hamiltonian of one sector, rows in determinant order.
#[derive(Debug, Clone)]
pub(crate) struct Sparse {
    offsets: Vec<usize>,
    columns: Vec<usize>,
    values: Vec<f64>,
    pub(crate) diagonal: Vec<f64>,
}

impl Sparse {
    pub(crate) fn apply(&self, x: &[f64]) -> Vec<f64> {
        (0..self.diagonal.len())
            .map(|row| {
                let range = self.offsets[row]..self.offsets[row + 1];
                self.columns[range.clone()]
                    .iter()
                    .zip(&self.values[range])
                    .fold(0.0, |acc, (&c, &v)| acc + v * x[c])
            })
            .collect()
    }
}

/// Upper bound on the non-zero entries of one row: the determinant itself,
/// its single excitations and its double excitations.
pub(crate) fn row_bound(orbitals: usize, alpha: usize, beta: usize) -> u128 {
    let (va, vb) = (orbitals - alpha, orbitals - beta);
    let pairs = |k: usize| (k * k.saturating_sub(1) / 2) as u128;
    1 + (alpha * va + beta * vb) as u128
        + pairs(alpha) * pairs(va)
        + pairs(beta) * pairs(vb)
        + (alpha * va) as u128 * (beta * vb) as u128
}

/// Bytes admitted for the sparse matrix of a sector and the vectors of its
/// eigensolve: sixteen bytes an entry at the row bound, plus forty vectors.
///
/// # Errors
/// [`QError::InvalidInput`] when the count overflows.
pub fn workspace_bytes(orbitals: usize, alpha: usize, beta: usize) -> Result<u64> {
    let dimension = sector_dimension(orbitals, alpha, beta);
    let entries = dimension.saturating_mul(row_bound(orbitals, alpha, beta));
    let bytes = entries
        .saturating_mul(16)
        .saturating_add(dimension.saturating_mul(8 * 40));
    u64::try_from(bytes).map_err(|_| invalid("exact.sector", "the workspace size overflows"))
}

pub(crate) fn sparse(ctx: &Ctx, system: &System, determinants: &[u64]) -> Result<Sparse> {
    ctx.check_cancelled()?;
    let rows: Vec<Result<Vec<(usize, f64)>>> = determinants
        .par_iter()
        .map(|&bits| {
            ctx.check_cancelled()?;
            apply_to_determinant(system, bits)
                .into_iter()
                .map(|(target, value)| {
                    determinants
                        .binary_search(&target)
                        .map(|index| (index, value))
                        .map_err(|_| QError::Internal {
                            location: "qemicore_stateprep::exact".into(),
                            message: "the Hamiltonian left the particle sector".into(),
                        })
                })
                .collect()
        })
        .collect();
    let mut matrix = Sparse {
        offsets: vec![0],
        columns: Vec::new(),
        values: Vec::new(),
        diagonal: vec![0.0; determinants.len()],
    };
    for (row, entries) in rows.into_iter().enumerate() {
        for (column, value) in entries? {
            if !value.is_finite() {
                return Err(QError::Numeric {
                    operation: "qemicore_stateprep::exact".into(),
                    message: "a Hamiltonian matrix element is not finite".into(),
                });
            }
            if column == row {
                matrix.diagonal[row] = value;
            }
            matrix.columns.push(column);
            matrix.values.push(value);
        }
        matrix.offsets.push(matrix.columns.len());
    }
    Ok(matrix)
}

/// The lowest eigenpairs of a sector.
#[derive(Debug, Clone)]
pub struct Lowest {
    /// The determinants of the sector, ascending.
    pub determinants: Vec<u64>,
    /// Energies, ascending, core energy included.
    pub energies: Vec<f64>,
    /// One normalised eigenvector per energy, in `determinants` order.
    pub vectors: Vec<Vec<f64>>,
    /// Measured residual norms `‖Hx − Ex‖`.
    pub residuals: Vec<f64>,
}

/// A deterministic vector with every symmetry broken, so an iterative solve
/// started from it cannot be confined to one irreducible representation.
fn scrambled(dim: usize, salt: u64) -> Vec<f64> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64 ^ salt;
    (0..dim)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        })
        .collect()
}

fn dense_lowest(ctx: &Ctx, matrix: &Sparse, roots: usize) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let dim = matrix.diagonal.len();
    let mut dense = Matrix::zeros(dim, dim);
    for row in 0..dim {
        for index in matrix.offsets[row]..matrix.offsets[row + 1] {
            let column = matrix.columns[index];
            // Both triangles are averaged: the two are equal to rounding for a
            // validated system, and the eigensolver wants them equal exactly.
            let value = 0.5 * matrix.values[index];
            dense.set(row, column, dense.get(row, column) + value);
            dense.set(column, row, dense.get(column, row) + value);
        }
    }
    let (values, vectors) = linalg::eigh(ctx, &dense)?;
    let k = roots.min(dim);
    let columns = (0..k)
        .map(|root| (0..dim).map(|i| vectors.get(i, root)).collect())
        .collect();
    Ok((values[..k].to_vec(), columns))
}

/// The lowest `roots` eigenpairs of the system's Hamiltonian in its sector.
///
/// Sectors up to [`DENSE_DIMENSION`] are diagonalised densely. Larger ones
/// are solved by Davidson's method from a start with every symmetry broken,
/// to a residual of [`RESIDUAL_TOLERANCE`]; a solve that does not reach it is
/// an error and never a looser answer. A degenerate level is returned as
/// some orthonormal basis of itself.
///
/// # Errors
/// As [`System::validate`] and [`sector_determinants`];
/// [`QError::InvalidInput`] for zero roots; [`QError::Numeric`] when the
/// iterative solve does not converge; [`QError::MemoryExceeded`];
/// [`QError::Cancelled`].
pub fn lowest(ctx: &Ctx, system: &System, roots: usize) -> Result<Lowest> {
    system.validate(ctx)?;
    if roots == 0 {
        return Err(invalid(
            "exact.roots",
            "at least one root must be asked for",
        ));
    }
    let n = system.orbitals();
    let determinants = sector_determinants(n, system.alpha, system.beta)?;
    let _memory = Reservation::new(ctx, workspace_bytes(n, system.alpha, system.beta)?)?;
    let matrix = sparse(ctx, system, &determinants)?;
    let dim = determinants.len();
    let (values, vectors) = if dim <= DENSE_DIMENSION {
        dense_lowest(ctx, &matrix, roots)?
    } else {
        let options = DavidsonOptions {
            roots,
            tolerance: RESIDUAL_TOLERANCE,
            max_applications: MAX_APPLICATIONS,
            max_subspace: 24 * roots,
        };
        let guesses = (0..roots).map(|r| scrambled(dim, r as u64)).collect();
        let mut apply = |x: &[f64]| -> Result<Vec<f64>> { Ok(matrix.apply(x)) };
        let found = davidson(ctx, &matrix.diagonal, guesses, &options, &mut apply)?;
        if !found.converged {
            return Err(QError::Numeric {
                operation: "qemicore_stateprep::exact::lowest".into(),
                message: format!(
                    "the eigensolve stopped after {} applications with residuals {:?}",
                    found.applications, found.residuals
                ),
            });
        }
        (found.values, found.vectors)
    };
    let residuals = values
        .iter()
        .zip(&vectors)
        .map(|(value, x)| {
            let hx = matrix.apply(x);
            let r: Vec<f64> = hx.iter().zip(x).map(|(a, b)| a - value * b).collect();
            dot(&r, &r).sqrt()
        })
        .collect();
    Ok(Lowest {
        determinants,
        energies: values.iter().map(|e| e + system.core_energy).collect(),
        vectors,
        residuals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ladder_signs_count_the_occupied_modes_below() {
        assert_eq!(ladder(0b0101, 1, true), Some((0b0111, -1.0)));
        assert_eq!(ladder(0b0101, 2, false), Some((0b0001, -1.0)));
        assert_eq!(ladder(0b0101, 0, true), None);
        assert_eq!(ladder(0b0101, 3, true), Some((0b1101, 1.0)));
    }

    #[test]
    fn sectors_are_enumerated_ascending_with_the_binomial_count() {
        let dets = sector_determinants(4, 2, 1).unwrap();
        assert_eq!(dets.len() as u128, sector_dimension(4, 2, 1));
        assert_eq!(dets.len(), 24);
        assert!(dets.windows(2).all(|w| w[0] < w[1]));
        for d in &dets {
            assert_eq!((d & 0x55).count_ones(), 2);
            assert_eq!((d & 0xAA).count_ones(), 1);
        }
        assert!(sector_determinants(3, 4, 0).is_err());
        assert!(matches!(
            sector_determinants(16, 8, 8),
            Err(QError::Unsupported { .. })
        ));
    }
}
