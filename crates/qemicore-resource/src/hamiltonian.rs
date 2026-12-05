//! The second-quantized Hamiltonian's coefficient one-norm, `λ`.
//!
//! Every qubitization-based resource estimate for chemistry is dominated by one
//! number, and it is this one. A block encoding of
//!
//! ```text
//! H = Σ_pq h_pq a†_p a_q + ½ Σ_pqrs (pq|rs) a†_p a†_r a_s a_q
//! ```
//!
//! encodes `H/λ`, so the walk operator's spectrum is compressed by `λ` and
//! phase estimation needs proportionally more of it. The T-count of a real
//! algorithm is `λ`, times a factor that depends on which block-encoding scheme
//! is used — and `λ` is the part that depends on the *chemistry*.
//!
//! # This is a definition, not a fitted formula
//!
//! That distinction is why this module came first and the block-encoding
//! costs ([`crate::encoding`]) came only once they could be transcribed rather
//! than recalled. `λ` is the one-norm of the Hamiltonian's coefficients: a sum of absolute
//! values, computable exactly from integrals this workspace already produces,
//! with nothing to transcribe and nothing to get subtly wrong beyond the
//! bookkeeping. It can be checked by hand on a two-orbital system, and it is.
//!
//! # The spin convention, which is where the factors of two live
//!
//! The integrals arrive over **spatial** orbitals; the Hamiltonian acts on
//! **spin** orbitals. Each spatial index `p` becomes two spin orbitals, and the
//! sums above run over all of them. For a spin-independent Hamiltonian that
//! makes the one-body one-norm `2 Σ_pq |h_pq|` — each spatial term appears once
//! per spin — and the two-body one `½ Σ_pqrs |(pq|rs)| · 4`, since each of the
//! two electron indices carries a spin sum.
//!
//! Getting that wrong is a factor of two or four in every downstream estimate,
//! and it would look entirely plausible. [`lambda`] therefore reports the two
//! contributions separately so they can be checked apart, and the tests pin a
//! hand-computed case.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg::eigh;
use qemicore_tensor::workspace::Reservation;
use rayon::prelude::*;

use crate::encoding::DoubleFactorized;

pub mod sector;

/// Maximum spatial-orbital count for the dense sector reference solver.
/// At six orbitals the largest alpha/beta sector contains 400 determinants.
pub const MAX_SPECTRAL_EXACT_ORBITALS: usize = 6;

/// Ground state of one alpha/beta sector of a spectral Hamiltonian.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralGroundState {
    /// Total energy in Hartree, including nuclear and electronic core constants.
    pub energy: f64,
    /// Alpha electrons in the solved space, excluding already-folded core pairs.
    pub alpha_electrons: usize,
    /// Beta electrons in the solved space, excluding already-folded core pairs.
    pub beta_electrons: usize,
    /// Ascending occupation bit strings: bit `2p` is alpha, bit `2p+1` beta.
    pub determinants: Vec<u64>,
    /// Normalized, native phase-fixed coefficients in determinant order.
    /// No vector over the full Fock space is allocated.
    pub coefficients: Vec<f64>,
    /// Measured `||H c − E c||₂` in Hartree, not a certified rounding-error bound.
    /// Evaluated with the electronic matrix/energy; scalar offsets cancel
    /// analytically, avoiding subtraction of large rounded total energies.
    pub residual_norm_ha: f64,
}

/// Borrowed spin-free Hamiltonian with spectral two-electron factors.
///
/// Inputs use one common **orthonormal spatial-orbital basis**. `one_body`
/// is the normal-ordered `h`, including any folded core mean field, not the
/// encoding's corrected `T′`. Nuclear repulsion and electronic frozen-core
/// energy are separate additive constants in Hartree. The caller establishes
/// these conventions; this view has no overlap matrix or core selection to
/// infer them from. It never refolds a core or changes a supplied operator.
///
/// Borrowing avoids duplicate factor/one-body storage and retains the factors'
/// memory reservation. This is an explicit Rust API, not an SCF dispatcher.
#[derive(Debug, Clone, Copy)]
pub struct SpectralHamiltonian<'a> {
    one_body: &'a Matrix<f64>,
    two_body: &'a DoubleFactorized<'a>,
    nuclear_repulsion: f64,
    core_energy: f64,
}

impl<'a> SpectralHamiltonian<'a> {
    /// Diagonalize one fixed alpha/beta electron sector natively.
    ///
    /// Uses `H = h + ½ Σ_l (A_l² − one_body(W_l²))`, where
    /// `A_l = Σ_pqσ W_l[p,q] a†_pσ a_qσ`. This identity follows by
    /// anticommuting the middle annihilation/creation pair in `A_l²`.
    /// Each one-body operator is assembled directly in the selected sector;
    /// no `n⁴` integral tensor, Pauli expansion or full-Fock matrix is formed.
    /// Nuclear and already-folded electronic-core constants are added once.
    ///
    /// This bounded reference supports at most [`MAX_SPECTRAL_EXACT_ORBITALS`]
    /// spatial orbitals (sector dimension at most 400). Dense diagonalization
    /// costs `O(D³)` and factor assembly `O(L D³ + L n³)` with `O(D²+n²)`
    /// workspace, where D is the selected sector dimension. Workspace and
    /// returned small vectors are admitted before allocation. Inputs retain
    /// their existing reservations; solver scratch releases on return/error.
    ///
    /// It solves the supplied truncated Hamiltonian, not an untruncated or
    /// physical-accuracy-certified one. There is no SCF solve or automatic
    /// workflow dispatch, and no bound on factorization error is inferred
    /// from the measured eigensolver residual.
    ///
    /// # Errors
    /// Refuses occupation counts above the spatial dimension, oversized
    /// references, nonfinite arithmetic and eigensolver failures; propagates
    /// memory and cancellation errors.
    pub fn ground_state_sector(
        &self,
        ctx: &Ctx,
        alpha_electrons: usize,
        beta_electrons: usize,
    ) -> Result<SpectralGroundState> {
        ctx.check_cancelled()?;
        let n = self.two_body.orbitals();
        if alpha_electrons > n || beta_electrons > n {
            return Err(spectral_input(
                "alpha and beta counts must each be at most the spatial-orbital count",
            ));
        }
        if n > MAX_SPECTRAL_EXACT_ORBITALS {
            return Err(QError::Unsupported {
                what: format!("spectral exact diagonalization over {n} spatial orbitals"),
                hint: Some(format!(
                    "the dense sector reference supports at most {MAX_SPECTRAL_EXACT_ORBITALS} spatial orbitals"
                )),
            });
        }
        let full_dimension = 1_u64 << (2 * n);
        let alpha_mask = (full_dimension - 1) / 3;
        let belongs = |bits: &u64| {
            (bits & alpha_mask).count_ones() as usize == alpha_electrons
                && (bits & (alpha_mask << 1)).count_ones() as usize == beta_electrons
        };
        let dimension = (0..full_dimension).filter(belongs).count();
        // H, a factor's sector matrix, eigensolver copies/sort workspace and
        // returned vectors. Conservative, independent of available memory.
        let bytes = (8 * dimension * dimension + 8 * n * n + 8 * dimension) as u64 * 8;
        ctx.memory().check(bytes)?;
        let _workspace = Reservation::new(ctx, bytes)?;
        let determinants: Vec<_> = (0..full_dimension).filter(belongs).collect();
        let mut matrix = Matrix::zeros(dimension, dimension);
        add_sector_one_body(ctx, &mut matrix, self.one_body, &determinants, 1.0)?;
        for index in 0..self.two_body.rotations().len() {
            ctx.check_cancelled()?;
            if self.two_body.summary().eigenvalues[index].is_empty() {
                continue;
            }
            let w = self.two_body.reconstruct_factor(ctx, index)?;
            let square = w.matmul(&w)?;
            add_sector_one_body(ctx, &mut matrix, &square, &determinants, -0.5)?;
            let mut operator = Matrix::zeros(dimension, dimension);
            add_sector_one_body(ctx, &mut operator, &w, &determinants, 1.0)?;
            for row in 0..dimension {
                ctx.check_cancelled()?;
                for col in 0..dimension {
                    let product: f64 = (0..dimension)
                        .map(|k| operator.get(row, k) * operator.get(k, col))
                        .sum();
                    matrix.set(row, col, matrix.get(row, col) + 0.5 * product);
                }
            }
        }
        // Keep the scalar outside diagonalization: adding a large constant
        // before solving can obscure small excitation gaps through rounding.
        if !matrix.all_finite() {
            return Err(sector_numeric("nonfinite sector Hamiltonian"));
        }
        let (energies, vectors) = eigh(ctx, &matrix)?;
        let coefficients: Vec<_> = (0..dimension).map(|row| vectors.get(row, 0)).collect();
        let electronic = energies[0];
        let energy = electronic + (self.nuclear_repulsion + self.core_energy);
        let mut residual_norm_ha = 0.0_f64;
        for row in 0..dimension {
            ctx.check_cancelled()?;
            let hc: f64 = coefficients
                .iter()
                .enumerate()
                .map(|(col, c)| matrix.get(row, col) * c)
                .sum();
            residual_norm_ha = residual_norm_ha.hypot(hc - electronic * coefficients[row]);
        }
        if !energy.is_finite()
            || !residual_norm_ha.is_finite()
            || coefficients.iter().any(|v| !v.is_finite())
        {
            return Err(sector_numeric("nonfinite sector eigenpair"));
        }
        Ok(SpectralGroundState {
            energy,
            alpha_electrons,
            beta_electrons,
            determinants,
            coefficients,
            residual_norm_ha,
        })
    }

    /// Bind existing operators and energy constants without allocating arrays.
    ///
    /// # Errors
    /// Refuses nonfinite/asymmetric or mismatched one-body matrices and
    /// nonfinite constants (including their sum); propagates cancellation.
    pub fn new(
        ctx: &Ctx,
        one_body: &'a Matrix<f64>,
        two_body: &'a DoubleFactorized<'a>,
        nuclear_repulsion: f64,
        core_energy: f64,
    ) -> Result<Self> {
        ctx.check_cancelled()?;
        let n = two_body.orbitals();
        if one_body.rows() != n
            || one_body.cols() != n
            || !one_body.all_finite()
            || !one_body.is_symmetric(1e-9)
            || !nuclear_repulsion.is_finite()
            || !core_energy.is_finite()
            || !(nuclear_repulsion + core_energy).is_finite()
        {
            return Err(spectral_input(
                "expected a finite symmetric one-body operator matching the factors and finite energy constants",
            ));
        }
        Ok(Self {
            one_body,
            two_body,
            nuclear_repulsion,
            core_energy,
        })
    }

    /// Normal-ordered one-body operator, including any already-folded core.
    #[must_use]
    pub fn one_body(&self) -> &Matrix<f64> {
        self.one_body
    }

    /// Retained two-electron factors in the same orbital basis.
    #[must_use]
    pub fn two_body(&self) -> &DoubleFactorized<'a> {
        self.two_body
    }

    /// Nuclear repulsion in Hartree, kept apart from electronic core energy.
    #[must_use]
    pub fn nuclear_repulsion(&self) -> f64 {
        self.nuclear_repulsion
    }

    /// Electronic frozen-core constant in Hartree, excluding nuclear repulsion.
    #[must_use]
    pub fn core_energy(&self) -> f64 {
        self.core_energy
    }

    /// Evaluate the restricted mean-field energy functional for a spin-summed
    /// symmetric density, `E = E_nuc + E_core + tr(P h) + tr(P (J − K/2))/2`.
    ///
    /// No SCF solve or density normalization is performed. This agrees with a
    /// closed-shell determinant energy for `P = 2 C_occ C_occᵀ`; arbitrary
    /// finite symmetric matrices are accepted as functional evaluations, not
    /// certified physical densities. Contraction uses `O(n²)` workspace.
    ///
    /// # Errors
    /// Refuses asymmetric/invalid densities and nonfinite energies; propagates
    /// factor-contraction memory, numeric and cancellation errors.
    pub fn mean_field_energy(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<f64> {
        ctx.check_cancelled()?;
        let n = self.two_body.orbitals();
        if density.rows() != n
            || density.cols() != n
            || !density.all_finite()
            || !density.is_symmetric(1e-9)
        {
            return Err(spectral_input(
                "expected a finite symmetric spin-summed density matching the orbital count",
            ));
        }
        let (j, k) = self.two_body.coulomb_exchange(ctx, density)?;
        let mut energy = self.nuclear_repulsion + self.core_energy;
        for p in 0..n {
            ctx.check_cancelled()?;
            for q in 0..n {
                energy += density.get(q, p)
                    * (self.one_body.get(p, q) + 0.5 * (j.get(p, q) - 0.5 * k.get(p, q)));
            }
        }
        if !energy.is_finite() {
            return Err(QError::Numeric {
                operation: "spectral mean-field energy".into(),
                message: "nonfinite energy".into(),
            });
        }
        Ok(energy)
    }
}

fn spectral_input(message: &str) -> QError {
    QError::InvalidInput {
        field: "hamiltonian.spectral".into(),
        message: message.into(),
    }
}

fn sector_numeric(message: &str) -> QError {
    QError::Numeric {
        operation: "spectral sector diagonalization".into(),
        message: message.into(),
    }
}

/// Add Σ_pqσ t_pq a†_pσ a_qσ in a fixed occupation sector. Removing q
/// precedes inserting p; each sign counts occupied bits below that operation.
fn add_sector_one_body(
    ctx: &Ctx,
    out: &mut Matrix<f64>,
    one: &Matrix<f64>,
    members: &[u64],
    scale: f64,
) -> Result<()> {
    for (col, &bits) in members.iter().enumerate() {
        ctx.check_cancelled()?;
        for spin in 0..2 {
            for q in 0..one.rows() {
                let q_bit = 1_u64 << (2 * q + spin);
                if bits & q_bit == 0 {
                    continue;
                }
                let removed = bits ^ q_bit;
                let q_parity = (bits & (q_bit - 1)).count_ones();
                for p in 0..one.rows() {
                    let p_bit = 1_u64 << (2 * p + spin);
                    if removed & p_bit != 0 {
                        continue;
                    }
                    let row = members.binary_search(&(removed | p_bit)).map_err(|_| {
                        sector_numeric("one-body operation left its electron sector")
                    })?;
                    let parity = q_parity + (removed & (p_bit - 1)).count_ones();
                    let sign = if parity.is_multiple_of(2) { 1.0 } else { -1.0 };
                    out.set(row, col, out.get(row, col) + scale * sign * one.get(p, q));
                }
            }
        }
    }
    Ok(())
}

/// The one-norm of a second-quantized Hamiltonian's coefficients.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lambda {
    /// One-body contribution, `2 Σ_pq |h_pq|`.
    pub one_body: f64,
    /// Two-body contribution, `2 Σ_pqrs |(pq|rs)|`.
    pub two_body: f64,
    /// Spatial orbitals the Hamiltonian was built over.
    pub orbitals: usize,
}

impl Lambda {
    /// The total, which is what a query count scales with.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.one_body + self.two_body
    }

    /// Spin orbitals: two per spatial orbital.
    #[must_use]
    pub fn spin_orbitals(&self) -> usize {
        2 * self.orbitals
    }
}

/// Compute `λ` from molecular-orbital integrals.
///
/// `one_body` is `h_pq` over spatial orbitals and `two_body` is `(pq|rs)` in
/// chemists' notation, flat and `n⁴`.
///
/// # Errors
/// Returns [`QError::Numeric`] if the two arrays disagree about the orbital
/// count, or if either holds a non-finite value — a `λ` built from a NaN would
/// propagate into a resource estimate as a plausible-looking number.
pub fn lambda(one_body: &Matrix<f64>, two_body: &[f64]) -> Result<Lambda> {
    let n = one_body.rows();
    if one_body.cols() != n {
        return Err(QError::Numeric {
            operation: "lambda".into(),
            message: format!(
                "the one-body matrix is {}x{}, not square",
                one_body.rows(),
                one_body.cols()
            ),
        });
    }
    if two_body.len() != n.pow(4) {
        return Err(QError::Numeric {
            operation: "lambda".into(),
            message: format!(
                "{} two-body integrals for {n} orbitals; expected {}",
                two_body.len(),
                n.pow(4)
            ),
        });
    }

    // Summed in index order, so the result is a function of the inputs alone.
    let mut one = 0.0;
    for p in 0..n {
        for q in 0..n {
            let value = one_body.get(p, q);
            if !value.is_finite() {
                return Err(non_finite("one-body", p, q));
            }
            one += value.abs();
        }
    }
    let mut two = 0.0;
    for (index, value) in two_body.iter().enumerate() {
        if !value.is_finite() {
            return Err(non_finite("two-body", index / n.pow(3), index % n));
        }
        two += value.abs();
    }

    Ok(Lambda {
        // Two spin orbitals per spatial one, and the Hamiltonian is spin-free:
        // each spatial coefficient appears once per spin in the one-body term,
        // and the ½ in front of the two-body sum cancels against the four spin
        // combinations of two electron indices, leaving a factor of two.
        one_body: 2.0 * one,
        two_body: 2.0 * two,
        orbitals: n,
    })
}

/// Compute `λ` from a factorized two-electron operator, `(pq|rs) = Σ_P
/// W^P_pq W^P_rs`, without forming the `n⁴` array.
///
/// The one-norm is over the *reconstructed* integrals, element by element,
/// the rows of the supermatrix formed from the vectors a wave of
/// [`LAMBDA_WAVE_ROWS`] at a time and summed before the next — `O(n⁴ L)` time
/// and a wave of rows of working memory. Every element is the sum over the
/// vectors in their order and the norm is summed in index order, so the
/// result is a function of the inputs alone — the same bits at every thread
/// count and wave size, and the bits of the one-row sweep this replaced
/// (2026-12-03) — and equal to [`lambda`] on the reconstructed array to
/// rounding.
///
/// The rows of a wave are formed in blocks of [`LAMBDA_BLOCK_ROWS`], each
/// block on its own thread and a tile of [`LAMBDA_TILE`] elements at a time,
/// so that a tile of every vector is read once for the whole block: the
/// one-row sweep read every vector whole for every row, serially, and took
/// hours for the 260 orbitals of caffeine in def2-SVP.
///
/// # Errors
/// Returns [`QError::Numeric`] if a vector's shape disagrees with the
/// one-body matrix, or if anything is non-finite.
pub fn lambda_from_vectors(one_body: &Matrix<f64>, vectors: &[Matrix<f64>]) -> Result<Lambda> {
    streamed_lambda(one_body, vectors, LAMBDA_WAVE_ROWS, || Ok(()))
}

/// Most rows of the supermatrix one wave of the coefficient norm holds.
pub const LAMBDA_WAVE_ROWS: usize = 128;

/// Rows of the supermatrix one thread forms together.
pub const LAMBDA_BLOCK_ROWS: usize = 8;

/// Elements of a row formed before the next vector is read.
pub const LAMBDA_TILE: usize = 512;

/// Bytes of `rows` rows of the supermatrix of `n` orbitals, rounded up to a
/// mebibyte and never under one; `None` on overflow.
fn lambda_rows_bytes(n: usize, rows: usize) -> Option<u64> {
    n.checked_mul(n)
        .and_then(|v| v.checked_mul(rows))
        .and_then(|v| v.checked_mul(8))
        .filter(|&v| isize::try_from(v).is_ok())
        .and_then(|v| u64::try_from(v).ok())
        .and_then(|v| v.checked_add((1 << 20) - 1))
        .map(|v| ((v >> 20) << 20).max(1 << 20))
        .filter(|&v| isize::try_from(v).is_ok())
}

/// Budgeted, cooperatively cancellable coefficient norm of retained factors.
/// Uses exactly the legacy [`lambda_from_vectors`] arithmetic and order, with
/// cancellation checks between waves and tiles. One n-by-n coefficient row
/// is what it needs; it takes a wave of up to [`LAMBDA_WAVE_ROWS`] of them
/// when the budget has the room, halving the wave until it fits, and the
/// result is the same bits whatever it was given. Caller-owned operators and
/// factors remain additional.
/// # Errors
/// Refuses exhausted memory, cancellation, checked-size overflow, malformed
/// matrices and nonfinite coefficients or accumulated norms.
pub fn lambda_from_vectors_with_ctx(
    ctx: &qemicore_common::ctx::Ctx,
    one_body: &Matrix<f64>,
    vectors: &[Matrix<f64>],
) -> Result<Lambda> {
    ctx.check_cancelled()?;
    let n = one_body.rows();
    let bytes = lambda_rows_bytes(n, 1).ok_or_else(|| QError::Numeric {
        operation: "lambda workspace".into(),
        message: "checked row workspace size overflow".into(),
    })?;
    ctx.memory().check(bytes)?;
    // The widest wave the budget holds, down to the one row it must.
    let mut rows = LAMBDA_WAVE_ROWS.min(n.saturating_mul(n)).max(1);
    let _scratch = loop {
        if rows == 1 {
            break Reservation::new(ctx, bytes)?;
        }
        if let Some(Ok(held)) = lambda_rows_bytes(n, rows).map(|wave| Reservation::new(ctx, wave)) {
            break held;
        }
        rows /= 2;
    };
    let result = streamed_lambda(one_body, vectors, rows, || ctx.check_cancelled())?;
    ctx.check_cancelled()?;
    if !result.total().is_finite() {
        return Err(non_finite("accumulated norm", 0, 0));
    }
    Ok(result)
}

fn streamed_lambda(
    one_body: &Matrix<f64>,
    vectors: &[Matrix<f64>],
    wave_rows: usize,
    check: impl Fn() -> Result<()> + Sync,
) -> Result<Lambda> {
    check()?;
    let n = one_body.rows();
    if one_body.cols() != n {
        return Err(QError::Numeric {
            operation: "lambda".into(),
            message: format!(
                "the one-body matrix is {}x{}, not square",
                one_body.rows(),
                one_body.cols()
            ),
        });
    }
    for (index, vector) in vectors.iter().enumerate() {
        check()?;
        if vector.rows() != n || vector.cols() != n {
            return Err(QError::Numeric {
                operation: "lambda".into(),
                message: format!(
                    "factorization vector {index} is {}x{}; the one-body matrix is {n}x{n}",
                    vector.rows(),
                    vector.cols()
                ),
            });
        }
    }
    let mut one = 0.0;
    for p in 0..n {
        check()?;
        for q in 0..n {
            let value = one_body.get(p, q);
            if !value.is_finite() {
                return Err(non_finite("one-body", p, q));
            }
            one += value.abs();
        }
    }
    // A wave of rows of the supermatrix at a time: (pq|·) = Σ_P W^P_pq W^P,
    // every row held in the storage order of a vector (slot r + s·n) so that
    // a tile of it is one contiguous stretch of each. An element takes its
    // terms in the order of the vectors whichever block and tile forms it.
    let mut two = 0.0;
    let size = n * n;
    let wave_rows = wave_rows.clamp(1, size.max(1));
    let mut wave = vec![0.0; if size == 0 { 0 } else { wave_rows * size }];
    let mut first = 0;
    while first < size {
        check()?;
        let rows = wave_rows.min(size - first);
        let held = &mut wave[..rows * size];
        held.fill(0.0);
        held.par_chunks_mut(LAMBDA_BLOCK_ROWS * size)
            .enumerate()
            .try_for_each(|(block, block_rows)| -> Result<()> {
                let start = first + block * LAMBDA_BLOCK_ROWS;
                for tile in (0..size).step_by(LAMBDA_TILE) {
                    check()?;
                    let end = (tile + LAMBDA_TILE).min(size);
                    for vector in vectors {
                        let data = vector.as_slice();
                        let stretch = &data[tile..end];
                        for (offset, row) in block_rows.chunks_exact_mut(size).enumerate() {
                            // Row p·n + q of the supermatrix.
                            let pq = start + offset;
                            let w_pq = data[pq / n + (pq % n) * n];
                            if w_pq == 0.0 {
                                continue;
                            }
                            for (slot, w_rs) in row[tile..end].iter_mut().zip(stretch) {
                                *slot += w_pq * w_rs;
                            }
                        }
                    }
                }
                Ok(())
            })?;
        // The norm, a row at a time and slot r·n + s after slot r·n + s − 1:
        // the order of the one-row sweep, whatever the wave.
        for (offset, row) in held.chunks_exact(size).enumerate() {
            for r in 0..n {
                for s in 0..n {
                    let value = row[r + s * n];
                    if !value.is_finite() {
                        return Err(non_finite("two-body", first + offset, r * n + s));
                    }
                    two += value.abs();
                }
            }
        }
        first += rows;
    }
    Ok(Lambda {
        one_body: 2.0 * one,
        two_body: 2.0 * two,
        orbitals: n,
    })
}

fn non_finite(which: &str, p: usize, q: usize) -> QError {
    QError::Numeric {
        operation: "lambda".into(),
        message: format!(
            "the {which} integrals hold a non-finite value near ({p}, {q}); a \
             one-norm built from it would reach a resource estimate looking \
             like an ordinary number"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admitted_streaming_preserves_bits_and_releases_its_row() {
        use qemicore_common::ctx::Ctx;
        let (h, factors) = spectral_fixture();
        let legacy = lambda_from_vectors(&h, &factors).unwrap();
        let ctx = Ctx::new().with_memory_limit(1 << 20);
        let checked = lambda_from_vectors_with_ctx(&ctx, &h, &factors).unwrap();
        assert_eq!(checked.orbitals, legacy.orbitals);
        assert_eq!(checked.one_body.to_bits(), legacy.one_body.to_bits());
        assert_eq!(checked.two_body.to_bits(), legacy.two_body.to_bits());
        assert_eq!(ctx.memory().used(), 0);
        let short = Ctx::new().with_memory_limit((1 << 20) - 1);
        assert_eq!(
            lambda_from_vectors_with_ctx(&short, &h, &factors)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(short.memory().used(), 0);
        let held = qemicore_tensor::workspace::Reservation::new(&ctx, 1 << 20).unwrap();
        assert_eq!(
            lambda_from_vectors_with_ctx(&ctx, &h, &factors)
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(ctx.memory().used(), 1 << 20);
        drop(held);
        ctx.cancel_token().cancel();
        assert_eq!(
            lambda_from_vectors_with_ctx(&ctx, &h, &factors)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    #[test]
    fn streaming_checks_cancellation_inside_contractions_and_norm_overflow() {
        use qemicore_common::ctx::Ctx;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (h, factors) = spectral_fixture();
        let ctx = Ctx::new();
        let calls = AtomicUsize::new(0);
        let result = streamed_lambda(&h, &factors, LAMBDA_WAVE_ROWS, || {
            // Initial, factor-shape and one-body row checks precede the first
            // wave of two-electron rows, which checks once itself. Cancel on
            // the first tile of that wave's one block.
            if calls.fetch_add(1, Ordering::SeqCst) + 1 == 7 {
                ctx.cancel_token().cancel();
            }
            ctx.check_cancelled()
        });
        assert_eq!(result.unwrap_err().code(), "CANCELLED");
        assert_eq!(calls.load(Ordering::SeqCst), 7);
        let ctx = Ctx::new();
        let huge = Matrix::from_col_major(2, 2, vec![f64::MAX; 4]).unwrap();
        assert_eq!(
            lambda_from_vectors_with_ctx(&ctx, &huge, &[])
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), 0);
        assert_eq!(
            lambda_from_vectors_with_ctx(&ctx, &h, &[Matrix::identity(3)])
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), 0);
        let impossible = Matrix::from_col_major(usize::MAX, 0, Vec::new()).unwrap();
        assert_eq!(
            lambda_from_vectors_with_ctx(&ctx, &impossible, &[])
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), 0);
    }

    /// The sweep [`streamed_lambda`] replaced: one row at a time, every
    /// vector read whole for it, serially.
    fn one_row_sweep(one_body: &Matrix<f64>, vectors: &[Matrix<f64>]) -> Lambda {
        let n = one_body.rows();
        let one: f64 = (0..n)
            .flat_map(|p| (0..n).map(move |q| (p, q)))
            .fold(0.0, |acc, (p, q)| acc + one_body.get(p, q).abs());
        let mut two = 0.0;
        let mut row = vec![0.0; n * n];
        for p in 0..n {
            for q in 0..n {
                row.fill(0.0);
                for vector in vectors {
                    let w_pq = vector.get(p, q);
                    if w_pq == 0.0 {
                        continue;
                    }
                    let data = vector.as_slice();
                    for (r, slots) in row.chunks_exact_mut(n).enumerate() {
                        for (s, slot) in slots.iter_mut().enumerate() {
                            *slot += w_pq * data[r + s * n];
                        }
                    }
                }
                for value in &row {
                    two += value.abs();
                }
            }
        }
        Lambda {
            one_body: 2.0 * one,
            two_body: 2.0 * two,
            orbitals: n,
        }
    }

    #[test]
    fn the_waves_are_the_one_row_sweep_to_the_bit_at_any_width_and_thread_count() {
        use qemicore_common::ctx::Ctx;
        // 25 orbitals: 625 rows of 625 elements, so several waves, a last
        // wave that is short, a last block that is short and a second tile.
        // Vectors that are not symmetric, with exact zeros among them.
        let n = 25;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let matrix = |next: &mut dyn FnMut() -> f64| {
            let values = (0..n * n)
                .map(|k| if k % 7 == 3 { 0.0 } else { next() })
                .collect();
            Matrix::from_col_major(n, n, values).unwrap()
        };
        let h = matrix(&mut next);
        let vectors: Vec<_> = (0..9).map(|_| matrix(&mut next)).collect();
        let reference = one_row_sweep(&h, &vectors);
        assert!(reference.two_body > 0.0);
        let same = |found: &Lambda| {
            assert_eq!(found.one_body.to_bits(), reference.one_body.to_bits());
            assert_eq!(found.two_body.to_bits(), reference.two_body.to_bits());
        };
        same(&lambda_from_vectors(&h, &vectors).unwrap());
        for rows in [1, 3, LAMBDA_BLOCK_ROWS, 100, 10_000] {
            same(&streamed_lambda(&h, &vectors, rows, || Ok(())).unwrap());
        }
        for threads in [1, 2, 5] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            same(&pool.install(|| lambda_from_vectors(&h, &vectors)).unwrap());
        }
        // Under a ceiling with room for one row and not for a wave, the
        // same bits from the narrower wave.
        let one_row = lambda_rows_bytes(n, 1).unwrap();
        let tight = Ctx::new().with_memory_limit(one_row);
        same(&lambda_from_vectors_with_ctx(&tight, &h, &vectors).unwrap());
        assert_eq!(tight.memory().used(), 0);
        let roomy = Ctx::new();
        same(&lambda_from_vectors_with_ctx(&roomy, &h, &vectors).unwrap());
        assert_eq!(roomy.memory().used(), 0);
    }

    fn spectral_fixture() -> (Matrix<f64>, Vec<Matrix<f64>>) {
        (
            Matrix::from_col_major(2, 2, vec![-1.3, 0.15, 0.15, -0.2]).unwrap(),
            vec![
                Matrix::from_col_major(2, 2, vec![0.45, 0.2, 0.2, -0.05]).unwrap(),
                Matrix::from_col_major(2, 2, vec![0.1, 0.0, 0.0, 0.01]).unwrap(),
            ],
        )
    }

    fn reconstruct_two(vectors: &[Matrix<f64>]) -> Vec<f64> {
        (0..16)
            .map(|i| {
                vectors
                    .iter()
                    .map(|w| w.get(i / 8, i / 4 % 2) * w.get(i / 2 % 2, i % 2))
                    .sum()
            })
            .collect()
    }

    #[test]
    fn spectral_sector_matches_every_native_two_orbital_sector() {
        use qemicore_ops::jordan_wigner;
        let ctx = Ctx::new();
        let (h, vectors) = spectral_fixture();
        for threshold in [0.0, 0.08, 1.0] {
            let factors = DoubleFactorized::from_vectors(&ctx, &vectors, threshold).unwrap();
            let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.7, -1.2).unwrap();
            let rebuilt: Vec<_> = (0..vectors.len())
                .map(|i| factors.reconstruct_factor(&ctx, i).unwrap())
                .collect();
            let full = jordan_wigner::hamiltonian(&h, &reconstruct_two(&rebuilt))
                .unwrap()
                .to_matrix()
                .unwrap();
            for alpha in 0..=2 {
                for beta in 0..=2 {
                    let got = view.ground_state_sector(&ctx, alpha, beta).unwrap();
                    assert_eq!(got.alpha_electrons, alpha);
                    assert_eq!(got.beta_electrons, beta);
                    let members: Vec<u64> = (0..16_u64)
                        .filter(|bits| {
                            (bits & 0b0101).count_ones() as usize == alpha
                                && (bits & 0b1010).count_ones() as usize == beta
                        })
                        .collect();
                    assert_eq!(got.determinants, members);
                    let d = members.len();
                    let mut reference = Matrix::zeros(d, d);
                    for (row, &bra) in members.iter().enumerate() {
                        for (col, &ket) in members.iter().enumerate() {
                            reference.set(
                                row,
                                col,
                                full.get(
                                    usize::try_from(bra).unwrap(),
                                    usize::try_from(ket).unwrap(),
                                ),
                            );
                        }
                    }
                    let (energies, _) = eigh(&ctx, &reference).unwrap();
                    assert!((got.energy - (energies[0] - 0.5)).abs() < 1e-12);
                    assert!(got.residual_norm_ha < 1e-12);
                    let norm: f64 = got.coefficients.iter().map(|c| c * c).sum();
                    assert!((norm - 1.0).abs() < 1e-13);
                    // Check the returned state against the independent matrix,
                    // not just the direct solver's own residual calculation.
                    for row in 0..d {
                        let hc: f64 = (0..d)
                            .map(|col| reference.get(row, col) * got.coefficients[col])
                            .sum();
                        assert!((hc - energies[0] * got.coefficients[row]).abs() < 1e-12);
                    }
                    assert_eq!(got, view.ground_state_sector(&ctx, alpha, beta).unwrap());
                }
            }
        }
    }

    #[test]
    fn spectral_sector_limits_constants_and_correlation() {
        let ctx = Ctx::new();
        let (h, vectors) = spectral_fixture();
        let mut pair_energies = Vec::new();
        for threshold in [0.0, 0.08, 1.0] {
            let factors = DoubleFactorized::from_vectors(&ctx, &vectors, threshold).unwrap();
            let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.7, -1.2).unwrap();
            let vacuum = view.ground_state_sector(&ctx, 0, 0).unwrap();
            assert_eq!(vacuum.energy.to_bits(), (-0.5_f64).to_bits());
            let one = view.ground_state_sector(&ctx, 1, 0).unwrap();
            assert!((one.energy - (eigh(&ctx, &h).unwrap().0[0] - 0.5)).abs() < 1e-13);
            let full = view.ground_state_sector(&ctx, 2, 2).unwrap();
            let density = Matrix::identity(2).axpy(1.0, &Matrix::identity(2)).unwrap();
            assert!((full.energy - view.mean_field_energy(&ctx, &density).unwrap()).abs() < 1e-13);
            let pair = view.ground_state_sector(&ctx, 1, 1).unwrap();
            pair_energies.push(pair.energy);
            let occupied = Matrix::from_col_major(2, 2, vec![2.0, 0.0, 0.0, 0.0]).unwrap();
            assert!(pair.energy < view.mean_field_energy(&ctx, &occupied).unwrap() - 1e-4);
            let shifted = SpectralHamiltonian::new(&ctx, &h, &factors, 1e10, 0.0)
                .unwrap()
                .ground_state_sector(&ctx, 1, 1)
                .unwrap();
            assert_eq!(pair.coefficients, shifted.coefficients);
            assert_eq!(
                pair.residual_norm_ha.to_bits(),
                shifted.residual_norm_ha.to_bits()
            );
            assert!((shifted.energy - (pair.energy + 0.5 + 1e10)).abs() < 2e-6);
        }
        assert!((pair_energies[0] - pair_energies[2]).abs() > 1e-3);
    }

    #[test]
    fn spectral_sector_refuses_invalid_counts_size_memory_and_cancellation() {
        let ctx = Ctx::new();
        let (h, vectors) = spectral_fixture();
        let factors = DoubleFactorized::from_vectors(&ctx, &vectors, 0.0).unwrap();
        let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.0, 0.0).unwrap();
        for (alpha, beta) in [(3, 0), (0, 3), (usize::MAX, usize::MAX)] {
            assert_eq!(
                view.ground_state_sector(&ctx, alpha, beta)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let tiny = Ctx::new().with_memory_limit(1);
        assert_eq!(
            view.ground_state_sector(&tiny, 1, 1).unwrap_err().code(),
            "MEM_EXCEEDED"
        );
        assert_eq!(tiny.memory().used(), 0);
        let large_h = Matrix::identity(7);
        let large = DoubleFactorized::from_vectors(&ctx, &[Matrix::zeros(7, 7)], 0.0).unwrap();
        let large_view = SpectralHamiltonian::new(&ctx, &large_h, &large, 0.0, 0.0).unwrap();
        assert_eq!(
            large_view
                .ground_state_sector(&ctx, 0, 0)
                .unwrap_err()
                .code(),
            "UNSUPPORTED"
        );
        ctx.cancel_token().cancel();
        assert_eq!(
            view.ground_state_sector(&ctx, 1, 1).unwrap_err().code(),
            "CANCELLED"
        );
    }

    #[test]
    fn spectral_sector_admits_largest_sector_without_full_fock_storage() {
        let ctx = Ctx::new().with_memory_limit(12 * 1024 * 1024);
        let mut h = Matrix::zeros(6, 6);
        for p in 0..6 {
            h.set(p, p, p as f64 - 3.0);
        }
        let factors = DoubleFactorized::from_vectors(&ctx, &[Matrix::zeros(6, 6)], 0.0).unwrap();
        let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.7, -1.2).unwrap();
        let before = ctx.memory().used();
        assert!(ctx.memory().check(4096 * 4096 * 8).is_err());
        let got = view.ground_state_sector(&ctx, 3, 3).unwrap();
        assert_eq!(got.determinants.len(), 400);
        assert!((got.energy + 12.5).abs() < 1e-13);
        assert!(got.residual_norm_ha < 1e-13);
        assert_eq!(ctx.memory().used(), before);
        h.set(0, 0, f64::MAX);
        let overflow = SpectralHamiltonian::new(&ctx, &h, &factors, 0.0, 0.0).unwrap();
        assert_eq!(
            overflow.ground_state_sector(&ctx, 3, 3).unwrap_err().code(),
            "NUMERIC"
        );
        assert_eq!(ctx.memory().used(), before);
    }

    #[test]
    fn spectral_sector_refuses_total_energy_overflow() {
        let ctx = Ctx::new();
        let h = Matrix::from_col_major(1, 1, vec![f64::MAX]).unwrap();
        let factors = DoubleFactorized::from_vectors(&ctx, &[Matrix::zeros(1, 1)], 0.0).unwrap();
        let view = SpectralHamiltonian::new(&ctx, &h, &factors, f64::MAX, 0.0).unwrap();
        assert_eq!(
            view.ground_state_sector(&ctx, 1, 0).unwrap_err().code(),
            "NUMERIC"
        );
    }

    #[test]
    fn spectral_hamiltonian_matches_a_determinant_and_keeps_constants_separate() {
        use qemicore_ops::{fock, jordan_wigner};
        let ctx = Ctx::new();
        let (h, vectors) = spectral_fixture();
        for threshold in [0.0, 0.08, 1.0] {
            let factors = DoubleFactorized::from_vectors(&ctx, &vectors, threshold).unwrap();
            let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.7, -1.2).unwrap();
            assert!(std::ptr::eq(view.one_body(), std::ptr::from_ref(&h)));
            assert!(std::ptr::eq(view.two_body(), std::ptr::from_ref(&factors)));
            assert_eq!(view.nuclear_repulsion().to_bits(), 0.7_f64.to_bits());
            assert_eq!(view.core_energy().to_bits(), (-1.2_f64).to_bits());
            let rebuilt: Vec<_> = (0..vectors.len())
                .map(|i| factors.reconstruct_factor(&ctx, i).unwrap())
                .collect();
            let op = jordan_wigner::hamiltonian(&h, &reconstruct_two(&rebuilt)).unwrap();
            let hf = fock::hartree_fock_state(4, 2).unwrap();
            let mut density = Matrix::zeros(2, 2);
            density.set(0, 0, 2.0);
            let expected = fock::expectation(&op, &hf).unwrap() + 0.7 - 1.2;
            assert!((view.mean_field_energy(&ctx, &density).unwrap() - expected).abs() < 1e-13);
            let shifted = SpectralHamiltonian::new(&ctx, &h, &factors, 1.7, -0.7).unwrap();
            assert!(
                (shifted.mean_field_energy(&ctx, &density).unwrap() - expected - 1.5).abs() < 1e-13
            );
            assert!(
                (view.mean_field_energy(&ctx, &Matrix::zeros(2, 2)).unwrap() + 0.5).abs() < 1e-14
            );
        }
    }

    #[test]
    fn spectral_error_covers_dense_coefficient_norm_and_every_exact_eigenvalue() {
        use crate::budget;
        use qemicore_common::schema::error_term::{ConfidenceBasis, TermKind};
        use qemicore_ops::jordan_wigner;
        use qemicore_tensor::linalg::eigh;
        let ctx = Ctx::new();
        let (h, vectors) = spectral_fixture();
        let exact = reconstruct_two(&vectors);
        let exact_matrix = jordan_wigner::hamiltonian(&h, &exact)
            .unwrap()
            .to_matrix()
            .unwrap();
        let (exact_values, _) = eigh(&ctx, &exact_matrix).unwrap();
        let mut had_nonzero_shift = false;
        for threshold in [0.0, 0.005, 0.08, 1.0] {
            let factors = DoubleFactorized::from_vectors(&ctx, &vectors, threshold).unwrap();
            let term = budget::spectral_factorization(&ctx, &vectors, &factors).unwrap();
            assert_eq!(term.kind, TermKind::Factorization);
            assert_eq!(term.basis, ConfidenceBasis::Bound);
            let rebuilt: Vec<_> = (0..vectors.len())
                .map(|i| factors.reconstruct_factor(&ctx, i).unwrap())
                .collect();
            let two = reconstruct_two(&rebuilt);
            let measured = budget::factorization(&exact, &two, 2).unwrap().magnitude();
            assert!(term.magnitude() + 1e-14 >= measured);
            let matrix = jordan_wigner::hamiltonian(&h, &two)
                .unwrap()
                .to_matrix()
                .unwrap();
            let (values, _) = eigh(&ctx, &matrix).unwrap();
            for (a, b) in exact_values.iter().zip(&values) {
                let shift = (a - b).abs();
                assert!(shift <= term.magnitude() + 1e-13);
                had_nonzero_shift |= shift > 1e-4;
            }
            let source = term.source.as_ref().unwrap();
            assert!(source.contains("normal-ordered h"));
            assert!(source.contains("floating-point roundoff is not enclosed"));
            let projected = budget::project(0.001, Some(term), None);
            assert_eq!(projected.budget.terms.len(), 2);
            assert!(!projected.missing.is_empty());
        }
        assert!(
            had_nonzero_shift,
            "a no-op truncation cannot validate an error bound"
        );
    }

    #[test]
    fn spectral_energy_uses_off_diagonal_density_and_one_body_terms() {
        use qemicore_ops::{complex::Complex, fock, jordan_wigner};
        let ctx = Ctx::new();
        let (h, vectors) = spectral_fixture();
        let factors = DoubleFactorized::from_vectors(&ctx, &vectors, 0.08).unwrap();
        let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.7, -1.2).unwrap();
        let rebuilt: Vec<_> = (0..vectors.len())
            .map(|i| factors.reconstruct_factor(&ctx, i).unwrap())
            .collect();
        let op = jordan_wigner::hamiltonian(&h, &reconstruct_two(&rebuilt)).unwrap();
        // (0.6 a†_0α + 0.8 a†_1α)(0.6 a†_0β + 0.8 a†_1β)|0>.
        // The cross determinant (0β,1α) has a minus sign from reordering.
        let mut state = vec![Complex::ZERO; 16];
        for (bits, value) in [(3, 0.36), (9, 0.48), (6, -0.48), (12, 0.64)] {
            state[bits] = Complex::new(value, 0.0);
        }
        let density = Matrix::from_col_major(2, 2, vec![0.72, 0.96, 0.96, 1.28]).unwrap();
        let expected = fock::expectation(&op, &state).unwrap() + 0.7 - 1.2;
        assert!((view.mean_field_energy(&ctx, &density).unwrap() - expected).abs() < 1e-13);
    }

    #[test]
    fn spectral_hamiltonian_refuses_bad_input_cancellation_and_overflow() {
        let ctx = Ctx::new();
        let (h, vectors) = spectral_fixture();
        let factors = DoubleFactorized::from_vectors(&ctx, &vectors, 0.0).unwrap();
        for (nuclear, core) in [(f64::NAN, 0.0), (0.0, f64::INFINITY), (f64::MAX, f64::MAX)] {
            assert_eq!(
                SpectralHamiltonian::new(&ctx, &h, &factors, nuclear, core)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let mut bad = Matrix::identity(2);
        bad.set(0, 1, 1.0);
        for one in [bad.clone(), Matrix::identity(3)] {
            assert_eq!(
                SpectralHamiltonian::new(&ctx, &one, &factors, 0.0, 0.0)
                    .unwrap_err()
                    .code(),
                "INVALID_INPUT"
            );
        }
        let view = SpectralHamiltonian::new(&ctx, &h, &factors, 0.0, 0.0).unwrap();
        assert_eq!(
            view.mean_field_energy(&ctx, &bad).unwrap_err().code(),
            "INVALID_INPUT"
        );
        bad.set(1, 0, f64::NAN);
        assert_eq!(
            view.mean_field_energy(&ctx, &bad).unwrap_err().code(),
            "INVALID_INPUT"
        );
        let tiny = Ctx::new().with_memory_limit(1);
        assert_eq!(
            view.mean_field_energy(&tiny, &Matrix::identity(2))
                .unwrap_err()
                .code(),
            "MEM_EXCEEDED"
        );
        let mut large = Matrix::identity(2);
        large.set(0, 0, f64::MAX);
        let overflow = SpectralHamiltonian::new(&ctx, &large, &factors, 0.0, 0.0).unwrap();
        let density = Matrix::identity(2).axpy(1.0, &Matrix::identity(2)).unwrap();
        assert_eq!(
            overflow
                .mean_field_energy(&ctx, &density)
                .unwrap_err()
                .code(),
            "NUMERIC"
        );
        ctx.cancel_token().cancel();
        assert_eq!(
            SpectralHamiltonian::new(&ctx, &h, &factors, 0.0, 0.0)
                .unwrap_err()
                .code(),
            "CANCELLED"
        );
        assert_eq!(
            view.mean_field_energy(&ctx, &density).unwrap_err().code(),
            "CANCELLED"
        );
    }

    /// A two-orbital case, computed by hand.
    ///
    /// The whole content of this module is a factor of two in two places, so the
    /// test that matters is one where the answer can be written down: with every
    /// one-body element `0.5` and every two-body element `0.25`, the raw sums
    /// are `4 × 0.5 = 2` and `16 × 0.25 = 4`, so with the spin factor of two on
    /// each, `λ = 2·2 + 2·4 = 4 + 8 = 12`.
    ///
    /// The first draft of this test asserted `2` and `10` — the raw one-body sum
    /// and a total built from it — while the prose above said 12. The test caught
    /// the assertions, which is the argument for writing the arithmetic out.
    #[test]
    fn a_two_orbital_case_matches_a_hand_computation() {
        let mut h = Matrix::zeros(2, 2);
        for p in 0..2 {
            for q in 0..2 {
                h.set(p, q, 0.5);
            }
        }
        let eri = vec![0.25; 16];
        let got = lambda(&h, &eri).expect("lambda");

        assert!((got.one_body - 4.0).abs() < 1e-15, "{}", got.one_body);
        assert!((got.two_body - 8.0).abs() < 1e-15, "{}", got.two_body);
        assert!((got.total() - 12.0).abs() < 1e-15, "{}", got.total());
        assert_eq!(got.spin_orbitals(), 4);
    }

    /// Signs do not cancel: `λ` is a one-norm.
    ///
    /// The mistake this rules out is summing the coefficients instead of their
    /// magnitudes, which on a realistic Hamiltonian gives a much smaller number
    /// and therefore a much cheaper — and wrong — resource estimate. It is the
    /// error that flatters the answer, which is the kind worth a test.
    #[test]
    fn opposite_signs_add_rather_than_cancel() {
        let mut h = Matrix::zeros(2, 2);
        h.set(0, 0, 1.0);
        h.set(0, 1, -1.0);
        h.set(1, 0, -1.0);
        h.set(1, 1, 1.0);
        let got = lambda(&h, &[0.0; 16]).expect("lambda");
        assert!(
            (got.one_body - 8.0).abs() < 1e-15,
            "signed sum would give 0; one-norm gives 8, got {}",
            got.one_body
        );
    }

    /// `λ` grows with the Hamiltonian, which is what makes it a cost driver.
    #[test]
    fn scaling_the_hamiltonian_scales_lambda() {
        let mut h = Matrix::zeros(3, 3);
        for p in 0..3 {
            for q in 0..3 {
                h.set(p, q, 0.1 * (p + q + 1) as f64);
            }
        }
        let eri: Vec<f64> = (0..81).map(|i| 0.01 * f64::from(i % 7)).collect();
        let base = lambda(&h, &eri).expect("lambda").total();

        let mut doubled = Matrix::zeros(3, 3);
        for p in 0..3 {
            for q in 0..3 {
                doubled.set(p, q, 2.0 * h.get(p, q));
            }
        }
        let scaled: Vec<f64> = eri.iter().map(|v| 2.0 * v).collect();
        let twice = lambda(&doubled, &scaled).expect("lambda").total();
        assert!(
            (twice - 2.0 * base).abs() < 1e-12,
            "{twice} vs {}",
            2.0 * base
        );
    }

    /// `λ` from vectors is `λ` from the array they reconstruct.
    ///
    /// Two vectors over three orbitals, the array assembled from them by
    /// hand, and the two one-norms equal to rounding — which is what lets
    /// a job that never holds the array report the same `λ` a dense one does.
    #[test]
    fn lambda_from_vectors_is_lambda_of_the_reconstruction() {
        let n = 3;
        let mut h = Matrix::zeros(n, n);
        let mut w1 = Matrix::zeros(n, n);
        let mut w2 = Matrix::zeros(n, n);
        for p in 0..n {
            for q in 0..n {
                h.set(p, q, 0.1 * (p as f64 + 1.0) - 0.05 * q as f64);
                let v = 0.3 * (p as f64 + 0.5) * (q as f64 + 0.5);
                w1.set(p, q, v);
                w1.set(q, p, v);
                let u = if p == q { 0.7 - 0.1 * p as f64 } else { -0.05 };
                w2.set(p, q, u);
            }
        }
        let vectors = [w1, w2];
        let mut eri = vec![0.0; n.pow(4)];
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        eri[((p * n + q) * n + r) * n + s] =
                            vectors.iter().map(|w| w.get(p, q) * w.get(r, s)).sum();
                    }
                }
            }
        }
        let dense = lambda(&h, &eri).expect("dense");
        let streamed = lambda_from_vectors(&h, &vectors).expect("streamed");
        assert!((dense.one_body - streamed.one_body).abs() < 1e-14);
        assert!(
            (dense.two_body - streamed.two_body).abs() < 1e-12,
            "{} vs {}",
            dense.two_body,
            streamed.two_body
        );
        assert_eq!(streamed.orbitals, n);
        assert_eq!(
            lambda_from_vectors(&h, &[Matrix::zeros(2, 2)])
                .expect_err("shape")
                .code(),
            "NUMERIC"
        );
    }

    #[test]
    fn mismatched_arrays_are_refused() {
        let h = Matrix::<f64>::zeros(2, 2);
        assert_eq!(
            lambda(&h, &[0.0; 15]).expect_err("wrong count").code(),
            "NUMERIC"
        );
        let mut bad = Matrix::<f64>::zeros(2, 2);
        bad.set(0, 0, f64::NAN);
        assert_eq!(
            lambda(&bad, &[0.0; 16]).expect_err("non-finite").code(),
            "NUMERIC"
        );
    }
}
