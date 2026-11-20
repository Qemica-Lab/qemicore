//! The three-index interaction over molecular orbitals, `B^P_pq`.
//!
//! Every quantity in [`super`] and in [`crate::bse`] is a contraction of
//! `B^P_pq = Σ_μν C_μp B^P_μν C_νq`: the polarisability over the
//! occupied–virtual block, the self-energy over the block of one orbital
//! against all others, the exchange self-energy over the occupied columns and
//! the screened kernel of the Bethe–Salpeter equation over the
//! occupied–occupied and virtual–virtual blocks. The whole `naux · nmo²`
//! array is kept, which is what bounds this to small molecules and is the
//! first thing a larger implementation would replace (by the blocks each
//! consumer reads, in the order it reads them).
//!
//! # Determinism
//!
//! One auxiliary function per task, each writing its own slab, every sum in
//! ascending index order (the discipline of [`crate::ao2mo`]); the result does
//! not depend on the thread count.

use qemicore_common::ctx::{Ctx, MemoryBudget};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use rayon::prelude::*;

use super::Interaction;

/// `B^P_pq` over all molecular orbitals, `P` slowest: element `(P, p, q)` at
/// `(P·nmo + p)·nmo + q`. Symmetric in `p, q`.
#[derive(Debug, Clone)]
pub struct MoTensor {
    /// Auxiliary (or Cholesky) vectors.
    pub naux: usize,
    /// Molecular orbitals.
    pub nmo: usize,
    /// The elements.
    pub data: Vec<f64>,
}

/// Refuse an allocation of `elements` doubles the budget cannot hold.
pub(crate) fn admit(ctx: &Ctx, elements: usize) -> Result<()> {
    let bytes = (elements as u64).saturating_mul(size_of::<f64>() as u64);
    if bytes >= MemoryBudget::THRESHOLD {
        ctx.memory().check(bytes)?;
    }
    Ok(())
}

impl MoTensor {
    /// Transform `interaction` to the orbitals in the columns of
    /// `coefficients`.
    ///
    /// # Errors
    /// [`QError::InvalidInput`] if the interaction and the coefficients
    /// disagree on the basis size or the vectors do not hold `rank · nbf²`
    /// elements; memory and cancellation errors propagate.
    pub fn transform(
        ctx: &Ctx,
        interaction: &Interaction<'_>,
        coefficients: &Matrix<f64>,
    ) -> Result<Self> {
        let nbf = coefficients.rows();
        let nmo = coefficients.cols();
        if interaction.nbf != nbf {
            return Err(QError::InvalidInput {
                field: "gw.interaction".into(),
                message: format!(
                    "the interaction is over {} basis functions and the orbitals over {nbf}",
                    interaction.nbf
                ),
            });
        }
        let stride = nbf * nbf;
        if interaction.vectors.len() != interaction.rank * stride {
            return Err(QError::InvalidInput {
                field: "gw.interaction".into(),
                message: format!(
                    "{} elements for {} vectors over {nbf} basis functions",
                    interaction.vectors.len(),
                    interaction.rank
                ),
            });
        }
        let naux = interaction.rank;
        admit(ctx, naux * nmo * nmo)?;
        let c = coefficients.as_slice(); // column-major: C_μp at p·nbf + μ
        let mut data = vec![0.0; naux * nmo * nmo];
        data.par_chunks_mut(nmo * nmo)
            .enumerate()
            .try_for_each(|(p_aux, slab)| -> Result<()> {
                ctx.check_cancelled()?;
                let block = &interaction.vectors[p_aux * stride..(p_aux + 1) * stride];
                // t[p][ν] = Σ_μ C_μp B_μν
                let mut t = vec![0.0; nmo * nbf];
                for p in 0..nmo {
                    let column = &c[p * nbf..(p + 1) * nbf];
                    let row = &mut t[p * nbf..(p + 1) * nbf];
                    for (mu, &cm) in column.iter().enumerate() {
                        for (acc, &b) in row.iter_mut().zip(&block[mu * nbf..(mu + 1) * nbf]) {
                            *acc += cm * b;
                        }
                    }
                }
                // B_pq = Σ_ν t[p][ν] C_νq
                for p in 0..nmo {
                    let row = &t[p * nbf..(p + 1) * nbf];
                    for q in 0..nmo {
                        let column = &c[q * nbf..(q + 1) * nbf];
                        slab[p * nmo + q] = row.iter().zip(column).map(|(a, b)| a * b).sum();
                    }
                }
                Ok(())
            })?;
        Ok(Self { naux, nmo, data })
    }

    /// `B^P_pq`.
    #[must_use]
    pub fn get(&self, aux: usize, p: usize, q: usize) -> f64 {
        self.data[(aux * self.nmo + p) * self.nmo + q]
    }

    /// The occupied–virtual block as an `naux × (nocc·nvir)` row-major array,
    /// pair `(i, a)` at `(i − first)·nvir + (a − occupied)` for `i` from
    /// `first` up to `occupied` and `a` from `occupied` up.
    #[must_use]
    pub fn occupied_virtual(&self, first: usize, occupied: usize) -> Vec<f64> {
        let nvir = self.nmo - occupied;
        let pairs = (occupied - first) * nvir;
        let mut out = vec![0.0; self.naux * pairs];
        for aux in 0..self.naux {
            for i in first..occupied {
                for a in occupied..self.nmo {
                    out[aux * pairs + (i - first) * nvir + (a - occupied)] = self.get(aux, i, a);
                }
            }
        }
        out
    }

    /// The row `B^P_{n m}` of one orbital `n` against the orbitals `m` from
    /// `first` up, as an `naux × (nmo − first)` row-major array.
    #[must_use]
    pub fn row(&self, n: usize, first: usize) -> Vec<f64> {
        let width = self.nmo - first;
        let mut out = vec![0.0; self.naux * width];
        for aux in 0..self.naux {
            let start = (aux * self.nmo + n) * self.nmo;
            out[aux * width..(aux + 1) * width]
                .copy_from_slice(&self.data[start + first..start + self.nmo]);
        }
        out
    }

    /// The exchange self-energy of every orbital over this interaction,
    /// `⟨p|Σ_x|p⟩ = −Σ_i (pi|ip) = −Σ_i Σ_P (B^P_pi)²`, all `occupied`
    /// orbitals included (a frozen core still exchanges).
    #[must_use]
    pub fn exchange(&self, occupied: usize) -> Vec<f64> {
        (0..self.nmo)
            .map(|p| {
                let mut sum = 0.0;
                for aux in 0..self.naux {
                    for i in 0..occupied {
                        let b = self.get(aux, p, i);
                        sum += b * b;
                    }
                }
                -sum
            })
            .collect()
    }
}

/// The diagonal `⟨p|M|p⟩ = Σ_μν C_μp M_μν C_νp` of an atomic-orbital matrix
/// in the molecular orbitals: how a caller turns the exchange–correlation
/// potential and the exact exchange of its SCF into the [`super::Reference`]
/// fields.
///
/// # Errors
/// [`QError::InvalidInput`] if `matrix` is not square over the basis of
/// `coefficients`.
pub fn diagonal(matrix: &Matrix<f64>, coefficients: &Matrix<f64>) -> Result<Vec<f64>> {
    let nbf = coefficients.rows();
    if matrix.rows() != nbf || matrix.cols() != nbf {
        return Err(QError::InvalidInput {
            field: "gw.reference".into(),
            message: format!(
                "a {}×{} matrix over orbitals in {nbf} basis functions",
                matrix.rows(),
                matrix.cols()
            ),
        });
    }
    Ok((0..coefficients.cols())
        .map(|p| {
            let column = coefficients.column(p);
            let mut sum = 0.0;
            for nu in 0..nbf {
                let inner: f64 = (0..nbf).map(|mu| column[mu] * matrix.get(mu, nu)).sum();
                sum += inner * column[nu];
            }
            sum
        })
        .collect())
}
