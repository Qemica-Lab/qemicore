//! Orbital domains, and orthonormal semicanonical bases of the PAOs on them.
//!
//! # Which atoms an orbital's domain holds
//!
//! Decided in [`super::differential`]: by default the Mulliken population of
//! localised orbital `i` on atom `A`,
//!
//! ```text
//! q_iA = Σ_{μ∈A} C_μi (S C)_μi ,      Σ_A q_iA = 1 ,
//! ```
//!
//! compared with the threshold `T_CutMKN` (atom `A` is in the domain `[i]`
//! when `|q_iA| ≥ T_CutMKN`), or on request the differential overlap of the
//! orbital with the PAOs on the atom compared with `T_CutDO`. A threshold of
//! zero puts every atom in every domain, which is the limit in which the
//! domain spaces are the whole virtual space. A pair's domain is the union of its two
//! orbitals' domains. No completeness test of the Boughton–Pulay kind is
//! made, and a domain that misses part of an orbital's tail is not detected
//! here — the second-order domain error is *measured* instead (see the
//! parent module), so what a coarse threshold costs is visible on the result.
//!
//! # The basis of a domain
//!
//! The PAOs of a domain's atoms are redundant: together all `nbf` of them
//! span only the `v` virtual dimensions. Each is normalised, the normalised
//! metric is diagonalised, and eigenvectors with eigenvalue at or below
//! `T_CutOrth` are dropped (canonical orthogonalisation, Löwdin's recipe for a
//! redundant set). The kept vectors are then rotated to diagonalise the
//! virtual Fock operator, so that amplitude denominators are divisions. A PAO
//! whose squared norm is below [`PAO_NORM_FLOOR`] — a basis function that
//! lies in the occupied space to rounding — is left out before normalising,
//! because normalising it would amplify rounding into a direction.
//!
//! For a domain that holds every atom the kept rank must be `v`: anything
//! less means `T_CutOrth` removed part of the virtual space itself, and the
//! calculation is refused rather than silently truncated. The normalised
//! metric's non-zero eigenvalues are bounded below by the smallest
//! eigenvalue of the atomic-orbital overlap, so this refusal fires only for a
//! threshold above that.

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use super::integrals::Integrals;
use super::linear::{Flops, gather, product, product_tn};

/// Squared norm below which a projected atomic orbital is treated as lying
/// in the occupied space and left out of every domain basis.
pub const PAO_NORM_FLOOR: f64 = 1e-10;

/// An orthonormal, semicanonical basis of the PAOs on a set of atoms.
#[derive(Debug, Clone)]
pub(super) struct DomainBasis {
    /// The atoms, ascending.
    pub(super) atoms: Vec<usize>,
    /// The PAOs used, ascending: the basis functions on those atoms whose
    /// projection is not below the norm floor.
    pub(super) functions: Vec<usize>,
    /// Coefficients over `functions`, `m × rank`: column `p` is the vector
    /// `Σ_μ y[μ][p] X_μ` of the virtual space.
    pub(super) y: Vec<f64>,
    /// Orthonormal vectors kept.
    pub(super) rank: usize,
    /// Virtual Fock eigenvalues in the basis, ascending.
    pub(super) eps: Vec<f64>,
}

fn invalid(field: &str, message: String) -> QError {
    QError::InvalidInput {
        field: field.into(),
        message,
    }
}

/// The union of two ascending atom lists.
pub(super) fn union(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out: Vec<usize> = a.iter().chain(b).copied().collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Whether two ascending lists share an element.
pub(super) fn intersects(a: &[usize], b: &[usize]) -> bool {
    let (mut p, mut q) = (0, 0);
    while p < a.len() && q < b.len() {
        match a[p].cmp(&b[q]) {
            std::cmp::Ordering::Less => p += 1,
            std::cmp::Ordering::Greater => q += 1,
            std::cmp::Ordering::Equal => return true,
        }
    }
    false
}

/// The orthonormal semicanonical basis of the PAOs on `atoms`.
///
/// `complete` says the atoms are every atom of the molecule; the kept rank
/// must then be the whole virtual space.
///
/// # Errors
/// Returns [`QError::InvalidInput`] when a complete domain loses virtual
/// directions to `cut_orthogonal`; propagates the eigensolver's failures and
/// cancellation.
pub(super) fn domain_basis(
    ctx: &Ctx,
    ints: &Integrals,
    atom_of_function: &[usize],
    atoms: Vec<usize>,
    complete: bool,
    cut_orthogonal: f64,
    flops: &mut Flops,
) -> Result<DomainBasis> {
    let nbf = ints.paos;
    let functions: Vec<usize> = (0..nbf)
        .filter(|&mu| {
            atoms.binary_search(&atom_of_function[mu]).is_ok()
                && ints.metric[mu * nbf + mu] >= PAO_NORM_FLOOR
        })
        .collect();
    let m = functions.len();
    let block = gather(&ints.metric, nbf, &functions, &functions);
    let scale: Vec<f64> = functions
        .iter()
        .map(|&mu| 1.0 / ints.metric[mu * nbf + mu].sqrt())
        .collect();
    let mut normalised = block.clone();
    for p in 0..m {
        for q in 0..m {
            normalised[p * m + q] *= scale[p] * scale[q];
        }
    }
    let (lambda, vectors) = if m == 0 {
        (Vec::new(), Matrix::zeros(0, 0))
    } else {
        linalg::eigh(ctx, &Matrix::from_col_major(m, m, normalised)?)?
    };
    flops.add(m * m * m);
    let kept: Vec<usize> = (0..m).filter(|&p| lambda[p] > cut_orthogonal).collect();
    let rank = kept.len();
    if complete && rank != ints.v {
        return Err(invalid(
            "corr.pno.domain.cut_orthogonal",
            format!(
                "with every atom in the domain the projected atomic orbitals keep {rank} of \
                 the {} virtual directions at T_CutOrth = {cut_orthogonal:e}; the threshold \
                 removes part of the virtual space itself",
                ints.v
            ),
        ));
    }
    // y = N^{-1/2} V_kept Λ^{-1/2}
    let mut y = vec![0.0; m * rank];
    for (r, &p) in kept.iter().enumerate() {
        let inverse_root = 1.0 / lambda[p].sqrt();
        for mu in 0..m {
            y[mu * rank + r] = scale[mu] * vectors.get(mu, p) * inverse_root;
        }
    }
    let fock_block = gather(&ints.fock, nbf, &functions, &functions);
    let half = product(&fock_block, &y, (m, m, rank), flops);
    let fock = product_tn(&y, &half, (rank, m, rank), flops);
    let (eps, w) = if rank == 0 {
        (Vec::new(), Matrix::zeros(0, 0))
    } else {
        linalg::eigh(ctx, &Matrix::from_col_major(rank, rank, fock)?)?
    };
    flops.add(rank * rank * rank);
    let mut semicanonical = vec![0.0; m * rank];
    for mu in 0..m {
        for q in 0..rank {
            let mut acc = 0.0;
            for p in 0..rank {
                acc += y[mu * rank + p] * w.get(p, q);
            }
            semicanonical[mu * rank + q] = acc;
        }
    }
    flops.add(m * rank * rank);
    Ok(DomainBasis {
        atoms,
        functions,
        y: semicanonical,
        rank,
        eps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn union_and_intersection_of_ascending_lists() {
        assert_eq!(union(&[0, 2, 5], &[1, 2, 7]), vec![0, 1, 2, 5, 7]);
        assert!(intersects(&[0, 2, 5], &[1, 2, 7]));
        assert!(!intersects(&[0, 3], &[1, 2, 7]));
        assert!(!intersects(&[], &[1]));
    }
}
