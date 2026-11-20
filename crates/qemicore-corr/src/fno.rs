//! Frozen natural orbitals: the virtual space truncated by what correlation
//! uses of it.
//!
//! The virtual block of the unrelaxed MP2 density, diagonalised, orders the
//! virtual space by how much each natural orbital takes part in the
//! correlation. Dropping the naturals whose occupation falls below a
//! threshold shrinks the virtual space a correlated method has to work in —
//! CCSD(T)'s `o²v⁴` most of all — at a cost that MP2 itself measures
//! exactly, because MP2 in the full space is what the density came from.
//! The kept naturals are **semicanonicalised**: the Fock operator, diagonal
//! in the canonical virtuals, is rotated into the kept space and diagonalised
//! again, so the perturbation theory that needs diagonal orbital energies
//! sees them. The occupied orbitals stay canonical and untouched.
//!
//! What is reported: the truncated MP2 correlation energy as the energy, and
//! the difference to the full one as a correction the caller can add back —
//! for MP2 that recovers the full value exactly, for a later CCSD(T) it is
//! the standard "ΔMP2" correction. It enters the error budget as a **bound**:
//! a truncation whose residual was computed, not estimated.

use qemicore_common::ctx::Ctx;
use qemicore_common::schema::error_term::{ConfidenceBasis, ErrorTerm, TermKind};
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::linalg;

use crate::active::NaturalOrbitals;
use crate::mp2::Mp2Result;

/// The truncated virtual space: canonical occupied orbitals, semicanonical
/// kept virtual naturals, and the accounting.
#[derive(Debug, Clone)]
pub struct Fno {
    /// `nbf × (occupied + kept)`: the occupied canonical orbitals followed by
    /// the kept virtual naturals, semicanonicalised.
    pub coefficients: Matrix<f64>,
    /// The orbital energies of those columns: canonical for the occupied,
    /// eigenvalues of the rotated Fock operator for the kept virtuals.
    pub orbital_energies: Vec<f64>,
    /// Occupied orbitals, all kept.
    pub n_occupied: usize,
    /// Virtual naturals kept.
    pub kept: usize,
    /// Virtual naturals dropped.
    pub discarded: usize,
    /// The occupation the dropped naturals carried between them.
    pub discarded_occupation: f64,
    /// The threshold that decided.
    pub threshold: f64,
}

/// What a frozen-natural-orbital truncation did to an MP2 energy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FnoInfo {
    /// Occupation below which a virtual natural was dropped.
    pub threshold: f64,
    /// Virtual naturals kept.
    pub kept: usize,
    /// Virtual naturals dropped.
    pub discarded: usize,
    /// The occupation the dropped naturals carried between them.
    pub discarded_occupation: f64,
    /// The MP2 correlation energy in the full virtual space, in Hartree.
    pub full_correlation: f64,
    /// `full − truncated`, in Hartree: negative, because the truncated space
    /// recovers less; adding it to the truncated energy restores the full one.
    pub correction: f64,
}

/// Truncate the virtual space of `canonical` to the naturals in `naturals`
/// with occupation at least `threshold`, and semicanonicalise them.
///
/// `naturals` must have been built on the same reference (see
/// [`crate::active::natural_orbitals_from`]); its `virtual_rotation` is what
/// the truncation reads. At least one virtual is always kept.
///
/// # Errors
/// [`QError::InvalidInput`] for a threshold outside `(0, 1)` or a mismatch
/// between the naturals and the reference; the eigensolver's failures.
pub fn truncate(
    ctx: &Ctx,
    naturals: &NaturalOrbitals,
    canonical: &Matrix<f64>,
    orbital_energies: &[f64],
    threshold: f64,
) -> Result<Fno> {
    if !(threshold > 0.0 && threshold < 1.0) {
        return Err(QError::InvalidInput {
            field: "corr.fno_threshold".into(),
            message: format!(
                "a frozen-natural-orbital threshold is an occupation strictly between 0 \
                 and 1; got {threshold:e}"
            ),
        });
    }
    let n_occupied = naturals.n_occupied;
    let nmo = canonical.cols();
    let nvir = nmo - n_occupied;
    let rotation = &naturals.virtual_rotation;
    if rotation.rows() != nvir || rotation.cols() != nvir || orbital_energies.len() != nmo {
        return Err(QError::InvalidInput {
            field: "corr.reference".into(),
            message: format!(
                "the naturals rotate {}×{} virtuals but the reference has {nvir} of {nmo} \
                 orbitals with {} energies",
                rotation.rows(),
                rotation.cols(),
                orbital_energies.len()
            ),
        });
    }
    let virtual_occupations = &naturals.occupations[n_occupied..];
    let kept = virtual_occupations
        .iter()
        .filter(|&&n| n >= threshold)
        .count()
        .max(1);
    let discarded = nvir - kept;
    let discarded_occupation = virtual_occupations[kept..].iter().fold(0.0, |a, b| a + b);

    // The Fock operator in the kept space: Uᵀ diag(ε) U over the kept
    // columns of the rotation, then its eigenvectors W.
    let mut fock = Matrix::zeros(kept, kept);
    for p in 0..kept {
        for q in 0..=p {
            let mut acc = 0.0;
            for a in 0..nvir {
                acc += rotation.get(a, p) * orbital_energies[n_occupied + a] * rotation.get(a, q);
            }
            fock.set(p, q, acc);
            fock.set(q, p, acc);
        }
    }
    let (energies, w) = linalg::eigh(&ctx.child("corr/fno"), &fock)?;

    // Coefficients: occupied canonical as they are, then C_vir · U_kept · W.
    let nbf = canonical.rows();
    let mut coefficients = Matrix::zeros(nbf, n_occupied + kept);
    for mu in 0..nbf {
        for i in 0..n_occupied {
            coefficients.set(mu, i, canonical.get(mu, i));
        }
    }
    for k in 0..kept {
        // v_k = Σ_p U[:, p] W[p, k] in canonical-virtual coordinates.
        let mut v = vec![0.0; nvir];
        for (a, va) in v.iter_mut().enumerate() {
            let mut acc = 0.0;
            for p in 0..kept {
                acc += rotation.get(a, p) * w.get(p, k);
            }
            *va = acc;
        }
        for mu in 0..nbf {
            let mut acc = 0.0;
            for (a, va) in v.iter().enumerate() {
                acc += canonical.get(mu, n_occupied + a) * va;
            }
            coefficients.set(mu, n_occupied + k, acc);
        }
    }
    let mut all_energies = orbital_energies[..n_occupied].to_vec();
    all_energies.extend_from_slice(&energies);
    Ok(Fno {
        coefficients,
        orbital_energies: all_energies,
        n_occupied,
        kept,
        discarded,
        discarded_occupation,
        threshold,
    })
}

/// The truncated result with the full one's accounting: the correction, the
/// counts, and a bound term in the budget for what the truncation cost.
#[must_use]
pub fn combine(full: &Mp2Result, mut truncated: Mp2Result, fno: &Fno) -> Mp2Result {
    let correction = full.correlation - truncated.correlation;
    let mut term = ErrorTerm::symmetric(
        TermKind::ActiveSpace,
        correction.abs(),
        ConfidenceBasis::Bound,
    );
    term.source = Some(format!(
        "frozen natural orbitals: {} of {} virtuals kept (occupation ≥ {:e}, {:.2e} \
         discarded); the correction is the full MP2 minus the truncated one, computed \
         exactly, and adding it back recovers the full value",
        fno.kept,
        fno.kept + fno.discarded,
        fno.threshold,
        fno.discarded_occupation
    ));
    truncated.budget.push(term);
    truncated.fno = Some(FnoInfo {
        threshold: fno.threshold,
        kept: fno.kept,
        discarded: fno.discarded,
        discarded_occupation: fno.discarded_occupation,
        full_correlation: full.correlation,
        correction,
    });
    truncated
}
