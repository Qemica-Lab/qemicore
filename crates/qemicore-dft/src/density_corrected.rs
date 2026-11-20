//! A functional's energy on a density it did not converge, and the density
//! sensitivity that says when that matters.
//!
//! Density-corrected DFT (HF-DFT) evaluates an approximate functional on the
//! Hartree–Fock density instead of its own self-consistent one. Where the
//! functional's own density is the problem — stretched bonds, anions,
//! hydrogen and halogen bonds, some barriers — that removes the
//! density-driven part of the error; where it is not, it changes little, and
//! where Hartree–Fock's density is worse than the functional's
//! (spin-contaminated radicals, multireference cases) it does harm. The
//! diagnostic that tells the cases apart is the *density sensitivity*
//!
//! ```text
//! S = | E_f[n_LDA] − E_f[n_HF] |
//! ```
//!
//! the spread of the functional's energy over two non-empirical densities
//! (E. Sim, S. Song and K. Burke, J. Phys. Chem. Lett. 9, 6385 (2018), Eq. 7,
//! read as arXiv:1809.10347v2 on 2026-11-15), with their cutoff of
//! 2 kcal/mol: above it a calculation is density sensitive and the
//! Hartree–Fock density is recommended; below it the self-consistent result
//! stands.
//!
//! # What is computed, and from what
//!
//! Nothing here builds an integral. A global hybrid's energy is
//!
//! ```text
//! E_f[P] = E_1e[P] + E_J[P] + a_f E_x^exact[P] + E_xc^f[P] + E_nn
//! ```
//!
//! and the calculation that produced `P` — Hartree–Fock, or Kohn–Sham with
//! another functional `s` — already reported the same expression with its own
//! `a_s` and `E_xc^s`. Subtracting,
//!
//! ```text
//! E_f[P] = E_s[P] − E_xc^s[P] + E_xc^f[P] + (a_f − a_s) E_x^exact[P]
//! ```
//!
//! so the functional's energy on a foreign density costs two quadratures
//! (one when the source is Hartree–Fock, whose `E_xc^s` is zero and `a_s` is
//! one) and, only when the two exact-exchange fractions differ, the
//! exact-exchange energy of that density, which the caller supplies from
//! whatever exchange build its SCF used ([`exact_exchange_energy`] forms it
//! from the exchange matrices). Everything else in `E_s` — one-electron and
//! Coulomb energy by whatever integral route, nuclear repulsion, any term
//! that depends on the density alone — is carried over unchanged, so the
//! result inherits the source calculation's integral approximations and
//! nothing new.
//!
//! The identity is exact for the *energy expression*. It says nothing about
//! stationarity: `E_f[P]` is not variational in `P`, so its nuclear gradient
//! is not the Kohn–Sham gradient expression at `P` (an orbital-response term
//! is missing), and no gradient is offered here.
//!
//! # Limits
//!
//! - Global hybrids and pure functionals only. A range-separated hybrid or a
//!   functional with nonlocal correlation cannot be held by an
//!   [`XcContribution`] at all, so neither can be the target or the source.
//! - `S` is defined for one calculation. For a reaction energy the published
//!   procedure forms the reaction energy on each density first and takes the
//!   difference of those; [`classify`] takes the two numbers, whichever they
//!   are.
//! - The cutoff is the authors' heuristic, established on small molecules
//!   and chemical energy differences (their Table 2). `S` of a total energy
//!   grows with the size of the system, and nothing here rescales the
//!   cutoff.

use qemicore_common::ctx::Ctx;
use qemicore_common::units::HARTREE_PER_KCAL_MOL;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;

use crate::contribution::XcContribution;

/// Density sensitivity above which a calculation counts as density
/// sensitive, in kcal/mol (Sim, Song and Burke 2018, text after Eq. 7).
pub const SENSITIVITY_CUTOFF_KCAL_PER_MOL: f64 = 2.0;

/// The calculation that produced a density.
#[derive(Debug, Clone, Copy)]
pub struct Source<'a> {
    /// Its converged total energy, in Hartree.
    pub total_energy: f64,
    /// Its exchange-correlation term, on the grid it was converged with;
    /// `None` for Hartree–Fock.
    pub term: Option<&'a XcContribution>,
}

impl<'a> Source<'a> {
    /// A Hartree–Fock calculation of total energy `total_energy`.
    #[must_use]
    pub fn hartree_fock(total_energy: f64) -> Self {
        Self {
            total_energy,
            term: None,
        }
    }

    /// A Kohn–Sham calculation of total energy `total_energy` with `term`.
    #[must_use]
    pub fn kohn_sham(total_energy: f64, term: &'a XcContribution) -> Self {
        Self {
            total_energy,
            term: Some(term),
        }
    }

    /// Fraction of exact exchange in the source's energy expression.
    #[must_use]
    pub fn exact_exchange(&self) -> f64 {
        self.term.map_or(1.0, |t| t.integrator().exact_exchange())
    }
}

/// A functional's energy on a density another calculation converged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnDensity {
    /// `E_f[P]`, the functional's total energy on the density, in Hartree.
    pub total: f64,
    /// `E_xc^f[P]`, the functional's semilocal exchange-correlation energy.
    pub xc: f64,
    /// `E_xc^s[P]`, the source's semilocal energy that was removed (zero for
    /// Hartree–Fock).
    pub source_xc: f64,
    /// `a_f`, the functional's fraction of exact exchange.
    pub exact_fraction: f64,
    /// `a_s`, the source's.
    pub source_exact_fraction: f64,
    /// `(a_f − a_s) E_x^exact[P]`, the exact-exchange energy exchanged
    /// between the two expressions; zero when the fractions agree.
    pub exact_exchange_shift: f64,
}

/// `E_x^exact[P] = −½ [Tr(P_α K_α) + Tr(P_β K_β)]`, the exact-exchange energy
/// of a pair of spin densities from their exchange matrices
/// `K_σ,μν = Σ_λσ P_σ,λσ (μλ|νσ)`.
///
/// For a closed shell pass the same half density and its exchange matrix
/// twice (`K[P/2] = K[P]/2`).
///
/// # Errors
/// [`QError::InvalidInput`] when the shapes disagree or the result is not
/// finite.
pub fn exact_exchange_energy(
    alpha: &Matrix<f64>,
    k_alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
    k_beta: &Matrix<f64>,
) -> Result<f64> {
    let n = alpha.rows();
    for m in [alpha, k_alpha, beta, k_beta] {
        if m.rows() != n || m.cols() != n {
            return Err(QError::InvalidInput {
                field: "density_corrected.exchange".into(),
                message: format!(
                    "densities and exchange matrices must all be {n}×{n}; found {}×{}",
                    m.rows(),
                    m.cols()
                ),
            });
        }
    }
    let mut total = 0.0;
    for (p, k) in [(alpha, k_alpha), (beta, k_beta)] {
        for i in 0..n {
            for j in 0..n {
                total += p.get(i, j) * k.get(j, i);
            }
        }
    }
    let energy = -0.5 * total;
    if !energy.is_finite() {
        return Err(QError::InvalidInput {
            field: "density_corrected.exchange".into(),
            message: "the exact-exchange energy is not finite".into(),
        });
    }
    Ok(energy)
}

/// The total energy of `target`'s functional on the spin densities `alpha`
/// and `beta` that `source` converged.
///
/// `exact_exchange` is `E_x^exact[P]` of those densities
/// ([`exact_exchange_energy`]). It is read only when the two exact-exchange
/// fractions differ — always for a Hartree–Fock source and a functional
/// with less than full exact exchange — and may be `None` otherwise.
///
/// `source.term`, when present, must be the term the source was converged
/// with, on its grid: its quadrature is what `source.total_energy` contains.
/// `target` may use any grid its functional admits.
///
/// # Errors
/// [`QError::InvalidInput`] when the fractions differ and `exact_exchange`
/// is missing, or when an input or the result is not finite. Propagates the
/// quadratures' errors (memory admission, cancellation).
pub fn energy_on_density(
    ctx: &Ctx,
    target: &XcContribution,
    source: &Source<'_>,
    alpha: &Matrix<f64>,
    beta: &Matrix<f64>,
    exact_exchange: Option<f64>,
) -> Result<OnDensity> {
    if !source.total_energy.is_finite() {
        return Err(QError::InvalidInput {
            field: "density_corrected.source".into(),
            message: "the source calculation's total energy is not finite".into(),
        });
    }
    let exact_fraction = target.integrator().exact_exchange();
    let source_exact_fraction = source.exact_exchange();
    // Exactly equal fractions exchange nothing; any difference, however
    // small, is a different energy expression and needs the exchange energy.
    let difference = exact_fraction - source_exact_fraction;
    let exact_exchange_shift = if difference == 0.0 {
        0.0
    } else {
        let Some(energy) = exact_exchange.filter(|e| e.is_finite()) else {
            return Err(QError::InvalidInput {
                field: "density_corrected.exact_exchange".into(),
                message: format!(
                    "{} carries {exact_fraction} of exact exchange and the calculation that \
                     produced the density {source_exact_fraction}; the exact-exchange energy \
                     of the density is needed to move between them",
                    target.integrator().name()
                ),
            });
        };
        difference * energy
    };
    let xc = target.evaluate_energy(ctx, alpha, beta)?;
    let source_xc = match source.term {
        Some(term) => term.evaluate_energy(ctx, alpha, beta)?,
        None => 0.0,
    };
    let total = source.total_energy - source_xc + xc + exact_exchange_shift;
    if !total.is_finite() {
        return Err(QError::InvalidInput {
            field: "density_corrected.energy".into(),
            message: "the energy on the supplied density is not finite".into(),
        });
    }
    Ok(OnDensity {
        total,
        xc,
        source_xc,
        exact_fraction,
        source_exact_fraction,
        exact_exchange_shift,
    })
}

/// The density sensitivity of one energy (or energy difference).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sensitivity {
    /// `S = |E_f[n_LDA] − E_f[n_HF]|`, in Hartree.
    pub hartree: f64,
    /// `S` in kcal/mol.
    pub kcal_per_mol: f64,
    /// Whether `S` exceeds [`SENSITIVITY_CUTOFF_KCAL_PER_MOL`]: the
    /// calculation is density sensitive and the Hartree–Fock density is the
    /// published recommendation.
    pub sensitive: bool,
}

/// The density sensitivity `S = |E_f[n_LDA] − E_f[n_HF]|` of a functional's
/// energy — or of an energy difference formed the same way on each density —
/// and its classification against the 2 kcal/mol cutoff.
///
/// Both arguments are in Hartree: the functional on the self-consistent LDA
/// density and on the Hartree–Fock density ([`energy_on_density`]).
///
/// # Errors
/// [`QError::InvalidInput`] when either energy is not finite.
pub fn classify(on_lda_density: f64, on_hf_density: f64) -> Result<Sensitivity> {
    if !on_lda_density.is_finite() || !on_hf_density.is_finite() {
        return Err(QError::InvalidInput {
            field: "density_corrected.sensitivity".into(),
            message: "the density sensitivity needs two finite energies".into(),
        });
    }
    let hartree = (on_lda_density - on_hf_density).abs();
    let kcal_per_mol = hartree / HARTREE_PER_KCAL_MOL;
    Ok(Sensitivity {
        hartree,
        kcal_per_mol,
        sensitive: kcal_per_mol > SENSITIVITY_CUTOFF_KCAL_PER_MOL,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exchange energy is `−½ Σ_σ Tr(P_σ K_σ)`, and shapes are checked.
    #[test]
    fn the_exchange_energy_is_the_trace_formula() {
        let mut p = Matrix::zeros(2, 2);
        let mut k = Matrix::zeros(2, 2);
        for (i, j, a, b) in [
            (0, 0, 1.0, 0.5),
            (0, 1, 0.2, -0.1),
            (1, 0, 0.2, -0.1),
            (1, 1, 0.7, 0.3),
        ] {
            p.set(i, j, a);
            k.set(i, j, b);
        }
        // Tr(PK) = 1·0.5 + 2·0.2·(−0.1) + 0.7·0.3 = 0.67, twice over.
        let energy = exact_exchange_energy(&p, &k, &p, &k).expect("energy");
        assert!((energy + 0.67).abs() < 1e-15, "{energy}");

        let wrong = Matrix::zeros(3, 3);
        let error = exact_exchange_energy(&p, &wrong, &p, &k).expect_err("shape");
        assert_eq!(error.code(), "INVALID_INPUT");
    }

    /// The classification is the published cutoff, strictly above.
    #[test]
    fn the_cutoff_is_two_kilocalories_per_mole() {
        let two = 2.0 * HARTREE_PER_KCAL_MOL;
        let below = classify(-76.0, -76.0 - 0.99 * two).expect("below");
        assert!(!below.sensitive);
        assert!((below.kcal_per_mol - 1.98).abs() < 1e-9);
        let above = classify(-76.0 - 1.01 * two, -76.0).expect("above");
        assert!(
            above.sensitive,
            "S is a magnitude: the order does not matter"
        );
        assert!((above.hartree - 1.01 * two).abs() < 1e-12);
        assert!(!classify(-1.0, -1.0).expect("zero").sensitive);
        for (a, b) in [(f64::NAN, 0.0), (0.0, f64::INFINITY)] {
            assert_eq!(classify(a, b).expect_err("finite").code(), "INVALID_INPUT");
        }
    }
}
