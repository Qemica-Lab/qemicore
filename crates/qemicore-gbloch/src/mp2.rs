//! Second-order Møller–Plesset correlation energy over a k-mesh, from the
//! fitted three-index tensors.
//!
//! With canonical bands `ψ_pk = Σ_μ C_μp(k) φ_μk` and crystal momentum
//! conserved, `k_i + k_j ≡ k_a + k_b`, the energy per cell is
//!
//! ```text
//! E₂ = (1/N_k³) Σ_{k_i k_j k_a} Σ_{ijab} Re{ conj(v_iajb) [2 v_iajb − v_ibja] }
//!                                         / (ε_i + ε_j − ε_a − ε_b)
//! v_iajb = (ψ*_i ψ_a | ψ*_j ψ_b) = Σ_R conj(W_R^{vo}(k_b,k_j)[b,j]) W_R^{ov}(k_i,k_a)[i,a]
//! W_R(k₁,k₂)[p,q] = Σ_μν conj(C_μp(k₁)) B_Rμν(k₁,k₂) C_νq(k₂)
//! ```
//!
//! The second pair density enters through its complex conjugate, which has
//! the same momentum transfer `k_a − k_i` as the first, so both factors use
//! the tensors of one transfer and one factorisation of its metric.
//!
//! No divergence correction is needed: an occupied–virtual pair density has
//! no charge, so the missing `p = 0` component and the Madelung constant drop
//! out. What remains of the finite mesh is the interaction of transition
//! dipoles with their images, which falls as the inverse number of k-points
//! (in a molecular cell, the inverse volume). Nothing here corrects it;
//! [`crate::finite_size`] extrapolates two meshes on that law.
//!
//! The auxiliary basis is whatever the fit handed in was built with. [`run`]
//! takes the fit of the mean field; a set fitted for Coulomb and exchange is
//! not fitted for these integrals, and the energy is the density-fitted MP2
//! energy *for that set*, which is what the tests compare. [`run_with`] with
//! [`Mp2Options::correlation_fit`] takes a second fit of the same cell and
//! mesh over a correlation-fitting set instead, which the mean field never
//! reads.
//!
//! # What [`run_with`] adds
//!
//! - **Spin components.** `E₂ = E_OS + E_SS` with `E_OS = Σ |v_iajb|²/D` and
//!   `E_SS = Σ Re{conj(v_iajb)(v_iajb − v_ibja)}/D`, `D` the denominator
//!   above. The total is accumulated as it always was and the opposite-spin
//!   part beside it; the same-spin part is their difference, so the total
//!   keeps its bits.
//! - **A frozen core.** The lowest `frozen` bands of every k-point are left
//!   out of the occupied sums. Bands are frozen by index, which names a set
//!   of bands only when that set is separated in energy from the rest over
//!   the whole mesh; it is refused otherwise.
//! - **Regularisation.** Each term times `(1 − e^{−κΔ})²` (κ-MP2) or
//!   `1 − e^{−σΔ²}` (σ²-MP2), `Δ = ε_a + ε_b − ε_i − ε_j`, with the
//!   conventional components of the same sum kept beside the regularised
//!   ones (Shee, Loipersberger, Rettig, Lee and Head-Gordon 2021, eqs. 4 and
//!   7). The strengths are the caller's: this crate holds no recommended
//!   value.
//!
//! Spin-component scaling is a linear combination of the two components and
//! is left to the caller.

use rayon::prelude::*;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;

use crate::cell::KPoints;
use crate::fitting::{Fitted, Pairs};
use crate::linalg::{C, CMatrix};
use crate::rhf::RhfResult;

/// An energy-gap regulariser of the pair sum.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Regulariser {
    /// Conventional MP2: every term at weight one.
    #[default]
    None,
    /// κ-MP2: every term times `(1 − e^{−κΔ})²`, `κ` in inverse Hartree.
    Kappa(f64),
    /// σ²-MP2: every term times `1 − e^{−σΔ²}`, `σ` in inverse Hartree
    /// squared.
    SigmaSquared(f64),
}

impl Regulariser {
    /// The factor on a term whose gap `ε_a + ε_b − ε_i − ε_j` is `gap`
    /// (positive, in Hartree); one for [`Self::None`]. Written with `exp_m1`
    /// so that a small exponent keeps its digits.
    #[must_use]
    pub fn factor(self, gap: f64) -> f64 {
        match self {
            Self::None => 1.0,
            Self::Kappa(kappa) => {
                let one_minus = -(-kappa * gap).exp_m1();
                one_minus * one_minus
            }
            Self::SigmaSquared(sigma) => -(-sigma * gap * gap).exp_m1(),
        }
    }

    /// Refuses a strength that is not finite and positive: zero is no
    /// correlation at all, and an infinite one is [`Self::None`].
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] naming the strength.
    pub fn validate(self) -> Result<()> {
        let (name, value) = match self {
            Self::None => return Ok(()),
            Self::Kappa(kappa) => ("kappa", kappa),
            Self::SigmaSquared(sigma) => ("sigma", sigma),
        };
        if value.is_finite() && value > 0.0 {
            return Ok(());
        }
        Err(QError::InvalidInput {
            field: "gbloch.mp2.regulariser".into(),
            message: format!(
                "{name} is a finite positive number (conventional MP2 is the limit of a large \
                 one and is Regulariser::None); got {value:e}"
            ),
        })
    }
}

/// What [`run_with`] does beyond [`run`]. The default is [`run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mp2Options {
    /// Lowest bands of every k-point left out of the occupied sums.
    pub frozen: usize,
    /// The weight on each term of the pair sum.
    pub regulariser: Regulariser,
    /// Whether `fitted` is a second fit of the same cell and mesh over
    /// another auxiliary set (a correlation-fitting one), and not the fit the
    /// reference state was converged with.
    pub correlation_fit: bool,
}

// Written out because the method card binds each documented default to a
// literal in this file.
#[allow(clippy::derivable_impls)]
impl Default for Mp2Options {
    fn default() -> Self {
        Self {
            frozen: 0, // every occupied band is correlated
            regulariser: Regulariser::None,
            correlation_fit: false, // the fit of the mean field
        }
    }
}

/// Two spin components of a second-order energy per cell, in Hartree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpinComponents {
    /// `Σ Re{conj(v_iajb)(v_iajb − v_ibja)}/D`.
    pub same_spin: f64,
    /// `Σ |v_iajb|²/D`.
    pub opposite_spin: f64,
}

/// The MP2 correlation energy of a converged k-point Hartree–Fock state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mp2Result {
    /// Correlation energy per cell, in Hartree: `same_spin + opposite_spin`,
    /// regularised when a regulariser was asked for.
    pub energy_correlation: f64,
    /// Hartree–Fock plus correlation energy per cell, in Hartree.
    pub energy_total: f64,
    /// Doubly occupied bands per k-point, the frozen ones included.
    pub occupied: usize,
    /// Fewest empty bands at any k-point.
    pub virtuals: usize,
    /// Same-spin component of `energy_correlation`: the total minus the
    /// opposite-spin component.
    pub same_spin: f64,
    /// Opposite-spin component of `energy_correlation`.
    pub opposite_spin: f64,
    /// Lowest bands of every k-point that were not correlated.
    pub frozen: usize,
    /// The regulariser the components carry.
    pub regulariser: Regulariser,
    /// The conventional components of the same pair sum, when a regulariser
    /// was asked for.
    pub unregularised: Option<SpinComponents>,
}

/// `W_R(k₁,k₂)[p,q]` for `p` in `rows` of `C(k₁)` and `q` in `cols` of `C(k₂)`,
/// as `rank × rows × cols`.
fn transform(
    fitted: &Fitted,
    reference: &RhfResult,
    k1: usize,
    k2: usize,
    rows: std::ops::Range<usize>,
    cols: std::ops::Range<usize>,
    rank: usize,
) -> Result<Vec<C>> {
    let n = fitted.functions();
    let (c1, c2) = (&reference.coefficients[k1], &reference.coefficients[k2]);
    let (nr, nc) = (rows.len(), cols.len());
    let block = fitted.tensor(k1, k2)?;
    let mut out = vec![C::ZERO; rank * nr * nc];
    let mut half = vec![C::ZERO; n * nc];
    for r in 0..rank {
        let slab = &block[r * n * n..(r + 1) * n * n];
        half.fill(C::ZERO);
        for mu in 0..n {
            for nu in 0..n {
                let value = slab[mu * n + nu];
                for (q, col) in cols.clone().enumerate() {
                    half[mu * nc + q] += value * c2.get(nu, col);
                }
            }
        }
        for (p, row) in rows.clone().enumerate() {
            for mu in 0..n {
                let weight = c1.get(mu, row).conj();
                for q in 0..nc {
                    out[(r * nr + p) * nc + q] += weight * half[mu * nc + q];
                }
            }
        }
    }
    Ok(out)
}

/// The MP2 correlation energy per cell: [`run_with`] at the default
/// [`Mp2Options`], every band correlated and no regulariser, from the fit of
/// the mean field.
///
/// # Errors
/// Returns [`QError::InvalidInput`] for a fit that does not hold every
/// k-pair, a reference that is not converged, is
/// not of this mesh and fit, or has no empty band, [`QError::Unsupported`]
/// for a smeared reference, [`QError::MemoryExceeded`]
/// when the transformed tensors do not fit the budget, and propagates
/// cancellation.
pub fn run(
    ctx: &Ctx,
    kpoints: &KPoints,
    fitted: &Fitted,
    reference: &RhfResult,
) -> Result<Mp2Result> {
    run_with(ctx, kpoints, fitted, reference, &Mp2Options::default())
}

/// The frozen bands of `reference` as a set: refused when none is left to
/// correlate, or when the highest frozen band anywhere on the mesh is not
/// below the lowest correlated one.
fn admit_frozen(reference: &RhfResult, frozen: usize) -> Result<()> {
    if frozen == 0 {
        return Ok(());
    }
    let invalid = |message: String| QError::InvalidInput {
        field: "gbloch.mp2.frozen".into(),
        message,
    };
    let nocc = reference.occupied;
    if frozen >= nocc {
        return Err(invalid(format!(
            "{frozen} frozen bands leave none of the {nocc} occupied bands to correlate"
        )));
    }
    let band = |index: usize| {
        reference
            .orbital_energies
            .iter()
            .filter_map(move |e| e.get(index))
    };
    let top = band(frozen - 1).fold(f64::NEG_INFINITY, |m, &v| m.max(v));
    let bottom = band(frozen).fold(f64::INFINITY, |m, &v| m.min(v));
    if top < bottom {
        return Ok(());
    }
    Err(invalid(format!(
        "the {frozen} lowest bands are not separated from the rest over the mesh: band {} \
         reaches {top:.6} Hartree and band {frozen} starts at {bottom:.6}. Bands are frozen \
         by index, which names a core only across a gap",
        frozen - 1
    )))
}

/// The MP2 correlation energy per cell with its spin components, and with a
/// frozen core, a regulariser and a separate correlation fit when `options`
/// asks for them.
///
/// At the default options the correlation energy is, bit for bit, that of
/// [`run`] before the options existed: the total is accumulated by the same
/// expression in the same order, and everything else beside it.
///
/// # Errors
/// As [`run`], plus [`QError::InvalidInput`] for a regulariser strength that
/// is not finite and positive, for frozen bands that leave nothing to
/// correlate or are not separated in energy from the correlated ones, and
/// for a correlation fit of another basis or mesh.
#[allow(clippy::too_many_lines)] // Checks, transformation, then the energy sum in one pass.
pub fn run_with(
    ctx: &Ctx,
    kpoints: &KPoints,
    fitted: &Fitted,
    reference: &RhfResult,
    options: &Mp2Options,
) -> Result<Mp2Result> {
    let ctx = ctx.child("gbloch/mp2");
    let (nk, nocc) = (kpoints.len(), reference.occupied);
    let (frozen, regulariser) = (options.frozen, options.regulariser);
    let invalid = |message: &str| QError::InvalidInput {
        field: "gbloch.mp2.reference".into(),
        message: message.into(),
    };
    regulariser.validate()?;
    fitted.require(Pairs::All, "MP2")?;
    if !reference.converged {
        return Err(invalid("the Hartree-Fock state is not converged"));
    }
    if let Some(smeared) = &reference.smearing {
        return Err(QError::Unsupported {
            what: format!(
                "MP2 on a reference with {} occupations",
                smeared.scheme.name()
            ),
            hint: Some(
                "the second-order energy is defined here for integer occupations and a gap: \
                 use fixed occupations on an insulator"
                    .into(),
            ),
        });
    }
    if options.correlation_fit {
        // A second fit shares the mesh and the orbital basis with the state,
        // and nothing else.
        let functions = reference.coefficients.first().map_or(0, CMatrix::rows);
        if reference.coefficients.len() != nk
            || fitted.rank.len() != reference.auxiliary_retained.len()
            || fitted.functions() != functions
        {
            return Err(invalid(
                "the correlation fit is not of this state's mesh and orbital basis",
            ));
        }
    } else if reference.coefficients.len() != nk || reference.auxiliary_retained != fitted.rank {
        return Err(invalid("the state does not belong to this mesh and fit"));
    }
    let bands: Vec<usize> = reference.coefficients.iter().map(CMatrix::cols).collect();
    let virtuals = bands
        .iter()
        .map(|&b| b.saturating_sub(nocc))
        .min()
        .unwrap_or(0);
    if nocc == 0 || virtuals == 0 {
        return Err(invalid("no occupied or no empty band to correlate"));
    }
    admit_frozen(reference, frozen)?;
    // The occupied bands that are correlated are `frozen..nocc`.
    let nact = nocc - frozen;
    let largest = bands.iter().max().copied().unwrap_or(0) - nocc;
    let rank = fitted.rank.iter().max().copied().unwrap_or(0);
    let bytes = [nk, nk, rank, nact, largest]
        .iter()
        .try_fold(32_u64, |acc, &n| acc.checked_mul(n as u64))
        .ok_or_else(|| invalid("the transformed tensors exceed the addressable range"))?;
    let _memory = Reservation::new(&ctx, bytes)?;

    // W^{ov}(k₁,k₂)[i,a] and W^{vo}(k₁,k₂)[b,j] for every ordered k-pair.
    let pairs: Vec<usize> = (0..nk * nk).collect();
    let transformed: Vec<(Vec<C>, Vec<C>)> = pairs
        .par_iter()
        .map(|&kp| {
            ctx.check_cancelled()?;
            let (k1, k2) = (kp / nk, kp % nk);
            let rank = fitted.rank[kpoints.transfer(k1, k2)];
            let occupied = frozen..nocc;
            let ov = transform(
                fitted,
                reference,
                k1,
                k2,
                occupied.clone(),
                nocc..bands[k2],
                rank,
            )?;
            let vo = transform(fitted, reference, k1, k2, nocc..bands[k1], occupied, rank)?;
            Ok((ov, vo))
        })
        .collect::<Result<Vec<_>>>()?;

    // (i k_i a k_a | j k_j b k_b) for fixed i, j over all a, b.
    let integral =
        |ki: usize, ka: usize, kj: usize, kb: usize, i: usize, j: usize, out: &mut [C]| {
            let rank = fitted.rank[kpoints.transfer(ki, ka)];
            let (na, nb) = (bands[ka] - nocc, bands[kb] - nocc);
            let ov = &transformed[ki * nk + ka].0;
            let vo = &transformed[kb * nk + kj].1;
            out[..na * nb].fill(C::ZERO);
            for r in 0..rank {
                for a in 0..na {
                    let left = ov[(r * nact + i) * na + a];
                    for b in 0..nb {
                        out[a * nb + b] += vo[(r * nb + b) * nact + j].conj() * left;
                    }
                }
            }
        };
    let energies = &reference.orbital_energies;
    let damped = regulariser != Regulariser::None;
    let outer: Vec<usize> = (0..nk).collect();
    // Per outer k-point: the total and its opposite-spin part, and both
    // again under the regulariser's factor.
    let partial: Vec<[f64; 4]> = outer
        .par_iter()
        .map(|&ki| {
            let mut direct = vec![C::ZERO; largest * largest];
            let mut swapped = vec![C::ZERO; largest * largest];
            let mut acc = 0.0;
            let mut opposite = 0.0;
            let mut acc_damped = 0.0;
            let mut opposite_damped = 0.0;
            for kj in 0..nk {
                for ka in 0..nk {
                    ctx.check_cancelled()?;
                    // k_b with k_j − k_b ≡ k_a − k_i.
                    let target = kpoints.transfer(ki, ka);
                    let Some(kb) = (0..nk).find(|&kb| kpoints.transfer(kb, kj) == target) else {
                        return Err(invalid(
                            "the mesh is not closed under momentum conservation",
                        ));
                    };
                    let (na, nb) = (bands[ka] - nocc, bands[kb] - nocc);
                    for i in 0..nact {
                        for j in 0..nact {
                            integral(ki, ka, kj, kb, i, j, &mut direct);
                            integral(ki, kb, kj, ka, i, j, &mut swapped);
                            for a in 0..na {
                                for b in 0..nb {
                                    let (v, x) = (direct[a * nb + b], swapped[b * na + a]);
                                    let gap = energies[ki][frozen + i] + energies[kj][frozen + j]
                                        - energies[ka][nocc + a]
                                        - energies[kb][nocc + b];
                                    let w = v.scale(2.0) - x;
                                    let term = (v.re * w.re + v.im * w.im) / gap;
                                    let square = (v.re * v.re + v.im * v.im) / gap;
                                    acc += term;
                                    opposite += square;
                                    if damped {
                                        let factor = regulariser.factor(-gap);
                                        acc_damped += factor * term;
                                        opposite_damped += factor * square;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Ok([acc, opposite, acc_damped, opposite_damped])
        })
        .collect::<Result<Vec<_>>>()?;
    let mut totals = [0.0_f64; 4];
    for value in &partial {
        for (total, part) in totals.iter_mut().zip(value) {
            *total += part;
        }
    }
    let per_cell = totals.map(|total| total / (nk * nk * nk) as f64);
    let conventional = SpinComponents {
        same_spin: per_cell[0] - per_cell[1],
        opposite_spin: per_cell[1],
    };
    let (energy_correlation, components) = if damped {
        (
            per_cell[2],
            SpinComponents {
                same_spin: per_cell[2] - per_cell[3],
                opposite_spin: per_cell[3],
            },
        )
    } else {
        (per_cell[0], conventional)
    };
    Ok(Mp2Result {
        energy_correlation,
        energy_total: reference.energy_total + energy_correlation,
        occupied: nocc,
        virtuals,
        same_spin: components.same_spin,
        opposite_spin: components.opposite_spin,
        frozen,
        regulariser,
        unregularised: damped.then_some(conventional),
    })
}
