//! Range-separated Gaussian density fitting of the periodic Coulomb problem.
//!
//! # What is fitted
//!
//! With Bloch functions `φ_μk = Σ_T e^{ik·T} μ(r − T)`, a pair density
//! `ρ_μν^{k_i k_j} = φ*_μk_i φ_νk_j` carries the crystal momentum
//! `q = k_j − k_i`. It is expanded in Bloch sums `χ_P^q` of an atom-centred
//! auxiliary Gaussian basis by minimising the Coulomb self-energy of the
//! residual, which needs two lattice-summed objects per cell,
//!
//! ```text
//! J_PQ(q)          = ⟨χ_P^q|χ_Q^q⟩    = Σ_T e^{iq·T} (χ_P⁰|χ_Q^T)
//! L_Pμν(k_i,k_j)   = ⟨χ_P^q|ρ_μν⟩     = Σ_T e^{ik_j·T} Σ_T' e^{-iq·T'} (χ_P^T'|μ⁰ν^T)
//! ```
//!
//! with `⟨f|g⟩ = ∫∫ f*(r) g(r')/|r − r'|`. With `J = C C†` (Cholesky) and
//! `B = C⁻¹ L`, every periodic two-electron integral is
//! `(ρ₁|ρ₂) ≈ Σ_R conj(B_R[ρ₂*]) B_R[ρ₁]`, with an error quadratic in the fit
//! residuals. That is the Gaussian density fitting of Sun, Berkelbach,
//! McClain and Chan (2017).
//!
//! # Why the sums above cannot be taken as written
//!
//! Both are sums of `1/R` interactions and converge conditionally at best. The
//! cure is Ewald's, applied to each auxiliary function. A solid-harmonic
//! Gaussian `χ_P` of angular momentum `l` has exactly one non-vanishing
//! multipole moment, of order `l`. Let `g_P` be the Gaussian of the same
//! angular function, exponent `η` and the same moment, which for a radial part
//! `Σ c_n e^{-α_n r²}` has the coefficient `Σ c_n (η/α_n)^{l+3/2}`. Then
//! `χ_P − g_P` has no multipole moment at all, its potential decays like
//! `e^{-min(α,η) r²}`, and
//!
//! ```text
//! ⟨χ_P|ρ⟩ = ⟨χ_P − g_P|ρ⟩            real space, absolutely convergent
//!         + (1/Ω) Σ_p conj(g̃_P(p)) (4π/p²) ρ̃(p)      reciprocal space, p = q + G
//! ```
//!
//! The second sum converges like `e^{-p²/4η}` whatever the steepness of the
//! orbital basis, because only the smooth `g_P` meets the Coulomb kernel
//! there; `ρ̃` and `g̃_P` are analytic Fourier transforms of Gaussians
//! (`crate::hermite::fourier`). This is the same separation as writing
//! `1/r = erfc(√η' r)/r + erf(√η' r)/r` on the auxiliary side, and all-electron
//! densities need no plane-wave resolution of their cores.
//!
//! # The `p = 0` term and the nuclei
//!
//! For a neutral cell the `p = 0` component of the total potential is a
//! constant that changes no energy, and it is dropped from every interaction:
//! electron–electron here, electron–nucleus here, and nucleus–nucleus in the
//! Ewald energy with its uniform background ([`qemicore_pbc::ewald`]). The
//! real-space sum of the short-range potential, however, *contains* its own
//! cell average, `v_P/Ω` times the charge of the other distribution, with
//! `v_P = ∫ (V_χ − V_g) = −(2π/3)(⟨r²⟩_χ − ⟨r²⟩_g)` for an s function and zero
//! otherwise, so that is subtracted explicitly.
//!
//! The nuclei are the same construction with a point charge in place of `χ_P`
//! (`v = πZ/η`). Their lattice-summed attraction is exact, not fitted, and is
//! returned as `V(k)`.
//!
//! # Truncations, all of them
//!
//! - orbital pairs `(μ⁰, ν^T)`: the rigorous bound of [`crate::overlap`];
//! - short-range terms: an *estimate*, pair bound × integrated auxiliary
//!   magnitude × `2√(θ/π) e^{-θ d²}`, with `θ` the harmonic combination of the
//!   pair's most diffuse exponent and `min(α, η)` and `d` the distance from the
//!   auxiliary centre to the segment joining the two orbital centres, kept
//!   while at least [`Settings::short_range_threshold`]; what the cut leaves
//!   out of one three-centre sum is reported as [`Fitted::short_range_tail`]
//!   (see *What the short-range cut leaves out* below);
//! - reciprocal vectors: `|p| ≤` [`Settings::reciprocal_cutoff`];
//! - the metric: both of its sums run [`METRIC_TIGHTENING`] further than the
//!   two thresholds above, because the fit divides by it; pivots below
//!   [`Settings::metric_threshold`] times its largest diagonal, or below the
//!   larger of the two real-space thresholds, leave the fit and are counted.
//!   The second floor is there because a direction with pivot `λ` returns the
//!   error `δ` of the three-index sums as `δ²/λ` in every fitted integral.
//!
//! Every cut of a lattice sum is a function of the geometry of the term alone,
//! so a supercell at Γ and the k-mesh it folds to keep the same terms and
//! agree to rounding, as long as the metric keeps every auxiliary function.
//! When it does not, the two factorisations discard different functions and
//! the two energies differ by the fitting error of what was discarded.
//! The split of the metric treats `P` and `Q` differently, so the computed
//! `J` is Hermitian only up to its truncation error; the antihermitian part
//! is measured, reported and removed.
//!
//! # What the short-range cut leaves out
//!
//! One element of `L`, and one of `V(k)`, is a double lattice sum: over the
//! translations `T` of the orbital pair and, for each, over the images of the
//! auxiliary function or of the nuclei. The cut acts on the inner sum, with a
//! reach `R_T` that depends on the pair bound of that translation, so every
//! translation leaves out its own remainder and the remainders add. For a
//! diffuse orbital pair hundreds of translations pass the pair threshold; a
//! weak one among them has a short reach, or none at all when its largest
//! term is already below the threshold, and what it leaves out is most of
//! its whole inner sum.
//!
//! The short-range interaction of a pair density of integrated magnitude `S`
//! with a source of integrated magnitude `m` lies under `S m erfc(√θ d)/d`
//! at distance `d` (for s functions exactly so: it is `S m [erfc(√θ₁ d) −
//! erfc(√θ₂ d)]/d` with both exponents at least `θ`; the estimate the cut
//! uses is the larger `S m 2√(θ/π) e^{-θd²}`). Summed over the images beyond
//! the reach in the continuum limit,
//!
//! ```text
//! tail(S m, θ, R) = (4π/Ω) S m ∫_R^∞ erfc(√θ d) d dd
//!                 = (4π/Ω) S m [erfc(√θ R) (1/4θ − R²/2) + R e^{-θR²}/(2√(πθ))]
//! ```
//!
//! which is `π S m/(Ωθ)` for a term that is left out whole (`R = 0`) and
//! `≈ π τ/(Ω θ² R)` for one cut at the threshold `τ`. The images left out lie
//! outside the capsule of radius `R` about the segment, hence outside the
//! ball of radius `R` about the centre of each primitive pair, which is on
//! the segment; that ball is what the integral excludes.
//!
//! [`Fitted::short_range_tail`] is the largest, over the orbital shell pairs
//! and over the rows of `L` (each auxiliary shell, and the nuclei taken
//! together as they are summed), of `Σ_T tail(S_T m, θ, R_T)`. It estimates
//! the error of one three-centre sum and of one element of `V(k)`; it is a
//! sum of magnitudes in the continuum limit, so it holds up to the
//! granularity of the lattice, and for functions with `l > 0` the magnitudes
//! are those of their envelopes. A fitted integral inherits the error of its
//! two three-centre sums through the fitting coefficients, which a
//! well-conditioned metric keeps of order one; the measurements are in the
//! method card. Until this was summed over the translations the reported
//! number was the largest single remainder, and understated the error of a
//! diffuse basis by an order of magnitude.
//!
//! # From the remainders to the energy
//!
//! The fit keeps the remainders element by element: `t_μν^P`, for each
//! orbital shell pair and each auxiliary shell, and `t_μν^nuc` for the
//! nuclei, is `Σ_T tail(S_T m, θ, R_T)` as above plus what the reciprocal
//! cutoff `K` leaves out, `(Σ_T S_T) m (2/π)√(πη) erfc(K/2√η)`, the
//! continuum sum of `4π/(Ω p²) e^{-p²/4η}` beyond `K` times the two
//! integrated magnitudes (`η` is `ω²` in a range-separated fit). They are
//! the same for every k-pair, because the Bloch phases have unit modulus.
//!
//! The energy of a self-consistent state is stationary in its density, so
//! what a change of the integrals changes in it is, to first order in that
//! change, the energy functional at the same density with the changed
//! integrals. With `ΔV`, `ΔL` and `ΔJ` the errors of the nuclear attraction,
//! of the three-centre sums and of the metric,
//!
//! ```text
//! ΔE = (1/N_k) Σ_k tr[P(k) ΔV(k)]
//!    + Re d†Δℓ − ½ d†ΔJ(0) d
//!    − w (1/N_k²) Σ_kk' Σ_ij s_i s_j [2 Re d_ij†ΔL_ij − d_ij†ΔJ(q) d_ij]
//! ```
//!
//! per cell. In the Hartree term `ℓ_P = (1/N_k) Σ_k Σ_λσ P_λσ(k)
//! L_Pσλ(k,k)` and `d = J⁻¹ℓ` holds the fitting coefficients of the
//! density: `E_J = ½ ℓ†J⁻¹ℓ`. In the exchange term `P(k) = Σ_i s_i w_i w_i†`
//! (the eigenvectors of `P(k)` scaled by the root of the magnitude of their
//! eigenvalue; `s_i = ±1`), `L_ij = Σ_μν conj(w_μi(k)) L_μν(k,k') w_νj(k')`,
//! `d_ij = J⁻¹(q) L_ij` holds the fitting coefficients of that pair density
//! and `w` is the weight of the exchange energy, `c/4` for a restricted
//! cycle keeping the fraction `c` and `c/2` per channel of an unrestricted
//! one. The coefficients are those the fit itself has, `d = C⁻†b` with
//! `J = C C†` over the retained functions and `b` the fitted density, so an
//! ill-conditioned metric, which makes them large, is in the bound.
//!
//! Every element of `ΔV` and `ΔL` lies under its remainder, which gives
//! [`Fitted::energy_bound`]:
//!
//! ```text
//! |ΔE| ≤ Σ_μν ⟨|P_μν|⟩ t_μν^nuc                                attraction
//!      + Σ_P |d_P| Σ_μν ⟨|P_μν|⟩ t_μν^P                          coulomb
//!      + 2w (1/N_k²) Σ_kk' Σ_P Σ_μν t_μν^P |X_P,μν(k,k')|        exchange
//!      + ε_J [½ (Σ_P |d_P|)² + w (1/N_k²) Σ_kk' Σ_ij (Σ_P |d_P,ij|)²]   metric
//! ```
//!
//! with `⟨|P_μν|⟩ = (1/N_k) Σ_k |P_μν(k)|`, `X_P,μν = Σ_ij s_i s_j
//! conj(d_P,ij) conj(w_μi(k)) w_νj(k')` (the occupied pairs are summed
//! before the magnitude is taken) and `ε_J` the remainder of one element of
//! the metric: its short-range remainder, its reciprocal one and the
//! antihermitian part that was measured and removed.
//!
//! What is rigorous and what is not. The inequality is the triangle
//! inequality and nothing else, so it holds whatever the signs. It is first
//! order: the second order is the square of the remainders over a gap, far
//! below them. With smeared occupations the stationary quantity is the free
//! energy, and the energy follows it to the entropy term. The remainders
//! are continuum integrals of magnitudes and envelopes, the estimates of the
//! section above; a cycle therefore reports the bound times
//! [`ENERGY_BOUND_SAFETY`]. The bound cannot see the cancellation between
//! the attraction and the Hartree energy of a neutral cell, which is why
//! the measured changes are a decade or two below it (the method card).
//! Until the remainders were contracted with the density, the cycles
//! weighted the largest of them by the electron count `N` as `2N²`, which
//! is neither a bound (an unrestricted hydrogen chain exceeds it) nor close.
//!
//! # The range-separated scheme
//!
//! [`FitScheme::RangeSeparated`] takes the same two lattice sums with the
//! Coulomb kernel itself divided, `1/r = erfc(ωr)/r + erf(ωr)/r` (Ye and
//! Berkelbach, 2021), and with what is diffuse kept out of real space
//! altogether. Auxiliary primitives of exponent `α > ω²` and orbital
//! primitive pairs of exponent `p = a + b > ω²` are *compact*, the rest
//! *diffuse*:
//!
//! ```text
//! compact pair, compact primitive:  ⟨χ|erfc(ω r₁₂)/r₁₂|ρ⟩            real space
//!                                 + (1/Ω) Σ_p conj(χ̃) (4π/p²) e^{-p²/4ω²} ρ̃   reciprocal
//! anything diffuse:                 (1/Ω) Σ_p conj(χ̃) (4π/p²) ρ̃              reciprocal
//! ```
//!
//! The attenuated interaction of a primitive of exponent `α` is the Coulomb
//! interaction of that primitive less the same angular function at the
//! exponent `αω²/(α + ω²)` with the same multipole moment (its convolution
//! with a unit Gaussian of exponent `ω²`), so the real-space integrals are
//! the kernels of the compensated scheme on a different difference of
//! Gaussians, and the cell average of the short-range potential of a charge
//! `q` is `πq/ω²`. It is subtracted against the charge of the compact pairs
//! alone, which is what the real-space sum saw.
//!
//! Every real-space term then decays at least as `erfc(ωd/√3)/d` and every
//! reciprocal term at least as `exp(−p²/4ω²)`, whatever the basis:
//! [`separation_bound`] is the error the two cutoffs leave. The compensated
//! scheme has no such statement for its real-space sum, whose range is set
//! by the most diffuse orbital and auxiliary exponents. Both schemes sum the
//! same integrals, without their zero-wavevector component, and differ by
//! their truncations alone; a fit reports which one it is in
//! [`Fitted::separation`]. The nuclei are compact point charges and the
//! diffuse orbital pairs meet them in reciprocal space bare.

use std::borrow::Cow;
use std::f64::consts::PI;

use rayon::prelude::*;

use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::workspace::Reservation;

use crate::bounds::{DELTA, Envelope, segment_distance};
use crate::cell::{Cell, KPoints};
use crate::hermite::{self, Scratch, ShellData};
use crate::linalg::{C, CMatrix, Cholesky, phase};
use crate::overlap::{OneElectron, ShellBounds};
use crate::settings::{FitScheme, PairStorage, Settings};

/// Which k-pairs `(k_i, k_j)` a fit builds and holds.
///
/// The Coulomb matrix and the nuclear attraction read the pairs `(k, k)`
/// only; the exchange matrix and MP2 read every ordered pair. A pair's tensor
/// is the same bits whichever set it was built in: every sum that makes it
/// runs over the terms of that pair alone, in an order the set does not enter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Pairs {
    /// Every ordered pair: `N_k²` tensors. What [`run`] builds.
    #[default]
    All,
    /// The pairs `(k, k)`: `N_k` tensors, all of momentum transfer zero.
    Diagonal,
}

impl Pairs {
    /// The smallest set a cycle keeping `fraction` of the exact exchange
    /// reads: the diagonal pairs when the exchange matrix is not built at all
    /// (`fraction == 0`, a pure functional), every pair otherwise.
    #[must_use]
    pub fn for_exchange(fraction: f64) -> Self {
        if fraction == 0.0 {
            Self::Diagonal
        } else {
            Self::All
        }
    }

    /// Number of tensors held on a mesh of `nk` points.
    #[must_use]
    pub fn count(self, nk: usize) -> usize {
        match self {
            Self::All => nk * nk,
            Self::Diagonal => nk,
        }
    }

    /// Whether this set holds every pair of `other`.
    #[must_use]
    pub fn covers(self, other: Self) -> bool {
        self == Self::All || other == Self::Diagonal
    }

    /// Where the tensor of `(ki, kj)` is stored, if it is.
    fn slot(self, nk: usize, ki: usize, kj: usize) -> Option<usize> {
        if ki >= nk || kj >= nk {
            return None;
        }
        match self {
            Self::All => Some(ki * nk + kj),
            Self::Diagonal => (ki == kj).then_some(ki),
        }
    }

    /// The pairs in storage order.
    fn list(self, nk: usize) -> Vec<(usize, usize)> {
        match self {
            Self::All => (0..nk * nk).map(|kp| (kp / nk, kp % nk)).collect(),
            Self::Diagonal => (0..nk).map(|k| (k, k)).collect(),
        }
    }

    /// The two factors of [`Pairs::count`], for checked byte counts.
    fn factors(self, nk: usize) -> [usize; 2] {
        match self {
            Self::All => [nk, nk],
            Self::Diagonal => [nk, 1],
        }
    }

    fn describe(self) -> &'static str {
        match self {
            Self::All => "every k-pair",
            Self::Diagonal => "the diagonal k-pairs (k, k) only",
        }
    }
}

/// How the tensor of a pair is read from the tensor that is kept for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Relation {
    /// The kept tensor itself.
    Same,
    /// `(−k_i, −k_j)` of the kept `(k_i, k_j)`: its complex conjugate.
    Conjugate,
    /// `(−k_j, −k_i)` of the kept `(k_i, k_j)`: its transpose in the two
    /// orbital indices.
    Transpose,
    /// `(k_j, k_i)` of the kept `(k_i, k_j)`: its conjugate transpose.
    Adjoint,
}

/// Which tensors a fit keeps and how every pair asked for is read from them.
#[derive(Debug, Clone)]
struct Layout {
    nk: usize,
    /// The kept pairs, in slot order.
    stored: Vec<(usize, usize)>,
    /// For the pair `k_i·N_k + k_j`: the slot it is read from and how, or
    /// nothing for a pair that was not asked for.
    map: Vec<Option<(usize, Relation)>>,
    /// The mesh point `−k` of each `k`; empty for [`PairStorage::Every`],
    /// which never reads it.
    inverse: Vec<usize>,
}

/// The mesh point that is `−k` modulo a reciprocal lattice vector, for each
/// point of the mesh.
fn inverse_points(kpoints: &KPoints) -> Result<Vec<usize>> {
    let fractional = kpoints.fractional();
    fractional
        .iter()
        .map(|k| {
            fractional
                .iter()
                .position(|other| {
                    (0..3).all(|c| {
                        let sum = k[c] + other[c];
                        (sum - sum.round()).abs() < 1e-8
                    })
                })
                .ok_or_else(|| QError::Unsupported {
                    what: "symmetry-unique k-pair storage on a mesh that does not hold −k for \
                           every k"
                        .into(),
                    hint: Some("store every pair (PairStorage::Every)".into()),
                })
        })
        .collect()
}

impl Layout {
    fn new(kpoints: &KPoints, pairs: Pairs, storage: PairStorage) -> Result<Self> {
        let nk = kpoints.len();
        let asked = pairs.list(nk);
        let mut map = vec![None; nk * nk];
        if storage == PairStorage::Every {
            for &(ki, kj) in &asked {
                map[ki * nk + kj] = pairs.slot(nk, ki, kj).map(|slot| (slot, Relation::Same));
            }
            return Ok(Self {
                nk,
                stored: asked,
                map,
                inverse: Vec::new(),
            });
        }
        let inverse = inverse_points(kpoints)?;
        // Of the four related pairs, two carry the transfer q and two −q. The
        // kept one is the lowest pair among those of the lower transfer index,
        // so the kept tensors carry one transfer of each ±q.
        let kept = |ki: usize, kj: usize| {
            let (forward, backward) = (kpoints.transfer(ki, kj), kpoints.transfer(kj, ki));
            let (ni, nj) = (inverse[ki], inverse[kj]);
            let lowest = forward.min(backward);
            [
                ((ki, kj), forward),
                ((nj, ni), forward),
                ((kj, ki), backward),
                ((ni, nj), backward),
            ]
            .into_iter()
            .filter(|&(_, q)| q == lowest)
            .map(|(pair, _)| pair)
            .min()
            .unwrap_or((ki, kj))
        };
        let mut stored: Vec<(usize, usize)> = asked.iter().map(|&(ki, kj)| kept(ki, kj)).collect();
        stored.sort_unstable();
        stored.dedup();
        let broken = |message: &str| QError::Internal {
            location: "gbloch::fitting::Layout::new".into(),
            message: message.into(),
        };
        for &(ki, kj) in &asked {
            let (a, b) = kept(ki, kj);
            let slot = stored
                .binary_search(&(a, b))
                .map_err(|_| broken("a kept k-pair without a slot"))?;
            let relation = if (ki, kj) == (a, b) {
                Relation::Same
            } else if (ki, kj) == (inverse[a], inverse[b]) {
                Relation::Conjugate
            } else if (ki, kj) == (inverse[b], inverse[a]) {
                Relation::Transpose
            } else if (ki, kj) == (b, a) {
                Relation::Adjoint
            } else {
                return Err(broken("a k-pair that is not related to its kept pair"));
            };
            map[ki * nk + kj] = Some((slot, relation));
        }
        Ok(Self {
            nk,
            stored,
            map,
            inverse,
        })
    }

    fn find(&self, ki: usize, kj: usize) -> Option<(usize, Relation)> {
        if ki >= self.nk || kj >= self.nk {
            return None;
        }
        self.map[ki * self.nk + kj]
    }
}

/// What the lattice sums index by.
struct Build {
    /// The k-pairs whose three-centre sums are taken, in the order of the
    /// accumulators.
    built: Vec<(usize, usize)>,
    /// For each kept tensor: where its own sums are, where the sums that
    /// fill its shell pairs `i < j` are, and whether those are conjugated.
    sources: Vec<(usize, usize, bool)>,
    /// `(k, position in built)` of every built pair `(k, k)`, ascending.
    diagonal: Vec<(usize, usize)>,
    /// The transfers the built pairs carry, ascending, and the position of
    /// every transfer of the mesh in that list (`usize::MAX` for one no built
    /// pair carries).
    needed: Vec<usize>,
    needed_slot: Vec<usize>,
}

impl Build {
    fn new(layout: &Layout, kpoints: &KPoints) -> Result<Self> {
        let broken = |message: &str| QError::Internal {
            location: "gbloch::fitting::Build::new".into(),
            message: message.into(),
        };
        // The shell pairs `i < j` of `(k_i, k_j)` are the mirror of the shell
        // pairs `j < i` of `(k_j, k_i)`, conjugated; where the points have
        // inverses, of `(−k_j, −k_i)` as they stand, which carries the same
        // transfer as the pair itself.
        let mirror = |&(ki, kj): &(usize, usize)| {
            if layout.inverse.is_empty() || ki == kj {
                ((kj, ki), true)
            } else {
                ((layout.inverse[kj], layout.inverse[ki]), false)
            }
        };
        let built = if layout.inverse.is_empty() {
            layout.stored.clone()
        } else {
            let mut built = layout.stored.clone();
            built.extend(layout.stored.iter().map(|pair| mirror(pair).0));
            built.sort_unstable();
            built.dedup();
            built
        };
        // Both lists are ascending: the pairs asked for are, and so is the
        // sorted union.
        let position = |pair: (usize, usize)| {
            built
                .binary_search(&pair)
                .map_err(|_| broken("a set of k-pairs that is not closed under transposition"))
        };
        let mut sources = Vec::with_capacity(layout.stored.len());
        for pair in &layout.stored {
            let (partner, conjugated) = mirror(pair);
            sources.push((position(*pair)?, position(partner)?, conjugated));
        }
        let diagonal: Vec<(usize, usize)> = built
            .iter()
            .enumerate()
            .filter(|(_, (ki, kj))| ki == kj)
            .map(|(at, &(k, _))| (k, at))
            .collect();
        let mut needed_slot = vec![usize::MAX; kpoints.transfers().len()];
        for &(ki, kj) in &built {
            needed_slot[kpoints.transfer(ki, kj)] = 0;
        }
        let needed: Vec<usize> = (0..needed_slot.len())
            .filter(|&q| needed_slot[q] == 0)
            .collect();
        for (position, &q) in needed.iter().enumerate() {
            needed_slot[q] = position;
        }
        Ok(Self {
            built,
            sources,
            diagonal,
            needed,
            needed_slot,
        })
    }
}

/// The fitted three-index tensors and the exact nuclear attraction.
#[derive(Debug, Clone)]
pub struct Fitted {
    nbf: usize,
    nk: usize,
    /// The pairs held.
    pairs: Pairs,
    /// Which of them are kept in memory.
    storage: PairStorage,
    layout: Layout,
    /// One tensor per kept pair, `rank × nbf × nbf` row-major. With
    /// [`PairStorage::Every`]: at `k_i·N_k + k_j` for [`Pairs::All`], at `k`
    /// for [`Pairs::Diagonal`].
    three_index: Vec<Vec<C>>,
    /// Retained auxiliary functions for each momentum transfer, whichever
    /// pairs are held: the metric of every transfer is factorised.
    pub rank: Vec<usize>,
    /// Auxiliary functions per cell offered to the fit.
    pub auxiliary_functions: usize,
    /// `V(k)`: the lattice-summed nuclear attraction, in Hartree.
    pub nuclear: Vec<CMatrix>,
    /// Largest `|J − J†|` element before the metric was made Hermitian.
    pub metric_asymmetry: f64,
    /// Estimated sum of the short-range terms one three-centre lattice sum
    /// (an element of `L`, or of `V(k)`) leaves out, in Hartree: over every
    /// translation of the orbital pair, the continuum-limit sum of the
    /// magnitudes of the terms beyond its cut, the largest over the orbital
    /// shell pairs and over the auxiliary shells and the nuclei. See the
    /// module documentation.
    pub short_range_tail: f64,
    /// Estimated sum of the reciprocal terms one integral leaves out, in Hartree.
    pub reciprocal_tail: f64,
    /// Largest number of reciprocal vectors summed for one momentum transfer
    /// of the pairs held.
    pub reciprocal_vectors: usize,
    /// Bytes of the fitted tensors: [`formal_bytes_for`] the pairs held,
    /// `16 N_k² (N_aux + 1) N²` for every pair; with [`PairStorage::Unique`]
    /// the same per tensor times [`Fitted::stored_pairs`].
    pub tensor_bytes: u64,
    /// The cutoffs of a range-separated fit and the bound they give; nothing
    /// for the compensated fit.
    pub separation: Option<Separation>,
    /// What [`Fitted::energy_bound`] reads.
    remainders: Remainders,
}

/// What the lattice sums of a fit left out, element by element, and the
/// factors of its metrics: everything [`Fitted::energy_bound`] reads beside
/// the tensors. `8 N_sp (N_as + 1)` bytes for the table, with `N_sp` the
/// orbital shell pairs and `N_as` the auxiliary shells, admitted during the
/// fit; the factors are the `16 N_k N_aux²` bytes [`work_bytes_for`] already
/// counts, kept instead of dropped.
#[derive(Debug, Clone)]
struct Remainders {
    /// The shell of each orbital function.
    shell_of: Vec<usize>,
    /// The auxiliary shell of each auxiliary function.
    aux_shell_of: Vec<usize>,
    /// Auxiliary shells plus one: the rows of the table, the nuclei last.
    rows: usize,
    /// `[shell pair (i, j), j ≤ i][row]`: what the short-range cut and the
    /// reciprocal cutoff leave out of one three-centre sum of that pair with
    /// that auxiliary shell, or with the nuclei, in Hartree.
    table: Vec<f64>,
    /// What the two sums of the metric leave out of one of its elements,
    /// with the antihermitian part that was measured and removed.
    metric: f64,
    /// The factor of the metric of each momentum transfer.
    factors: Vec<Cholesky>,
}

impl Remainders {
    /// Where the row of the shell pair of two functions starts in the table.
    fn pair(&self, mu: usize, nu: usize) -> usize {
        let (i, j) = (self.shell_of[mu], self.shell_of[nu]);
        let (i, j) = (i.max(j), i.min(j));
        (i * (i + 1) / 2 + j) * self.rows
    }
}

/// A first-order bound on what the lattice-sum truncations of a fit change
/// in the energy per cell at given densities, by the term of the energy, in
/// Hartree. See *From the remainders to the energy* in the module
/// documentation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EnergyBound {
    /// Through the nuclear attraction: `Σ_μν ⟨|P_μν|⟩ t_μν^nuc`.
    pub attraction: f64,
    /// Through the three-centre sums of the Hartree energy:
    /// `Σ_P |d_P| Σ_μν ⟨|P_μν|⟩ t_μν^P`, with `d` the fitting coefficients of
    /// the density.
    pub coulomb: f64,
    /// Through the three-centre sums of the exchange energy, with the
    /// fitting coefficients of the occupied pair densities.
    pub exchange: f64,
    /// Through the metric, in both energies.
    pub metric: f64,
}

impl EnergyBound {
    /// The four parts together.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.attraction + self.coulomb + self.exchange + self.metric
    }
}

/// The factor [`Fitted::energy_bound`] is multiplied by where a cycle reports
/// it in its energy estimate.
///
/// The bound is a sum of magnitudes and needs no factor for the signs it
/// ignores. The factor answers for what the remainders themselves leave open:
/// each is a lattice sum replaced by an integral, and for functions with
/// `l > 0` the magnitudes are those of envelopes.
pub const ENERGY_BOUND_SAFETY: f64 = 2.0;

/// `P = Σ_i s_i w_i w_i†` of a Hermitian `P`: the columns `w_i`, eigenvectors
/// scaled by the root of the magnitude of their eigenvalue, and the signs.
/// Eigenvalues below `1e-12` of the largest magnitude are left out.
fn outer_factors(ctx: &Ctx, density: &CMatrix) -> Result<(CMatrix, Vec<f64>)> {
    let (values, vectors) = crate::linalg::eigh(ctx, density)?;
    let largest = values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let kept: Vec<usize> = (0..values.len())
        .filter(|&i| values[i].abs() > 1e-12 * largest)
        .collect();
    let n = density.rows();
    let mut out = CMatrix::zeros(n, kept.len());
    for mu in 0..n {
        for (column, &i) in kept.iter().enumerate() {
            out.set(mu, column, vectors.get(mu, i).scale(values[i].abs().sqrt()));
        }
    }
    Ok((out, kept.iter().map(|&i| values[i].signum()).collect()))
}

/// What a range-separated fit cut on, and the bound that follows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Separation {
    /// The range-separation parameter `ω`, in Bohr⁻¹.
    pub omega: f64,
    /// Largest distance, in Bohr, between an auxiliary centre and the segment
    /// of an orbital pair up to which short-range three-centre terms were
    /// summed: the real-space cutoff.
    pub real_space_cutoff: f64,
    /// Wavevector length at which the reciprocal sum stopped, in Bohr⁻¹: the
    /// plane-wave cutoff.
    pub plane_wave_cutoff: f64,
    /// Auxiliary primitives of exponent above `ω²`, whose interaction with
    /// the compact orbital pairs is divided between the two sums.
    pub compact_primitives: usize,
    /// Auxiliary primitives of exponent at most `ω²`, summed in reciprocal
    /// space alone.
    pub diffuse_primitives: usize,
    /// [`separation_bound`] at these cutoffs and the volume of the cell.
    pub bound: SeparationBound,
}

/// What the two lattice sums of a range-separated fit leave out of one
/// integral between a pair density and an auxiliary function of unit
/// integrated magnitude, in Hartree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeparationBound {
    /// The real-space terms beyond the cutoff.
    pub short_range: f64,
    /// The reciprocal terms beyond the cutoff.
    pub long_range: f64,
}

impl SeparationBound {
    /// Both parts together.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.short_range + self.long_range
    }
}

/// The error the two cutoffs of a range-separated fit leave in one integral,
/// per unit integrated magnitude of the pair density and of the auxiliary
/// function, for a cell of `volume` Bohr³.
///
/// Every real-space term is the interaction of a primitive pair of exponent
/// `p > ω²` with an auxiliary primitive `α > ω²` through `erfc(ωr)/r`, which
/// is the Coulomb interaction of two unit Gaussians at reduced exponent
/// `θ = (1/p + 1/α + 1/ω²)⁻¹ > ω²/3` less its long-range part, and lies
/// under `erfc(√θ d)/d ≤ erfc(ωd/√3)/d` at separation `d`. Summed over the
/// lattice beyond `real_space_cutoff` in the continuum limit,
///
/// ```text
/// (4π/Ω) ∫_R^∞ d · erfc(sd) dd = (4π/Ω) [erfc(sR) (1/4s² − R²/2) + R e^{-s²R²}/(2s√π)],  s = ω/√3
/// ```
///
/// Every reciprocal term carries a Gaussian no wider than `exp(−p²/4ω²)`: the
/// attenuated kernel gives exactly that, and what is summed in reciprocal
/// space alone has a primitive of exponent at most `ω²` on one side. Beyond
/// `plane_wave_cutoff`, in the continuum limit,
///
/// ```text
/// (1/Ω) Σ_{|p|>K} (4π/p²) e^{-p²/4ω²} → (2/π) ∫_K^∞ e^{-p²/4ω²} dp = (2ω/√π) erfc(K/2ω)
/// ```
///
/// Both are bounds on sums of magnitudes with the sums replaced by integrals,
/// so they hold up to the granularity of the lattice; the angular factors of
/// functions with `l > 0` are inside the unit magnitudes.
#[must_use]
pub fn separation_bound(
    omega: f64,
    real_space_cutoff: f64,
    plane_wave_cutoff: f64,
    volume: f64,
) -> SeparationBound {
    use qemicore_tensor::special::erfc;
    let s = omega / 3.0_f64.sqrt();
    let (r, x) = (real_space_cutoff, s * real_space_cutoff);
    let integral =
        erfc(x) * (0.25 / (s * s) - 0.5 * r * r) + r * (-x * x).exp() / (2.0 * s * PI.sqrt());
    SeparationBound {
        short_range: 4.0 * PI / volume * integral.max(0.0),
        long_range: 2.0 * omega / PI.sqrt() * erfc(plane_wave_cutoff / (2.0 * omega)),
    }
}

impl Fitted {
    /// `B_R[μν](k_i, k_j)` as `rank × nbf × nbf`, row-major, borrowed from
    /// the fit.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for a pair this fit does not hold —
    /// an off-diagonal pair of a [`Pairs::Diagonal`] fit, or an index beyond
    /// the mesh — and for a pair a [`PairStorage::Unique`] fit holds through
    /// a related pair, which [`Fitted::tensor`] rebuilds. A pair that was not
    /// built is never read as zero.
    pub fn block(&self, ki: usize, kj: usize) -> Result<&[C]> {
        match self.layout.find(ki, kj) {
            Some((slot, Relation::Same)) => Ok(self.three_index[slot].as_slice()),
            Some(_) => Err(QError::InvalidInput {
                field: "gbloch.fitting.pair_storage".into(),
                message: format!(
                    "the tensor of the k-pair ({ki}, {kj}) is not stored: this fit keeps one \
                     pair of each set related by transposition and time reversal; read it with \
                     Fitted::tensor"
                ),
            }),
            None => Err(self.not_built(ki, kj)),
        }
    }

    /// `B_R[μν](k_i, k_j)` as `rank × nbf × nbf`, row-major: borrowed when
    /// the fit keeps that pair, rebuilt from the related pair it keeps
    /// otherwise (`rank N²` complex numbers, alive while the caller holds
    /// them). With [`PairStorage::Every`] this is [`Fitted::block`].
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for a pair this fit does not hold.
    pub fn tensor(&self, ki: usize, kj: usize) -> Result<Cow<'_, [C]>> {
        let (slot, relation) = self
            .layout
            .find(ki, kj)
            .ok_or_else(|| self.not_built(ki, kj))?;
        let kept = self.three_index[slot].as_slice();
        let n = self.nbf;
        let transposed = |conjugate: bool| {
            let mut out = vec![C::ZERO; kept.len()];
            for (target, source) in out.chunks_exact_mut(n * n).zip(kept.chunks_exact(n * n)) {
                for mu in 0..n {
                    for nu in 0..n {
                        let value = source[nu * n + mu];
                        target[mu * n + nu] = if conjugate { value.conj() } else { value };
                    }
                }
            }
            out
        };
        Ok(match relation {
            Relation::Same => Cow::Borrowed(kept),
            Relation::Conjugate => Cow::Owned(kept.iter().map(|v| v.conj()).collect()),
            Relation::Transpose => Cow::Owned(transposed(false)),
            Relation::Adjoint => Cow::Owned(transposed(true)),
        })
    }

    fn not_built(&self, ki: usize, kj: usize) -> QError {
        QError::InvalidInput {
            field: "gbloch.fitting.pairs".into(),
            message: format!(
                "the tensor of the k-pair ({ki}, {kj}) was not built: this fit holds {} of \
                 a mesh of {} points",
                self.pairs.describe(),
                self.nk
            ),
        }
    }

    /// Which of the pairs held are kept in memory.
    #[must_use]
    pub fn storage(&self) -> PairStorage {
        self.storage
    }

    /// Number of tensors kept in memory.
    #[must_use]
    pub fn stored_pairs(&self) -> usize {
        self.three_index.len()
    }

    /// The k-pairs this fit holds.
    #[must_use]
    pub fn pairs(&self) -> Pairs {
        self.pairs
    }

    /// Refuse a fit that does not hold the pairs `reader` reads.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] naming the reader and both sets.
    pub fn require(&self, needed: Pairs, reader: &str) -> Result<()> {
        if self.pairs.covers(needed) {
            return Ok(());
        }
        Err(QError::InvalidInput {
            field: "gbloch.fitting.pairs".into(),
            message: format!(
                "{reader} reads {} and this fit holds {}: fit with fitting::run, or \
                 fitting::run_pairs with Pairs::All",
                needed.describe(),
                self.pairs.describe()
            ),
        })
    }

    /// Orbital functions per cell.
    #[must_use]
    pub fn functions(&self) -> usize {
        self.nbf
    }

    /// A first-order bound on what the truncated lattice sums of this fit
    /// change in the energy per cell of a state with the densities `total`
    /// (`P(k)`, both spins together), in Hartree.
    ///
    /// `exchange` lists what the exchange energy is summed over: for each
    /// entry `(w, P_s)` the energy holds
    /// `−w (1/N_k²) Σ_kk' Σ_R tr[B_R(k,k') P_s(k') B_R†(k,k') P_s(k)]`.
    /// A restricted cycle keeping the fraction `c` of the exchange passes
    /// `(c/4, P)`, an unrestricted one `(c/2, P_α)` and `(c/2, P_β)`; an
    /// entry of weight zero is not read, so a pure functional needs the
    /// diagonal pairs only.
    ///
    /// The bound is first order in the remainders, which is the whole
    /// change of a variational energy up to their square; it is not a bound
    /// on the change of the densities. It excludes the auxiliary-basis error
    /// and the cut of the orbital pairs. The work is that of one exchange
    /// build contracted with orbitals, and the result does not depend on the
    /// thread count.
    ///
    /// # Errors
    /// Returns [`QError::InvalidInput`] for a mesh or densities that are not
    /// those of this fit, or an exchange entry on a fit without the
    /// off-diagonal pairs, and propagates the eigensolver and cancellation.
    pub fn energy_bound(
        &self,
        ctx: &Ctx,
        kpoints: &KPoints,
        total: &[CMatrix],
        exchange: &[(f64, &[CMatrix])],
    ) -> Result<EnergyBound> {
        let (n, nk) = (self.nbf, self.nk);
        let shaped =
            |set: &[CMatrix]| set.len() == nk && set.iter().all(|p| p.rows() == n && p.cols() == n);
        if kpoints.len() != nk || !shaped(total) || exchange.iter().any(|(_, set)| !shaped(set)) {
            return Err(QError::InvalidInput {
                field: "gbloch.fitting.energy_bound".into(),
                message: "needs the mesh of the fit and one density matrix per k-point over its \
                          basis"
                    .into(),
            });
        }
        let held = &self.remainders;
        let rows = held.rows;
        let weight = 1.0 / nk as f64;
        // ⟨|P_μν|⟩ over the mesh, added over the functions of each shell pair,
        // against the remainders of that pair.
        let mut magnitude = vec![0.0; held.table.len() / rows];
        for p in total {
            for mu in 0..n {
                for nu in 0..n {
                    magnitude[held.pair(mu, nu) / rows] += weight * p.get(mu, nu).abs();
                }
            }
        }
        let mut left_out = vec![0.0; rows];
        for (pair, &m) in magnitude.iter().enumerate() {
            for (slot, &t) in left_out.iter_mut().zip(&held.table[pair * rows..]) {
                *slot += m * t;
            }
        }
        // The fitting coefficients of the density: d = (L L†)⁻¹ ℓ = L⁻† b.
        let factor = &held.factors[kpoints.transfer(0, 0)];
        let mut d = vec![C::ZERO; factor.pivots.len()];
        for (k, p) in total.iter().enumerate() {
            let block = self.tensor(k, k)?;
            for (r, slot) in d.iter_mut().enumerate() {
                let slab = &block[r * n * n..(r + 1) * n * n];
                let mut acc = C::ZERO;
                for sigma in 0..n {
                    for lambda in 0..n {
                        acc += slab[sigma * n + lambda] * p.get(lambda, sigma);
                    }
                }
                *slot += acc.scale(weight);
            }
        }
        factor.backward(&mut d, 1, 0);
        let (mut coulomb, mut norm) = (0.0, 0.0);
        for (value, &pivot) in d.iter().zip(&factor.pivots) {
            coulomb += value.abs() * left_out[held.aux_shell_of[pivot]];
            norm += value.abs();
        }
        let mut out = EnergyBound {
            attraction: left_out[rows - 1],
            coulomb,
            exchange: 0.0,
            metric: 0.5 * norm * norm * held.metric,
        };
        for &(share, densities) in exchange {
            if share == 0.0 {
                continue;
            }
            self.require(Pairs::All, "the exchange part of the energy bound")?;
            let factored: Vec<(CMatrix, Vec<f64>)> = densities
                .iter()
                .map(|p| outer_factors(ctx, p))
                .collect::<Result<_>>()?;
            let points: Vec<usize> = (0..nk).collect();
            let parts: Vec<(f64, f64)> = points
                .par_iter()
                .map(|&k| {
                    ctx.check_cancelled()?;
                    self.exchange_remainder(kpoints, &factored, k)
                })
                .collect::<Result<_>>()?;
            let scale = share.abs() * weight * weight;
            for (sums, metric) in parts {
                out.exchange += 2.0 * scale * sums;
                out.metric += scale * held.metric * metric;
            }
        }
        Ok(out)
    }

    /// For the k-point `k` against every `k'`, with `P(k) = Σ_i s_i w_i w_i†`
    /// as `factored` holds it: `Σ_k' Σ_P Σ_μν t_μν^P |X_P,μν(k,k')|`, with
    /// `X_P,μν = Σ_ij s_i s'_j conj(d_P,ij) conj(w_μi) w'_νj` and `d_ij` the
    /// fitting coefficients of the pair density `conj(w_i(k)) w'_j(k')`; and
    /// `Σ_k' Σ_ij (Σ_P |d_P,ij|)²`, what the metric's error multiplies.
    fn exchange_remainder(
        &self,
        kpoints: &KPoints,
        factored: &[(CMatrix, Vec<f64>)],
        k: usize,
    ) -> Result<(f64, f64)> {
        let n = self.nbf;
        let held = &self.remainders;
        let (bra, bra_signs) = &factored[k];
        let m = bra.cols();
        let (mut sums, mut metric) = (0.0, 0.0);
        for (other, (ket, ket_signs)) in factored.iter().enumerate() {
            let m2 = ket.cols();
            if m == 0 || m2 == 0 {
                continue;
            }
            let block = self.tensor(k, other)?;
            let factor = &held.factors[kpoints.transfer(k, other)];
            let rank = factor.pivots.len();
            let pairs = m * m2;
            // M_R,ij = w_i†(k) B_R(k,k') w'_j(k'), then d_ij = L⁻† M_ij.
            let mut coefficients = vec![C::ZERO; rank * pairs];
            let mut half = vec![C::ZERO; n * m2];
            for (slab, target) in block
                .chunks_exact(n * n)
                .zip(coefficients.chunks_exact_mut(pairs))
            {
                half.fill(C::ZERO);
                for (row, out) in slab.chunks_exact(n).zip(half.chunks_exact_mut(m2)) {
                    for (&b, orbitals) in row.iter().zip(ket.as_slice().chunks_exact(m2)) {
                        for (slot, &c) in out.iter_mut().zip(orbitals) {
                            *slot += b * c;
                        }
                    }
                }
                for (orbitals, row) in bra.as_slice().chunks_exact(m).zip(half.chunks_exact(m2)) {
                    for (i, &c) in orbitals.iter().enumerate() {
                        let c = c.conj();
                        for (slot, &h) in target[i * m2..(i + 1) * m2].iter_mut().zip(row) {
                            *slot += c * h;
                        }
                    }
                }
            }
            for pair in 0..pairs {
                factor.backward(&mut coefficients, pairs, pair);
            }
            let mut norms = vec![0.0; pairs];
            let mut inner = vec![C::ZERO; m * n];
            for (d, &pivot) in coefficients.chunks_exact(pairs).zip(&factor.pivots) {
                let row = held.aux_shell_of[pivot];
                // inner_iν = Σ_j s_i s'_j conj(d_ij) w'_νj
                inner.fill(C::ZERO);
                for i in 0..m {
                    for (j, &value) in d[i * m2..(i + 1) * m2].iter().enumerate() {
                        norms[i * m2 + j] += value.abs();
                        let value = value.conj().scale(bra_signs[i] * ket_signs[j]);
                        for nu in 0..n {
                            inner[i * n + nu] += value * ket.get(nu, j);
                        }
                    }
                }
                for mu in 0..n {
                    for nu in 0..n {
                        let mut x = C::ZERO;
                        for i in 0..m {
                            x += bra.get(mu, i).conj() * inner[i * n + nu];
                        }
                        sums += held.table[held.pair(mu, nu) + row] * x.abs();
                    }
                }
            }
            metric += norms.iter().map(|v| v * v).sum::<f64>();
        }
        Ok((sums, metric))
    }

    /// Estimated error of one fitted Coulomb integral, and of one element of
    /// the nuclear attraction, from the lattice sums alone, in Hartree: the
    /// two tails and the measured metric asymmetry. It does not include the
    /// auxiliary-basis error, which no fit can state, and it is the error of
    /// the three-centre sums: a fitted integral carries it multiplied by its
    /// fitting coefficients, which an ill-conditioned metric makes large.
    #[must_use]
    pub fn coulomb_estimate(&self) -> f64 {
        self.short_range_tail + self.reciprocal_tail + self.metric_asymmetry
    }
}

/// How much further the metric's two sums run than the three-index ones.
///
/// The fit divides by the metric. An error `δ` in `J` is harmless against an
/// eigenvalue far above it and fatal against one near it: the factorisation
/// meets a negative pivot and silently loses rank. Auxiliary sets in a solid
/// have eigenvalues many decades below one, so the metric, which is cheap, is
/// summed five decades further than the thresholds ask of everything else.
pub const METRIC_TIGHTENING: f64 = 1e-5;

/// Everything the tasks read, built once.
struct Setup<'c, 'a> {
    cell: &'c Cell<'a>,
    kpoints: &'c KPoints,
    settings: Settings,
    shells: Vec<ShellData>,
    bounds: ShellBounds,
    aux: Vec<ShellData>,
    /// `χ_P − g_P` for each auxiliary shell.
    diff: Vec<ShellData>,
    /// `g_P` for each auxiliary shell.
    smooth: Vec<ShellData>,
    aux_offsets: Vec<usize>,
    naux: usize,
    aux_mass: Vec<f64>,
    aux_theta: Vec<f64>,
    /// `Z(δ − g)` for each nucleus.
    nuclei: Vec<ShellData>,
    /// Hermite expansions of `ket`, `diff` and `nuclei`, built once: they do
    /// not depend on the lattice image they are evaluated at.
    diff_dist: Vec<hermite::Dist>,
    nuclei_dist: Vec<hermite::Dist>,
    unit: ShellData,
    /// The k-pairs summed, and `(k, position)` of each `(k, k)` among them.
    pairs: Vec<(usize, usize)>,
    diagonal: Vec<(usize, usize)>,
    /// The transfers those pairs carry, ascending: their indices, their
    /// vectors, and the position of each transfer of the mesh in that list
    /// (`usize::MAX` for one no built pair carries).
    needed: Vec<usize>,
    needed_vectors: Vec<[f64; 3]>,
    needed_slot: Vec<usize>,
    /// `p = q + G` for each needed transfer, in the order of `needed`, and
    /// where each list starts in the union.
    points: Vec<Vec<[f64; 3]>>,
    point_offset: Vec<usize>,
    all_points: Vec<[f64; 3]>,
    /// `conj(g̃_P(p)) 4π/(Ω p²)` as `[needed q][(naux + 1) × points]`,
    /// nuclei last.
    weights: Vec<Vec<C>>,
    /// Cell-averaged short-range potential of each row, `naux + 1` long.
    average: Vec<f64>,
    /// The exponent whose Gaussian bounds the reciprocal sum: η, or ω².
    exponent: f64,
    /// `ω²` of a range-separated fit: primitives and primitive pairs of
    /// exponent above it are compact, the rest are summed in reciprocal space
    /// alone. Nothing for the compensated fit.
    split: Option<f64>,
    /// What the metric's real-space sum has on its right: every auxiliary
    /// shell, or its compact primitives in a range-separated fit.
    ket: Vec<ShellData>,
    ket_dist: Vec<hermite::Dist>,
    /// The diffuse primitives of every auxiliary shell (range-separated fit).
    far: Vec<ShellData>,
    /// `conj(χ̃_P(p)) 4π/(Ω p²)` on the points of `weights`, the nuclei bare,
    /// for what is summed in reciprocal space alone (range-separated fit).
    full_weights: Vec<Vec<C>>,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `∫ f(r) dr` and `∫ f(r) r² dr` of an s-type radial expansion.
fn monopole_moments(shell: &ShellData) -> (f64, f64) {
    let mut out = (0.0, 0.0);
    for &(alpha, c) in &shell.prims {
        if alpha.is_finite() {
            let charge = c * (PI / alpha).powf(1.5);
            out.0 += charge;
            out.1 += charge * 1.5 / alpha;
        } else {
            out.0 += c;
        }
    }
    out
}

/// An auxiliary shell divided at `ω² = limit`: what is summed in real space
/// (each compact primitive less its smoothed copy), what meets the
/// attenuated reciprocal sum (the smoothed copies and the diffuse
/// primitives), the compact primitives and the diffuse ones.
///
/// `erfc(ωr)/r` on a primitive of exponent `α` is the Coulomb interaction
/// with the primitive less its convolution with a unit Gaussian of exponent
/// `ω²`: the same angular function at the exponent `αω²/(α + ω²)` with the
/// same multipole moment.
fn separate(shell: &ShellData, limit: f64) -> [ShellData; 4] {
    let power = shell.l as f64 + 1.5;
    let (mut short, mut long) = (Vec::new(), Vec::new());
    let (mut compact, mut diffuse) = (Vec::new(), Vec::new());
    for &(alpha, c) in &shell.prims {
        if alpha > limit {
            let reduced = alpha * limit / (alpha + limit);
            let moment = c * (reduced / alpha).powf(power);
            short.extend([(alpha, c), (reduced, -moment)]);
            long.push((reduced, moment));
            compact.push((alpha, c));
        } else {
            long.push((alpha, c));
            diffuse.push((alpha, c));
        }
    }
    [short, long, compact, diffuse].map(|prims| shell.with_prims(prims))
}

impl<'c, 'a> Setup<'c, 'a> {
    /// The Fourier transforms of `shells`, one per auxiliary shell, on
    /// `points`: `naux × points.len()`.
    fn transform(&self, shells: &[ShellData], points: &[[f64; 3]]) -> Vec<C> {
        let np = points.len();
        let mut transform = vec![C::ZERO; self.naux * np];
        for (shell, &offset) in shells.iter().zip(&self.aux_offsets) {
            let dist = hermite::single(shell, shell.centre);
            let mut block = vec![C::ZERO; shell.ncart() * np];
            hermite::fourier(&dist, shell, &self.unit, points, &mut block);
            let mut dims = [shell.ncart(), np];
            let block = hermite::to_ao(block, &mut dims, 0, shell);
            transform[offset * np..(offset + shell.size) * np].copy_from_slice(&block);
        }
        transform
    }

    #[allow(clippy::too_many_lines)] // Every table the tasks read, built in order.
    fn new(
        cell: &'c Cell<'a>,
        kpoints: &'c KPoints,
        settings: Settings,
        build: &Build,
    ) -> Result<Self> {
        let split = match settings.fit {
            FitScheme::Compensated => None,
            FitScheme::RangeSeparated { omega } => Some(omega * omega),
        };
        let eta = settings.fit.exponent(settings.eta);
        let (pairs, diagonal) = (build.built.clone(), build.diagonal.clone());
        let (needed, needed_slot) = (build.needed.clone(), build.needed_slot.clone());
        let shells: Vec<ShellData> = cell.basis().shells.iter().map(ShellData::new).collect();
        let aux: Vec<ShellData> = cell.auxiliary().shells.iter().map(ShellData::new).collect();
        let bounds = ShellBounds::new(&shells);
        let mut diff = Vec::with_capacity(aux.len());
        let mut smooth = Vec::with_capacity(aux.len());
        let (mut ket, mut far) = (Vec::new(), Vec::new());
        for shell in &aux {
            let power = shell.l as f64 + 1.5;
            if let Some(limit) = split {
                let [short, long, compact, diffuse] = separate(shell, limit);
                diff.push(short);
                smooth.push(long);
                ket.push(compact);
                far.push(diffuse);
                continue;
            }
            ket.push(shell.clone());
            far.push(shell.with_prims(Vec::new()));
            let moment: f64 = shell
                .prims
                .iter()
                .map(|&(alpha, c)| c * (eta / alpha).powf(power))
                .sum();
            let mut prims = shell.prims.clone();
            prims.push((eta, -moment));
            diff.push(shell.with_prims(prims));
            smooth.push(shell.with_prims(vec![(eta, moment)]));
        }
        let density = (eta / PI).powf(1.5);
        let nuclei: Vec<ShellData> = cell
            .atoms()
            .iter()
            .map(|atom| {
                let z = f64::from(atom.z);
                let centre = [atom.position.x, atom.position.y, atom.position.z];
                ShellData::point(centre, z)
                    .with_prims(vec![(f64::INFINITY, z), (eta, -z * density)])
            })
            .collect();
        let naux = cell.auxiliary().n_functions();
        let mut average = vec![0.0; naux + 1];
        let aux_offsets = cell.auxiliary().shell_offsets();
        for (shell, &offset) in diff.iter().zip(&aux_offsets) {
            if shell.l == 0 {
                average[offset] = -2.0 * PI / 3.0 * monopole_moments(shell).1;
            }
        }
        average[naux] = nuclei
            .iter()
            .map(|n| -2.0 * PI / 3.0 * monopole_moments(n).1)
            .sum();
        let mut out = Self {
            cell,
            kpoints,
            settings,
            aux_mass: ket.iter().map(|s| Envelope::value(s).mass()).collect(),
            aux_theta: match split {
                None => aux.iter().map(|s| s.min_exponent().min(eta)).collect(),
                // The slowest decay of a shell's short-range potential: its
                // smallest reduced exponent.
                Some(_) => diff.iter().map(ShellData::min_exponent).collect(),
            },
            ket_dist: ket.iter().map(|s| hermite::single(s, s.centre)).collect(),
            ket,
            far,
            exponent: eta,
            split,
            full_weights: Vec::new(),
            diff_dist: diff.iter().map(|s| hermite::single(s, s.centre)).collect(),
            nuclei_dist: nuclei
                .iter()
                .map(|s| hermite::single(s, s.centre))
                .collect(),
            shells,
            bounds,
            aux,
            diff,
            smooth,
            aux_offsets,
            naux,
            nuclei,
            unit: ShellData::point([0.0; 3], 1.0),
            pairs,
            diagonal,
            needed_vectors: needed.iter().map(|&q| kpoints.transfers()[q]).collect(),
            needed,
            needed_slot,
            points: Vec::new(),
            point_offset: Vec::new(),
            all_points: Vec::new(),
            weights: Vec::new(),
            average,
        };
        let (points, weights) =
            out.reciprocal(settings.reciprocal_cutoff(), &out.needed_vectors)?;
        for list in &points {
            out.point_offset.push(out.all_points.len());
            out.all_points.extend_from_slice(list);
        }
        if split.is_some() {
            out.full_weights = out.full(&points);
        }
        out.points = points;
        out.weights = weights;
        Ok(out)
    }

    /// `conj(χ̃_P(p)) 4π/(Ω p²)` of the auxiliary functions as they are, and
    /// of the bare nuclei in the last row, on each list of `lists`.
    fn full(&self, lists: &[Vec<[f64; 3]>]) -> Vec<Vec<C>> {
        let volume = self.cell.volume();
        let rows = self.naux + 1;
        lists
            .iter()
            .map(|points| {
                let np = points.len();
                let mut weights = vec![C::ZERO; rows * np];
                for (shell, &offset) in self.aux.iter().zip(&self.aux_offsets) {
                    let dist = hermite::single(shell, shell.centre);
                    let mut block = vec![C::ZERO; shell.ncart() * np];
                    hermite::fourier(&dist, shell, &self.unit, points, &mut block);
                    let mut dims = [shell.ncart(), np];
                    let block = hermite::to_ao(block, &mut dims, 0, shell);
                    for f in 0..shell.size {
                        for (n, p) in points.iter().enumerate() {
                            let kernel = 4.0 * PI / (volume * dot(*p, *p));
                            weights[(offset + f) * np + n] = block[f * np + n].conj().scale(kernel);
                        }
                    }
                }
                for nucleus in &self.nuclei {
                    let z = nucleus.prims[0].1;
                    for (n, p) in points.iter().enumerate() {
                        let kernel = 4.0 * PI / (volume * dot(*p, *p));
                        weights[self.naux * np + n] +=
                            phase(dot(*p, nucleus.centre)).scale(z * kernel);
                    }
                }
                weights
            })
            .collect()
    }

    /// The vectors `p = q + G` inside `cutoff` for every transfer of
    /// `transfers`, and the smooth weights `conj(g̃_P(p)) 4π/(Ω p²)` on them,
    /// nuclei in the last row.
    #[allow(clippy::type_complexity)] // Two parallel per-transfer lists.
    fn reciprocal(
        &self,
        cutoff: f64,
        transfers: &[[f64; 3]],
    ) -> Result<(Vec<Vec<[f64; 3]>>, Vec<Vec<C>>)> {
        let volume = self.cell.volume();
        let rows = self.naux + 1;
        let (mut all_points, mut all_weights) = (Vec::new(), Vec::new());
        for q in transfers {
            let centre = [-q[0], -q[1], -q[2]];
            let points: Vec<[f64; 3]> = self
                .cell
                .reciprocal_points(centre, cutoff)?
                .into_iter()
                .map(|g| [q[0] + g[0], q[1] + g[1], q[2] + g[2]])
                .filter(|p| dot(*p, *p) > 1e-16)
                .collect();
            let np = points.len();
            let mut weights = vec![C::ZERO; rows * np];
            for ((shell, base), &offset) in self.smooth.iter().zip(&self.aux).zip(&self.aux_offsets)
            {
                let dist = hermite::single(shell, base.centre);
                let mut block = vec![C::ZERO; shell.ncart() * np];
                hermite::fourier(&dist, shell, &self.unit, &points, &mut block);
                let mut dims = [shell.ncart(), np];
                let block = hermite::to_ao(block, &mut dims, 0, shell);
                for f in 0..shell.size {
                    for (n, p) in points.iter().enumerate() {
                        let kernel = 4.0 * PI / (volume * dot(*p, *p));
                        weights[(offset + f) * np + n] = block[f * np + n].conj().scale(kernel);
                    }
                }
            }
            for nucleus in &self.nuclei {
                let z = nucleus.prims[0].1;
                for (n, p) in points.iter().enumerate() {
                    let p2 = dot(*p, *p);
                    let kernel = 4.0 * PI / (volume * p2) * (-p2 / (4.0 * self.exponent)).exp();
                    weights[self.naux * np + n] += phase(dot(*p, nucleus.centre)).scale(z * kernel);
                }
            }
            all_points.push(points);
            all_weights.push(weights);
        }
        Ok((all_points, all_weights))
    }

    /// Whether, and how far, a short-range term of this magnitude scale reaches:
    /// the distance at which `amplitude · exp(−θ d²)` meets the threshold.
    fn short_range_reach(&self, amplitude: f64, theta: f64) -> Option<f64> {
        Self::reach(amplitude, theta, self.settings.short_range_threshold)
    }

    fn reach(amplitude: f64, theta: f64, threshold: f64) -> Option<f64> {
        let ratio = amplitude / threshold;
        (ratio > 1.0).then(|| (ratio.ln() / theta).sqrt())
    }

    /// Threshold of the metric's short-range terms.
    fn metric_threshold(&self) -> f64 {
        self.settings.short_range_threshold * METRIC_TIGHTENING
    }

    /// Reciprocal cutoff of the metric: where `exp(−p²/4η)` has fallen to the
    /// reciprocal threshold times [`METRIC_TIGHTENING`], but not below `1e-18`.
    fn metric_cutoff(&self) -> f64 {
        let target = (self.settings.reciprocal_threshold * METRIC_TIGHTENING).max(1e-18);
        2.0 * (self.exponent * (1.0 / target).ln()).sqrt()
    }

    /// Continuum-limit sum of the magnitudes of the short-range terms of one
    /// lattice sum beyond `reach` (zero for a sum that is left out whole):
    /// `(4π/Ω) magnitude ∫_reach^∞ erfc(√θ d) d dd`, with `magnitude` the
    /// product of the integrated magnitudes of the two distributions.
    ///
    /// Read by the reported estimate alone; no cut depends on it. A shell
    /// with nothing to sum in real space (every primitive diffuse in a
    /// range-separated fit) has no magnitude and no exponent, and no tail.
    fn tail(&self, magnitude: f64, theta: f64, reach: f64) -> f64 {
        use qemicore_tensor::special::erfc;
        if !(magnitude > 0.0 && theta.is_finite() && theta > 0.0) {
            return 0.0;
        }
        let s = theta.sqrt();
        let x = s * reach;
        let integral = erfc(x) * (0.25 / theta - 0.5 * reach * reach)
            + reach * (-x * x).exp() / (2.0 * s * PI.sqrt());
        4.0 * PI / self.cell.volume() * magnitude * integral.max(0.0)
    }
}

/// Rows of `L` for one orbital shell pair: `[built k-pair][row][a][b]`.
struct PairRows {
    data: Vec<C>,
    /// The largest, over the auxiliary shells and the nuclei, of what the
    /// short-range cut leaves out of one sum of this pair.
    tail: f64,
    /// What it leaves out of the sums of each auxiliary shell and, in the
    /// last place, of the nuclei: the remainders `tail` is the largest of.
    tails: Vec<f64>,
    /// Sum of the pair bounds of the translations summed: the integrated
    /// magnitude of the Bloch pair density of this shell pair.
    mass: f64,
    /// Largest distance at which a short-range term was kept.
    reach: f64,
}

/// Accumulators of one orbital shell pair across its translations.
struct PairWork {
    rows: Vec<C>,
    density: Vec<C>,
    /// What the short-range cut leaves out of the sums of each auxiliary
    /// shell, and in the last place of the nuclei, added over the
    /// translations of the pair.
    tails: Vec<f64>,
    /// Sum of the pair bounds of the translations summed.
    mass: f64,
    reach: f64,
    scratch: Scratch,
}

/// The short-range interaction of one displaced orbital pair with every
/// auxiliary shell and nucleus, added to `work.rows` with its Bloch phases.
// One displaced pair against every auxiliary shell, then every nucleus; the
// k index selects the mesh point, the transfer and the phase together.
#[allow(clippy::too_many_lines, clippy::needless_range_loop)]
fn short_range(
    setup: &Setup<'_, '_>,
    work: &mut PairWork,
    dist: &hermite::Dist,
    i: usize,
    j: usize,
    t: [f64; 3],
    pair_bound: f64,
    diffuse: f64,
) -> Result<()> {
    let (si, sj) = (&setup.shells[i], &setup.shells[j]);
    let (ni, nj) = (si.size, sj.size);
    let nrows = setup.naux + 1;
    let (a, b) = (si.centre, [0, 1, 2].map(|c| sj.centre[c] + t[c]));
    let mid = [0, 1, 2].map(|c| 0.5 * (a[c] + b[c]));
    let half = 0.5
        * dot(
            [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
            [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
        )
        .sqrt();
    // Only the transfers of the pairs built: each slab below is one transfer's
    // own sum over the images, so leaving the others out changes no bit.
    let transfers = &setup.needed_vectors;
    let (nca, ncb) = (si.ncart(), sj.ncart());
    let bloch: Vec<C> = setup
        .kpoints
        .cartesian()
        .iter()
        .map(|k| phase(dot(*k, t)))
        .collect();

    for (p, shell) in setup.diff.iter().enumerate() {
        let theta = diffuse * setup.aux_theta[p] / (diffuse + setup.aux_theta[p]);
        let amplitude = pair_bound * setup.aux_mass[p] * 2.0 * (theta / PI).sqrt();
        let reach = setup.short_range_reach(amplitude, theta);
        work.tails[p] += setup.tail(pair_bound * setup.aux_mass[p], theta, reach.unwrap_or(0.0));
        let Some(reach) = reach else {
            continue;
        };
        let centre = [0, 1, 2].map(|c| mid[c] - shell.centre[c]);
        let ncc = shell.ncart();
        let mut block = vec![0.0; nca * ncb * ncc];
        let mut summed = vec![C::ZERO; transfers.len() * nca * ncb * ncc];
        let mut any = false;
        for image in setup.cell.translations(centre, reach + half)? {
            let c = [0, 1, 2].map(|x| shell.centre[x] + image[x]);
            let d = segment_distance(c, a, b);
            if amplitude * (-theta * d * d).exp() < setup.settings.short_range_threshold {
                continue;
            }
            block.fill(0.0);
            work.reach = work.reach.max(d);
            let ket = &setup.diff_dist[p];
            hermite::coulomb(dist, si, sj, ket, shell, c, &mut block, &mut work.scratch);
            for (q, slab) in transfers.iter().zip(summed.chunks_mut(nca * ncb * ncc)) {
                let factor = phase(-dot(*q, image));
                for (slot, &value) in slab.iter_mut().zip(&block) {
                    *slot += factor.scale(value);
                }
            }
            any = true;
        }
        if !any {
            continue;
        }
        let nq = transfers.len();
        let mut dims = [nq, nca, ncb, ncc];
        let summed = hermite::to_ao(summed, &mut dims, 1, si);
        let summed = hermite::to_ao(summed, &mut dims, 2, sj);
        let summed = hermite::to_ao(summed, &mut dims, 3, shell);
        let nc = shell.size;
        for (slot, &(ki, kj)) in setup.pairs.iter().enumerate() {
            let q = setup.needed_slot[setup.kpoints.transfer(ki, kj)];
            let base = slot * nrows + setup.aux_offsets[p];
            for ab in 0..ni * nj {
                for c in 0..nc {
                    work.rows[(base + c) * ni * nj + ab] +=
                        bloch[kj] * summed[(q * ni * nj + ab) * nc + c];
                }
            }
        }
    }

    // The nuclei: q = 0 only, all atoms into the one last row.
    let theta = diffuse * setup.exponent / (diffuse + setup.exponent);
    let mut block = vec![0.0; nca * ncb];
    let mut any = false;
    for (nucleus, ket) in setup.nuclei.iter().zip(&setup.nuclei_dist) {
        let amplitude = pair_bound * nucleus.prims[0].1 * 2.0 * (theta / PI).sqrt();
        let reach = setup.short_range_reach(amplitude, theta);
        work.tails[setup.diff.len()] +=
            setup.tail(pair_bound * nucleus.prims[0].1, theta, reach.unwrap_or(0.0));
        let Some(reach) = reach else {
            continue;
        };
        let centre = [0, 1, 2].map(|c| mid[c] - nucleus.centre[c]);
        for image in setup.cell.translations(centre, reach + half)? {
            let c = [0, 1, 2].map(|x| nucleus.centre[x] + image[x]);
            let d = segment_distance(c, a, b);
            if amplitude * (-theta * d * d).exp() < setup.settings.short_range_threshold {
                continue;
            }
            hermite::coulomb(dist, si, sj, ket, nucleus, c, &mut block, &mut work.scratch);
            any = true;
        }
    }
    if any {
        let mut dims = [nca, ncb];
        let block = hermite::to_ao(hermite::to_ao(block, &mut dims, 0, si), &mut dims, 1, sj);
        for &(k, at) in &setup.diagonal {
            let base = (at * nrows + setup.naux) * ni * nj;
            for (slot, &value) in work.rows[base..base + ni * nj].iter_mut().zip(&block) {
                *slot += bloch[k].scale(value);
            }
        }
    }
    Ok(())
}

/// Every row of `L` for the orbital shell pair `(i, j)`.
fn pair_rows(ctx: &Ctx, setup: &Setup<'_, '_>, i: usize, j: usize) -> Result<PairRows> {
    let (si, sj) = (&setup.shells[i], &setup.shells[j]);
    let (ni, nj, npairs) = (si.size, sj.size, setup.pairs.len());
    let nrows = setup.naux + 1;
    let threshold = setup.settings.pair_threshold;
    let images = setup
        .bounds
        .images(setup.cell, &setup.shells, i, j, threshold)?;
    let np_all = setup.all_points.len();
    let np_max = setup.points.iter().map(Vec::len).max().unwrap_or(0);
    let mut work = PairWork {
        rows: vec![C::ZERO; npairs * nrows * ni * nj],
        density: vec![C::ZERO; npairs * ni * nj * np_max],
        tails: vec![0.0; setup.diff.len() + 1],
        mass: 0.0,
        reach: 0.0,
        scratch: Scratch::default(),
    };
    if let Some(limit) = setup.split {
        return separated_rows(ctx, setup, i, j, limit, &images.kept, work);
    }
    let diffuse = setup.bounds.value[i].min_exponent() + setup.bounds.value[j].min_exponent();
    for t in &images.kept {
        ctx.check_cancelled()?;
        let shifted = [0, 1, 2].map(|c| sj.centre[c] + t[c]);
        let dist = hermite::pair(si, si.centre, sj, shifted, 0, threshold * 1e-4);
        if dist.is_empty() {
            continue;
        }
        let d = [0, 1, 2].map(|c| shifted[c] - si.centre[c]);
        let pair_bound = setup.bounds.value[i].overlap(&setup.bounds.value[j], dot(d, d));
        work.mass += pair_bound;
        short_range(setup, &mut work, &dist, i, j, *t, pair_bound, diffuse)?;

        // The pair's Fourier transform on every p, with the ket's Bloch phase.
        let mut transform = vec![C::ZERO; si.ncart() * sj.ncart() * np_all];
        hermite::fourier(&dist, si, sj, &setup.all_points, &mut transform);
        let mut dims = [si.ncart(), sj.ncart(), np_all];
        let transform = hermite::to_ao(transform, &mut dims, 0, si);
        let transform = hermite::to_ao(transform, &mut dims, 1, sj);
        for (slot, &(ki, kj)) in setup.pairs.iter().enumerate() {
            let q = setup.needed_slot[setup.kpoints.transfer(ki, kj)];
            let (np, start) = (setup.points[q].len(), setup.point_offset[q]);
            let factor = phase(dot(setup.kpoints.cartesian()[kj], *t));
            for ab in 0..ni * nj {
                let source = &transform[ab * np_all + start..ab * np_all + start + np];
                let base = (slot * ni * nj + ab) * np_max;
                for (slot, &value) in work.density[base..base + np].iter_mut().zip(source) {
                    *slot += factor * value;
                }
            }
        }
    }
    // Contract the summed pair transform with the smooth weights.
    for (slot, &(ki, kj)) in setup.pairs.iter().enumerate() {
        let q = setup.needed_slot[setup.kpoints.transfer(ki, kj)];
        let np = setup.points[q].len();
        let rows = if ki == kj { nrows } else { setup.naux };
        for row in 0..rows {
            let weights = &setup.weights[q][row * np..(row + 1) * np];
            for ab in 0..ni * nj {
                let base = (slot * ni * nj + ab) * np_max;
                let mut acc = C::ZERO;
                for (&w, &rho) in weights.iter().zip(&work.density[base..base + np]) {
                    acc += w * rho;
                }
                work.rows[(slot * nrows + row) * ni * nj + ab] += acc;
            }
        }
    }
    Ok(PairRows {
        data: work.rows,
        tail: work.tails.iter().fold(0.0, |m, &v| m.max(v)),
        tails: work.tails,
        mass: work.mass,
        reach: work.reach,
    })
}

/// Add the Fourier transform of one displaced pair distribution, with the
/// ket's Bloch phase, to the accumulator `density` of every built k-pair.
fn transform_pair(
    setup: &Setup<'_, '_>,
    dist: &hermite::Dist,
    i: usize,
    j: usize,
    t: [f64; 3],
    density: &mut [C],
) {
    let (si, sj) = (&setup.shells[i], &setup.shells[j]);
    let (ni, nj) = (si.size, sj.size);
    let np_all = setup.all_points.len();
    let np_max = setup.points.iter().map(Vec::len).max().unwrap_or(0);
    let mut transform = vec![C::ZERO; si.ncart() * sj.ncart() * np_all];
    hermite::fourier(dist, si, sj, &setup.all_points, &mut transform);
    let mut dims = [si.ncart(), sj.ncart(), np_all];
    let transform = hermite::to_ao(transform, &mut dims, 0, si);
    let transform = hermite::to_ao(transform, &mut dims, 1, sj);
    for (slot, &(ki, kj)) in setup.pairs.iter().enumerate() {
        let q = setup.needed_slot[setup.kpoints.transfer(ki, kj)];
        let (np, start) = (setup.points[q].len(), setup.point_offset[q]);
        let factor = phase(dot(setup.kpoints.cartesian()[kj], t));
        for ab in 0..ni * nj {
            let source = &transform[ab * np_all + start..ab * np_all + start + np];
            let base = (slot * ni * nj + ab) * np_max;
            for (slot, &value) in density[base..base + np].iter_mut().zip(source) {
                *slot += factor * value;
            }
        }
    }
}

/// Every row of `L` for the orbital shell pair `(i, j)` in a range-separated
/// fit with `ω² = limit`.
///
/// A primitive pair of exponent `p = a + b` above `ω²` is compact: its
/// interaction with the compact auxiliary primitives through `erfc(ωr)/r` is
/// summed in real space, the rest of its interaction in reciprocal space
/// with the attenuated weights. A primitive pair at or below `ω²` is diffuse:
/// its transform falls at least as `exp(−p²/4ω²)` by itself and its whole
/// interaction, with every auxiliary function and every nucleus, is summed in
/// reciprocal space with the bare weights. The cell average the real-space
/// sum contains is that of the compact pairs alone, whose charge is their
/// transform at zero.
fn separated_rows(
    ctx: &Ctx,
    setup: &Setup<'_, '_>,
    i: usize,
    j: usize,
    limit: f64,
    images: &[[f64; 3]],
    mut work: PairWork,
) -> Result<PairRows> {
    let (si, sj) = (&setup.shells[i], &setup.shells[j]);
    let (ni, nj) = (si.size, sj.size);
    let nrows = setup.naux + 1;
    let threshold = setup.settings.pair_threshold;
    let np_max = setup.points.iter().map(Vec::len).max().unwrap_or(0);
    // The most diffuse compact primitive pair, with the share of each
    // exponent the envelopes of functions with l > 0 spend on their
    // polynomial.
    let scale = |shell: &ShellData| if shell.l == 0 { 1.0 } else { 1.0 - DELTA };
    let mut diffuse = f64::INFINITY;
    for &(a, _) in &si.prims {
        for &(b, _) in &sj.prims {
            if a + b > limit {
                diffuse = diffuse.min(a * scale(si) + b * scale(sj));
            }
        }
    }
    let mut far = vec![C::ZERO; work.density.len()];
    let mut charge = vec![C::ZERO; setup.diagonal.len() * ni * nj];
    let origin = [[0.0; 3]];
    for t in images {
        ctx.check_cancelled()?;
        let shifted = [0, 1, 2].map(|c| sj.centre[c] + t[c]);
        let dist = hermite::pair(si, si.centre, sj, shifted, 0, threshold * 1e-4);
        if dist.is_empty() {
            continue;
        }
        let (compact, rest) = dist.split(limit);
        let d = [0, 1, 2].map(|c| shifted[c] - si.centre[c]);
        let pair_bound = setup.bounds.value[i].overlap(&setup.bounds.value[j], dot(d, d));
        work.mass += pair_bound;
        if !compact.is_empty() {
            short_range(setup, &mut work, &compact, i, j, *t, pair_bound, diffuse)?;
            transform_pair(setup, &compact, i, j, *t, &mut work.density);
            let mut total = vec![C::ZERO; si.ncart() * sj.ncart()];
            hermite::fourier(&compact, si, sj, &origin, &mut total);
            let mut dims = [si.ncart(), sj.ncart(), 1];
            let total = hermite::to_ao(total, &mut dims, 0, si);
            let total = hermite::to_ao(total, &mut dims, 1, sj);
            for (slab, &(k, _)) in charge.chunks_mut(ni * nj).zip(&setup.diagonal) {
                let factor = phase(dot(setup.kpoints.cartesian()[k], *t));
                for (slot, &value) in slab.iter_mut().zip(&total) {
                    *slot += factor * value;
                }
            }
        }
        if !rest.is_empty() {
            transform_pair(setup, &rest, i, j, *t, &mut far);
        }
    }
    for (slot, &(ki, kj)) in setup.pairs.iter().enumerate() {
        let q = setup.needed_slot[setup.kpoints.transfer(ki, kj)];
        let np = setup.points[q].len();
        let rows = if ki == kj { nrows } else { setup.naux };
        for row in 0..rows {
            let attenuated = &setup.weights[q][row * np..(row + 1) * np];
            let bare = &setup.full_weights[q][row * np..(row + 1) * np];
            for ab in 0..ni * nj {
                let base = (slot * ni * nj + ab) * np_max;
                let mut acc = C::ZERO;
                for (&w, &rho) in attenuated.iter().zip(&work.density[base..base + np]) {
                    acc += w * rho;
                }
                for (&w, &rho) in bare.iter().zip(&far[base..base + np]) {
                    acc += w * rho;
                }
                work.rows[(slot * nrows + row) * ni * nj + ab] += acc;
            }
        }
    }
    // The cell average of the short-range potentials at q = 0, against the
    // charge of what was summed in real space.
    let volume = setup.cell.volume();
    for (slab, &(_, at)) in charge.chunks(ni * nj).zip(&setup.diagonal) {
        for (row, &average) in setup.average.iter().enumerate() {
            if average == 0.0 {
                continue;
            }
            let base = (at * nrows + row) * ni * nj;
            for (slot, &value) in work.rows[base..base + ni * nj].iter_mut().zip(slab) {
                *slot = *slot - value.scale(average / volume);
            }
        }
    }
    Ok(PairRows {
        data: work.rows,
        tail: work.tails.iter().fold(0.0, |m, &v| m.max(v)),
        tails: work.tails,
        mass: work.mass,
        reach: work.reach,
    })
}

/// Rows of the metric for one auxiliary shell: `[q][function of P][all aux]`.
fn metric_rows(ctx: &Ctx, setup: &Setup<'_, '_>, p: usize) -> Result<(Vec<C>, f64)> {
    let (bra_shell, naux) = (&setup.diff[p], setup.naux);
    let transfers = setup.kpoints.transfers();
    let (nq, np_size, ncp) = (transfers.len(), bra_shell.size, bra_shell.ncart());
    let bra = &setup.diff_dist[p];
    let mut rows = vec![C::ZERO; nq * np_size * naux];
    let mut scratch = Scratch::default();
    let mut tail = 0.0_f64;
    for (q_shell, ket_shell) in setup.ket.iter().enumerate() {
        ctx.check_cancelled()?;
        if ket_shell.prims.is_empty() || bra_shell.prims.is_empty() {
            continue;
        }
        let own = ket_shell.min_exponent();
        let theta = setup.aux_theta[p] * own / (setup.aux_theta[p] + own);
        let magnitude = setup.aux_mass[p] * setup.aux_mass[q_shell];
        let amplitude = magnitude * 2.0 * (theta / PI).sqrt();
        let reach = Setup::reach(amplitude, theta, setup.metric_threshold());
        tail = tail.max(setup.tail(magnitude, theta, reach.unwrap_or(0.0)));
        let Some(reach) = reach else {
            continue;
        };
        let ncq = ket_shell.ncart();
        let centre = [0, 1, 2].map(|c| bra_shell.centre[c] - ket_shell.centre[c]);
        let mut block = vec![0.0; ncp * ncq];
        let mut summed = vec![C::ZERO; nq * ncp * ncq];
        for image in setup.cell.translations(centre, reach)? {
            block.fill(0.0);
            let c = [0, 1, 2].map(|x| ket_shell.centre[x] + image[x]);
            let ket = &setup.ket_dist[q_shell];
            hermite::coulomb(
                bra,
                bra_shell,
                &setup.unit,
                ket,
                ket_shell,
                c,
                &mut block,
                &mut scratch,
            );
            for (q, slab) in transfers.iter().zip(summed.chunks_mut(ncp * ncq)) {
                let factor = phase(dot(*q, image));
                for (slot, &value) in slab.iter_mut().zip(&block) {
                    *slot += factor.scale(value);
                }
            }
        }
        let mut dims = [nq, ncp, ncq];
        let summed = hermite::to_ao(summed, &mut dims, 1, bra_shell);
        let summed = hermite::to_ao(summed, &mut dims, 2, ket_shell);
        let nqs = ket_shell.size;
        for q in 0..nq {
            for f in 0..np_size {
                let target = (q * np_size + f) * naux + setup.aux_offsets[q_shell];
                let source = (q * np_size + f) * nqs;
                rows[target..target + nqs].copy_from_slice(&summed[source..source + nqs]);
            }
        }
    }
    Ok((rows, tail))
}

/// The Coulomb metric of every transfer, Hermitian, with its measured asymmetry.
fn metric(ctx: &Ctx, setup: &Setup<'_, '_>) -> Result<(Vec<CMatrix>, f64, f64)> {
    let naux = setup.naux;
    let nq = setup.kpoints.transfers().len();
    let shells: Vec<usize> = (0..setup.aux.len()).collect();
    let rows: Vec<(Vec<C>, f64)> = shells
        .par_iter()
        .map(|&p| metric_rows(ctx, setup, p))
        .collect::<Result<Vec<_>>>()?;
    let mut out = vec![CMatrix::zeros(naux, naux); nq];
    let mut tail = 0.0_f64;
    for (p, (block, shell_tail)) in rows.iter().enumerate() {
        let size = setup.aux[p].size;
        tail = tail.max(*shell_tail);
        for (q, matrix) in out.iter_mut().enumerate() {
            for f in 0..size {
                let source = &block[(q * size + f) * naux..(q * size + f + 1) * naux];
                let row = setup.aux_offsets[p] + f;
                matrix.as_mut_slice()[row * naux..(row + 1) * naux].copy_from_slice(source);
            }
        }
    }
    // Reciprocal part: Σ_p w_P(p) χ̃_Q(p), and the p = 0 average at q = 0.
    let charges: Vec<f64> = setup
        .ket
        .iter()
        .flat_map(|s| {
            let charge = if s.l == 0 { monopole_moments(s).0 } else { 0.0 };
            std::iter::repeat_n(charge, s.size)
        })
        .collect();
    // The metric of every transfer, whichever pairs are built: the retained
    // counts and the measured asymmetry are reported for the whole mesh.
    let (point_lists, weight_lists) =
        setup.reciprocal(setup.metric_cutoff(), setup.kpoints.transfers())?;
    let full_lists = if setup.split.is_some() {
        setup.full(&point_lists)
    } else {
        Vec::new()
    };
    let mut asymmetry = 0.0_f64;
    for (q, matrix) in out.iter_mut().enumerate() {
        ctx.check_cancelled()?;
        let points = &point_lists[q];
        let np = points.len();
        // Every ket against the weights of the compensated scheme; in a
        // range-separated fit the compact kets against the attenuated
        // weights and the diffuse kets against the bare ones.
        let compact = setup.transform(&setup.ket, points);
        let mut terms = vec![(weight_lists[q].as_slice(), compact.as_slice())];
        let diffuse;
        if setup.split.is_some() {
            diffuse = setup.transform(&setup.far, points);
            terms.push((full_lists[q].as_slice(), diffuse.as_slice()));
        }
        let rows: Vec<Vec<C>> = (0..naux)
            .into_par_iter()
            .map(|p| {
                (0..naux)
                    .map(|other| {
                        let mut acc = C::ZERO;
                        for (weights, transform) in &terms {
                            let w = &weights[p * np..(p + 1) * np];
                            for (&a, &b) in w.iter().zip(&transform[other * np..(other + 1) * np]) {
                                acc += a * b;
                            }
                        }
                        acc
                    })
                    .collect()
            })
            .collect();
        for (p, row) in rows.iter().enumerate() {
            for (other, &value) in row.iter().enumerate() {
                let mut entry = matrix.get(p, other) + value;
                if q == 0 {
                    entry =
                        entry - C::real(setup.average[p] * charges[other] / setup.cell.volume());
                }
                matrix.set(p, other, entry);
            }
        }
        asymmetry = asymmetry.max(matrix.anti_hermitian_norm());
        matrix.hermitize();
    }
    Ok((out, asymmetry, tail))
}

/// Fit the pair densities of every k-pair and sum the nuclear attraction.
///
/// [`run_pairs`] with [`Pairs::All`].
///
/// # Errors
/// Returns [`QError::InvalidInput`] for settings out of range or a
/// `one_electron` result of another problem, [`QError::MemoryExceeded`] when
/// the tensors do not fit the budget, [`QError::Numeric`] when no auxiliary
/// function survives the metric floor, and propagates cancellation.
pub fn run(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    one_electron: &OneElectron,
    settings: &Settings,
) -> Result<Fitted> {
    run_pairs(ctx, cell, kpoints, one_electron, settings, Pairs::All)
}

/// Fit the pair densities of the k-pairs `pairs` and sum the nuclear
/// attraction.
///
/// The tensors of the pairs left out are neither summed nor stored, and
/// [`Fitted::block`] refuses them. The metric is summed and factorised for
/// every transfer of the mesh whichever pairs are asked for, so
/// [`Fitted::rank`], the nuclear attraction, the estimates and every tensor
/// that is built are the bits [`run`] gives.
///
/// # Errors
/// As [`run`]; the memory admitted is that of the pairs asked for.
#[allow(clippy::too_many_lines)] // Metric, three-index rows, cell averages, factorisation: in order.
pub fn run_pairs(
    ctx: &Ctx,
    cell: &Cell<'_>,
    kpoints: &KPoints,
    one_electron: &OneElectron,
    settings: &Settings,
    pairs: Pairs,
) -> Result<Fitted> {
    let held = pairs;
    let storage = settings.pair_storage;
    settings.validate()?;
    let ctx = ctx.child("gbloch/fitting");
    let (nbf, nk) = (cell.basis().n_functions(), kpoints.len());
    if one_electron.overlap.len() != nk || one_electron.overlap.iter().any(|s| s.rows() != nbf) {
        return Err(QError::InvalidInput {
            field: "gbloch.fitting.one_electron".into(),
            message: "the overlap matrices are not those of this cell and mesh".into(),
        });
    }
    let naux = cell.auxiliary().n_functions();
    let layout = Layout::new(kpoints, held, storage)?;
    let tensor_bytes = match storage {
        PairStorage::Every => formal_bytes_for(held, nk, naux, nbf)?,
        PairStorage::Unique => tensor_bytes_of([layout.stored.len(), 1], naux, nbf)?,
    };
    // The unfitted rows and the fitted tensors are alive together at the end.
    let _memory = Reservation::new(&ctx, tensor_bytes.saturating_mul(2))?;
    let build = Build::new(&layout, kpoints)?;
    let setup = Setup::new(cell, kpoints, *settings, &build)?;
    let np_max = setup.points.iter().map(Vec::len).max().unwrap_or(0);
    let _work = Reservation::new(&ctx, work_bytes(setup.needed.len(), nk, naux, np_max)?)?;
    // A range-separated fit holds the bare weights beside the attenuated ones.
    let _bare = match setup.split {
        Some(_) => Some(Reservation::new(
            &ctx,
            work_bytes(setup.needed.len(), 0, naux, np_max)?,
        )?),
        None => None,
    };

    let ns = setup.shells.len();
    let table_rows = setup.aux.len() + 1;
    let _table = Reservation::new(&ctx, (8 * (ns * (ns + 1) / 2) * table_rows) as u64)?;
    let (metric, metric_asymmetry, metric_tail) = metric(&ctx, &setup)?;
    // `L_Pνμ(k_j, k_i) = conj(L_Pμν(k_i, k_j))`, because the auxiliary functions
    // are real: only shell pairs with `j ≤ i` are summed, and the rest mirrored.
    let pairs: Vec<(usize, usize)> = (0..ns).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
    let blocks: Vec<PairRows> = pairs
        .par_iter()
        .map(|&(i, j)| pair_rows(&ctx, &setup, i, j))
        .collect::<Result<Vec<_>>>()?;

    let nrows = naux + 1;
    let offsets = cell.basis().shell_offsets();
    let nstored = layout.stored.len();
    let mut rows = vec![vec![C::ZERO; nrows * nbf * nbf]; nstored];
    let mut short_range_tail = metric_tail;
    let mut real_space_cutoff = 0.0_f64;
    // What each three-centre sum leaves out, read by the energy bound alone:
    // the short-range remainders of the pair and, per unit of the two
    // integrated magnitudes, the reciprocal terms beyond the cutoff.
    let beyond = |cutoff: f64| {
        (2.0 / PI)
            * (PI * setup.exponent).sqrt()
            * qemicore_tensor::special::erfc(cutoff / (2.0 * setup.exponent.sqrt()))
    };
    let reciprocal_unit = beyond(settings.reciprocal_cutoff());
    let mut row_mass: Vec<f64> = setup
        .aux
        .iter()
        .map(|s| Envelope::value(s).mass())
        .collect();
    row_mass.push(setup.nuclei.iter().map(|n| n.prims[0].1).sum());
    let mut table = Vec::with_capacity(pairs.len() * table_rows);
    for block in &blocks {
        for (&short, &mass) in block.tails.iter().zip(&row_mass) {
            table.push(short + block.mass * mass * reciprocal_unit);
        }
    }
    let largest_mass = row_mass[..table_rows - 1]
        .iter()
        .fold(0.0_f64, |m, &v| m.max(v));
    let metric_remainder = metric_tail
        + largest_mass * largest_mass * beyond(setup.metric_cutoff())
        + metric_asymmetry;
    for (&(i, j), block) in pairs.iter().zip(&blocks) {
        let (ni, nj) = (setup.shells[i].size, setup.shells[j].size);
        short_range_tail = short_range_tail.max(block.tail);
        real_space_cutoff = real_space_cutoff.max(block.reach);
        for (target, &(own, partner, conjugated)) in rows.iter_mut().zip(&build.sources) {
            for row in 0..nrows {
                for a in 0..ni {
                    for b in 0..nj {
                        let (mu, nu) = (offsets[i] + a, offsets[j] + b);
                        target[(row * nbf + mu) * nbf + nu] =
                            block.data[((own * nrows + row) * ni + a) * nj + b];
                        if i != j {
                            let value = block.data[((partner * nrows + row) * ni + a) * nj + b];
                            target[(row * nbf + nu) * nbf + mu] =
                                if conjugated { value.conj() } else { value };
                        }
                    }
                }
            }
        }
    }
    drop(blocks);

    // Remove the cell average of the short-range potentials at q = 0.
    let volume = cell.volume();
    let mut attraction: Vec<Option<CMatrix>> = vec![None; nk];
    for (k, slot) in attraction.iter_mut().enumerate() {
        let Some((kept, Relation::Same)) = layout.find(k, k) else {
            continue;
        };
        let target = &mut rows[kept];
        let overlap = one_electron.overlap[k].as_slice();
        for (row, &average) in setup.average.iter().enumerate() {
            // A range-separated fit took the average out pair by pair,
            // against the charge of what it summed in real space.
            if average == 0.0 || setup.split.is_some() {
                continue;
            }
            let slab = &mut target[row * nbf * nbf..(row + 1) * nbf * nbf];
            for (slot, &s) in slab.iter_mut().zip(overlap) {
                *slot = *slot - s.scale(average / volume);
            }
        }
        let mut v = CMatrix::zeros(nbf, nbf);
        for (slot, &value) in v.as_mut_slice().iter_mut().zip(&target[naux * nbf * nbf..]) {
            *slot = -value;
        }
        v.hermitize();
        *slot = Some(v);
    }
    // `V(−k) = conj(V(k))` where the pair `(k, k)` is read from `(−k, −k)`.
    let mut nuclear = Vec::with_capacity(nk);
    for (k, own) in attraction.iter().enumerate() {
        if let Some(v) = own {
            nuclear.push(v.clone());
            continue;
        }
        let mut v = layout
            .inverse
            .get(k)
            .and_then(|&other| attraction[other].clone())
            .ok_or_else(|| QError::Internal {
                location: "gbloch::fitting::run_pairs".into(),
                message: "a set of k-pairs without its diagonal".into(),
            })?;
        for value in v.as_mut_slice() {
            *value = value.conj();
        }
        nuclear.push(v);
    }

    let mut factors = Vec::with_capacity(metric.len());
    for matrix in &metric {
        ctx.check_cancelled()?;
        let largest = (0..naux)
            .map(|n| matrix.get(n, n).re)
            .fold(0.0_f64, f64::max);
        // A direction of the metric with pivot λ returns the error δ of the
        // three-index sums as δ²/λ in every fitted integral, so no pivot below
        // δ itself is kept, whatever the relative floor says.
        let noise = settings.short_range_threshold.max(settings.pair_threshold);
        let floor = (settings.metric_threshold * largest).max(noise);
        factors.push(Cholesky::factor(matrix, floor)?);
    }
    if storage == PairStorage::Unique {
        // A tensor rebuilt from a related pair of the opposite transfer is in
        // the fitting basis of that transfer, conjugated. The metric of −q is
        // the conjugate of that of q up to the error of its sums; the factor
        // of −q is made the conjugate of that of q exactly, pivot order and
        // retained count with it, so every tensor of one transfer, kept or
        // rebuilt, is in one fitting basis.
        for k in 0..nk {
            let (q, back) = (kpoints.transfer(0, k), kpoints.transfer(k, 0));
            if q < back {
                factors[back] = factors[q].conjugate();
            }
        }
    }
    let pairs: Vec<usize> = (0..nstored).collect();
    let three_index: Vec<Vec<C>> = pairs
        .par_iter()
        .map(|&kp| {
            ctx.check_cancelled()?;
            let (ki, kj) = layout.stored[kp];
            let factor = &factors[kpoints.transfer(ki, kj)];
            let rank = factor.pivots.len();
            let mut out = vec![C::ZERO; rank * nbf * nbf];
            let mut column = vec![C::ZERO; rank];
            for pair in 0..nbf * nbf {
                factor.forward(&rows[kp], nbf * nbf, pair, &mut column);
                for (r, &value) in column.iter().enumerate() {
                    out[r * nbf * nbf + pair] = value;
                }
            }
            Ok(out)
        })
        .collect::<Result<Vec<_>>>()?;

    let cutoff = settings.reciprocal_cutoff();
    let mass = setup.aux_mass.iter().fold(1.0_f64, |m, &v| m.max(v));
    Ok(Fitted {
        nbf,
        nk,
        pairs: held,
        storage,
        layout,
        three_index,
        rank: factors.iter().map(|f| f.pivots.len()).collect(),
        auxiliary_functions: naux,
        nuclear,
        metric_asymmetry,
        short_range_tail,
        reciprocal_tail: mass
            * (2.0 / PI)
            * (PI * setup.exponent).sqrt()
            * qemicore_tensor::special::erfc(cutoff / (2.0 * setup.exponent.sqrt())),
        reciprocal_vectors: np_max,
        tensor_bytes,
        separation: match settings.fit {
            FitScheme::Compensated => None,
            FitScheme::RangeSeparated { omega } => {
                let primitives = |shells: &[ShellData]| shells.iter().map(|s| s.prims.len()).sum();
                Some(Separation {
                    omega,
                    real_space_cutoff,
                    plane_wave_cutoff: cutoff,
                    compact_primitives: primitives(&setup.ket),
                    diffuse_primitives: primitives(&setup.far),
                    bound: separation_bound(omega, real_space_cutoff, cutoff, volume),
                })
            }
        },
        remainders: Remainders {
            shell_of: shell_index(setup.shells.iter().map(|s| s.size)),
            aux_shell_of: shell_index(setup.aux.iter().map(|s| s.size)),
            rows: table_rows,
            table,
            metric: metric_remainder,
            factors,
        },
    })
}

/// The shell of each function of shells of the given sizes, in order.
fn shell_index(sizes: impl Iterator<Item = usize>) -> Vec<usize> {
    sizes
        .enumerate()
        .flat_map(|(shell, size)| std::iter::repeat_n(shell, size))
        .collect()
}

/// `16 N_k² (N_aux + 1) N²` bytes, the fitted tensors over every k-pair:
/// [`formal_bytes_for`] with [`Pairs::All`].
///
/// # Errors
/// Returns [`QError::Unsupported`] if the count does not fit a `u64`.
pub fn formal_bytes(nk: usize, naux: usize, nbf: usize) -> Result<u64> {
    formal_bytes_for(Pairs::All, nk, naux, nbf)
}

/// Bytes of the fitted tensors over the k-pairs `pairs`:
/// `16 N_pairs (N_aux + 1) N²`, with `N_pairs = N_k²` for [`Pairs::All`] and
/// `N_k` for [`Pairs::Diagonal`]. The fit admits twice this, the unfitted
/// rows and the fitted tensors being alive together, and
/// [`work_bytes_for`] beside it.
///
/// # Errors
/// Returns [`QError::Unsupported`] if the count does not fit a `u64`.
pub fn formal_bytes_for(pairs: Pairs, nk: usize, naux: usize, nbf: usize) -> Result<u64> {
    tensor_bytes_of(pairs.factors(nk), naux, nbf)
}

/// Number of tensors a fit of `pairs` on `kpoints` keeps in memory with
/// `storage`: [`Pairs::count`] for [`PairStorage::Every`], one per set of
/// pairs related by transposition and time reversal for
/// [`PairStorage::Unique`].
///
/// # Errors
/// Returns [`QError::Unsupported`] for [`PairStorage::Unique`] on a mesh that
/// does not hold `−k` for every `k`.
pub fn stored_pairs(kpoints: &KPoints, pairs: Pairs, storage: PairStorage) -> Result<usize> {
    Ok(Layout::new(kpoints, pairs, storage)?.stored.len())
}

/// Bytes of the fitted tensors a fit of `pairs` on `kpoints` keeps with
/// `storage`: `16 (N_aux + 1) N²` times [`stored_pairs`]. The fit admits
/// twice this.
///
/// # Errors
/// As [`stored_pairs`] and [`formal_bytes_for`].
pub fn stored_bytes(
    kpoints: &KPoints,
    pairs: Pairs,
    storage: PairStorage,
    naux: usize,
    nbf: usize,
) -> Result<u64> {
    tensor_bytes_of([stored_pairs(kpoints, pairs, storage)?, 1], naux, nbf)
}

/// `16 · count · (N_aux + 1) N²` with the count given as two factors.
fn tensor_bytes_of([first, second]: [usize; 2], naux: usize, nbf: usize) -> Result<u64> {
    [first, second, naux + 1, nbf, nbf]
        .iter()
        .try_fold(16_u64, |acc, &n| acc.checked_mul(n as u64))
        .ok_or_else(|| QError::Unsupported {
            what: "fitted tensors beyond the addressable range".into(),
            hint: Some("reduce the k-mesh, the basis or the auxiliary basis".into()),
        })
}

/// Bytes of the reciprocal weights and metrics held during a fit of the
/// k-pairs `pairs`, with `np_max` the most reciprocal vectors of one transfer:
/// `16 N_q (N_aux + 1) np_max` for the weights, with `N_q` the transfers those
/// pairs carry (`N_k` for [`Pairs::All`], one for [`Pairs::Diagonal`]), and
/// `32 N_k N_aux²` for the metrics, which are built for every transfer.
///
/// # Errors
/// Returns [`QError::Unsupported`] if the count does not fit a `u64`.
pub fn work_bytes_for(pairs: Pairs, nk: usize, naux: usize, np_max: usize) -> Result<u64> {
    let transfers = match pairs {
        Pairs::All => nk,
        Pairs::Diagonal => nk.min(1),
    };
    work_bytes(transfers, nk, naux, np_max)
}

/// Bytes of the reciprocal weights of `transfers` momentum transfers and of
/// the metrics of all `nk` held during the fit.
fn work_bytes(transfers: usize, nk: usize, naux: usize, np_max: usize) -> Result<u64> {
    let weights = [transfers, naux + 1, np_max];
    let metrics = [nk, naux, naux];
    let product = |dims: &[usize]| {
        dims.iter()
            .try_fold(16_u64, |acc, &n| acc.checked_mul(n as u64))
    };
    product(&weights)
        .zip(product(&metrics))
        .and_then(|(a, b)| a.checked_add(b.checked_mul(2)?))
        .ok_or_else(|| QError::Unsupported {
            what: "fitting workspace beyond the addressable range".into(),
            hint: Some("reduce the k-mesh, the cell or the auxiliary basis".into()),
        })
}
