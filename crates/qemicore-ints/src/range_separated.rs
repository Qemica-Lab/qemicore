//! Two-electron integrals over the range-separated Coulomb operators.
//!
//! A range-separated hybrid functional splits the electron repulsion as
//!
//! ```text
//! 1/r₁₂ = erf(ω r₁₂)/r₁₂ + erfc(ω r₁₂)/r₁₂
//! ```
//!
//! and treats the exchange of the two parts differently: the long-range part
//! (the first, finite at `r₁₂ = 0` and `1/r₁₂` at large separation) by exact
//! exchange, the short-range part mostly by a density functional. This module
//! evaluates `(μν|λσ)` over either part in the native McMurchie–Davidson
//! engine, stores them densely or contracts them integral-direct, and composes
//! the exchange of a range-separated hybrid into a single
//! [`TwoElectron`] provider ([`Hybrid`]).
//!
//! # The integral, derived
//!
//! Both parts are superpositions of Gaussian geminals:
//!
//! ```text
//! erf(ω r)/r = (2/√π) ∫₀^ω e^{−u² r²} du,        1/r = (2/√π) ∫₀^∞ e^{−u² r²} du.
//! ```
//!
//! The Coulomb integral between two spherical Gaussian distributions of
//! exponents `p` and `q` a distance `R` apart follows from the second line by
//! the substitution `t² = u²/(α + u²)`, `α = pq/(p + q)`, which maps
//! `u ∈ [0, ∞)` onto `t ∈ [0, 1)` and gives
//! `2π^{5/2}/(pq√(p+q)) · F₀(α R²)` with the Boys function
//! `F₀(x) = ∫₀¹ e^{−x t²} dt`. Stopping the `u` integral at `ω` stops the `t`
//! integral at `t_max = ω/√(α + ω²)`, and rescaling `t = t_max s` gives
//!
//! ```text
//! ∫₀^{t_max} e^{−α R² t²} dt = θ F₀(α′ R²),     α′ = α ω²/(α + ω²),   θ = √(α′/α).
//! ```
//!
//! So the long-range integral is the Coulomb one with the reduced exponent in
//! the Boys argument replaced by `α′` and the prefactor multiplied by `θ`.
//! Hermite Gaussians of higher order are derivatives of the spherical one with
//! respect to its centre, and differentiating `θ F₀(α′ R²)` brings down
//! `−2α′` where the Coulomb integral brings down `−2α`:
//!
//! ```text
//! R⁽ⁿ⁾₀₀₀ = θ (−2α′)ⁿ Fₙ(α′ R²)                       (long range)
//! R⁽ⁿ⁾₀₀₀ = (−2α)ⁿ Fₙ(α R²) − θ (−2α′)ⁿ Fₙ(α′ R²)     (short range)
//! ```
//!
//! after which the recurrences, the Hermite expansion coefficients, the
//! contraction and the solid-harmonic transformation are the Coulomb engine's,
//! shared and not copied. `ω → ∞` gives `α′ → α`, `θ → 1`: the Coulomb
//! integral. `ω → 0` gives `θ → ω/√α`: the long-range integral vanishes
//! linearly, as `(2ω/√π) S_μν S_λσ`, the operator having become the constant
//! `2ω/√π`.
//!
//! The short-range seed is a difference of two Boys ladders. Where the two
//! nearly cancel — `ω` large against the exponents — the result keeps the
//! absolute accuracy of the Coulomb integral and loses relative accuracy
//! accordingly. That is the regime where the short-range integral is itself
//! negligible beside the long-range one.
//!
//! # Screening
//!
//! Both operators are positive definite (their Fourier transforms are
//! `(4π/k²) e^{−k²/4ω²}` and `(4π/k²)(1 − e^{−k²/4ω²})`), so the Schwarz
//! inequality holds with the operator's own diagonal, `√(μν|μν)` over that
//! operator, and that is what every path here screens with.
//!
//! # What is here and what is not
//!
//! * [`run`]: the dense `n⁴` array, laid out like
//!   [`IntegralEngine::eri_dense`](crate::IntegralEngine::eri_dense)'s.
//! * [`direct`]: an integral-direct handle ([`Direct`]) over the operator.
//! * [`quartet`]: one shell-quartet block.
//! * [`Hybrid`]: `J` from one provider and the exchange
//!   `c_SR K^{SR} + c_LR K^{LR}` composed from it and a long-range provider.
//!
//! Not here: density-fitted (three-index) attenuated integrals, analytic
//! nuclear derivatives of the attenuated integrals, and the recorded
//! density-weighted screening of [`crate::screening`], which a handle over an
//! attenuated operator refuses.

use qemicore_basis::{BasisSet, Shell};
use qemicore_common::ctx::Ctx;
use qemicore_common::{QError, Result};
use qemicore_tensor::dense::Matrix;
use qemicore_tensor::mean_field::{SpinPair, TwoElectron};

use crate::backend::native::{Interaction, check_angular_momentum, eri_block_with, eri_dense_with};
use crate::direct::Direct;
use crate::engine::Screening;

/// Which part of the split Coulomb operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Range {
    /// `erf(ω r₁₂)/r₁₂`.
    Long,
    /// `erfc(ω r₁₂)/r₁₂`.
    Short,
}

/// One part of the range-separated Coulomb operator, with its `ω` checked.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Attenuation {
    omega: f64,
    range: Range,
}

impl Attenuation {
    /// `erf(ω r₁₂)/r₁₂`, with `omega` in inverse Bohr.
    ///
    /// # Errors
    /// Refuses an `omega` that is not finite and positive: zero is no
    /// operator at all, and the full Coulomb operator is the engine's own
    /// path, not the limit of this one.
    pub fn long_range(omega: f64) -> Result<Self> {
        Self::new(omega, Range::Long)
    }

    /// `erfc(ω r₁₂)/r₁₂`, with `omega` in inverse Bohr.
    ///
    /// # Errors
    /// As [`Self::long_range`].
    pub fn short_range(omega: f64) -> Result<Self> {
        Self::new(omega, Range::Short)
    }

    fn new(omega: f64, range: Range) -> Result<Self> {
        if !(omega.is_finite() && omega > 0.0) {
            return Err(QError::InvalidInput {
                field: "integrals.range_separation.omega".into(),
                message: format!(
                    "the range-separation parameter must be finite and positive, in inverse \
                     Bohr; got {omega}"
                ),
            });
        }
        Ok(Self { omega, range })
    }

    /// The range-separation parameter, in inverse Bohr.
    #[must_use]
    pub fn omega(&self) -> f64 {
        self.omega
    }

    /// Which part of the operator.
    #[must_use]
    pub fn range(&self) -> Range {
        self.range
    }

    fn interaction(self) -> Interaction {
        match self.range {
            Range::Long => Interaction::LongRange(self.omega),
            Range::Short => Interaction::ShortRange(self.omega),
        }
    }
}

/// All two-electron integrals `(μν|λσ)` over one part of the range-separated
/// operator, as a flat `nbf⁴` array indexed by [`crate::eri_index`].
///
/// The enumeration, batching, parallel evaluation and scatter are the Coulomb
/// engine's ([`crate::MdEngine`]'s dense build), so the result does not
/// depend on the thread count. Quartets whose Schwarz bound over this operator
/// falls below `screening.threshold` are left at zero.
///
/// The size ceiling is the memory budget's: the array is `8 nbf⁴` bytes and is
/// checked against `ctx.memory()` before it is allocated — about 150 functions
/// at the 4 GiB default. Past that, use [`direct`].
///
/// # Errors
/// Refuses angular momentum above the engine's bound, an array over the
/// memory budget, and cancellation.
pub fn run(
    ctx: &Ctx,
    basis: &BasisSet,
    attenuation: Attenuation,
    screening: Screening,
) -> Result<Vec<f64>> {
    check_angular_momentum(basis)?;
    eri_dense_with(ctx, basis, screening, attenuation.interaction())
}

/// An integral-direct handle over one part of the range-separated operator.
///
/// Every build through it re-evaluates the surviving shell quartets over the
/// attenuated operator and digests them exactly as the Coulomb handle does;
/// `O(n²)` memory. Wrap it in [`crate::Repulsion::Direct`] to use it as a
/// [`TwoElectron`] provider.
///
/// # Errors
/// Refuses angular momentum above the engine's bound, and propagates
/// cancellation from the Schwarz pass.
pub fn direct(
    ctx: &Ctx,
    basis: &BasisSet,
    attenuation: Attenuation,
    screening: Screening,
) -> Result<Direct> {
    check_angular_momentum(basis)?;
    Direct::with_interaction(ctx, basis, screening, attenuation.interaction())
}

/// One contracted shell-quartet block `(ij|kl)` over one part of the
/// range-separated operator, row-major over the four shells' functions.
///
/// # Errors
/// Refuses angular momentum above the engine's bound.
pub fn quartet(attenuation: Attenuation, shells: [&Shell; 4]) -> Result<Vec<f64>> {
    if let Some(shell) = shells
        .iter()
        .find(|s| s.l > crate::backend::native::mcmurchie_davidson::MAX_ANGULAR_MOMENTUM)
    {
        return Err(QError::Unsupported {
            what: format!("angular momentum l = {}", shell.l),
            hint: Some(format!(
                "the McMurchie-Davidson engine is bounded at l = {}",
                crate::backend::native::mcmurchie_davidson::MAX_ANGULAR_MOMENTUM
            )),
        });
    }
    let [si, sj, sk, sl] = shells;
    Ok(eri_block_with(attenuation.interaction(), si, sj, sk, sl))
}

/// The two-electron interaction of a range-separated hybrid: Coulomb from one
/// provider, and an exchange in which the short- and the long-range part of
/// the operator carry different weights.
///
/// With `K` the exchange matrix over `1/r₁₂` and `K^{LR}` the one over
/// `erf(ω r₁₂)/r₁₂`, the exchange this provider returns is
///
/// ```text
/// K_eff = c_SR K^{SR} + c_LR K^{LR} = c_SR K + (c_LR − c_SR) K^{LR}
/// ```
///
/// so that a driver forming `J − ½ K_eff` (restricted) or `J − K_eff` per spin
/// has formed the hybrid's `J − c_SR K^{SR} − c_LR K^{LR}`. **The weights are
/// already inside `K_eff`**: the functional contribution run beside this
/// provider must tell the driver to keep the provider's exchange whole (an
/// exact-exchange fraction of one), or the weights are applied twice.
///
/// The full exchange is not built when `c_SR` is zero. That the two providers
/// share an ordered basis, and that `long_range` really is the `erf` part for
/// the functional's `ω`, are the caller's statements: a provider behind a
/// trait object cannot be asked.
#[derive(Clone, Copy)]
pub struct Hybrid<'a> {
    coulomb: &'a dyn TwoElectron<Value = f64>,
    long_range: &'a dyn TwoElectron<Value = f64>,
    short_fraction: f64,
    long_fraction: f64,
}

impl std::fmt::Debug for Hybrid<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Hybrid")
            .field("short_fraction", &self.short_fraction)
            .field("long_fraction", &self.long_fraction)
            .finish_non_exhaustive()
    }
}

impl<'a> Hybrid<'a> {
    /// Compose `coulomb` (the full operator: `J`, and `K` when
    /// `short_fraction` is not zero) with `long_range` (the `erf` operator:
    /// `K^{LR}` only).
    ///
    /// # Errors
    /// Refuses a fraction outside `[0, 1]` or not finite.
    pub fn new(
        coulomb: &'a dyn TwoElectron<Value = f64>,
        long_range: &'a dyn TwoElectron<Value = f64>,
        short_fraction: f64,
        long_fraction: f64,
    ) -> Result<Self> {
        for (name, fraction) in [
            ("short_fraction", short_fraction),
            ("long_fraction", long_fraction),
        ] {
            if !(fraction.is_finite() && (0.0..=1.0).contains(&fraction)) {
                return Err(QError::InvalidInput {
                    field: format!("integrals.range_separation.{name}"),
                    message: format!(
                        "an exact-exchange fraction must be finite and in [0, 1]; got {fraction}"
                    ),
                });
            }
        }
        Ok(Self {
            coulomb,
            long_range,
            short_fraction,
            long_fraction,
        })
    }

    /// Weight of exact exchange over the short-range operator.
    #[must_use]
    pub fn short_fraction(&self) -> f64 {
        self.short_fraction
    }

    /// Weight of exact exchange over the long-range operator.
    #[must_use]
    pub fn long_fraction(&self) -> f64 {
        self.long_fraction
    }

    /// `c_SR K + (c_LR − c_SR) K^{LR}`, element by element.
    fn mix(&self, full: Option<&Matrix<f64>>, long: &Matrix<f64>) -> Result<Matrix<f64>> {
        let weight = self.long_fraction - self.short_fraction;
        let data: Vec<f64> = match full {
            Some(full) => {
                if full.rows() != long.rows() || full.cols() != long.cols() {
                    return Err(QError::InvalidInput {
                        field: "integrals.range_separation".into(),
                        message: "the Coulomb and the long-range provider returned exchange \
                                  matrices of different shapes"
                            .into(),
                    });
                }
                full.as_slice()
                    .iter()
                    .zip(long.as_slice())
                    .map(|(k, l)| self.short_fraction * k + weight * l)
                    .collect()
            }
            None => long.as_slice().iter().map(|l| weight * l).collect(),
        };
        Matrix::from_col_major(long.rows(), long.cols(), data)
    }

    /// The exchange of a density of any symmetry.
    fn exchange(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        let long = self.long_range.build_exchange_general(ctx, density)?;
        if self.short_fraction == 0.0 {
            self.mix(None, &long)
        } else {
            let full = self.coulomb.build_exchange_general(ctx, density)?;
            self.mix(Some(&full), &long)
        }
    }
}

impl TwoElectron for Hybrid<'_> {
    type Value = f64;

    /// Both parts are fixed linear maps of the density up to their declared
    /// screening, so history is reusable exactly when both providers say so.
    fn supports_density_differences(&self) -> bool {
        self.coulomb.supports_density_differences()
            && self.long_range.supports_density_differences()
    }

    fn build_g(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        let (j, k) = self.build_jk(ctx, density)?;
        j.axpy(-0.5, &k)
    }

    fn build_j(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.coulomb.build_j(ctx, density)
    }

    fn build_jk(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<(Matrix<f64>, Matrix<f64>)> {
        let long = self.long_range.build_exchange_general(ctx, density)?;
        if self.short_fraction == 0.0 {
            let j = self.coulomb.build_j(ctx, density)?;
            Ok((j, self.mix(None, &long)?))
        } else {
            let (j, full) = self.coulomb.build_jk(ctx, density)?;
            Ok((j, self.mix(Some(&full), &long)?))
        }
    }

    fn build_jk_pair(
        &self,
        ctx: &Ctx,
        alpha: &Matrix<f64>,
        beta: &Matrix<f64>,
    ) -> Result<SpinPair<f64>> {
        let long_alpha = self.long_range.build_exchange_general(ctx, alpha)?;
        let long_beta = self.long_range.build_exchange_general(ctx, beta)?;
        if self.short_fraction == 0.0 {
            Ok((
                self.coulomb.build_j(ctx, alpha)?,
                self.mix(None, &long_alpha)?,
                self.coulomb.build_j(ctx, beta)?,
                self.mix(None, &long_beta)?,
            ))
        } else {
            let (ja, ka, jb, kb) = self.coulomb.build_jk_pair(ctx, alpha, beta)?;
            Ok((
                ja,
                self.mix(Some(&ka), &long_alpha)?,
                jb,
                self.mix(Some(&kb), &long_beta)?,
            ))
        }
    }

    fn build_exchange_general(&self, ctx: &Ctx, density: &Matrix<f64>) -> Result<Matrix<f64>> {
        self.exchange(ctx, density)
    }
}
