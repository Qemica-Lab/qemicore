//! Hermite seeds of the Gaussian-geminal operators, for `crate::f12`.
//!
//! A Gaussian geminal `e^{−ω r₁₂²}` is separable and its integral between two
//! spherical Gaussian distributions of exponents `p` and `q` a distance `R`
//! apart is elementary. Integrating the first electron and then the second,
//!
//! ```text
//! ∫∫ e^{−p|r₁−P|²} e^{−ω r₁₂²} e^{−q|r₂−Q|²} = π³ [pq + (p+q)ω]^{−3/2} e^{−ρ R²},
//!                                            ρ = αω/(α + ω),  α = pq/(p + q).
//! ```
//!
//! The contraction of [`super::coulomb_seeded`] multiplies every table by
//! `2π^{5/2}/(pq√(p+q))` and raises Hermite indices with `α`, so each
//! operator below is handed to it as seeds `sₙ` with
//! `R⁽ⁿ⁾₀₀₀ = (−2α)ⁿ sₙ · 2π^{5/2}/(pq√(p+q))`, and `R⁽ⁿ⁾₀₀₀` is
//! `(2 d/dR²)ⁿ` of the spherical integral. With `T = R²`:
//!
//! * **`e^{−ω r²}`**: `sₙ = (√π/2) α (α+ω)^{−3/2} (ρ/α)ⁿ e^{−ρT}`.
//! * **`e^{−ω r²}/r`**: writing `1/r` as `(2/√π)∫₀^∞ e^{−u² r²} du`, the
//!   geminal integral at exponent `u² + ω` and the substitution
//!   `t² = u²/(β + u²)`, `β = α + ω`, give the spherical integral
//!   `2π^{5/2}/((p+q)^{3/2} β) · e^{−aT} F₀(bT)` with `a = αω/β`,
//!   `b = α²/β` (`a + b = α`). Its `n`-th `T` derivative is a binomial sum
//!   by Leibniz's rule, and
//!   `sₙ = (α/β) e^{−aT} Σₖ C(n,k) (ω/β)^{n−k} (α/β)^k F_k(bT)`: positive
//!   terms only, and the Coulomb seed `F_n(αT)` at `ω = 0`.
//! * **`r² e^{−λ r²}`**: minus the `λ` derivative of the geminal integral,
//!   `K e^{−ρT}(c₀ + c₁T)` with `c₀ = 3/(2(α+λ))`, `c₁ = α²/(α+λ)²`, so
//!   `sₙ = (√π/2) α (α+λ)^{−3/2} e^{−ρT} [(ρ/α)ⁿ(c₀ + c₁T) − n (ρ/α)^{n−1} c₁/α]`.
//!
//! Each is linear in its expansion coefficient, so an operator that is a sum
//! of terms seeds the recurrence with the sum of their seeds. Everything after
//! the seed — the recurrence, the Hermite expansion coefficients, the
//! two-step contraction, the normalisation and the solid-harmonic transform —
//! is the Coulomb engine's own path.

use qemicore_basis::Shell;
use qemicore_tensor::dual::Real;

use super::{Distribution, HermiteSeed, RTable, coulomb_seeded, radial_table_into, to_pure_4};
use crate::boys::boys_ladder_real_into;

/// `√π / 2`.
const HALF_SQRT_PI: f64 = 0.886_226_925_452_758;

/// Which radial factor multiplies each Gaussian term `c e^{−ω r₁₂²}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GeminalKind {
    /// `Σ c e^{−ω r²}`.
    Plain,
    /// `Σ c e^{−ω r²} / r`.
    OverR12,
    /// `Σ c r² e^{−ω r²}`.
    R12Squared,
}

/// A sum of Gaussian-geminal terms `(c, ω)` with one radial factor.
#[derive(Debug, Clone, Copy)]
pub(crate) struct GeminalSeed<'a> {
    pub(crate) kind: GeminalKind,
    pub(crate) terms: &'a [(f64, f64)],
}

impl<R: Real> HermiteSeed<R> for GeminalSeed<'_> {
    fn fill(
        &self,
        r: &mut RTable<R>,
        boys: &mut Vec<R>,
        seeds: &mut Vec<R>,
        tmax: usize,
        p: f64,
        q: f64,
        pq: [R; 3],
    ) {
        let alpha = p * q / (p + q);
        let t = pq[0] * pq[0] + pq[1] * pq[1] + pq[2] * pq[2];
        seeds.clear();
        seeds.resize(tmax + 1, R::ZERO);
        for &(c, omega) in self.terms {
            match self.kind {
                GeminalKind::Plain => {
                    let beta = alpha + omega;
                    let ratio = omega / beta; // ρ/α
                    let base = R::from_f64(c * HALF_SQRT_PI * alpha / (beta * beta.sqrt()))
                        * (-(R::from_f64(alpha * ratio) * t)).exp();
                    let mut scale = 1.0;
                    for seed in seeds.iter_mut() {
                        *seed += base * R::from_f64(scale);
                        scale *= ratio;
                    }
                }
                GeminalKind::OverR12 => {
                    let beta = alpha + omega;
                    let (w, v) = (omega / beta, alpha / beta);
                    boys_ladder_real_into(boys, tmax, R::from_f64(alpha * v) * t);
                    let base = R::from_f64(c * v) * (-(R::from_f64(alpha * w) * t)).exp();
                    for (n, seed) in seeds.iter_mut().enumerate() {
                        // Σₖ C(n,k) w^{n−k} v^k F_k, binomial built up in k.
                        let mut binomial = 1.0;
                        let mut acc = R::ZERO;
                        for (k, &f) in boys.iter().enumerate().take(n + 1) {
                            let weight = binomial
                                * w.powi(i32::try_from(n - k).unwrap_or(i32::MAX))
                                * v.powi(i32::try_from(k).unwrap_or(i32::MAX));
                            acc += R::from_f64(weight) * f;
                            binomial = binomial * (n - k) as f64 / (k + 1) as f64;
                        }
                        *seed += base * acc;
                    }
                }
                GeminalKind::R12Squared => {
                    let beta = alpha + omega;
                    let ratio = omega / beta;
                    let (c0, c1) = (1.5 / beta, alpha * alpha / (beta * beta));
                    let base = R::from_f64(c * HALF_SQRT_PI * alpha / (beta * beta.sqrt()))
                        * (-(R::from_f64(alpha * ratio) * t)).exp();
                    let linear = R::from_f64(c0) + R::from_f64(c1) * t;
                    let mut scale = 1.0; // (ρ/α)ⁿ
                    let mut lower = 0.0; // n (ρ/α)^{n−1}
                    for (n, seed) in seeds.iter_mut().enumerate() {
                        *seed +=
                            base * (R::from_f64(scale) * linear - R::from_f64(lower * c1 / alpha));
                        lower = (n + 1) as f64 * scale;
                        scale *= ratio;
                    }
                }
            }
        }
        radial_table_into(r, seeds, tmax, alpha, pq);
    }
}

/// One contracted shell-quartet block `(ij|g|kl)` over a geminal operator,
/// laid out like [`super::eri_block`]'s: row-major over the four shells'
/// functions, pure shells transformed.
pub(crate) fn geminal_block(
    seed: GeminalSeed<'_>,
    si: &Shell,
    sj: &Shell,
    sk: &Shell,
    sl: &Shell,
) -> Vec<f64> {
    let (bra, ket) = (Distribution::pair(si, sj), Distribution::pair(sk, sl));
    let [a, b] = bra.centres();
    let [c, d] = ket.centres();
    let out = coulomb_seeded(&seed, &bra, &ket, [a, b, c, d]);
    to_pure_4(&out, [Some(si), Some(sj), Some(sk), Some(sl)])
}
