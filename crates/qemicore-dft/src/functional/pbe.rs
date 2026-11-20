//! PBE exchange: the first functional here that reads the density gradient.
//!
//! A generalized gradient approximation multiplies the local exchange energy by
//! an enhancement factor depending on the reduced gradient
//! `s = |∇ρ| / (2 k_F ρ)`, which measures how fast the density varies on the
//! scale of its own Fermi wavelength. Where `s = 0` the density is locally
//! uniform and the LDA is recovered exactly.
//!
//! # Why PBE's form is what it is
//!
//! Perdew, Burke and Ernzerhof fixed every parameter from a known constraint
//! rather than a fit, which is why the functional has no empirical content and
//! why its two constants are worth naming:
//!
//! - `κ = 0.804` is the largest value for which the enhancement factor still
//!   satisfies the local Lieb–Oxford bound, `F_x ≤ 1 + κ`.
//! - `μ = 0.2195…` makes the small-`s` expansion cancel the second-order
//!   gradient expansion of *correlation*, so that the two together recover the
//!   linear response of the uniform electron gas.
//!
//! Both are consequences, not choices, and both are checkable: the tests below
//! assert the bound and the LDA limit rather than the numbers.

use super::dual::DensityScalar;
use super::kernel::scale_kernel;
use super::{DENSITY_CUTOFF, Density, Functional, Value};

/// `(3/4)(3/π)^{1/3}`, the Dirac exchange coefficient.
const DIRAC: f64 = 0.738_558_766_382_022_4;

/// The Lieb–Oxford-derived ceiling on the enhancement factor.
const KAPPA: f64 = 0.804;

/// The gradient coefficient, `β π² / 3` with PBE's `β`.
const MU: f64 = 0.219_514_972_764_517_1;

/// Density below which the gradient terms are not evaluated.
///
/// Higher than [`DENSITY_CUTOFF`] on purpose. The reduced gradient carries
/// `ρ^{-8/3}`, so in the tail it is the ratio of two quantities that are both
/// numerically noise, and the enhancement factor saturates at `1 + κ` there
/// regardless. Evaluating it anyway turns grid noise into a large multiplier on
/// a small number.
const GRADIENT_CUTOFF: f64 = 1e-10;

/// PBE exchange.
///
/// Spin-polarized by the same exact scaling relation the LDA uses:
/// `E_x[ρ_α, ρ_β] = ½(E_x[2ρ_α] + E_x[2ρ_β])`. Each channel is evaluated as a
/// closed-shell system at twice its own density — and, because `σ` is quadratic
/// in `∇ρ`, at *four* times its own `σ`. That factor of four is the one thing
/// here that is easy to get wrong and invisible afterwards, so it has its own
/// test.
#[derive(Debug, Clone, Copy, Default)]
pub struct PbeExchange;

/// Closed-shell PBE exchange energy density and its partials.
///
/// Returns `(e, ∂e/∂ρ, ∂e/∂σ)`.
fn closed_shell<T: DensityScalar>(rho: T, sigma: T, limiting: bool) -> (T, T, T) {
    if rho < T::from_f64(DENSITY_CUTOFF) {
        return (T::from_f64(0.0), T::from_f64(0.0), T::from_f64(0.0));
    }
    let cube_root = rho.cbrt();
    let local = -T::from_f64(DIRAC) * rho * cube_root;
    let local_slope = -(T::from_f64(4.0) / T::from_f64(3.0)) * T::from_f64(DIRAC) * cube_root;

    if rho < T::from_f64(GRADIENT_CUTOFF) || (sigma.value() <= 0.0 && !limiting) {
        return (local, local_slope, T::from_f64(0.0));
    }

    // s² = σ / (4 (3π²)^{2/3} ρ^{8/3}).
    let scale = T::from_f64(4.0)
        * (T::from_f64(3.0)
            * T::from_f64(std::f64::consts::PI)
            * T::from_f64(std::f64::consts::PI))
        .powf(2.0 / 3.0);
    let denominator = scale * rho.powf(8.0 / 3.0);
    let s2 = sigma / denominator;

    // F_x = 1 + κ − κ/u with u = 1 + μ s²/κ, so dF/ds² = μ/u².
    let u = T::from_f64(1.0) + T::from_f64(MU) * s2 / T::from_f64(KAPPA);
    let enhancement = T::from_f64(1.0) + T::from_f64(KAPPA) - T::from_f64(KAPPA) / u;
    let enhancement_slope = T::from_f64(MU) / (u * u);

    let e = local * enhancement;
    // ∂s²/∂ρ = −(8/3) s²/ρ.
    let d_rho = local_slope * enhancement
        + local * enhancement_slope * (-T::from_f64(8.0) / T::from_f64(3.0)) * s2 / rho;
    let d_sigma = local * enhancement_slope / denominator;
    (e, d_rho, d_sigma)
}

impl Functional for PbeExchange {
    fn name(&self) -> &'static str {
        "PBEx"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn exact_exchange(&self) -> f64 {
        0.0
    }

    fn evaluate(&self, density: &Density) -> Value {
        exchange(density, false)
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, |d| exchange(d, true))
    }
}

pub(super) fn exchange<T: DensityScalar>(density: &Density<T>, limiting: bool) -> Value<T> {
    // `½ e(2ρ_σ, 4σ_σσ)`, so `∂/∂ρ_σ = ∂e/∂ρ` and `∂/∂σ_σσ = 2 ∂e/∂σ`.
    let (e_alpha, d_rho_alpha, d_sigma_alpha) = closed_shell(
        T::from_f64(2.0) * density.rho_alpha,
        T::from_f64(4.0) * density.sigma_aa,
        limiting,
    );
    let (e_beta, d_rho_beta, d_sigma_beta) = closed_shell(
        T::from_f64(2.0) * density.rho_beta,
        T::from_f64(4.0) * density.sigma_bb,
        limiting,
    );

    Value {
        e: T::from_f64(0.5) * (e_alpha + e_beta),
        v_rho_alpha: d_rho_alpha,
        v_rho_beta: d_rho_beta,
        v_sigma_aa: T::from_f64(2.0) * d_sigma_alpha,
        v_sigma_ab: T::from_f64(0.0),
        v_sigma_bb: T::from_f64(2.0) * d_sigma_beta,
    }
}

/// PBE's `β`, fixed by the second-order gradient expansion of correlation in
/// the high-density limit.
const BETA: f64 = 0.066_724_550_603_149_22;

/// `γ = (1 − ln 2)/π²`, fixed by the second-order gradient expansion in the
/// *slowly varying* limit.
const GAMMA: f64 = 0.031_090_690_869_654_895;

/// Below this the gradient correction is switched off.
///
/// `A` diverges as the local correlation energy goes to zero, which it does in
/// the tail. The divergence is benign analytically — `H → 0` faster than `A`
/// grows — and is not benign in floating point, where `exp(−ε/γφ³) − 1` loses
/// every significant digit before `A` gets large.
const STIFFNESS_FLOOR: f64 = 1e-12;

/// PBE correlation.
///
/// The gradient correction `H` is built so that three limits hold exactly: it
/// vanishes for a uniform density, it cancels the logarithmic divergence of the
/// local correlation energy in the high-density limit, and it drives the
/// correlation energy to zero for a rapidly varying density. Those are the
/// constraints the tests check.
///
/// It is defined on top of PW92 and not on top of VWN. The two local
/// parametrizations agree closely, but `A` below is an exponential of the local
/// correlation energy divided by `γφ³`, so a different local functional does not
/// give a slightly different answer — it gives a functional PBE's constraints
/// were never derived for.
///
/// The PW92 constants are libxc's `LDA_C_PW_MOD`, the digits of Perdew's own
/// PBE routine and what libxc's `GGA_C_PBE` (and so PySCF's PBE) is built on;
/// this and PBE0 agree with libxc pointwise to rounding
/// (`tests/libxc_points.rs`).
#[derive(Debug, Clone, Copy, Default)]
pub struct PbeCorrelation;

/// `φ(ζ) = ½[(1+ζ)^{2/3} + (1−ζ)^{2/3}]` and `dφ/dζ`.
fn spin_factor<T: DensityScalar>(density: &Density<T>) -> (T, T) {
    // Form 1±zeta from spin fractions directly. Subtracting zeta from one
    // loses relative precision in a small minority channel, amplified by
    // the negative powers in the potential and its response.
    let total = density.total();
    let plus = (T::from_f64(2.0) * density.rho_alpha / total).max(T::ZERO);
    let minus = (T::from_f64(2.0) * density.rho_beta / total).max(T::ZERO);
    // Fixed empty-spin directions have zero change in this endpoint power.
    let power = |x: T| {
        if x.value() == 0.0 {
            T::ZERO
        } else {
            x.powf(2.0 / 3.0)
        }
    };
    let phi = T::from_f64(0.5) * (power(plus) + power(minus));
    // `φ'` diverges at |ζ| = 1; clamped because the density there is polarized
    // to machine precision and the derivative is multiplied by `1 − ζ`, which is
    // zero.
    let slope = if plus > T::from_f64(1e-12) && minus > T::from_f64(1e-12) {
        (T::from_f64(1.0) / T::from_f64(3.0)) * (plus.powf(-1.0 / 3.0) - minus.powf(-1.0 / 3.0))
    } else {
        T::from_f64(0.0)
    };
    (phi, slope)
}

impl Functional for PbeCorrelation {
    fn name(&self) -> &'static str {
        "PBEc"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn evaluate(&self, density: &Density) -> Value {
        correlation(density, false)
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, |d| correlation(d, true))
    }
}

pub(super) fn correlation<T: DensityScalar>(density: &Density<T>, limiting: bool) -> Value<T> {
    use super::lda::{pw92_energy, wigner_seitz};

    let rho = density.total();
    if rho < T::from_f64(DENSITY_CUTOFF) {
        return Value::default();
    }
    let zeta = density.zeta();
    let rs = wigner_seitz(rho);
    let (epsilon, d_epsilon_d_rs, d_epsilon_d_zeta) = pw92_energy(rs, zeta);

    // The local part, exactly PW92.
    let radial = (-rs / T::from_f64(3.0)) * d_epsilon_d_rs;
    let local = Value {
        e: rho * epsilon,
        v_rho_alpha: epsilon + radial + d_epsilon_d_zeta * (T::from_f64(1.0) - zeta),
        v_rho_beta: epsilon + radial - d_epsilon_d_zeta * (T::from_f64(1.0) + zeta),
        ..Value::default()
    };

    let sigma_total = density.sigma_aa + T::from_f64(2.0) * density.sigma_ab + density.sigma_bb;
    if rho < T::from_f64(GRADIENT_CUTOFF) || (sigma_total.value() <= 0.0 && !limiting) {
        return local;
    }
    let (phi, d_phi_d_zeta) = spin_factor(density);
    let phi3 = phi * phi * phi;

    // t² = σ / (4 φ² k_s² ρ²), with k_s² = 4 k_F/π and k_F = (3π²ρ)^{1/3}.
    // Collecting the powers, t² ∝ σ ρ^{-7/3} φ^{-2}.
    let k_f = (T::from_f64(3.0)
        * T::from_f64(std::f64::consts::PI)
        * T::from_f64(std::f64::consts::PI)
        * rho)
        .cbrt();
    let k_s2 = T::from_f64(4.0) * k_f / T::from_f64(std::f64::consts::PI);
    let t2 = sigma_total / (T::from_f64(4.0) * phi * phi * k_s2 * rho * rho);

    // A = (β/γ) / (exp(−ε/(γφ³)) − 1).
    let exponential = (-epsilon / (T::from_f64(GAMMA) * phi3)).exp();
    let gap = exponential - T::from_f64(1.0);
    if gap.abs() < T::from_f64(STIFFNESS_FLOOR) {
        return local;
    }
    let a = (T::from_f64(BETA) / T::from_f64(GAMMA)) / gap;

    let a_t2 = a * t2;
    let numerator = t2 * (T::from_f64(1.0) + a_t2);
    let denominator = T::from_f64(1.0) + a_t2 + a_t2 * a_t2;
    // y(1+y)=D-1. Above y=1, form the small complement explicitly
    // so directional derivatives do not subtract the saturated numerator
    // and denominator responses. Below it, retain the small-y product.
    let w = if a_t2.value() >= 1.0 {
        (T::from_f64(BETA) / T::from_f64(GAMMA)) / a * (T::ONE - T::ONE / denominator)
    } else {
        (T::from_f64(BETA) / T::from_f64(GAMMA)) * numerator / denominator
    };
    let h = T::from_f64(GAMMA) * phi3 * (T::from_f64(1.0) + w).ln();

    // Partials of H.
    let d_h_d_w = T::from_f64(GAMMA) * phi3 / (T::from_f64(1.0) + w);
    // With y=A t² and D=1+y+y², D-y(1+y)=1. Expanding
    // the quotient rule first subtracts O(y³) terms to recover O(y),
    // destroying the response in the low-density/high-gradient limit.
    let d_w_d_t2 = (T::from_f64(BETA) / T::from_f64(GAMMA)) * (T::ONE + T::from_f64(2.0) * a_t2)
        / (denominator * denominator);
    // D-(1+y)(1+2y)=-y(2+y); avoid cancellation also at small y.
    let d_w_d_a = if a_t2.value() >= 1.0 {
        // y³(2+y)=D²-(1+2y+3y²). The complement retains the
        // vanishing t² derivative when this coefficient saturates.
        -(T::from_f64(BETA) / T::from_f64(GAMMA)) / (a * a)
            * (T::ONE
                - (T::ONE + T::from_f64(2.0) * a_t2 + T::from_f64(3.0) * a_t2 * a_t2)
                    / (denominator * denominator))
    } else {
        -(T::from_f64(BETA) / T::from_f64(GAMMA)) * t2 * t2 * a_t2 * (T::from_f64(2.0) + a_t2)
            / (denominator * denominator)
    };
    let d_h_d_t2 = d_h_d_w * d_w_d_t2;
    let d_h_d_a = d_h_d_w * d_w_d_a;
    let d_h_d_phi_explicit =
        T::from_f64(3.0) * T::from_f64(GAMMA) * phi * phi * (T::from_f64(1.0) + w).ln();

    // A depends on ε and on φ.
    let d_a_d_epsilon = (T::from_f64(BETA) / T::from_f64(GAMMA)) * exponential
        / (gap * gap * T::from_f64(GAMMA) * phi3);
    let d_a_d_phi =
        -(T::from_f64(BETA) / T::from_f64(GAMMA)) * exponential * T::from_f64(3.0) * epsilon
            / (gap * gap * T::from_f64(GAMMA) * phi3 * phi);

    // ζ derivatives, shared by both spins up to the factor below.
    let d_epsilon_d_rho_shared = (-rs / (T::from_f64(3.0) * rho)) * d_epsilon_d_rs;
    let d_h_d_zeta = (d_h_d_phi_explicit + d_h_d_a * d_a_d_phi) * d_phi_d_zeta
        + d_h_d_t2 * (-T::from_f64(2.0) * t2 / phi) * d_phi_d_zeta
        + d_h_d_a * d_a_d_epsilon * d_epsilon_d_zeta;

    // ρ at fixed ζ: t² carries ρ^{-7/3}, and ε moves through rs.
    let d_h_d_rho = d_h_d_t2 * (-T::from_f64(7.0) / T::from_f64(3.0)) * t2 / rho
        + d_h_d_a * d_a_d_epsilon * d_epsilon_d_rho_shared;

    // e_H = ρ H, so v_σ = H + ρ ∂H/∂ρ_σ.
    let v_alpha = h + rho * (d_h_d_rho + d_h_d_zeta * (T::from_f64(1.0) - zeta) / rho);
    let v_beta = h + rho * (d_h_d_rho - d_h_d_zeta * (T::from_f64(1.0) + zeta) / rho);

    // σ enters only through σ_total, whose partials are (1, 2, 1).
    let d_h_d_sigma = if limiting && sigma_total.value() == 0.0 {
        d_h_d_t2 / (T::from_f64(4.0) * phi * phi * k_s2 * rho * rho)
    } else {
        d_h_d_t2 * t2 / sigma_total
    };
    Value {
        e: local.e + rho * h,
        v_rho_alpha: local.v_rho_alpha + v_alpha,
        v_rho_beta: local.v_rho_beta + v_beta,
        v_sigma_aa: rho * d_h_d_sigma,
        v_sigma_ab: T::from_f64(2.0) * rho * d_h_d_sigma,
        v_sigma_bb: rho * d_h_d_sigma,
    }
}

/// PBE: PBE exchange with PBE correlation.
#[derive(Debug, Clone, Copy, Default)]
pub struct Pbe;

impl Functional for Pbe {
    fn name(&self) -> &'static str {
        "PBE"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn exact_exchange(&self) -> f64 {
        0.0
    }

    fn evaluate(&self, density: &Density) -> Value {
        PbeExchange
            .evaluate(density)
            .plus(PbeCorrelation.evaluate(density))
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, |d| {
            exchange(d, true).plus(correlation(d, true))
        })
    }
}

/// PBE0: PBE with a quarter of its exchange replaced by the exact one.
///
/// The mixing fraction is `1/4`, argued from perturbation theory rather than
/// fitted. The driver keeps that fraction of Hartree–Fock exchange and this
/// supplies the rest.
#[derive(Debug, Clone, Copy, Default)]
pub struct Pbe0;

/// Fraction of exact exchange in PBE0.
const PBE0_EXACT: f64 = 0.25;

impl Functional for Pbe0 {
    fn name(&self) -> &'static str {
        "PBE0"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn exact_exchange(&self) -> f64 {
        PBE0_EXACT
    }

    fn evaluate(&self, density: &Density) -> Value {
        let mut exchange = PbeExchange.evaluate(density);
        // The driver has already kept `PBE0_EXACT` of the exact exchange, so the
        // semilocal part supplies what is left.
        let keep = 1.0 - PBE0_EXACT;
        exchange.e *= keep;
        exchange.v_rho_alpha *= keep;
        exchange.v_rho_beta *= keep;
        exchange.v_sigma_aa *= keep;
        exchange.v_sigma_ab *= keep;
        exchange.v_sigma_bb *= keep;
        exchange.plus(PbeCorrelation.evaluate(density))
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, |d| {
            scale_kernel(exchange(d, true), 1.0 - PBE0_EXACT).plus(correlation(d, true))
        })
    }
}

/// PBE exchange's gradient correction on its own.
#[derive(Debug, Clone, Copy, Default)]
pub struct PbeExchangeGradient;

fn exchange_gradient<T: DensityScalar>(density: &Density<T>) -> Value<T> {
    let full = exchange(density, true);
    let local = super::lda::slater(density);
    Value {
        e: full.e - local.e,
        v_rho_alpha: full.v_rho_alpha - local.v_rho_alpha,
        v_rho_beta: full.v_rho_beta - local.v_rho_beta,
        ..full
    }
}

impl Functional for PbeExchangeGradient {
    fn name(&self) -> &'static str {
        "PBEx-gradient"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn exact_exchange(&self) -> f64 {
        0.0
    }

    fn evaluate(&self, density: &Density) -> Value {
        let full = PbeExchange.evaluate(density);
        let local = super::lda::Slater.evaluate(density);
        Value {
            e: full.e - local.e,
            v_rho_alpha: full.v_rho_alpha - local.v_rho_alpha,
            v_rho_beta: full.v_rho_beta - local.v_rho_beta,
            ..full
        }
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, exchange_gradient)
    }
}

/// [`PbeExchangeGradient`], for the component registry.
#[must_use]
pub fn pbe_exchange_gradient_only() -> PbeExchangeGradient {
    PbeExchangeGradient
}

/// PBE exchange with VWN5 correlation.
///
/// **Not PBE.** PBE's correlation is its own gradient-corrected functional built
/// on PW92, and this pairs PBE exchange with the local VWN correlation already
/// implemented. It is a real functional — the gradient correction to exchange is
/// where most of the improvement over the LDA lives — but it must not be
/// reported as PBE, so it is named for what it is.
#[derive(Debug, Clone, Copy, Default)]
pub struct PbeExchangeVwn;

impl Functional for PbeExchangeVwn {
    fn name(&self) -> &'static str {
        "PBEx-VWN"
    }

    fn needs_gradient(&self) -> bool {
        true
    }

    fn exact_exchange(&self) -> f64 {
        0.0
    }

    fn evaluate(&self, density: &Density) -> Value {
        PbeExchange
            .evaluate(density)
            .plus(super::lda::VwnCorrelation.evaluate(density))
    }

    fn linearize(
        &self,
        density: &Density,
        direction: &Density,
    ) -> qemicore_common::Result<super::kernel::LinearizedValue> {
        super::kernel::evaluate(density, direction, |d| {
            exchange(d, true).plus(super::lda::vwn(d))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::check::derivatives_match_finite_differences;
    use super::super::lda::Slater;
    use super::*;

    /// Densities with a spread of reduced gradients, including the uniform limit
    /// and gradients large enough to saturate the enhancement factor.
    fn probes() -> Vec<Density> {
        let mut out = Vec::new();
        for total in [1e-6_f64, 0.01, 0.3, 2.0, 40.0] {
            for zeta in [0.0_f64, 0.4, 1.0] {
                for gradient in [0.0_f64, 0.01, 1.0, 50.0] {
                    let rho_alpha = 0.5 * total * (1.0 + zeta);
                    let rho_beta = 0.5 * total * (1.0 - zeta);
                    out.push(Density {
                        rho_alpha,
                        rho_beta,
                        sigma_aa: gradient * rho_alpha * rho_alpha,
                        sigma_ab: gradient * rho_alpha * rho_beta,
                        sigma_bb: gradient * rho_beta * rho_beta,
                    });
                }
            }
        }
        out
    }

    #[test]
    fn pbe_exchange_derivatives_match_finite_differences() {
        for density in probes() {
            derivatives_match_finite_differences(&PbeExchange, density, 1e-5);
        }
    }

    #[test]
    fn the_combined_functional_derivatives_match_finite_differences() {
        for density in probes() {
            derivatives_match_finite_differences(&PbeExchangeVwn, density, 1e-5);
        }
    }

    /// At zero gradient PBE exchange must be Slater exchange, exactly.
    ///
    /// The constraint that fixes the functional's whole normalization: a GGA is
    /// a correction to the LDA, and if it does not reduce to it the correction
    /// has been applied to the wrong baseline.
    #[test]
    fn a_uniform_density_recovers_slater_exchange() {
        for total in [1e-4_f64, 0.5, 7.0] {
            for zeta in [0.0_f64, 0.3, 1.0] {
                let density = Density {
                    rho_alpha: 0.5 * total * (1.0 + zeta),
                    rho_beta: 0.5 * total * (1.0 - zeta),
                    ..Density::default()
                };
                let gradient_corrected = PbeExchange.evaluate(&density).e;
                let local = Slater.evaluate(&density).e;
                assert!(
                    (gradient_corrected - local).abs() < 1e-14 * local.abs().max(1e-12),
                    "ρ={total}, ζ={zeta}: PBE gives {gradient_corrected:.14}, \
                     Slater gives {local:.14}"
                );
            }
        }
    }

    /// The exact spin-scaling relation, which pins the factor of four on `σ`.
    ///
    /// `σ` is quadratic in `∇ρ`, so doubling a spin density means quadrupling
    /// its `σ`. Using two instead leaves a functional that still reduces to
    /// Slater, still passes every derivative check, and is wrong wherever the
    /// density has a gradient — which is everywhere that matters.
    #[test]
    fn pbe_exchange_obeys_the_exact_spin_scaling_relation() {
        for density in probes() {
            let mixed = PbeExchange.evaluate(&density).e;
            let doubled = |rho: f64, sigma: f64| {
                PbeExchange
                    .evaluate(&Density {
                        rho_alpha: rho,
                        rho_beta: rho,
                        sigma_aa: sigma,
                        sigma_ab: sigma,
                        sigma_bb: sigma,
                    })
                    .e
            };
            let scaled = 0.5
                * (doubled(density.rho_alpha, density.sigma_aa)
                    + doubled(density.rho_beta, density.sigma_bb));
            assert!(
                (mixed - scaled).abs() < 1e-12 * mixed.abs().max(1e-10),
                "spin scaling fails at ρ_α={:.3e}, σ_αα={:.3e}: {mixed:.14} vs {scaled:.14}",
                density.rho_alpha,
                density.sigma_aa
            );
        }
    }

    /// The Lieb–Oxford bound: `F_x ≤ 1 + κ` for every density, however sharp.
    ///
    /// This is what `κ` is *for*, and it is a property of the exact functional
    /// rather than of this approximation, so it must hold at every point rather
    /// than on average. Checked against Slater, whose ratio to PBE is exactly
    /// the enhancement factor.
    #[test]
    fn the_enhancement_factor_respects_the_lieb_oxford_bound() {
        for gradient in [0.0_f64, 1.0, 1e3, 1e8, 1e14] {
            let density = Density {
                rho_alpha: 0.5,
                rho_beta: 0.5,
                sigma_aa: gradient,
                sigma_ab: gradient,
                sigma_bb: gradient,
            };
            let enhancement = PbeExchange.evaluate(&density).e / Slater.evaluate(&density).e;
            assert!(
                (1.0..=1.0 + KAPPA + 1e-12).contains(&enhancement),
                "σ={gradient:e}: enhancement factor {enhancement} is outside [1, {}]",
                1.0 + KAPPA
            );
        }
    }

    /// Exchange is stabilizing and a gradient can only make it more so.
    #[test]
    fn a_gradient_lowers_the_exchange_energy() {
        let uniform = Density {
            rho_alpha: 0.4,
            rho_beta: 0.4,
            ..Density::default()
        };
        let varying = Density {
            sigma_aa: 0.3,
            sigma_ab: 0.3,
            sigma_bb: 0.3,
            ..uniform
        };
        let flat = PbeExchange.evaluate(&uniform).e;
        let sharp = PbeExchange.evaluate(&varying).e;
        assert!(sharp < flat, "{sharp} is not below {flat}");
    }

    #[test]
    fn vacuum_contributes_nothing() {
        let value = PbeExchange.evaluate(&Density::default());
        assert!(value.e.abs() < f64::EPSILON);
        assert!(value.v_rho_alpha.is_finite() && value.v_sigma_aa.is_finite());
    }

    /// What the gradient cutoff actually costs, stated rather than assumed
    /// small.
    ///
    /// It is a genuine discontinuity: switching the enhancement factor off takes
    /// it from as much as `1 + κ` down to `1`, so the *relative* jump is tens of
    /// percent. What makes it harmless is where it sits — at `ρ = 1e-10` the
    /// exchange energy density is around `4e-14`, so the absolute jump is
    /// `3e-14` per unit volume.
    ///
    /// Worth measuring rather than waving away, because a Fock matrix that jumps
    /// as the density crosses a threshold is exactly the kind of thing that
    /// stops an SCF converging — the DIIS collapse found while wiring in the LDA
    /// was that shape of problem.
    #[test]
    fn the_gradient_cutoff_costs_little_in_absolute_terms() {
        let at = |rho: f64| {
            PbeExchange
                .evaluate(&Density {
                    rho_alpha: 0.5 * rho,
                    rho_beta: 0.5 * rho,
                    sigma_aa: rho * rho,
                    sigma_ab: rho * rho,
                    sigma_bb: rho * rho,
                })
                .e
        };
        let below = at(GRADIENT_CUTOFF * 0.999);
        let above = at(GRADIENT_CUTOFF * 1.001);
        let jump = (below - above).abs();

        assert!(jump < 1e-12, "the cutoff jumps by {jump:e} per unit volume");
        // And it is a large *relative* jump, so the bound above is doing real
        // work rather than restating that both sides are near zero.
        assert!(
            jump > 0.1 * below.abs(),
            "the jump is {jump:e} against an energy density of {:e}; if it has \
             become relatively small the cutoff could simply be lowered",
            below.abs()
        );
    }

    #[test]
    fn pbe_correlation_derivatives_match_finite_differences() {
        for density in probes() {
            derivatives_match_finite_differences(&PbeCorrelation, density, 1e-4);
        }
    }

    #[test]
    fn pbe_derivatives_match_finite_differences() {
        for density in probes() {
            derivatives_match_finite_differences(&Pbe, density, 1e-4);
        }
    }

    #[test]
    fn pbe0_derivatives_match_finite_differences() {
        for density in probes() {
            derivatives_match_finite_differences(&Pbe0, density, 1e-4);
        }
    }

    /// PBE correlation must reduce to PW92 for a uniform density: `H` vanishes
    /// when the gradient does, by construction.
    #[test]
    fn a_uniform_density_recovers_pw92_correlation() {
        use super::super::lda::Pw92Correlation;

        for total in [1e-4_f64, 0.02, 0.9, 15.0] {
            for zeta in [0.0_f64, 0.35, 1.0] {
                let density = Density {
                    rho_alpha: 0.5 * total * (1.0 + zeta),
                    rho_beta: 0.5 * total * (1.0 - zeta),
                    ..Density::default()
                };
                let gradient_corrected = PbeCorrelation.evaluate(&density);
                let local = Pw92Correlation.evaluate(&density);
                assert!(
                    (gradient_corrected.e - local.e).abs() < 1e-14 * local.e.abs().max(1e-12),
                    "ρ={total}, ζ={zeta}: PBE gives {}, PW92 gives {}",
                    gradient_corrected.e,
                    local.e
                );
                assert!(
                    (gradient_corrected.v_rho_alpha - local.v_rho_alpha).abs() < 1e-12,
                    "the potentials disagree at ρ={total}, ζ={zeta}"
                );
            }
        }
    }

    /// The gradient correction to correlation is *destabilizing*: it removes
    /// correlation energy where the density varies rapidly, which is the
    /// opposite sign to the exchange correction.
    ///
    /// Worth asserting because getting the sign wrong would leave a functional
    /// that still reduces to PW92 and still passes every derivative check, and
    /// would over-bind everything.
    #[test]
    fn the_correlation_gradient_correction_raises_the_energy() {
        let uniform = Density {
            rho_alpha: 0.3,
            rho_beta: 0.3,
            ..Density::default()
        };
        let varying = Density {
            sigma_aa: 0.2,
            sigma_ab: 0.2,
            sigma_bb: 0.2,
            ..uniform
        };
        let flat = PbeCorrelation.evaluate(&uniform).e;
        let sharp = PbeCorrelation.evaluate(&varying).e;
        assert!(
            sharp > flat,
            "the correction lowered correlation from {flat} to {sharp}"
        );
        assert!(sharp <= 0.0, "correlation became positive: {sharp}");
    }

    /// A rapidly varying density has no correlation energy left: `H → −ε_c` as
    /// `t → ∞`, so the total goes to zero. This is one of the constraints PBE
    /// was built to satisfy.
    #[test]
    fn correlation_vanishes_for_a_rapidly_varying_density() {
        let density = Density {
            rho_alpha: 0.3,
            rho_beta: 0.3,
            sigma_aa: 1e8,
            sigma_ab: 1e8,
            sigma_bb: 1e8,
        };
        let e = PbeCorrelation.evaluate(&density).e;
        let local = super::super::lda::Pw92Correlation.evaluate(&density).e;
        assert!(
            e.abs() < 0.05 * local.abs(),
            "correlation is {e} against a local {local}; it should have been \
             quenched"
        );
    }

    /// PBE0 keeps exactly a quarter of the exact exchange, and its semilocal
    /// part supplies the other three quarters.
    #[test]
    fn pbe0_splits_its_exchange_in_the_documented_ratio() {
        assert!((Pbe0.exact_exchange() - 0.25).abs() < 1e-15);

        let density = Density {
            rho_alpha: 0.4,
            rho_beta: 0.25,
            sigma_aa: 0.1,
            sigma_ab: 0.05,
            sigma_bb: 0.03,
        };
        let hybrid = Pbe0.evaluate(&density).e;
        let pure = Pbe.evaluate(&density).e;
        let correlation = PbeCorrelation.evaluate(&density).e;
        // Removing a quarter of the semilocal exchange is the only difference.
        let expected = pure - 0.25 * (pure - correlation);
        assert!(
            (hybrid - expected).abs() < 1e-14 * expected.abs(),
            "PBE0 gives {hybrid:.14}, expected {expected:.14}"
        );
    }

    #[test]
    fn minority_spin_factor_retains_relative_precision() {
        use qemicore_tensor::dual::Dual;
        for minority in [1e-6_f64, 1e-9, 1e-12] {
            let d = Density {
                rho_alpha: Dual::constant(0.6),
                rho_beta: Dual {
                    value: minority,
                    derivative: minority,
                },
                ..Density::default()
            };
            let (phi, slope) = spin_factor(&d);
            let rho = 0.6 + minority;
            let plus = 1.2 / rho;
            let minus = 2.0 * minority / rho;
            let expected_slope = (plus.powf(-1.0 / 3.0) - minus.powf(-1.0 / 3.0)) / 3.0;
            assert!((slope.value - expected_slope).abs() <= 2e-15 * expected_slope.abs());
            // d zeta / d log(rho_beta) = -2 rho_alpha rho_beta / rho^2.
            let dzeta = -1.2 * minority / (rho * rho);
            let expected_phi_change = expected_slope * dzeta;
            assert!(
                (phi.derivative - expected_phi_change).abs() <= 2e-12 * expected_phi_change.abs()
            );
            let expected_slope_change =
                -(plus.powf(-4.0 / 3.0) + minus.powf(-4.0 / 3.0)) / 9.0 * dzeta;
            assert!(
                (slope.derivative - expected_slope_change).abs()
                    <= 2e-12 * expected_slope_change.abs()
            );
        }
    }

    #[test]
    fn minority_pbe_potential_response_matches_resolved_density_differences() {
        use super::super::kernel::fields;
        for minority in [1e-6_f64, 1e-8, 1e-10, 1e-12] {
            let point = Density {
                rho_alpha: 0.6,
                rho_beta: minority,
                sigma_aa: 0.03,
                sigma_ab: 0.0,
                sigma_bb: minority * minority,
            };
            let direction = Density {
                rho_beta: minority,
                ..Density::default()
            };
            let response = PbeCorrelation.linearize(&point, &direction).unwrap();
            let h = f64::EPSILON.powf(0.2);
            let samples = [-2.0, -1.0, 1.0, 2.0].map(|factor| {
                let d = Density {
                    rho_beta: minority * (1.0 + factor * h),
                    ..point
                };
                fields(&PbeCorrelation.evaluate(&d))
            });
            for (i, actual) in fields(&response.change).into_iter().enumerate() {
                let expected = (8.0 * (samples[2][i] - samples[1][i])
                    - (samples[3][i] - samples[0][i]))
                    / (12.0 * h);
                assert!(
                    (actual - expected).abs() <= 2e-9 + 2e-6 * actual.abs().max(expected.abs()),
                    "minority={minority:e} field={i}: {actual:e} versus {expected:e}"
                );
            }
        }
    }

    /// PW92 and VWN5 are fits to the same data and must agree to within the
    /// spread of that data — a few percent — everywhere the density is
    /// chemically relevant.
    ///
    /// Not a tight check, and not meant to be: it catches a transcribed
    /// parameter or a dropped term, which would show up as tens of percent or
    /// worse, without pretending the two parametrizations are interchangeable.
    #[test]
    fn pw92_and_vwn_agree_to_within_their_fitting_spread() {
        use super::super::lda::{Pw92Correlation, VwnCorrelation};

        for total in [0.01_f64, 0.1, 1.0, 10.0] {
            for zeta in [0.0_f64, 0.5, 1.0] {
                let density = Density {
                    rho_alpha: 0.5 * total * (1.0 + zeta),
                    rho_beta: 0.5 * total * (1.0 - zeta),
                    ..Density::default()
                };
                let pw92 = Pw92Correlation.evaluate(&density).e;
                let vwn = VwnCorrelation.evaluate(&density).e;
                let relative = (pw92 - vwn).abs() / vwn.abs().max(1e-12);
                assert!(
                    relative < 0.05,
                    "ρ={total}, ζ={zeta}: PW92 {pw92:.8} against VWN {vwn:.8}, \
                     differing by {:.1}%",
                    relative * 100.0
                );
            }
        }
    }
}
